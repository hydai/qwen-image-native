#pragma once

namespace throughput::delta {
constexpr int dim = 4096;
constexpr size_t elements = size_t(rows)*dim;
struct Cache {
    Buffer<int8_t> codes{elements};
    Buffer<int32_t> dots{elements};
    Buffer<int8_t> permuted{dim*dim};
    Buffer<int> groups{dim/128};
    int last = -1;

    // Calibrate once on steps 1 -> 2. Apply the same K permutation to both
    // operands, leaving cached INT32 sums and FP32 scales in original order.
    void calibrate(const int8_t* x, const int8_t* w, int block) {
        GpuTimer timer;
        timer.start();
        std::array<int,dim/128> hits{};
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < dim/128; ++g) {
                int i = r*dim + g*128;
                hits[g] += !memcmp(x+i,codes.data+i,128);
            }
        std::iota(groups.data,groups.data+dim/128,0);
        std::stable_sort(groups.data,groups.data+dim/128,[&](int a, int b) { return hits[a] > hits[b]; });
        for (int n = 0; n < dim; ++n)
            for (int g = 0; g < dim/128; ++g)
                memcpy(permuted.data+n*dim+128*g,w+n*dim+128*groups.data[g],128);
        printf("[delta-order] block=%d ms=%.4f groups=",block,timer.stop_ms());
        for (int g = 0; g < dim/128; ++g) printf("%s%d",g ? "," : "",groups.data[g]);
        putchar('\n');
    }
};
inline std::array<std::unique_ptr<Cache>,blocks.size()> caches;

// Include readback and bucket construction in the measured compacted path.
// All fallback rows must sort before rows with a nonzero leading skip.
inline void bucket(const int* first, uint32_t* order) {
    std::array<int,34> next{};
    for (int i = 0; i < rows; ++i) {
        if (first[i] < -1 || first[i] > 32) throw std::runtime_error("Invalid delta offset");
        ++next[first[i]+1];
    }
    int total = 0;
    for (auto& n : next) {
        int count = n;
        n = total;
        total += count;
    }
    for (int i = 0; i < rows; ++i) order[next[first[i]+1]++] = i;
}

// The real projection always uses the current FP32 scales and gate. Reuse
// only the integer dot product, never the previous BF16 activation.
inline void replay(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                   uint16_t* dst, const float* gate, int m, int block) {
    if (m != rows || replayed >= blocks.size() || block != blocks[replayed])
        throw std::runtime_error("Unexpected delta projection");
    auto& cache = caches[replayed++];
    if (!step) cache = std::make_unique<Cache>();
    if (!cache || cache->last != step-1) throw std::runtime_error("Missing delta state");
    auto& old = *cache;
    Buffer<int32_t> reference(elements), updated(elements), first(rows);
    Buffer<int8_t> saved(elements), encoded(elements), sorted(elements);
    Buffer<uint32_t> order(rows);
    Buffer<uint16_t> trial(elements);
    const size_t bytes = elements*sizeof(uint16_t);
    std::vector<uint16_t> before(elements);
    hipDeviceSynchronize();
    memcpy(before.data(),dst,bytes);
    auto reset = [&] { memcpy(trial.data,before.data(),bytes); };
    auto control = [&](uint16_t* out) {
        launch_gemm_i8_gate_resid(x,xs,w,ws,out,gate,rows,dim,dim);
    };
    auto product = [&](const char* name, const int8_t* a, int32_t* out, bool ranked = false) {
        metal::dispatch(name, MTLSizeMake(dim/64,(rows+63)/64,1),MTLSizeMake(128,1,1),true,
                        a,xs,ranked ? old.permuted.data : w,ws,trial.data,gate,old.dots.data,
                        out,first.data,order.data,rows);
    };
    auto update = [&](bool compact, bool ranked = false) {
        metal::dispatch("delta_encode",MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),true,
                        x,old.codes.data,saved.data,encoded.data,first.data,old.groups.data,int(ranked));
        if (compact) {
            hipDeviceSynchronize();
            bucket(first.data,order.data);
            metal::dispatch("delta_gather",MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),true,
                            encoded.data,order.data,sorted.data);
        }
        product(compact ? "delta_prefix" : "delta_dense",
                compact ? sorted.data : encoded.data,updated.data,ranked);
    };
    auto check = [&](bool check_dots) {
        if (check_dots && memcmp(reference.data,updated.data,elements*sizeof(int32_t)))
            throw std::runtime_error("INT32 delta reconstruction failed");
        if (memcmp(dst,trial.data,bytes)) throw std::runtime_error("BF16 delta residual mismatch");
    };
    control(dst);
    hipDeviceSynchronize();
    reset();
    product("delta_seed",x,reference.data);
    hipDeviceSynchronize();
    check(false);

    if (!step) {
        if (!block) {
            // Force complete and partial prefix skips, including the tail,
            // plus rows whose signed difference cannot fit in one byte.
            memcpy(old.codes.data,x,elements);
            for (int i = 0; i < rows; ++i) {
                int j = i*dim;
                if (i < 64) {
                    while (j < (i+1)*dim && (x[j] == 0 || x[j] == -1)) ++j;
                    if (j == (i+1)*dim) throw std::runtime_error("Cannot force overflow in delta self-test");
                    old.codes.data[j] = x[j] > 0 ? -128 : 127;
                } else if (i < 128) {
                    j += 3*128;
                    old.codes.data[j] = x[j] == 127 ? 126 : x[j]+1;
                }
            }
            product("delta_seed",old.codes.data,updated.data);
            hipDeviceSynchronize();
            std::swap(old.dots.data,updated.data);
            reset();
            update(true);
            hipDeviceSynchronize();
            check(true);
            if (first.data[64] != 3 || first.data[rows-1] != 32 ||
                std::count(first.data,first.data+64,-1) != 64)
                throw std::runtime_error("Delta self-test did not exercise all paths");
            puts("[check] delta_self_test=exact");
        }
        memcpy(old.codes.data,x,elements);
        std::swap(old.dots.data,reference.data);
    } else {
        if (step == 1) old.calibrate(x,w,block);
        memset(saved.data,0,elements);
        memset(encoded.data,0,elements);
        memset(sorted.data,0,elements);
        int possible[2]{}, omitted[2]{};
        constexpr const char* labels[] = {"base","dense","prefix","ranked","repeat"};
        constexpr int count = std::size(labels), rounds = 4;
        std::array<std::array<double,rounds>,count> times{};
        auto run = [&](int j, int round) {
            reset();
            const bool changed = j >= 1 && j <= 3;
            if (changed) memset(updated.data,0x7f,elements*sizeof(int32_t));
            GpuTimer timer;
            timer.start();
            if (changed) update(j >= 2,j == 3);
            else control(trial.data);
            double elapsed = timer.stop_ms();
            check(changed);
            if (round == 0 && (j == 2 || j == 3)) {
                for (int i = 0; i < rows; ++i) {
                    possible[j-2] += std::max(0,first.data[i]);
                    if (i%64 == 0)
                        omitted[j-2] += std::max(0,first.data[order.data[i]]) * std::min(64,rows-i);
                }
            }
            if (round >= 0) times[j][round] = elapsed;
        };
        if (step == 1 && !block) for (int j = 0; j < count; ++j) run(j,-1);
        for (int r = 0; r < rounds; ++r)
            for (int j = 0; j < count; ++j)
                run((step+replayed+(r/2)*2+(r%2 ? count-1-j : j))%count,r);
        if (memcmp(saved.data,x,elements)) throw std::runtime_error("Stale delta codes");
        printf("[delta-ms] step=%d block=%d fallback=%ld leading=%d skipped=%d"
               " ranked_leading=%d ranked_skipped=%d exact=1",step+1,block,
               long(std::count(first.data,first.data+rows,-1)),possible[0],omitted[0],possible[1],omitted[1]);
        auto print_times = [&](int j) {
            auto& t = times[j];
            printf(" %s=%.4f,%.4f,%.4f,%.4f",labels[j],t[0],t[1],t[2],t[3]);
        };
        for (int j = 0; j < count; ++j) print_times(j);
        putchar('\n');
        std::swap(old.dots.data,updated.data);
        std::swap(old.codes.data,saved.data);

        // Only after all real samples. Vary a synthetic previous activation
        // while holding the current input, weights and expected result fixed.
        // Every row shares a prefix, with no overflow or fragmented buckets.
        if (step == 7 && block == blocks.back()) {
            for (int skip : {0,16,32,8,24,4,20,12,28}) {
                memcpy(old.codes.data,x,elements);
                for (int r = 0; r < rows; ++r)
                    for (int g = skip; g < dim/128; ++g) {
                        int i = r*dim + g*128;
                        old.codes.data[i] = x[i] == 127 ? 126 : x[i]+1;
                    }
                reset();
                product("delta_seed",old.codes.data,updated.data);
                hipDeviceSynchronize();
                std::swap(old.dots.data,updated.data);
                // Reuse the two controls and the natural prefix path.
                for (int r = 0; r < rounds; ++r)
                    for (int j = 0; j < 3; ++j)
                        run(2*((r/2+(r%2 ? 2-j : j))%3),r);
                if (std::count(first.data,first.data+rows,skip) != rows)
                    throw std::runtime_error("Incorrect synthetic prefix length");
                printf("[delta-forced] groups=%d exact=1",skip);
                for (int j : {0,2,4}) print_times(j);
                putchar('\n');
            }
        }
        fflush(stdout);
    }
    old.last = step;
    if (step == 7) cache.reset();
}
} // namespace throughput::delta
