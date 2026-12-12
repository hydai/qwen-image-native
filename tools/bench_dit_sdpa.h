#pragma once
#include "bench_dit_mass.h"

namespace throughput {
struct AttentionCase {
    const char* name;
    int batches;        // 0 keeps the token-major MPSGraph result.
    int stride;         // Number of queries per head, including any padding.
};

inline bool run_sdpa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                     int8_t* quant, float* scales, int rows, int keys, int block) {
    const bool sweep = experiment == "sdpa-sweep";
    if (sweep && step != 1) return false;
    if (rows != 8664 || keys < rows || block != attention_calls++)
        throw std::runtime_error("Unexpected attention shape or block order");
    if (query::plan.mask) return query::run(step,block,q,k,v,keys,out,quant,scales);
    if (experiment == "sdpa-mass") {
        mass::sample(q,k,keys-rows,block);
        return false; // Let the normal full-resolution attention drive generation.
    }
    auto apply = [&](AttentionCase c, uint16_t* y, int8_t* codes, float* scale, uint16_t* pad) {
        if (c.stride != rows) {
            metal::dispatch("pad_queries", MTLSizeMake((c.stride+7)/8,32,1), MTLSizeMake(256,1,1),
                            true, q, pad, rows, c.stride);
        }
        if (!metal_bench_sdpa(c.stride == rows ? q : pad, k, v, y, c.stride, keys, 32,
                              c.batches != 0, 128, std::max(c.batches, 1)))
            throw std::runtime_error("Missing BF16 SDPA path");
        if (c.batches)
            metal::dispatch("rotate_heads", MTLSizeMake(rows,1,1), MTLSizeMake(256,1,1),
                            true, y, codes, scale, c.stride);
        else
            launch_convrot256_quant_i8_bf16(y, codes, scale, rows, 4096);
    };
    if (!sweep) {
        int batches = experiment == "sdpa-head" ? 1 : experiment == "sdpa-b32" ? 32 : 4;
        apply({experiment.c_str(), batches, rows}, out, quant, scales, nullptr);
        return true;
    }

    const int aligned = (rows+127)/128*128;
    const AttentionCase cases[] = {
        {"base",0,rows}, {"head",1,rows}, {"b4",4,rows}, {"b32",32,rows},
        {"align",1,aligned}, {"square",1,keys}, {"b4align",4,aligned}, {"repeat",0,rows},
    };
    constexpr int count = std::size(cases), rounds = 4;
    const size_t storage = size_t(std::max(aligned,keys))*4096;
    Buffer<uint16_t> padded(storage), actual(storage);
    Buffer<int8_t> codes(size_t(rows)*4096);
    Buffer<float> scale(rows);
    Buffer<uint32_t> diff(3*rows);
    std::array<std::array<double,rounds>,count> times{};
    std::array<bool,count> accepted;
    accepted.fill(true);

    // The sampler always uses this control; none of the candidates below
    // can affect another block, even if it fails a numerical check.
    apply(cases[0], out, quant, scales, nullptr);
    hipDeviceSynchronize();
    auto compare = [&](int stride) {
        metal::dispatch("sdpa_compare", MTLSizeMake(rows,1,1), MTLSizeMake(32,1,1), true,
                        out, actual.data, quant, codes.data, scales, scale.data, diff.data, stride);
        hipDeviceSynchronize();
        std::array<unsigned,3> changed{};
        for (int t = 0; t < rows; ++t)
            for (int j = 0; j < 3; ++j) changed[j] += diff.data[3*t+j];
        return changed;
    };
    auto run = [&](int j, int round) {
        if (!accepted[j]) return;
        auto c = cases[j];
        GpuTimer timer;
        timer.start();
        apply(c, actual.data, codes.data, scale.data, padded.data);
        double ms = timer.stop_ms();
        auto errors = compare(c.batches ? c.stride : 0);
        if (errors[0] || errors[1] || errors[2]) {
            if (!c.batches) throw std::runtime_error("SDPA reference was not reproducible");
            printf("[sdpa-reject] block=%d case=%s bf16=%u codes=%u scales=%u\n",
                   block, c.name, errors[0], errors[1], errors[2]);
            accepted[j] = false;
        }
        if (round >= 0) times[j][round] = ms;
    };
    if (!block) {
        printf("[sdpa] step=2 rows=%d keys=%d heads=32 aligned=%d rounds=%d cases=%d\n",
               rows,keys,aligned,rounds,count);
        for (int j = 0; j < count; ++j) {
            run(j,-1);
            if (j == 0) {
                // Corrupt the final BF16 value, INT8 code and row scale
                // to check all three counters on the partial final tile.
                actual.data[rows*4096-1] ^= 1;
                codes.data[rows*4096-1] ^= 1;
                scale.data[rows-1] = -1;
                if (compare(0) != std::array<unsigned,3>{1,1,1})
                    throw std::runtime_error("SDPA comparison self-test failed");
            }
        }
    }
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < count; ++j)
            run((block + (r/2)*(count/2) + (r%2 ? count-1-j : j)) % count,r);

    printf("[sdpa-ms] block=%d", block);
    for (int j = 0; j < count; ++j) {
        const auto& t = times[j];
        if (accepted[j]) printf(" %s=%.4f,%.4f,%.4f,%.4f", cases[j].name,t[0],t[1],t[2],t[3]);
    }
    putchar('\n');
    return true;
}

inline void run_qkv(const QwenDiTBlock& b, const int8_t* x, const float* xs,
                    const float* cs, const float* sn, uint16_t* q, uint16_t* k, uint16_t* v,
                    int rows, int keys, int block) {
    if (block != cache::plan.index(step,qkv_calls++) + temporal::reused + skip::state.skipped ||
        rows != tokens::plan.rows(step,block,false) || keys < rows)
        throw std::runtime_error("Unexpected QKV layout or block");
    if (tokens::plan.mask) tokens::attention_rows += rows;
    struct Variant {
        const char* label;
        Kernel separate;
        const char* fused = nullptr;
    };
    constexpr Variant original[] = {
        {"base",Kernel::Base}, {"wide",Kernel::Wide}, {"local",Kernel::Base,"qkv_local"},
        {"local8",Kernel::Base,"qkv_local_grouped"}, {"shuffle",Kernel::Base,"qkv_shuffle"},
        {"shuffle8",Kernel::Base,"qkv_shuffle_grouped"}, {"square",Kernel::Square}, {"repeat",Kernel::Base}
    };
    constexpr Variant vectorized[] = {
        {"base",Kernel::Base,"qkv_local_grouped"}, {"v2",Kernel::Base,"qkv_v2"},
        {"v4",Kernel::Base,"qkv_v4"}, {"v8",Kernel::Base,"qkv_v8"},
        {"v4p4",Kernel::Base,"qkv_v4p4"}, {"v4p16",Kernel::Base,"qkv_v4p16"},
        {"v4fix",Kernel::Base,"qkv_v4fix"}, {"repeat",Kernel::Base,"qkv_local_grouped"}
    };
    const bool vector_sweep = experiment == "i8-qkv" && step == 1;
    const auto& cases = vector_sweep ? vectorized : original;
    auto apply = [&](Variant option, uint16_t* oq, uint16_t* ok, uint16_t* ov) {
        if (option.fused) {
            metal::dispatch(option.fused, MTLSizeMake(96,(rows+63)/64,1), MTLSizeMake(128,1,1), true,
                            x,xs,b.d_w_qkv,b.d_s_qkv,oq,ok,ov,b.d_norm_q,b.d_norm_k,cs,sn,rows,keys,DiT::EPS);
        } else {
            kernel = option.separate;
            launch_gemm_i8_split_qkv(x,xs,b.d_w_qkv,b.d_s_qkv,oq,ok,ov,rows,dim,dim,keys,keys-rows);
            kernel = Kernel::Base;
            launch_rms_rope_qk_dit(oq,ok,b.d_norm_q,b.d_norm_k,cs,sn,rows,DiT::HEADS,DiT::EPS,keys,keys-rows);
        }
    };
    if (!vector_sweep && experiment != "qkv-sweep") {
        apply({"fused",Kernel::Base,"qkv_local_grouped"}, q,k,v);
        return;
    }
    apply(cases[0],q,k,v);
    hipDeviceSynchronize();
    const size_t nq = size_t(rows)*dim, nk = size_t(keys)*dim;
    Buffer<uint16_t> oq(nq), ok(nk), ov(nk);
    for (int h = 0; h < DiT::HEADS; ++h) {
        size_t start = h * keys * DiT::HEAD_DIM, prefix = (keys-rows)*DiT::HEAD_DIM;
        memcpy(ok.data + start, k + start, 2*prefix);
        memcpy(ov.data + start, v + start, 2*prefix);
    }
    constexpr int count = std::size(original), rounds = 4;
    std::array<std::array<double,rounds>,count> times{};
    std::array<bool,count> accepted;
    accepted.fill(true);
    auto measure = [&](int j, int r) {
        if (!accepted[j]) return;
        if (vector_sweep) {
            memset(oq.data,0xff,2*nq);
            for (int h = 0; h < DiT::HEADS; ++h) {
                const size_t start = ((h+1)*keys-rows)*DiT::HEAD_DIM;
                memset(ok.data+start,0xff,2*rows*DiT::HEAD_DIM);
                memset(ov.data+start,0xff,2*rows*DiT::HEAD_DIM);
            }
        }
        GpuTimer timer;
        timer.start();
        apply(cases[j],oq.data,ok.data,ov.data);
        double ms = timer.stop_ms();
        bool bad_q = memcmp(oq.data,q,2*nq), bad_k = memcmp(ok.data,k,2*nk), bad_v = memcmp(ov.data,v,2*nk);
        if (bad_q || bad_k || bad_v) {
            if (j == 0 || j == count-1) throw std::runtime_error("Unstable QKV control");
            printf("[qkv-reject] block=%d case=%s q=%d k=%d v=%d\n", block,cases[j].label,bad_q,bad_k,bad_v);
            accepted[j] = false;
        }
        if (r >= 0) times[j][r] = ms;
    };
    if (!block) {
        printf("[qkv] step=2 rows=%d keys=%d heads=32 rounds=%d cases=%d\n", rows,keys,rounds,count);
        for (int j = 0; j < count; ++j) measure(j,-1);
    }
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < count; ++j)
            measure((block+(r/2)*(count/2)+(r%2 ? count-1-j : j)) % count,r);
    printf("[qkv-ms] block=%d",block);
    for (int j = 0; j < count; ++j) {
        auto& t = times[j];
        if (accepted[j]) printf(" %s=%.4f,%.4f,%.4f,%.4f",cases[j].label,t[0],t[1],t[2],t[3]);
    }
    putchar('\n');
}

// Repeat each complete step on the same latent. Rotate starting order and
// reverse it to balance drift. Only the original velocity drives Euler.
template<size_t N>
inline void compare_steps(const char* const (&modes)[N], DiT& d, const float* latent, float sigma,
                          const float* te, float* velocity, size_t elements) {
    const std::string study = experiment;
    const bool joint = joint_steps(study);
    constexpr int count = N;
    Buffer<float> trial(elements);
    std::vector<float> expected(elements);
    const size_t bytes = elements * sizeof(float);
    if (!d.prefix_cached) d.fill_prefix_cache(te);
    hipDeviceSynchronize();
    std::array<std::array<double,2>,count> times{};
    bool first = true;
    auto run = [&](int j, int rep) {
        experiment = modes[j];
        auto dst = j ? trial.data : velocity;
        if (joint) std::memset(dst,0xff,bytes);
        GpuTimer timer;
        const double start = joint ? uptime_seconds() : 0.;
        timer.start();
        d.forward_step(latent,sigma,te,dst);
        double ms = timer.stop_ms();
        const double end = joint ? uptime_seconds() : 0.;
        end_step(true);
        if (first) memcpy(expected.data(),dst,bytes);
        else if (memcmp(expected.data(),dst,bytes))
            throw std::runtime_error("Velocity mismatch at step " + std::to_string(step+1) + " " + experiment);
        first = false;
        if (joint)
            printf("[joint] step=%d rep=%d mode=%s start=%.9f end=%.9f ms=%.4f\n",
                   step+1,rep,experiment.c_str(),start,end,ms);
        if (rep >= 0) times[j][rep] = ms;
    };
    // Warm the endpoints, covering all graph layouts and kernels in this study.
    if (!step) {
        run(0,-1);
        run(count-1,-1);
    }
    // For the two-factor study, balance the preceding mode within each set
    // of four steps. Swap inner and outer positions on the second trajectory.
    constexpr int order[] = {0,1,3,2};
    for (int rep = 0; rep < 2; ++rep) {
        for (int j = 0; j < count; ++j) {
            const int pos = rep ? count-1-j : j;
            const int offset = joint ? order[(pos + (study == "joint-shift" ? 2 : 0)) % 4] : pos;
            run((step+offset)%count,rep);
        }
    }
    experiment = study;
    printf("[steps-ms] step=%d elements=%zu exact=1", step+1,elements);
    for (int j = 0; j < count; ++j)
        printf(" %s=%.4f,%.4f",modes[j],times[j][0],times[j][1]);
    putchar('\n');
    fflush(stdout);
}

inline void compare_steps(DiT& d, const float* latent, float sigma, const float* te,
                          float* velocity, size_t elements) {
    constexpr const char* attention[] = {"packed","sdpa-b4","qkv-fused","attn-combo"};
    constexpr const char* int8[] = {"qkv-fused","i8-tuned"};
    constexpr const char* joint[] = {"qkv-fused","attn-combo","i8-tuned","joint-layout"};
    constexpr const char* registers[] = {"qkv-fused","greg64v4","greg128v4"};
    constexpr const char* rotations[] = {"qkv-fused","h256-v4","h256-v16"};
    constexpr const char* overlap_modes[] = {"qkv-fused","overlap-barrier19","overlap-early19"};
    if (joint_steps(experiment))
        compare_steps(joint,d,latent,sigma,te,velocity,elements);
    else if (experiment == "overlap-steps")
        compare_steps(overlap_modes,d,latent,sigma,te,velocity,elements);
    else if (experiment == "h256-steps")
        compare_steps(rotations,d,latent,sigma,te,velocity,elements);
    else if (experiment == "i8-reg-steps")
        compare_steps(registers,d,latent,sigma,te,velocity,elements);
    else if (experiment == "i8-steps")
        compare_steps(int8,d,latent,sigma,te,velocity,elements);
    else
        compare_steps(attention,d,latent,sigma,te,velocity,elements);
}
} // namespace throughput
