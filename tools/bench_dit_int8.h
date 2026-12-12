#pragma once

namespace throughput {
struct Int8Tile {
    const char* name;
    int rows = 0, cols = 0, groups = 0;
};

// Restore inputs outside the timer and always advance the sampler using the
// original result in dst. Poison the entire write-only SwiGLU destination.
template<size_t N, class Apply>
inline void sweep_int8(const Int8Tile (&cases)[N], const char* stage, int block, int depth,
                       uint16_t* dst, size_t elements, bool inplace, Apply apply) {
    const size_t bytes = elements*sizeof(uint16_t);
    Buffer<uint16_t> trial(elements);
    std::vector<uint16_t> before(inplace ? elements : 0);
    if (inplace) {
        hipDeviceSynchronize();
        memcpy(before.data(),dst,bytes);
    }
    apply(cases[0],dst);
    hipDeviceSynchronize();

    constexpr int count = N, rounds = 4;
    std::array<std::array<double,rounds>,count> times{};
    std::array<bool,count> accepted;
    accepted.fill(true);
    auto run = [&](int j, int r) {
        if (!accepted[j]) return;
        if (inplace) memcpy(trial.data,before.data(),bytes);
        else memset(trial.data,0xff,bytes);
        GpuTimer timer;
        timer.start();
        apply(cases[j],trial.data);
        double ms = timer.stop_ms();
        if (memcmp(trial.data,dst,bytes)) {
            if (!cases[j].rows) throw std::runtime_error("Unstable INT8 control");
            auto diff = std::mismatch(trial.data,trial.data+elements,dst);
            printf("[i8-reject] stage=%s block=%d case=%s index=%zu got=%u want=%u\n",
                   stage,block,cases[j].name,size_t(diff.first-trial.data),*diff.first,*diff.second);
            accepted[j] = false;
        }
        if (r >= 0) times[j][r] = ms;
    };
    if (!block) {
        printf("[i8] stage=%s step=2 rows=8664 depth=%d rounds=%d cases=%d\n",stage,depth,rounds,count);
        for (int j = 0; j < count; ++j) run(j,-1);
    }
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < count; ++j)
            run((block + (r/2)*(count/2) + (r%2 ? count-1-j : j)) % count,r);
    printf("[i8-ms] stage=%s block=%d",stage,block);
    for (int j = 0; j < count; ++j) {
        const auto& t = times[j];
        if (accepted[j]) printf(" %s=%.4f,%.4f,%.4f,%.4f",cases[j].name,t[0],t[1],t[2],t[3]);
    }
    putchar('\n');
    fflush(stdout);
}

inline void int8_residual(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                          uint16_t* dst, const float* gate, int rows, int depth, int block) {
    constexpr Int8Tile cases[] = {
        {"base"}, {"tg64",64,64,4}, {"tgwide",64,128,4}, {"tgtall",128,64,4},
        {"regwide",64,128,4}, {"regtall",128,64,4}, {"reg128",128,128,8},
        {"reg128_4",128,128,4}, {"reg128_2p",128,128,8},
        {"reg256",128,256,8}, {"reg256t",256,128,8}, {"repeat"}
    };
    const bool down = depth == 12288;
    if (rows != 8664 || (!down && depth != dim) || residual_calls++ != 2*block+int(down))
        throw std::runtime_error("Unexpected INT8 residual input");
    auto apply = [&](Int8Tile t, uint16_t* out) {
        if (!t.rows) {
            launch_gemm_i8_gate_resid(x,xs,w,ws,out,gate,rows,dim,depth);
        } else {
            metal::dispatch(t.name, MTLSizeMake(dim/t.cols, (rows+t.rows-1)/t.rows, 1),
                            MTLSizeMake(t.groups*32,1,1), true, x,xs,w,ws,out,gate,rows,depth);
        }
    };
    if (experiment == "i8-tuned") {
        apply(down ? Int8Tile{"down_v4",64,128,4} : Int8Tile{"out_v4",64,64,4},dst);
    } else if (experiment == "i8-refine" && step == 1) {
        constexpr Int8Tile out_cases[] = {
            {"base"}, {"tg64",64,64,4}, {"out_p2",64,64,4}, {"out_p4",64,64,4},
            {"out_p16",64,64,4}, {"out_v2",64,64,4}, {"out_v4",64,64,4}, {"out_v8",64,64,4}, {"repeat"}
        };
        constexpr Int8Tile down_cases[] = {
            {"base"}, {"tgwide",64,128,4}, {"down_p2",64,128,4}, {"down_p4",64,128,4},
            {"down_p16",64,128,4}, {"down_v2",64,128,4}, {"down_v4",64,128,4}, {"down_v8",64,128,4}, {"repeat"}
        };
        sweep_int8(down ? down_cases : out_cases,down ? "down" : "out",block,depth,dst,size_t(rows)*dim,true,apply);
    } else if (experiment == "i8-sweep" && step == 1)
        sweep_int8(cases,down ? "down" : "out",block,depth,dst,size_t(rows)*dim,true,apply);
    else
        apply(cases[0],dst);
}

inline bool int8_gate(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                      uint16_t* dst, int rows, int block) {
    if (experiment == "i8-tuned") {
        if (rows != 8664 || block != vector_gates++)
            throw std::runtime_error("Unexpected INT8 gate tile order");
        metal::dispatch("guvec4", MTLSizeMake(12288/64,(rows+63)/64,1),
                        MTLSizeMake(128,1,1), true, x,xs,w,ws,dst,rows);
        return true;
    }
    if ((experiment != "i8-gates" && experiment != "i8-refine" && experiment != "i8-registers") || step != 1) return false;
    if (rows != 8664) throw std::runtime_error("Unexpected INT8 gate input");
    constexpr Int8Tile cases[] = {
        {"base"}, {"gu2",64,64,4}, {"gu4",64,64,4}, {"gu16",64,64,4}, {"gu32",64,64,4},
        {"gu2sg",64,64,2}, {"gu8sg",64,64,8}, {"guvec",64,64,4}, {"gufix",64,64,4}, {"repeat"}
    };
    auto apply = [&](Int8Tile t, uint16_t* out) {
        const char* name = t.rows ? t.name : "gate_paired_grouped";
        const int height = t.rows ? t.rows : 64;
        metal::dispatch(name, MTLSizeMake(12288/64,(rows+height-1)/height,1),
                        MTLSizeMake(t.rows ? t.groups*32 : 128,1,1), true, x,xs,w,ws,out,rows);
    };
    if (experiment == "i8-registers") {
        constexpr Int8Tile registers[] = {
            {"base"}, {"greg64",64,64,4}, {"greg64v4",64,64,4}, {"greg64x8",64,64,8},
            {"greg128",128,64,8}, {"greg128v4",128,64,8}, {"greg128x4",128,64,4},
            {"gdual64",64,64,4}, {"gdual128",128,64,4}, {"repeat"}
        };
        sweep_int8(registers,"gate",block,dim,dst,size_t(rows)*12288,false,apply);
    } else if (experiment == "i8-refine") {
        constexpr Int8Tile more[] = {
            {"base"}, {"guvec",64,64,4}, {"guvec4",64,64,4}, {"guvec8",64,64,4},
            {"guv2p4",64,64,4}, {"guv2p16",64,64,4}, {"guv2fix",64,64,4}, {"repeat"}
        };
        sweep_int8(more,"gate",block,dim,dst,size_t(rows)*12288,false,apply);
    } else {
        sweep_int8(cases,"gate",block,dim,dst,size_t(rows)*12288,false,apply);
    }
    return true;
}

inline void packed_gate(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                        uint16_t* dst, int m, bool prefix) {
    if (prefix) ++packed_prefix;
    else {
        int block = replaced++;
        if (tokens::plan.mask) {
            if (m != tokens::plan.rows(step,block,true)) throw std::runtime_error("Wrong MLP token count");
            tokens::gate_rows += m;
        }
        if (register_trial(experiment)) {
            if (m != 8664 || block != vector_gates++) throw std::runtime_error("Unexpected register gate");
            const int height = experiment == "greg64v4" ? 64 : 128;
            metal::dispatch(experiment.c_str(), MTLSizeMake(12288/64,(m+height-1)/height,1),
                            MTLSizeMake(height*2,1,1), true, x,xs,w,ws,dst,m);
            return;
        }
        if (int8_mode(experiment) && int8_gate(x,xs,w,ws,dst,m,block)) return;
    }
    metal::dispatch("gate_paired_grouped", MTLSizeMake(12288/64, (m+63)/64, 1),
                    MTLSizeMake(128, 1, 1), true, x, xs, w, ws, dst, m);
}

} // namespace throughput
