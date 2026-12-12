#pragma once

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

namespace throughput::hadamard {
struct Input {
    const uint16_t* x;
    const float* weight; // Only AdaLN has a modulation vector.
    int rows, width;
    float eps;
    size_t count() const { return size_t(rows)*width; }

    void run(int variant, int8_t* codes, float* scales) const {
        constexpr const char* kernels[][3] = {
            {"rotate_ada","ada4","ada16"},
            {"rotate_out","out4","out16"},
            {"rotate_mlp","mlp4","mlp16"}
        };
        int kind = weight ? 0 : width == 4096 ? 1 : 2;
        metal::dispatch(kernels[kind][variant],MTLSizeMake(rows,1,1),MTLSizeMake(width/16,1,1),
                        true,x,weight,codes,scales,eps);
    }
};

struct Output {
    int8_t* codes;
    float* scales;
    explicit Output(const Input& in) {
        hipMalloc(&codes,in.count());
        hipMalloc(&scales,in.rows*sizeof(float));
    }
    ~Output() { hipFree(codes); hipFree(scales); }
    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;

    void poison(const Input& in) {
        // -128 and a NaN cannot be produced by a finite, symmetric row quantizer.
        std::memset(codes,0x80,in.count());
        std::memset(scales,0xff,in.rows*sizeof(float));
    }
    void check(const Input& in, const void* q, const float* s, const char* name) const {
        if (std::memcmp(scales,s,in.rows*sizeof(float)))
            throw std::runtime_error(std::string(name)+" changed FP32 scales");
        if (std::memcmp(codes,q,in.count()))
            throw std::runtime_error(std::string(name)+" changed INT8 codes");
    }
};

inline bool active(const std::string& mode) {
    return mode == "h256-sweep" || mode == "h256-v4" || mode == "h256-v16";
}

inline int calls = 0;
inline constexpr const char* stages[] = {"pre_qkv","attention_out","pre_gate","mlp_down"};

// Rotate and reverse the order across four rounds, with a duplicate control.
// Input preparation, poisoning and exact checks stay outside the timer.
template<class Apply>
inline void measure(int block, const char* stage, const char* const (&tags)[4], const Input& in,
                    const int8_t* codes, const float* scales, Output& tmp, Apply apply) {
    constexpr int count = 4, rounds = 4;
    std::array<std::array<double,rounds>,count> ms{};
    auto run_case = [&](int j, int r) {
        tmp.poison(in);
        GpuTimer timer;
        timer.start();
        apply(j);
        double elapsed = timer.stop_ms();
        tmp.check(in,codes,scales,tags[j]);
        if (r >= 0) ms[j][r] = elapsed;
    };
    if (!block) for (int j = 0; j < count; ++j) run_case(j,-1);
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < count; ++j)
            run_case((block+(r/2)*2+(r%2 ? count-1-j : j))%count,r);
    printf("[h256-ms] step=2 block=%d stage=%s codes=%zu scales=%d",block,stage,in.count(),in.rows);
    for (int j = 0; j < count; ++j) {
        const auto& t = ms[j];
        printf(" %s=%.6f,%.6f,%.6f,%.6f",tags[j],t[0],t[1],t[2],t[3]);
    }
    putchar('\n');
    fflush(stdout);
}

inline void sweep(const Input& in, const int8_t* codes, const float* scales, int block, int stage) {
    hipDeviceSynchronize();
    Output tmp(in);
    constexpr const char* tags[] = {"base","v4","v16","repeat"};
    constexpr int variants[] = {0,1,2,0};
    measure(block,stages[stage],tags,in,codes,scales,tmp,
            [&](int i) { in.run(variants[i],tmp.codes,tmp.scales); });
}

inline void run(const std::string& mode, int step, const Input& in, int8_t* codes, float* scales) {
    int stage = calls%4, block = calls/4;
    if (step < 0 || step >= 8 || block >= 32 || in.rows != 8664 ||
        bool(in.weight) != (stage == 0 || stage == 2) || in.width != (stage == 3 ? 12288 : 4096))
        throw std::runtime_error("Unexpected H256 input or stage");
    ++calls;
    in.run(mode == "h256-v4" ? 1 : mode == "h256-v16" ? 2 : 0,codes,scales);
    if (mode == "h256-sweep" && step == 1) sweep(in,codes,scales,block,stage);
}

inline void finish(int step, bool timing_pass) {
    if (calls != 128) throw std::runtime_error("Incomplete H256 coverage");
    if (!timing_pass) printf("[h256] step=%d blocks=32 calls=%d\n",step+1,calls);
    calls = 0;
}
} // namespace throughput::hadamard
