#ifndef QWEN_METAL
#include <hip/hip_runtime.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include "../src/common.h"
#include "../src/kernels.h"

static uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void check_metrics(const char* name, const std::vector<float>& ref, const std::vector<uint16_t>& got_bf16,
                          double& out_cos, double& out_snr) {
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, err2 = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = (double)ref[i];
        double g = (double)bf16_to_f32_host(got_bf16[i]);
        dot += r * g;
        n_ref += r * r;
        n_got += g * g;
        double d = r - g;
        err2 += d * d;
        max_abs = std::max(max_abs, (float)std::fabs(d));
    }
    out_cos = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-18);
    out_snr = 10.0 * std::log10((n_ref + 1e-18) / (err2 + 1e-18));
    printf("  %-26s : cos = %.6f | SNR = %6.2f dB | max_abs = %.4f\n",
           name, out_cos, out_snr, max_abs);
}

int main() {
    // Non-multiple of 256/32 shape + synthetic prefix outliers mimicking Qwen-Image-2.1!
    const int H = 4, D = 128, Sq = 317, Sk = 389;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<uint16_t> h_Q((size_t)H * Sq * D);
    std::vector<uint16_t> h_K((size_t)H * Sk * D);
    std::vector<uint16_t> h_V((size_t)H * Sk * D);

    // Build realistic Q, K (with channel mean bias!), V (with 16 high-magnitude prefix tokens!)
    for (int h = 0; h < H; ++h) {
        std::vector<float> k_bias(D);
        for (int d = 0; d < D; ++d) k_bias[d] = dist(rng) * 2.5f;
        for (int s = 0; s < Sq; ++s) {
            for (int d = 0; d < D; ++d) {
                h_Q[((size_t)h * Sq + s) * D + d] = f32_to_bf16_host(dist(rng) * 0.8f);
            }
        }
        for (int s = 0; s < Sk; ++s) {
            float v_scale = (s < 16) ? 6.0f : 0.7f; // text-prefix outlier tokens!
            for (int d = 0; d < D; ++d) {
                h_K[((size_t)h * Sk + s) * D + d] = f32_to_bf16_host(dist(rng) * 0.8f + k_bias[d]);
                h_V[((size_t)h * Sk + s) * D + d] = f32_to_bf16_host(dist(rng) * v_scale);
            }
        }
    }

    // Exact FP32 CPU FlashAttention reference (Output is Row-Major [Sq, H*D]!)
    std::vector<float> h_O_ref((size_t)Sq * H * D, 0.0f);
    const float scale = 1.0f / std::sqrt((float)D);
    for (int h = 0; h < H; ++h) {
        std::vector<float> scores(Sk);
        for (int q = 0; q < Sq; ++q) {
            float mx = -1e30f;
            for (int k = 0; k < Sk; ++k) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += bf16_to_f32_host(h_Q[((size_t)h * Sq + q) * D + d]) *
                           bf16_to_f32_host(h_K[((size_t)h * Sk + k) * D + d]);
                }
                scores[k] = dot * scale;
                mx = std::max(mx, scores[k]);
            }
            float l = 0.0f;
            for (int k = 0; k < Sk; ++k) {
                scores[k] = std::exp(scores[k] - mx);
                l += scores[k];
            }
            float inv_l = 1.0f / l;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < Sk; ++k) {
                    acc += scores[k] * bf16_to_f32_host(h_V[((size_t)h * Sk + k) * D + d]);
                }
                h_O_ref[(size_t)q * (H * D) + h * D + d] = acc * inv_l;
            }
        }
    }

    // Allocate GPU buffers
    uint16_t *d_Q, *d_K, *d_V, *d_O;
    uint8_t *d_q4, *d_k4, *d_v4;
    float *d_qsc, *d_ksc, *d_vsc, *d_kpart, *d_kmean;
    HIP_CHECK(hipMalloc(&d_Q, h_Q.size() * 2));
    HIP_CHECK(hipMalloc(&d_K, h_K.size() * 2));
    HIP_CHECK(hipMalloc(&d_V, h_V.size() * 2));
    HIP_CHECK(hipMalloc(&d_O, (size_t)Sq * H * D * 2));
    HIP_CHECK(hipMalloc(&d_q4, (size_t)H * Sq * 64));
    HIP_CHECK(hipMalloc(&d_qsc, (size_t)H * Sq * 2 * 4));
    HIP_CHECK(hipMalloc(&d_k4, (size_t)H * Sk * 64));
    HIP_CHECK(hipMalloc(&d_ksc, (size_t)H * Sk * 2 * 4));
    HIP_CHECK(hipMalloc(&d_v4, (size_t)H * Sk * 64));
    HIP_CHECK(hipMalloc(&d_vsc, (size_t)H * Sk * 4));
    HIP_CHECK(hipMalloc(&d_kpart, (size_t)H * 32 * D * 4));
    HIP_CHECK(hipMalloc(&d_kmean, (size_t)H * D * 4));

    HIP_CHECK(hipMemcpy(d_Q, h_Q.data(), h_Q.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_K, h_K.data(), h_K.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_V, h_V.data(), h_V.size() * 2, hipMemcpyHostToDevice));

    std::vector<uint16_t> h_O_bf16((size_t)Sq * H * D);
    std::vector<uint16_t> h_O_m1((size_t)Sq * H * D);
    std::vector<uint16_t> h_O_m2((size_t)Sq * H * D);
    std::vector<uint16_t> h_O_m2_rep((size_t)Sq * H * D);

    printf("Testing FlashAttention on H=%d Sq=%d Sk=%d D=%d (with K-bias + 16x 6.0-sigma prefix V outliers):\n",
           H, Sq, Sk, D);

    // 0. BF16 baseline kernel
    HIP_CHECK(hipMemset(d_O, 0, h_O_bf16.size() * 2));
    launch_fa_dit_bf16(d_Q, d_K, d_V, d_O, Sq, Sk, H, D, false, 0, true, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_O_bf16.data(), d_O, h_O_bf16.size() * 2, hipMemcpyDeviceToHost));
    double cos_bf16, snr_bf16;
    check_metrics("BF16 baseline (ref)", h_O_ref, h_O_bf16, cos_bf16, snr_bf16);

    // 1. Mode 1: A4W4-QK + BF16-PV
    HIP_CHECK(hipMemset(d_O, 0, h_O_m1.size() * 2));
    launch_fa_dit_i4(d_Q, d_K, d_V, d_O, d_q4, d_qsc, d_k4, d_ksc, d_v4, d_vsc, d_kpart, d_kmean, Sq, Sk, H, 1, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_O_m1.data(), d_O, h_O_m1.size() * 2, hipMemcpyDeviceToHost));
    double cos_m1, snr_m1;
    check_metrics("Mode 1 (A4W4-QK+BF16-PV)", h_O_ref, h_O_m1, cos_m1, snr_m1);

    // 2. Mode 2: A4W4-Full (Q4@K4 + Pu4@V4 + fused H128 epilogue)
    HIP_CHECK(hipMemset(d_O, 0, h_O_m2.size() * 2));
    launch_fa_dit_i4(d_Q, d_K, d_V, d_O, d_q4, d_qsc, d_k4, d_ksc, d_v4, d_vsc, d_kpart, d_kmean, Sq, Sk, H, 2, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_O_m2.data(), d_O, h_O_m2.size() * 2, hipMemcpyDeviceToHost));
    double cos_m2, snr_m2;
    check_metrics("Mode 2 (A4W4-Full)", h_O_ref, h_O_m2, cos_m2, snr_m2);

    // 3. Repeat determinism check for Mode 2
    HIP_CHECK(hipMemset(d_O, 0, h_O_m2_rep.size() * 2));
    launch_fa_dit_i4(d_Q, d_K, d_V, d_O, d_q4, d_qsc, d_k4, d_ksc, d_v4, d_vsc, d_kpart, d_kmean, Sq, Sk, H, 2, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_O_m2_rep.data(), d_O, h_O_m2_rep.size() * 2, hipMemcpyDeviceToHost));
    bool bit_exact = (h_O_m2 == h_O_m2_rep);
    printf("  Mode 2 bit-exact repeat    : %s\n", bit_exact ? "PASS (bit-identical)" : "FAIL");

    hipFree(d_Q); hipFree(d_K); hipFree(d_V); hipFree(d_O);
    hipFree(d_q4); hipFree(d_qsc); hipFree(d_k4); hipFree(d_ksc);
    hipFree(d_v4); hipFree(d_vsc); hipFree(d_kpart); hipFree(d_kmean);

    bool ok = (cos_bf16 > 0.9999) && (cos_m1 > 0.990) && (cos_m2 > 0.975) && bit_exact;
    printf("\nOVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
