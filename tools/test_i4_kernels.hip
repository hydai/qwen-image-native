#include "../src/common.h"
#include "../src/safetensors.h"
#include "../src/kernels.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <random>

// Exact CPU reference for regular Radix-4 Hadamard H_256
static void cpu_had256(float* v) {
    auto h4 = [](float& a, float& b, float& c, float& d) {
        float s = (a + b) + (c + d);
        float oa = s - 2.0f * d, ob = s - 2.0f * c, oc = s - 2.0f * b, od = s - 2.0f * a;
        a = oa * 0.5f; b = ob * 0.5f; c = oc * 0.5f; d = od * 0.5f;
    };
    for (int stride = 1; stride <= 64; stride *= 4) {
        for (int base = 0; base < 256; base += stride * 4) {
            for (int off = 0; off < stride; ++off) {
                h4(v[base + off], v[base + off + stride], v[base + off + 2 * stride], v[base + off + 3 * stride]);
            }
        }
    }
}

static void check_vec(const char* name, const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0, nr = 0, ng = 0, max_err = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i], g = got[i];
        dot += r * g; nr += r * r; ng += g * g;
        max_err = std::max(max_err, std::abs(r - g));
    }
    double cos = dot / (std::sqrt(nr * ng) + 1e-12);
    double rel = std::sqrt(nr + ng - 2.0 * dot > 0 ? (nr + ng - 2.0 * dot) : 0.0) / (std::sqrt(nr) + 1e-12);
    printf("  [TEST] %-34s cos=%.7f rel_L2=%.5f max_abs=%.4f %s\n",
           name, cos, rel, max_err, (cos > 0.9999 && rel < 0.015) ? "PASS" : "FAIL!!!");
    if (!(cos > 0.9999 && rel < 0.015)) exit(1);
}

static void run_suite(int G, bool with_svd) {
    printf("=== Unit Test: G=%d, SVDQuant-r32=%d ===\n", G, (int)with_svd);
    std::mt19937 rng(42 + G + (with_svd ? 100 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> qd(-7, 7);

    const int M = 197; // non-multiple of 128 to test boundary masking!
    const int K = 4096;
    const int N_out = 768; // divisible by 3*128=384 (D=256, H=2) AND 128!
    const int N_half = 384; // GateUp: 2*N_half = 768
    const int num_g = K / G;
    const int M_pad = ((M + 127) >> 7) << 7;

    // Input X [M, K] bf16, scale [K] f32, smooth [K] f32
    std::vector<uint16_t> h_x(M * K);
    std::vector<float> h_x_f(M * K), h_scale(K), h_smooth(K, 1.0f);
    for (int i = 0; i < M * K; ++i) {
        float v = nd(rng) * 0.7f;
        h_x[i] = host_f32_to_bf16(v);
        h_x_f[i] = host_bf16_to_f32(h_x[i]);
    }
    for (int k = 0; k < K; ++k) {
        h_scale[k] = nd(rng) * 0.2f;
        h_smooth[k] = with_svd ? (0.5f + std::abs(nd(rng)) * 0.5f) : 1.0f;
    }

    // Weight W_i4 [N_out, K] -> packed nibbles [N_out, K/2], gscale [N_out, num_g]
    std::vector<int8_t> h_w_q(N_out * K);
    std::vector<uint8_t> h_w_nib(N_out * (K / 2));
    std::vector<float> h_w_sc(N_out * num_g);
    for (int n = 0; n < N_out; ++n) {
        for (int g = 0; g < num_g; ++g) h_w_sc[n * num_g + g] = 0.02f + 0.03f * std::abs(nd(rng));
        for (int k = 0; k < K; k += 2) {
            int q0 = qd(rng), q1 = qd(rng);
            h_w_q[n * K + k] = (int8_t)q0;
            h_w_q[n * K + k + 1] = (int8_t)q1;
            h_w_nib[n * (K / 2) + (k / 2)] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }

    // Optional SVDQuant rank-32 BF16 branches
    std::vector<uint16_t> h_lup(32 * K), h_ldn(N_out * 32);
    std::vector<float> h_lup_f(32 * K), h_ldn_f(N_out * 32);
    for (int i = 0; i < 32 * K; ++i) { h_lup[i] = host_f32_to_bf16(nd(rng) * 0.05f); h_lup_f[i] = host_bf16_to_f32(h_lup[i]); }
    for (int i = 0; i < N_out * 32; ++i) { h_ldn[i] = host_f32_to_bf16(nd(rng) * 0.05f); h_ldn_f[i] = host_bf16_to_f32(h_ldn[i]); }

    // CPU reference: AdaLN + smooth + H256 + per-group INT4 quant -> deq Xq
    std::vector<float> h_x_sm_ref(M * K), h_x_deq(M * K);
    for (int m = 0; m < M; ++m) {
        double mean = 0;
        for (int k = 0; k < K; ++k) mean += h_x_f[m * K + k];
        mean /= K;
        double var = 0;
        for (int k = 0; k < K; ++k) { double d = h_x_f[m * K + k] - mean; var += d * d; }
        float inv_std = 1.0f / std::sqrt((float)(var / K) + 1e-6f);
        for (int k = 0; k < K; ++k) {
            float v = (h_x_f[m * K + k] - (float)mean) * inv_std * (1.0f + h_scale[k]);
            if (with_svd) v /= h_smooth[k];
            h_x_sm_ref[m * K + k] = host_bf16_to_f32(host_f32_to_bf16(v));
            h_x_deq[m * K + k] = v;
        }
        for (int b = 0; b < K; b += 256) cpu_had256(&h_x_deq[m * K + b]);
        for (int g = 0; g < num_g; ++g) {
            float amax = 1e-8f;
            for (int j = 0; j < G; ++j) amax = std::max(amax, std::abs(h_x_deq[m * K + g * G + j]));
            float sc = amax / 7.0f;
            for (int j = 0; j < G; ++j) {
                int q = std::max(-7, std::min(7, (int)std::lrintf(h_x_deq[m * K + g * G + j] / sc)));
                h_x_deq[m * K + g * G + j] = q * sc;
            }
        }
    }

    // CPU reference Y = X_deq @ W_deq^T + (with_svd ? (X_sm @ L_up^T) @ L_dn^T : 0)
    std::vector<float> h_w_deq(N_out * K);
    for (int n = 0; n < N_out; ++n)
        for (int g = 0; g < num_g; ++g)
            for (int j = 0; j < G; ++j)
                h_w_deq[n * K + g * G + j] = h_w_q[n * K + g * G + j] * h_w_sc[n * num_g + g];

    std::vector<float> h_t_ref(M * 32, 0.0f);
    if (with_svd) {
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < 32; ++r) {
                double s = 0;
                for (int k = 0; k < K; ++k) s += (double)h_x_sm_ref[m * K + k] * h_lup_f[r * K + k];
                h_t_ref[m * 32 + r] = host_bf16_to_f32(host_f32_to_bf16((float)s));
            }
    }

    std::vector<float> h_y_ref(M * N_out, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N_out; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)h_x_deq[m * K + k] * h_w_deq[n * K + k];
            if (with_svd) {
                for (int r = 0; r < 32; ++r) s += (double)h_t_ref[m * 32 + r] * h_ldn_f[n * 32 + r];
            }
            h_y_ref[m * N_out + n] = (float)s;
        }
    }

    // Upload GPU buffers
    uint16_t *d_x, *d_x_sm = nullptr, *d_lup = nullptr, *d_ldn = nullptr, *d_t = nullptr;
    float *d_scale, *d_smooth = nullptr, *d_x_gsc, *d_gate;
    uint8_t *d_x_pk;
    HIP_CHECK(hipMalloc(&d_x, M * K * 2));
    HIP_CHECK(hipMalloc(&d_scale, K * 4));
    HIP_CHECK(hipMalloc(&d_x_pk, M_pad * (K / 2)));
    HIP_CHECK(hipMalloc(&d_x_gsc, M_pad * num_g * 4));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_scale, h_scale.data(), K * 4, hipMemcpyHostToDevice));
    if (with_svd) {
        HIP_CHECK(hipMalloc(&d_smooth, K * 4));
        HIP_CHECK(hipMalloc(&d_x_sm, M_pad * K * 2));
        HIP_CHECK(hipMalloc(&d_lup, 32 * K * 2));
        HIP_CHECK(hipMalloc(&d_ldn, N_out * 32 * 2));
        HIP_CHECK(hipMalloc(&d_t, M_pad * 32 * 2));
        HIP_CHECK(hipMemcpy(d_smooth, h_smooth.data(), K * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_lup, h_lup.data(), 32 * K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ldn, h_ldn.data(), N_out * 32 * 2, hipMemcpyHostToDevice));
    }

    launch_adaln_convrot256_quant_i4(d_x, d_scale, d_smooth, d_x_pk, d_x_gsc, d_x_sm, M, 1e-6f, G, 0);
    if (with_svd) launch_svdquant_lora_down_r32(d_x_sm, d_lup, d_t, M, K, 0);

    // 1. Test GateResid (EPI=1) with BN=128
    uint8_t* d_w128 = pack_and_upload_i4_tiles(h_w_nib.data(), N_out, K, 128, 128);
    float*   d_s128 = pack_and_upload_gscales(h_w_sc.data(), N_out, num_g, 128);
    std::vector<uint16_t> h_res(M * N_out);
    std::vector<float> h_gate(N_out), h_epi1_ref(M * N_out);
    for (int n = 0; n < N_out; ++n) h_gate[n] = 0.3f + 0.5f * nd(rng);
    for (int i = 0; i < M * N_out; ++i) {
        float r0 = nd(rng) * 0.5f;
        h_res[i] = host_f32_to_bf16(r0);
        h_epi1_ref[i] = host_bf16_to_f32(h_res[i]) + h_gate[i % N_out] * h_y_ref[i];
    }
    uint16_t* d_res;
    HIP_CHECK(hipMalloc(&d_res, M * N_out * 2));
    HIP_CHECK(hipMalloc(&d_gate, N_out * 4));
    HIP_CHECK(hipMemcpy(d_res, h_res.data(), M * N_out * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate, h_gate.data(), N_out * 4, hipMemcpyHostToDevice));
    launch_gemm_i4_gate_resid(d_x_pk, d_x_gsc, d_w128, d_s128, d_t, d_ldn, d_res, d_gate, M, N_out, K, G, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_got16(M * N_out);
    HIP_CHECK(hipMemcpy(h_got16.data(), d_res, M * N_out * 2, hipMemcpyDeviceToHost));
    std::vector<float> h_got(M * N_out);
    for (int i = 0; i < M * N_out; ++i) h_got[i] = host_bf16_to_f32(h_got16[i]);
    check_vec("AdaLN+Quant+GEMM_i4_GateResid", h_epi1_ref, h_got);

    // 2. Test Fused SwiGLU (BN=64)
    uint8_t* d_w64 = pack_and_upload_i4_tiles(h_w_nib.data(), 2 * N_half, K, 64, 128);
    float*   d_s64 = pack_and_upload_gscales(h_w_sc.data(), 2 * N_half, num_g, 64);
    uint16_t* d_sw;
    HIP_CHECK(hipMalloc(&d_sw, M * N_half * 2));
    launch_gemm_i4_swiglu(d_x_pk, d_x_gsc, d_w64, d_s64, d_t, d_ldn, d_sw, M, N_half, K, G, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_sw16(M * N_half);
    HIP_CHECK(hipMemcpy(h_sw16.data(), d_sw, M * N_half * 2, hipMemcpyDeviceToHost));
    std::vector<float> h_sw_ref(M * N_half), h_sw_got(M * N_half);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N_half; ++n) {
            float g = h_y_ref[m * N_out + n];
            float u = h_y_ref[m * N_out + N_half + n];
            h_sw_ref[m * N_half + n] = (g / (1.0f + std::exp(-g))) * u;
            h_sw_got[m * N_half + n] = host_bf16_to_f32(h_sw16[m * N_half + n]);
        }
    }
    check_vec("AdaLN+Quant+GEMM_i4_SwiGLU", h_sw_ref, h_sw_got);

    // 3. Test Head-Major Split-QKV (EPI=2, D=256, H=2, kv_stride_rows=M+62, kv_row_off=62)
    const int D = N_out / 3;
    const int H = D / 128;
    const int S_pfx = 62;
    const int Sk = S_pfx + M;
    uint16_t *d_q, *d_kf, *d_vf;
    HIP_CHECK(hipMalloc(&d_q,  M * D * 2));
    HIP_CHECK(hipMalloc(&d_kf, H * Sk * 128 * 2));
    HIP_CHECK(hipMalloc(&d_vf, H * Sk * 128 * 2));
    launch_gemm_i4_split_qkv(d_x_pk, d_x_gsc, d_w128, d_s128, d_t, d_ldn, d_q, d_kf, d_vf, M, D, K, G, Sk, S_pfx, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_q16(M * D), h_k16(H * Sk * 128), h_v16(H * Sk * 128);
    HIP_CHECK(hipMemcpy(h_q16.data(), d_q, M * D * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_k16.data(), d_kf, H * Sk * 128 * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_v16.data(), d_vf, H * Sk * 128 * 2, hipMemcpyDeviceToHost));
    std::vector<float> h_qkv_got(M * N_out);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < 128; ++d) {
                h_qkv_got[m * N_out + 0 * D + h * 128 + d] = host_bf16_to_f32(h_q16[(h * M + m) * 128 + d]);
                h_qkv_got[m * N_out + 1 * D + h * 128 + d] = host_bf16_to_f32(h_k16[(h * Sk + S_pfx + m) * 128 + d]);
                h_qkv_got[m * N_out + 2 * D + h * 128 + d] = host_bf16_to_f32(h_v16[(h * Sk + S_pfx + m) * 128 + d]);
            }
        }
    }
    check_vec("AdaLN+Quant+GEMM_i4_SplitQKV", h_y_ref, h_qkv_got);
    hipFree(d_q); hipFree(d_kf); hipFree(d_vf);

    hipFree(d_x); hipFree(d_scale); hipFree(d_x_pk); hipFree(d_x_gsc);
    hipFree(d_w128); hipFree(d_s128); hipFree(d_res); hipFree(d_gate);
    hipFree(d_w64); hipFree(d_s64); hipFree(d_sw);
    if (with_svd) { hipFree(d_smooth); hipFree(d_x_sm); hipFree(d_lup); hipFree(d_ldn); hipFree(d_t); }
}

int main() {
    for (int G : {64, 128, 256}) {
        run_suite(G, false);
        run_suite(G, true);
    }
    printf("ALL INT4 PROJECTION TESTS PASSED!\n");
    return 0;
}
