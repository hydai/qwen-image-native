#include "kernels.h"
#include "parameters.h"
#ifdef QWEN_METAL_STORE_BENCH
#include "bench_dit_pipeline.h"
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
#include "bench_dit_reuse.h"
#endif
#ifdef QWEN_METAL_ANE_BENCH
#include "bench_ane_block.h"
#endif
#include <algorithm>
#include <cmath>

// One-dimensional kernels dispatch an exact number of elements. Matrix and
// reduction kernels own their threadgroup shape and handle their own tails.
template <class... Args> static void elements(const char* name, size_t count, Args... args) {
    metal::dispatch(name, MTLSizeMake(count, 1, 1), MTLSizeMake(128, 1, 1), false, args...);
}
template <class... Args>
static void groups(const char* name, size_t x, size_t y, size_t threads, Args... args) {
    metal::dispatch(name, MTLSizeMake(x, y, 1), MTLSizeMake(threads, 1, 1), true, args...);
}

void launch_te_embed(const int32_t* ids, const int8_t* w, const float* sc, float* out, int s, hipStream_t) {
    groups("embed", 16, s, 256, ids, w, sc, out);
}
static void quantize(const void* x, const float* w, const float* smooth, void* q, float* scales,
                     uint16_t* smoothed, int rows, int k, QuantInput kind, int group, float eps) {
    if (!group && rows > 512 && metal_latency_trial() &&
        ((kind == AdaLN && k == 4096) ||
         (kind == BF16 && (k == 4096 || k == 12288)))) {
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        if (rows == 8664 && throughput::hadamard::active(throughput::experiment)) {
            throughput::hadamard::run(throughput::experiment,throughput::step,
                                      {static_cast<const uint16_t*>(x),w,rows,k,eps},
                                      static_cast<int8_t*>(q),scales);
            return;
        }
#endif
#ifdef QWEN_METAL_COMBO_BENCH
        if (kind == BF16 && k == 4096 && rows == 8664 && dit_pipeline::head_major(dit_pipeline::current)) {
            groups("rotate_heads",rows,1,256,x,q,scales,rows);
            return;
        }
#endif
        groups(kind == AdaLN ? "rotate_ada" : k == 4096 ? "rotate_out" : "rotate_mlp",
               rows, 1, k / 16, x, w, q, scales, eps);
        return;
    }
    groups("quantize", rows, 1, 256, x, w, smooth, q, scales, smoothed, k, int(kind), group, eps,
           int(smooth != nullptr), int(smoothed != nullptr));
}
void launch_te_rmsnorm_convrot_q8(const float* x, const float* w, int8_t* q, float* scales, int m, float eps,
                                  hipStream_t) {
    quantize(x, w, nullptr, q, scales, nullptr, m, 4096, RMSNorm, 0, eps);
}
void launch_te_convrot_q8_f32(const float* x, int8_t* q, float* scales, int m, int k, bool swiglu,
                              hipStream_t) {
    quantize(x, nullptr, nullptr, q, scales, nullptr, m, k, swiglu ? SwiGLU : FP32, 0, 0);
}
void launch_adaln_convrot256_quant_i8(const uint16_t* x, const float* w, int8_t* q, float* scales, int m,
                                      float eps, hipStream_t) {
    quantize(x, w, nullptr, q, scales, nullptr, m, 4096, AdaLN, 0, eps);
}
#ifdef QWEN_METAL_ATTENTION_BENCH
void metal_quantize_head_major(const uint16_t* x, int8_t* q, float* scales, int rows, int channels) {
    quantize(x, nullptr, nullptr, q, scales, nullptr, rows, channels, HeadMajorBF16, 0, 0);
}
#endif
void metal_quantize_mlp_row(const uint16_t* gated, int8_t* q, float* scales, int rows) {
    groups("mlp_row512", rows, 1, 512, gated, q, scales);
}
void launch_convrot256_quant_i8_bf16(const uint16_t* x, int8_t* q, float* scales, int m, int k, hipStream_t) {
    quantize(x, nullptr, nullptr, q, scales, nullptr, m, k, BF16, 0, 0);
}
void launch_adaln_convrot256_quant_i4(const uint16_t* x, const float* w, const float* smooth, uint8_t* q,
                                      float* scales, uint16_t* smoothed, int m, float eps, int g,
                                      hipStream_t) {
    quantize(x, w, smooth, q, scales, smoothed, m, 4096, AdaLN, g, eps);
}
void launch_convrot256_quant_i4_bf16(const uint16_t* x, const float* smooth, uint8_t* q, float* scales,
                                     uint16_t* smoothed, int m, int k, int g, hipStream_t) {
    quantize(x, nullptr, smooth, q, scales, smoothed, m, k, BF16, g, 0);
}

static void project(const void* x, const float* xs, const void* w, const float* ws, void* out,
                    const void* second, uint16_t* third, const uint16_t* low_rank, const uint16_t* down,
                    int m, int n, int k, int group, Epilogue op, int stride = 0, int offset = 0) {
    const char* label = op == SplitQKV ? "qkv" : op == GateUp ? "gate_up" :
                        op == GatedResidual ? (k == 12288 ? "mlp_down" : "attention_out") : "projection";
#ifdef QWEN_METAL_THROUGHPUT_BENCH
    if (!group && m > 512) throughput::observe(label, static_cast<const int8_t*>(x), xs, m, k);
#endif
    metal_label_projection(label);
    Projection p{m, n, k, group, (group && op == GateUp) ? 64 : 128, op, stride, offset, low_rank != nullptr};
#ifdef QWEN_METAL_ANE_BENCH
    if (ane_projection(label, x, xs, ws, out, second, third, p)) return;
#endif
    if (!group && metal_has_int8_matmul()) {
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        auto variant = throughput::kernel;
        if (m == 8664 && op == GateUp && throughput::try_gate(x, xs, w, ws, out, m, n, k, variant))
            return;
        if (m == 8664 && op == GateUp && throughput::experiment == "tuned") {
            variant = throughput::Kernel::Square;
            ++throughput::replaced;
        }
        if (m == 8664 && variant != throughput::Kernel::Base) {
            const auto t = throughput::choose(variant, op == SplitQKV, op == GateUp);
            groups(t.name, n / t.cols, (m + t.rows - 1) / t.rows, 128,
                   x, xs, w, ws, out, second, third, p);
            return;
        }
#endif
        // Prefix length is at most 512. Only change the long image-token MLP down projection.
        bool wide = op == GatedResidual && k == 12288 && n == 4096 && m > 512 && metal_uses_wide_down();
#ifdef QWEN_METAL_COMBO_BENCH
        if (op == GatedResidual && k == 4096 && n == 4096 && m == 8664 &&
            dit_pipeline::vector_output(dit_pipeline::current)) {
            groups("out_v4",n/64,(m+63)/64,128,x,xs,w,ws,out,second,m,k);
            return;
        }
#endif
#ifdef QWEN_METAL_STORE_BENCH
        if (wide && m == 8664) {
            if (auto kernel = dit_pipeline::down_kernel(dit_pipeline::current)) {
                groups(kernel, n / 128, (m + 63) / 64, 128, x, xs, w, ws, out, second, m, k);
                return;
            }
        }
#endif
        int width = wide ? 128 : 64;
        groups(wide ? "project_int8_wide_down" : "project_int8", (n + width - 1) / width,
               (m + 63) / 64, 128, x, xs, w, ws, out, second, third, p);
        return;
    }
    groups("project", n / 32, (m + 31) / 32, 128, x, xs, w, ws, out, second, third, low_rank, down, p);
}
void launch_gemm_i8_f32(const int8_t* x, const float* xs, const int8_t* w, const float* ws, float* dst, int m,
                        int n, int k, bool add, hipStream_t, float*) {
    project(x, xs, w, ws, dst, nullptr, nullptr, nullptr, nullptr, m, n, k, 0, add ? ResidualF32 : StoreF32);
}
void launch_gemm_i8_bf16(const int8_t* x, const float* xs, const int8_t* w, const float* ws, uint16_t* dst,
                         int m, int n, int k, hipStream_t) {
    project(x, xs, w, ws, dst, nullptr, nullptr, nullptr, nullptr, m, n, k, 0, StoreBF16);
}
void launch_gemm_i8_gate_resid(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                               uint16_t* dst, const float* gate, int m, int n, int k, hipStream_t) {
    project(x, xs, w, ws, dst, gate, nullptr, nullptr, nullptr, m, n, k, 0, GatedResidual);
}
void launch_gemm_i8_split_qkv(const int8_t* x, const float* xs, const int8_t* w, const float* ws, uint16_t* q,
                              uint16_t* key, uint16_t* v, int m, int d, int k, int stride, int off,
                              hipStream_t) {
    project(x, xs, w, ws, q, key, v, nullptr, nullptr, m, 3 * d, k, 0, SplitQKV, stride, off);
}
void metal_paired_gate(const int8_t* x, const float* xs, const int8_t* weights, const float* ws,
                       uint16_t* dst, int rows) {
    const char* kernel = "gate_paired_grouped";
#ifdef QWEN_METAL_STORE_BENCH
    if (rows == 8664) kernel = dit_pipeline::gate_kernel(dit_pipeline::current);
#endif
    groups(kernel, 12288 / 64, (rows + 63) / 64, 128, x, xs, weights, ws, dst, rows);
}
void metal_fused_qkv(const int8_t* x, const float* xs, const int8_t* weights, const float* ws,
                     uint16_t* q, uint16_t* key, uint16_t* value, const float* qnorm, const float* knorm,
                     const float* cosine, const float* sine, int rows, int keys, float eps) {
    groups("qkv_local_grouped", 3 * 32, (rows + 63) / 64, 128, x, xs, weights, ws, q, key, value,
           qnorm, knorm, cosine, sine, rows, keys, eps);
}
void launch_gemm_i8_swiglu(const int8_t* x, const float* xs, const int8_t* w, const float* ws, uint16_t* dst,
                           int m, int n, int k, hipStream_t) {
    project(x, xs, w, ws, dst, nullptr, nullptr, nullptr, nullptr, m, n, k, 0, GateUp);
}
void launch_gemm_i4_split_qkv(const uint8_t* x, const float* xs, const uint8_t* w, const float* ws,
                              const uint16_t* t, const uint16_t* down, uint16_t* q, uint16_t* key,
                              uint16_t* v, int m, int d, int k, int g, int stride, int off, hipStream_t) {
    project(x, xs, w, ws, q, key, v, t, down, m, 3 * d, k, g, SplitQKV, stride, off);
}
void launch_gemm_i4_gate_resid(const uint8_t* x, const float* xs, const uint8_t* w, const float* ws,
                               const uint16_t* t, const uint16_t* down, uint16_t* dst, const float* gate,
                               int m, int n, int k, int g, hipStream_t) {
    project(x, xs, w, ws, dst, gate, nullptr, t, down, m, n, k, g, GatedResidual);
}
void launch_gemm_i4_swiglu(const uint8_t* x, const float* xs, const uint8_t* w, const float* ws,
                           const uint16_t* t, const uint16_t* down, uint16_t* dst, int m, int n, int k, int g,
                           hipStream_t) {
    project(x, xs, w, ws, dst, nullptr, nullptr, t, down, m, n, k, g, GateUp);
}
void launch_svdquant_lora_down_r32(const uint16_t* x, const uint16_t* up, uint16_t* t, int m, int k,
                                   hipStream_t st) {
    launch_gemm_bf16(x, up, nullptr, nullptr, t, m, 32, k, 1, false, false, false, st);
}

void launch_te_qkv_rmsnorm_rope(const float* qkv, const float* qn, const float* kn, float* q, float* k,
                                float* v, int s, float eps, float theta, hipStream_t) {
    groups("te_rope", 48, s, 32, qkv, qn, kn, q, k, v, eps, theta);
}
void launch_fa_te_gqa_causal_f32(const float* q, const float* k, const float* v, float* out, int s, int hq,
                                 int hkv, hipStream_t) {
    groups("attention", s, hq, 32, q, k, v, out, s, s, hq, hkv, 1, 0, 1);
}
void launch_fa_dit_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int sq,
                        int sk, int h, int d, bool causal, int variant, bool major, hipStream_t) {
#ifdef QWEN_METAL_COMBO_BENCH
    if (major && !causal && d == 128 && sq == 8664) {
        if (!metal_try_sdpa(q,k,v,out,sq,sk,h,dit_pipeline::head_major(dit_pipeline::current)))
            throw std::runtime_error("Missing image SDPA graph");
        return;
    }
#endif
    if (major && !causal && d == 128 && sq >= 32 && metal_try_sdpa(q, k, v, out, sq, sk, h))
        return;
    groups("attention", sq, h, 32, q, k, v, out, sq, sk, h, h, int(causal), int(major), 0);
}
void launch_rms_rope_qk_dit(uint16_t* q, uint16_t* k, const float* qn, const float* kn, const float* cs,
                            const float* sn, int m, int h, float eps, int stride, int off, hipStream_t) {
    groups("dit_rope", m, h, 32, q, qn, cs, sn, m, h, stride ? m : 0, 0, eps);
    groups("dit_rope", m, h, 32, k, kn, cs, sn, m, h, stride, off, eps);
}
void launch_copy_prefix_kv_headmajor(const uint16_t* pk, const uint16_t* pv, uint16_t* k, uint16_t* v, int h,
                                     int prefix, int stride, hipStream_t) {
    elements("prefix_kv", size_t(h) * prefix * 128, pk, pv, k, v, prefix, stride);
}
void launch_dit_txt_norm(const float* x, const float* w, uint16_t* out, int m, float eps, hipStream_t) {
    groups("txt_norm", m, 1, 32, x, w, out, eps);
}
void launch_dit_gelu(uint16_t* x, int count, hipStream_t) { elements("gelu", count, x); }
void launch_dit_img_in(const float* x, const uint16_t* w, uint16_t* out, int m, hipStream_t) {
    elements("img_in", size_t(m) * 4096, x, w, out, m);
}
void launch_dit_last_adaln_proj_out(const uint16_t* x, const float* scale, const uint16_t* w, float* out,
                                    int m, float eps, hipStream_t) {
    groups("img_out", m, 64, 32, x, scale, w, out, m, eps);
}
void launch_euler_step(float* x, const float* v, float dt, int n, hipStream_t) {
    elements("euler", n, x, v, dt);
}

static void dense(const uint16_t* x, const uint16_t* w, const float* bias, const uint16_t* resid,
                  uint16_t* out, Dense p) {
    const bool blocked = !(p.m % 8 || p.n % 8 || p.k % 8 || p.up) &&
                         p.m > 512 && metal_latency_trial();
    const int stripe = 4096;
    for (p.row_start = 0; p.row_start < p.m; p.row_start += stripe) {
        int count = std::min(stripe, p.m - p.row_start);
        int edge = blocked ? 32 : 8;
        const char* kernel = blocked ? (p.width ? "dense_block_conv" : "dense_block_mm") : "dense";
        groups(kernel, (p.n + edge - 1) / edge, (count + edge - 1) / edge, 32, x, w, bias, resid, out, p,
               int(bias != nullptr), int(resid != nullptr));
    }
}
void launch_gemm_bf16(const uint16_t* a, const uint16_t* b, const float* bias, const uint16_t* resid,
                      uint16_t* out, int m, int n, int k, float alpha, bool kn, bool has_bias, bool add,
                      hipStream_t) {
    dense(a, b, has_bias ? bias : nullptr, add ? resid : nullptr, out,
          {m, n, k, 0, 0, 0, 0, 0, kn, 0, alpha});
}
void launch_vae_conv3x3_144(const uint16_t* x, const uint16_t* w, const float* bias, const uint16_t* resid,
                            uint16_t* out, int h, int width, int ci, int co, bool up, bool add, hipStream_t) {
    dense(x, w, bias, add ? resid : nullptr, out,
          {h * width * (up ? 4 : 1), co, ci, width, h, up, 144, 48, 0, 0, 1});
}
void launch_vae_conv_up2x_2x2_144(const uint16_t* x, const uint16_t* w, const float* bias, uint16_t* out,
                                  int h, int width, int ci, int co, hipStream_t st) {
    launch_vae_conv3x3_144(x, w, bias, nullptr, out, h, width, ci, co, true, false, st);
}
void launch_vae_conv3x3_gen(const uint16_t* x, const uint16_t* w, const float* bias, uint16_t* out, int h,
                            int width, int ci, int co, hipStream_t) {
    dense(x, w, bias, nullptr, out, {h * width, co, ci, width, h, 0, 64, 16, 0, 0, 1});
}
void launch_vae_head_conv3x3_144to4(const uint16_t* x, const uint16_t* w, const float* bias, uint16_t* out,
                                    int h, int width, hipStream_t) {
    if (bias && width % 32 == 0 && metal_latency_trial() && metal_has_vae_head32()) {
        groups("vae_head32", width / 32, h, 32, x, w, bias, out, width, h);
        return;
    }
    dense(x, w, bias, nullptr, out, {h * width, 4, 144, width, h, 0, 4, 144, 0, 0, 1});
}
void launch_vae_rmsnorm(const uint16_t* x, const float* gamma, uint16_t* out, int m, int c, bool activate,
                        hipStream_t) {
    groups("vae_norm", m, 1, 32, x, gamma, out, c, int(activate));
}
void launch_vae_dupup_add(uint16_t* out, const uint16_t* x, int h, int width, int ci, int co, int mode,
                          hipStream_t) {
    elements("shortcut", size_t(4) * h * width * co, out, x, width, ci, co, mode);
}
void metal_vae_tiled_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                               uint16_t* scores, uint16_t* out, int tokens, int channels) {
    const float scale = 1.f / std::sqrt(float(channels));
    for (int start = 0; start < tokens; start += metal_vae_attention_rows) {
        int rows = std::min(metal_vae_attention_rows, tokens - start);
        int groups_y = (rows + 31) / 32;
        size_t offset = size_t(start) * channels;
        groups("vae_attention_qk", (tokens + 63) / 64, groups_y, 128,
               q + offset, k, scores, rows, tokens, channels, scale);
        groups("softmax_rows", rows, 1, 32, scores, tokens);
        groups("vae_attention_pv", (channels + 63) / 64, groups_y, 128,
               scores, v, out + offset, rows, channels, tokens, 1.f);
    }
}
void launch_vae_row_softmax(uint16_t* x, int size, hipStream_t) {
    groups("softmax_rows", size, 1, 32, x, size);
}
void launch_vae_nchw_to_nhwc(const float* x, const float* mean, const float* sd, uint16_t* out, int m, int c,
                             hipStream_t) {
    elements("layout", size_t(m) * c, x, mean, sd, out, m, c, int(sd != nullptr));
}
void launch_vae_split_qkv(const uint16_t* x, uint16_t* q, uint16_t* k, uint16_t* v, int m, int c,
                          hipStream_t) {
    elements("split_vae", size_t(m) * c, x, q, k, v, c);
}
void launch_vae_postprocess_rgba(const uint16_t* x, float* f, uint8_t* bytes, int h, int width, hipStream_t) {
    elements("rgba", size_t(h) * width * 4, x, f, bytes, int(f != nullptr));
}
void launch_fa_dit_i4(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, uint8_t* q4,
                      float* qs, uint8_t* k4, float* ks, uint8_t* v4, float* vs, float*, float* mean, int sq,
                      int sk, int h, int mode, hipStream_t) {
    elements("key_mean", h * 128, k, mean, sk);
    groups("attention_quant", sq, h, 32, q, nullptr, q4, qs, sq, 0, 0);
    groups("attention_quant", sk, h, 32, k, mean, k4, ks, sk, 0, 1);
    if (mode == 2)
        groups("attention_quant", sk, h, 32, v, nullptr, v4, vs, sk, 1, 0);
    groups("attention_i4", sq, h, 32, q4, qs, k4, ks, v, v4, vs, out, sq, sk, h, mode);
}
