#include "common.h"
#ifdef QWEN_METAL
#include <dispatch/dispatch.h>
#endif
#include "safetensors.h"
#include "kernels.h"
#ifdef QWEN_METAL_ZERO_BENCH
#include "bench_dit_zero.h"
#endif
#ifdef QWEN_METAL_STRASSEN_BENCH
#include "bench_dit_strassen.h"
#endif
#ifdef QWEN_METAL_PIPELINE_BENCH
#include "bench_dit_pipeline.h"
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
#include "bench_dit_reuse.h"
#endif
#ifdef QWEN_METAL_MLP_BENCH
#include "bench_dit_mlp.h"
#endif
#ifdef QWEN_METAL_ANE_BENCH
#include "bench_ane_block.h"
#endif
#include <vector>
#include <string>
#include <cmath>

// =============================================================================
// Native RDNA 3.5 Qwen-Image-2.1 20B DiT (32 blocks, INT8/INT4 ConvRot + Prefix KV Cache)
//   Per-projection INT4 bitmask (i4_mask):
//     bit 0 (1): GateUp + SwiGLU
//     bit 1 (2): MlpOut + GateResid
//     bit 2 (4): Attn QKV
//     bit 3 (8): Attn Out + GateResid
// =============================================================================
struct I4Proj {
    uint8_t*  d_w_pk = nullptr;    // packed [N/BN, K/128, BN, 64B]
    float*    d_w_sc = nullptr;    // packed [N/BN, K/G, BN]
    float*    d_smooth = nullptr;  // [K] optional (SVDQuant)
    uint16_t* d_lora_up = nullptr; // [32, K] bf16 optional
    uint16_t* d_lora_dn = nullptr; // [N, 32] bf16 optional
};

struct QwenDiTBlock {
#ifdef QWEN_METAL_STRIDE_BENCH
    int8_t *stride_qkv = nullptr, *stride_gate = nullptr;
#endif
    int8_t* d_w_qkv = nullptr;      // packed [12288/128, 4096/64, 128, 64] (fused Q, K, V!)
    float*  d_s_qkv = nullptr;      // [12288]
    float*  d_norm_q = nullptr;     // [128]
    float*  d_norm_k = nullptr;     // [128]
    int8_t* d_w_out = nullptr;      // packed [4096/128, 4096/64, 128, 64]
    float*  d_s_out = nullptr;      // [4096]
    int8_t* d_w_gu = nullptr;       // packed [24576/128, 4096/64, 128, 64]
    float*  d_s_gu = nullptr;       // [24576]
    int8_t* d_w_mlp_out = nullptr;  // packed [4096/128, 12288/64, 128, 64]
    float*  d_s_mlp_out = nullptr;  // [4096]

    bool use_i4_qkv = false, use_i4_out = false, use_i4_gu = false, use_i4_mlp_out = false;
    I4Proj i4_qkv, i4_out, i4_gu, i4_mlp_out;
#ifdef QWEN_METAL_MLP_BENCH
    MlpDownWeights mlp_down_weights[3];
#endif
};

struct QwenImage21DiT {
    static constexpr int NUM_BLOCKS = 32;
    static constexpr int DIM = 4096;
    static constexpr int INTER = 12288;
    static constexpr int HEADS = 32;
    static constexpr int HEAD_DIM = 128;
    static constexpr float EPS = 1e-6f;

    // Host copies of small conditioning weights (computed on CPU in <0.1ms/step -> zero launch tax!)
    std::vector<uint16_t> h_t_lin1;   // [4096, 256]
    std::vector<uint16_t> h_t_lin2;   // [4096, 4096]
    std::vector<uint16_t> h_mod_w;    // [16384, 4096]
    std::vector<uint16_t> h_nout_w;   // [4096, 4096]

    // GPU weights
    float*    d_txt_norm_w = nullptr; // [4096]
    uint16_t* d_txt_in1_w = nullptr;  // [4096, 4096]
    uint16_t* d_txt_in2_w = nullptr;  // [4096, 4096]
    uint16_t* d_img_in_w = nullptr;   // [4096, 64]
    uint16_t* d_proj_out_w = nullptr; // [64, 4096]
    std::vector<QwenDiTBlock> blocks;

    // Runtime geometry & quant config
    int lh = 0, lw = 0, M_img = 0, S_prefix = 0;
    int fa_variant = 0; // 0 = nw16_bn16 (8w/EU), 1 = nw8_bn32 (6w/EU)
    int fa_i4_mode = 0; // 0 = BF16 FA, 1 = A4W4-QK+BF16-PV, 2 = A4W4-Full
    int i4_mask = 0;
    int i4_group_size = 128;
    bool has_svdquant = false;
    bool has_i8 = true;
#ifdef QWEN_METAL
    bool mlp_row_quant = false;
    bool fused = false; // Set before loading. Also selects the gate/up weight layout.
#endif

    // Modulation vectors on GPU: [scale1, gate1, scale2, gate2, last_scale] for target + prefix
    float*    d_mod_target = nullptr; // 5 * 4096
    float*    d_mod_prefix = nullptr; // 4 * 4096
    float*    d_rope_cos_img = nullptr, *d_rope_sin_img = nullptr; // [M_img, 64]
    float*    d_rope_cos_pfx = nullptr, *d_rope_sin_pfx = nullptr; // [S_prefix, 64]

    // Activation buffers (reused across all 32 blocks!)
    uint16_t* d_x = nullptr;          // [M_img, 4096] bf16
    uint16_t* d_pfx = nullptr;        // [S_prefix, 4096] bf16
    uint16_t* d_pfx_tmp = nullptr;    // [S_prefix, 4096] bf16
    int8_t*   d_x_q8 = nullptr;       // [M_pad, 12288] int8
    float*    d_x_sc = nullptr;       // [M_pad] f32
    uint8_t*  d_x_q4 = nullptr;       // [M_pad, 6144] packed int4 tiles
    float*    d_x_gsc = nullptr;      // [M_pad * (12288/64)] per-group f32 scales
    uint16_t* d_x_smooth = nullptr;   // [M_pad, 12288] smoothed bf16 (only when SVDQuant)
    uint16_t* d_t_lora = nullptr;     // [M_pad, 32] bf16 low-rank activation (only when SVDQuant)
    uint16_t* d_q = nullptr;          // [M_img, 4096] bf16
    uint16_t* d_k_full = nullptr;
    uint16_t* d_v_full = nullptr;
    uint16_t* d_attn_o = nullptr;     // [M_img, 4096] bf16
    uint16_t* d_swiglu = nullptr;     // [M_img, 12288] bf16

    // Native INT4 FlashAttention scratch buffers (only allocated when fa_i4_mode > 0: 41-60 MB total!)
    uint8_t*  d_fa_q4 = nullptr;       // [H, M_img, 64]
    float*    d_fa_qsc = nullptr;      // [H, M_img, 2]
    uint8_t*  d_fa_k4 = nullptr;       // [H, Sk, 64]
    float*    d_fa_ksc = nullptr;      // [H, Sk, 2]
    uint8_t*  d_fa_v4 = nullptr;       // [H, Sk, 64] (mode 2 only)
    float*    d_fa_vsc = nullptr;      // [H, Sk]     (mode 2 only)
    float*    d_fa_kpartial = nullptr; // [H, 32, 128]
    float*    d_fa_kmean = nullptr;    // [H, 128]

    // Prefix KV cache across 32 blocks: [32][S_prefix, 4096]
    uint16_t* d_pfx_k_cache = nullptr;
    uint16_t* d_pfx_v_cache = nullptr;
#ifdef QWEN_METAL_ATTENTION_BENCH
    int attention_bench_step = 0;
#endif
#ifdef QWEN_METAL_MLP_BENCH
    int mlp_bench_step = 0;
#endif
#ifdef QWEN_METAL_ANE_BENCH
    int ane_step = 0;
    bool ane_apply = false;
#endif
    bool prefix_cached = false;

    void free_all() {
        auto f = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        auto f_i4 = [&](I4Proj& P) {
            f(P.d_w_pk); f(P.d_w_sc); f(P.d_smooth); f(P.d_lora_up); f(P.d_lora_dn);
        };
        f(d_txt_norm_w); f(d_txt_in1_w); f(d_txt_in2_w); f(d_img_in_w); f(d_proj_out_w);
        for (auto& B : blocks) {
#ifdef QWEN_METAL_STRIDE_BENCH
            f(B.stride_qkv); f(B.stride_gate);
#endif
            f(B.d_w_qkv); f(B.d_s_qkv); f(B.d_norm_q); f(B.d_norm_k);
            f(B.d_w_out); f(B.d_s_out); f(B.d_w_gu); f(B.d_s_gu);
            f(B.d_w_mlp_out); f(B.d_s_mlp_out);
            f_i4(B.i4_qkv); f_i4(B.i4_out); f_i4(B.i4_gu); f_i4(B.i4_mlp_out);
#ifdef QWEN_METAL_MLP_BENCH
            for (auto& weights : B.mlp_down_weights) {
                f(weights.codes);
                f(weights.scales);
            }
#endif
        }
        blocks.clear();
        f(d_mod_target); f(d_mod_prefix);
        f(d_rope_cos_img); f(d_rope_sin_img); f(d_rope_cos_pfx); f(d_rope_sin_pfx);
        f(d_x); f(d_pfx); f(d_pfx_tmp);
        f(d_x_q8); f(d_x_sc); f(d_x_q4); f(d_x_gsc); f(d_x_smooth); f(d_t_lora);
        f(d_q); f(d_k_full); f(d_v_full); f(d_attn_o); f(d_swiglu);
        f(d_fa_q4); f(d_fa_qsc); f(d_fa_k4); f(d_fa_ksc);
        f(d_fa_v4); f(d_fa_vsc); f(d_fa_kpartial); f(d_fa_kmean);
        f(d_pfx_k_cache); f(d_pfx_v_cache);
        prefix_cached = false;
    }

    ~QwenImage21DiT() { free_all(); }

    void load(const std::string& path, const std::string& i4_path = "", int mask = 0, const std::vector<int>& skip_blocks = {}) {
        i4_mask = (!i4_path.empty()) ? mask : 0;
        has_svdquant = false;
        std::vector<bool> skip_i4(NUM_BLOCKS, false);
        for (int b : skip_blocks) if (b >= 0 && b < NUM_BLOCKS) skip_i4[b] = true;

        bool need_i8 = (i4_mask != 15) || !skip_blocks.empty();
        bool need_i4 = (i4_mask != 0);
        has_i8 = need_i8;

        SafeTensorsFile st_i8, st_i4;
        if (need_i8) st_i8.open_file(path);
        if (need_i4) st_i4.open_file(i4_path);
        const SafeTensorsFile& st_shared = need_i4 ? st_i4 : st_i8;

        printf("[DiT] Loading (i4_mask=%d, need_i8=%d, need_i4=%d, skip_i4=%zu)...\n",
               i4_mask, (int)need_i8, (int)need_i4, skip_blocks.size());

        auto copy_host_bf16 = [&](const std::string& name, std::vector<uint16_t>& dst) {
            const auto& m = st_shared.meta(name);
            dst.resize(m.nbytes() / 2);
            memcpy(dst.data(), st_shared.data_ptr(name), m.nbytes());
        };
        copy_host_bf16("time_text_embed.timestep_embedder.linear_1.weight", h_t_lin1);
        copy_host_bf16("time_text_embed.timestep_embedder.linear_2.weight", h_t_lin2);
        copy_host_bf16("modulation.1.weight", h_mod_w);
        copy_host_bf16("norm_out.linear.weight", h_nout_w);

        d_txt_norm_w = st_shared.upload_bf16_as_f32_gpu("txt_in.text_norm.weight");
        d_txt_in1_w  = st_shared.upload_gpu<uint16_t>("txt_in.in_layer.weight");
        d_txt_in2_w  = st_shared.upload_gpu<uint16_t>("txt_in.out_layer.weight");
        d_img_in_w   = st_shared.upload_gpu<uint16_t>("img_in.weight");
        d_proj_out_w = st_shared.upload_gpu<uint16_t>("proj_out.weight");

#ifdef QWEN_METAL
        int checkpoint_group = 0;
#endif
        auto load_i4_proj = [&](I4Proj& dst, const std::string& pref, int N, int K, int BN) {
            const auto& m_sc = st_i4.meta(pref + ".weight_gscale");
            int num_g = (int)m_sc.shape.at(1);
            if (num_g <= 0) throw std::runtime_error("Invalid group scale shape: " + pref);
            i4_group_size = (num_g == 1) ? 0 : (K / num_g);
#ifdef QWEN_METAL
            if ((i4_group_size != 64 && i4_group_size != 128 && i4_group_size != 256) ||
                K != num_g * i4_group_size || (checkpoint_group && checkpoint_group != i4_group_size))
                throw std::runtime_error("Expected a uniform INT4 group size of 64, 128 or 256: " + pref);
            checkpoint_group = i4_group_size;
#endif
            dst.d_w_pk = pack_and_upload_i4_tiles((const uint8_t*)st_i4.data_ptr(pref + ".weight_i4"), N, K, BN, 128);
            dst.d_w_sc = pack_and_upload_gscales((const float*)st_i4.data_ptr(pref + ".weight_gscale"), N, num_g, BN);
            if (st_i4.has(pref + ".smooth_scale")) {
                dst.d_smooth  = st_i4.upload_gpu<float>(pref + ".smooth_scale");
                dst.d_lora_up = st_i4.upload_gpu<uint16_t>(pref + ".lora_up");
                dst.d_lora_dn = st_i4.upload_gpu<uint16_t>(pref + ".lora_down");
                has_svdquant = true;
            }
        };

        blocks.resize(NUM_BLOCKS);
        for (int i = 0; i < NUM_BLOCKS; ++i) {
            std::string p = "transformer_blocks." + std::to_string(i) + ".";
            auto& B = blocks[i];
            B.d_norm_q = st_shared.upload_bf16_as_f32_gpu(p + "attn.norm_q.weight");
            B.d_norm_k = st_shared.upload_bf16_as_f32_gpu(p + "attn.norm_k.weight");

            B.use_i4_gu      = need_i4 && !skip_i4[i] && ((i4_mask & 1) != 0);
            B.use_i4_mlp_out = need_i4 && !skip_i4[i] && ((i4_mask & 2) != 0);
            B.use_i4_qkv     = need_i4 && !skip_i4[i] && ((i4_mask & 4) != 0);
            B.use_i4_out     = need_i4 && !skip_i4[i] && ((i4_mask & 8) != 0);

            if (B.use_i4_qkv) {
                load_i4_proj(B.i4_qkv, p + "attn.qkv", 12288, 4096, 128);
            } else {
                const auto* q = static_cast<const int8_t*>(st_i8.data_ptr(p + "attn.to_q.weight"));
                const auto* k = static_cast<const int8_t*>(st_i8.data_ptr(p + "attn.to_k.weight"));
                const auto* v = static_cast<const int8_t*>(st_i8.data_ptr(p + "attn.to_v.weight"));
#ifdef QWEN_METAL_STRIDE_BENCH
                if (dit_pipeline::need_pad(false)) B.stride_qkv = dit_pipeline::upload_qkv(q, k, v);
                if (dit_pipeline::need_dense(false))
#endif
                    B.d_w_qkv = pack_and_upload_i8_cat_n({{q, DIM}, {k, DIM}, {v, DIM}}, DIM, 128, 64);
                B.d_s_qkv = upload_f32_cat({
                    {(const float*)st_i8.data_ptr(p + "attn.to_q.weight_scale"), 4096},
                    {(const float*)st_i8.data_ptr(p + "attn.to_k.weight_scale"), 4096},
                    {(const float*)st_i8.data_ptr(p + "attn.to_v.weight_scale"), 4096},
                });
            }

            if (B.use_i4_out) {
                load_i4_proj(B.i4_out, p + "attn.to_out.0", 4096, 4096, 128);
            } else {
                B.d_w_out = pack_and_upload_i8_tiles((const int8_t*)st_i8.data_ptr(p + "attn.to_out.0.weight"), 4096, 4096, 128, 64);
                B.d_s_out = st_i8.upload_gpu<float>(p + "attn.to_out.0.weight_scale");
            }

            if (B.use_i4_gu) {
                load_i4_proj(B.i4_gu, p + "img_mlp.gate_up", 24576, 4096, 64);
#ifdef QWEN_METAL
#ifdef QWEN_METAL_THROUGHPUT_BENCH
            } else if (throughput::uses_packed()) {
                auto upload_pairs = throughput::upload_panels;
#else
            } else if (fused) {
#ifdef QWEN_METAL_STRIDE_BENCH
                auto upload_pairs = [&](const int8_t* g, const int8_t* u) {
                    if (dit_pipeline::need_pad(true)) B.stride_gate = dit_pipeline::upload_gate(g, u);
                    return dit_pipeline::need_dense(true) ? metal_upload_gate_pairs(g, u) : nullptr;
                };
#else
                auto upload_pairs = metal_upload_gate_pairs;
#endif
#endif
                const auto gu = p + "img_mlp.gate_up";
                if (st_i8.has(gu + ".weight")) {
                    const auto w = static_cast<const int8_t*>(st_i8.data_ptr(gu + ".weight"));
                    B.d_w_gu = upload_pairs(w, w + INTER * DIM);
                    B.d_s_gu = st_i8.upload_gpu<float>(gu + ".weight_scale");
                } else {
                    const auto g = p + "img_mlp.gate_layer", u = p + "img_mlp.proj";
                    B.d_w_gu = upload_pairs(
                        static_cast<const int8_t*>(st_i8.data_ptr(g + ".weight")),
                        static_cast<const int8_t*>(st_i8.data_ptr(u + ".weight")));
                    B.d_s_gu = upload_f32_cat({
                        {static_cast<const float*>(st_i8.data_ptr(g + ".weight_scale")), INTER},
                        {static_cast<const float*>(st_i8.data_ptr(u + ".weight_scale")), INTER},
                    });
                }
#endif
            } else if (st_i8.has(p + "img_mlp.gate_up.weight")) {
                B.d_w_gu = pack_and_upload_i8_tiles((const int8_t*)st_i8.data_ptr(p + "img_mlp.gate_up.weight"), 24576, 4096, 128, 64);
                B.d_s_gu = st_i8.upload_gpu<float>(p + "img_mlp.gate_up.weight_scale");
            } else {
                B.d_w_gu = pack_and_upload_i8_cat_n({
                    {(const int8_t*)st_i8.data_ptr(p + "img_mlp.gate_layer.weight"), 12288},
                    {(const int8_t*)st_i8.data_ptr(p + "img_mlp.proj.weight"),       12288},
                }, 4096, 128, 64);
                B.d_s_gu = upload_f32_cat({
                    {(const float*)st_i8.data_ptr(p + "img_mlp.gate_layer.weight_scale"), 12288},
                    {(const float*)st_i8.data_ptr(p + "img_mlp.proj.weight_scale"),       12288},
                });
            }

            const auto down = p + "img_mlp.out";
#ifdef QWEN_METAL_MLP_BENCH
            if (mlp_down_experiment()) {
                const auto& groups = st_i4.meta(down + ".weight_gscale");
                if (st_i4.has(down + ".smooth_scale") || groups.shape != std::vector<int64_t>{DIM, INTER / 128})
                    throw std::runtime_error("Down experiments require a group-128 INT4 checkpoint without SVDQuant");
                if (mlp_down_replay()) {
                    load_i4_proj(B.i4_mlp_out, down, DIM, INTER, 128);
                    if (i % 8 != 0) continue;
                    B.d_w_mlp_out = pack_and_upload_i8_tiles(
                        (const int8_t*)st_i8.data_ptr(down + ".weight"), DIM, INTER, 128, 64);
                    B.d_s_mlp_out = st_i8.upload_gpu<float>(down + ".weight_scale");
                }
                for (int j = 0; j < 3; ++j) {
                    int group = mlp_down_groups[j];
                    if (!mlp_down_replay() && group != mlp_down_group()) continue;
                    auto& weights = B.mlp_down_weights[j];
                    if (group == 128) {
                        const auto& codes = st_i4.meta(down + ".weight_i4");
                        if (codes.nbytes() != size_t(DIM) * INTER / 2 || groups.nbytes() != size_t(DIM) * (INTER / 128) * sizeof(float))
                            throw std::runtime_error("Invalid packed INT4 down projection: " + down);
                        weights.codes = st_i4.upload_gpu<uint8_t>(down + ".weight_i4");
                        weights.scales = st_i4.upload_gpu<float>(down + ".weight_gscale");
                    } else {
                        weights = mlp_down_requantize((const int8_t*)st_i8.data_ptr(down + ".weight"),
                                                       (const float*)st_i8.data_ptr(down + ".weight_scale"), group);
                    }
                }
                i4_group_size = mlp_down_group();
                continue;
            }
#endif
            if (B.use_i4_mlp_out) {
                load_i4_proj(B.i4_mlp_out, down, 4096, 12288, 128);
            } else {
                B.d_w_mlp_out = pack_and_upload_i8_tiles((const int8_t*)st_i8.data_ptr(down + ".weight"), 4096, 12288, 128, 64);
                B.d_s_mlp_out = st_i8.upload_gpu<float>(down + ".weight_scale");
            }
        }
        printf("[DiT] Loaded & packed 32 blocks cleanly (i4_mask=%d, i4_group=%d, svdquant=%d).\n",
               i4_mask, i4_group_size, (int)has_svdquant);
    }

    void prepare_geometry(int height, int width, int s_prefix, bool reuse = false) {
#ifdef QWEN_METAL_ANE_BENCH
        ane_step = 0;
#endif
        // Text KV belongs to the new request, even if token count and resolution match.
        prefix_cached = false;
#ifdef QWEN_METAL_ATTENTION_BENCH
        attention_bench_step = 0;
#endif
#ifdef QWEN_METAL_MLP_BENCH
        mlp_bench_step = 0;
#endif
        if (reuse && d_x && lh == height / 16 && lw == width / 16 && S_prefix == s_prefix)
            return;
        lh = height / 16;
        lw = width / 16;
        M_img = lh * lw;
        S_prefix = s_prefix;

        auto realloc_buf = [](auto*& ptr, size_t bytes) {
            if (ptr) hipFree(ptr);
            HIP_CHECK(hipMalloc(&ptr, bytes));
        };

        realloc_buf(d_mod_target, 5 * DIM * sizeof(float));
        realloc_buf(d_mod_prefix, 4 * DIM * sizeof(float));
        realloc_buf(d_rope_cos_img, (size_t)M_img * 64 * sizeof(float));
        realloc_buf(d_rope_sin_img, (size_t)M_img * 64 * sizeof(float));
        realloc_buf(d_rope_cos_pfx, (size_t)S_prefix * 64 * sizeof(float));
        realloc_buf(d_rope_sin_pfx, (size_t)S_prefix * 64 * sizeof(float));

        int max_rows = std::max(M_img, S_prefix);
        int M_pad = ((max_rows + 255) / 256) * 256;
        realloc_buf(d_x,       (size_t)M_pad * DIM * sizeof(uint16_t));
        realloc_buf(d_pfx,     (size_t)S_prefix * DIM * sizeof(uint16_t));
        realloc_buf(d_pfx_tmp, (size_t)S_prefix * DIM * sizeof(uint16_t));
        if (has_i8) {
            realloc_buf(d_x_q8, (size_t)M_pad * INTER);
            realloc_buf(d_x_sc, (size_t)M_pad * sizeof(float));
        }
        if (i4_mask != 0) {
            realloc_buf(d_x_q4,  (size_t)M_pad * (INTER / 2));
            realloc_buf(d_x_gsc, (size_t)M_pad * (INTER / 64) * sizeof(float));
            if (has_svdquant) {
                realloc_buf(d_x_smooth, (size_t)M_pad * INTER * sizeof(uint16_t));
                realloc_buf(d_t_lora,   (size_t)M_pad * 32 * sizeof(uint16_t));
            }
        }
        realloc_buf(d_q,       (size_t)max_rows * DIM * sizeof(uint16_t));
        int key_rows = S_prefix + M_img;
#ifdef QWEN_METAL_KEYS_BENCH
        key_rows = dit_pipeline::pitch(key_rows, dit_pipeline::sweep ? dit_pipeline::Keys128 : dit_pipeline::selected);
#endif
        realloc_buf(d_k_full,  (size_t)key_rows * DIM * sizeof(uint16_t));
        realloc_buf(d_v_full,  (size_t)key_rows * DIM * sizeof(uint16_t));
        realloc_buf(d_attn_o,  (size_t)max_rows * DIM * sizeof(uint16_t));
#ifdef QWEN_METAL_MLP_BENCH
        realloc_buf(d_swiglu, mlp_scratch_bytes(M_img, S_prefix));
#else
        realloc_buf(d_swiglu, (size_t)max_rows * INTER * sizeof(uint16_t));
#endif

        if (fa_i4_mode > 0) {
            const int Sk_max = S_prefix + M_img;
            realloc_buf(d_fa_q4,       (size_t)HEADS * M_img * 64);
            realloc_buf(d_fa_qsc,      (size_t)HEADS * M_img * 2 * sizeof(float));
            realloc_buf(d_fa_k4,       (size_t)HEADS * Sk_max * 64);
            realloc_buf(d_fa_ksc,      (size_t)HEADS * Sk_max * 2 * sizeof(float));
            realloc_buf(d_fa_kpartial, (size_t)HEADS * 32 * HEAD_DIM * sizeof(float));
            realloc_buf(d_fa_kmean,    (size_t)HEADS * HEAD_DIM * sizeof(float));
            if (fa_i4_mode == 2) {
                realloc_buf(d_fa_v4,  (size_t)HEADS * Sk_max * 64);
                realloc_buf(d_fa_vsc, (size_t)HEADS * Sk_max * sizeof(float));
            }
        }

        realloc_buf(d_pfx_k_cache, (size_t)NUM_BLOCKS * S_prefix * DIM * sizeof(uint16_t));
        realloc_buf(d_pfx_v_cache, (size_t)NUM_BLOCKS * S_prefix * DIM * sizeof(uint16_t));

        // Build exact 3D RoPE tables on host in fp64 -> upload fp32!
        // axes_dims_rope = (16, 56, 56), theta = 10000
        const int axes[3] = {16, 56, 56};
        double omegas[64];
        int p_idx = 0;
        for (int ax = 0; ax < 3; ++ax) {
            int d = axes[ax];
            for (int j = 0; j < d / 2; ++j) {
                double sc = (double)(2 * j) / (double)d;
                omegas[p_idx++] = 1.0 / pow(10000.0, sc);
            }
        }

        // Prefix text tokens: pos = (i, i, i)
        std::vector<float> h_cos_pfx(S_prefix * 64), h_sin_pfx(S_prefix * 64);
        for (int i = 0; i < S_prefix; ++i) {
            double pos = (double)i;
            for (int k = 0; k < 64; ++k) {
                double ang = pos * omegas[k];
                h_cos_pfx[i * 64 + k] = (float)cos(ang);
                h_sin_pfx[i * 64 + k] = (float)sin(ang);
            }
        }
        HIP_CHECK(hipMemcpy(d_rope_cos_pfx, h_cos_pfx.data(), h_cos_pfx.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_rope_sin_pfx, h_sin_pfx.data(), h_sin_pfx.size() * sizeof(float), hipMemcpyHostToDevice));

        // Image tokens: pos = (S_prefix, h - (lh - lh/2), w - (lw - lw/2))
        std::vector<float> h_cos_img((size_t)M_img * 64), h_sin_img((size_t)M_img * 64);
        double h_off = (double)(lh - lh / 2);
        double w_off = (double)(lw - lw / 2);
        for (int h = 0; h < lh; ++h) {
            for (int w = 0; w < lw; ++w) {
                int m = h * lw + w;
                double p0 = (double)S_prefix;
                double p1 = (double)h - h_off;
                double p2 = (double)w - w_off;
                for (int k = 0; k < 64; ++k) {
                    double pv = (k < 8) ? p0 : (k < 36 ? p1 : p2);
                    double ang = pv * omegas[k];
                    h_cos_img[(size_t)m * 64 + k] = (float)cos(ang);
                    h_sin_img[(size_t)m * 64 + k] = (float)sin(ang);
                }
            }
        }
        HIP_CHECK(hipMemcpy(d_rope_cos_img, h_cos_img.data(), h_cos_img.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_rope_sin_img, h_sin_img.data(), h_sin_img.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    // Compute timestep embeddings & modulation vectors on CPU (exact bf16-rounded math, <0.2ms!)
    void compute_modulation(float timestep, float* d_dst, bool include_last_scale, hipStream_t st) {
        // t = ((timestep * 1000).to(bf16) / 1000).to(bf16)
        float t1000 = host_bf16_to_f32(host_f32_to_bf16(timestep * 1000.0f));
        float t_rnd = host_bf16_to_f32(host_f32_to_bf16(t1000 / 1000.0f));

        // sinusoidal embedding(t_rnd, dim=256, max_period=10000, time_factor=1000.0)
        float emb[256];
        double scaled_t = 1000.0 * (double)t_rnd;
        for (int i = 0; i < 128; ++i) {
            double freq = exp(-log(10000.0) * (double)i / 128.0);
            double arg = scaled_t * freq;
            emb[i]       = host_bf16_to_f32(host_f32_to_bf16((float)cos(arg)));
            emb[i + 128] = host_bf16_to_f32(host_f32_to_bf16((float)sin(arg)));
        }

        auto matvec_bf16 = [](const std::vector<uint16_t>& W, const float* x, int N, int K, std::vector<float>& y) {
            y.resize(N);
            auto row_dot = [&](int n) {
                const uint16_t* row = W.data() + (size_t)n * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += host_bf16_to_f32(row[k]) * x[k];
                y[n] = host_bf16_to_f32(host_f32_to_bf16(acc));
            };
#ifdef QWEN_METAL
            // Keep each row's dot product in the original accumulation order.
            if (metal_latency_trial()) {
                dispatch_apply((N + 127) / 128, DISPATCH_APPLY_AUTO, ^(size_t chunk) {
                    int start = int(chunk) * 128;
                    for (int n = start; n < std::min(start + 128, N); ++n) row_dot(n);
                });
                return;
            }
#endif
            for (int n = 0; n < N; ++n) row_dot(n);
        };

        std::vector<float> h1, temb, temb_silu, mod, last_s;
        matvec_bf16(h_t_lin1, emb, DIM, 256, h1);
        for (int i = 0; i < DIM; ++i) {
            float v = h1[i];
            h1[i] = host_bf16_to_f32(host_f32_to_bf16(v / (1.0f + expf(-v))));
        }
        matvec_bf16(h_t_lin2, h1.data(), DIM, DIM, temb);

        temb_silu.resize(DIM);
        for (int i = 0; i < DIM; ++i) {
            float v = temb[i];
            temb_silu[i] = host_bf16_to_f32(host_f32_to_bf16(v / (1.0f + expf(-v))));
        }
        matvec_bf16(h_mod_w, temb_silu.data(), 4 * DIM, DIM, mod);
        // gate1 = tanh(mod[1]), gate2 = tanh(mod[3])
        for (int i = 0; i < DIM; ++i) {
            mod[1 * DIM + i] = host_bf16_to_f32(host_f32_to_bf16(tanhf(mod[1 * DIM + i])));
            mod[3 * DIM + i] = host_bf16_to_f32(host_f32_to_bf16(tanhf(mod[3 * DIM + i])));
        }

        if (include_last_scale) {
            matvec_bf16(h_nout_w, temb_silu.data(), DIM, DIM, last_s);
            mod.insert(mod.end(), last_s.begin(), last_s.end());
        }
        HIP_CHECK(hipMemcpyAsync(d_dst, mod.data(), mod.size() * sizeof(float), hipMemcpyHostToDevice, st));
    }

    // Unified single-block executor supporting per-projection INT8/INT4 + optional SVDQuant r=32
    void run_block(
        int i, uint16_t* d_act, int M,
        const float* s1, const float* g1, const float* s2, const float* g2,
        bool is_prefix, hipStream_t st
    ) {
        const auto& B = blocks[i];
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        // Only the token benchmark changes the image row count inside a step.
        const int Sk = is_prefix ? S_prefix : S_prefix + M;
#else
        const int Sk = is_prefix ? S_prefix : (S_prefix + M_img);
#endif
        const int kv_stride = Sk;
        const int kv_off = is_prefix ? 0 : S_prefix;
        uint16_t* k_dst = is_prefix ? (d_pfx_k_cache + (size_t)i * S_prefix * DIM) : d_k_full;
        uint16_t* v_dst = is_prefix ? (d_pfx_v_cache + (size_t)i * S_prefix * DIM) : d_v_full;
        const float* rcos = is_prefix ? d_rope_cos_pfx : d_rope_cos_img;
        const float* rsin = is_prefix ? d_rope_sin_pfx : d_rope_sin_img;
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        namespace tok = throughput::tokens;
        const bool reduced = !is_prefix && tok::plan.active(throughput::step,i);
        if (reduced && !tok::plan.mlp) {
            rcos = tok::buf->cosine.data;
            rsin = tok::buf->sine.data;
        }
        // A hit replaces QKV and SDPA only. Always project into the current
        // residual with the current gate, then run the entire MLP below.
        if (auto* cached = is_prefix ? nullptr : throughput::temporal::lookup(throughput::step,i)) {
            launch_gemm_i8_gate_resid(cached->codes.get(), cached->scales.get(), B.d_w_out, B.d_s_out,
                                      d_act, g1, M, DIM, DIM, st);
        } else {
        const bool grouped = !is_prefix && throughput::overlap::active(throughput::experiment);
#else
        constexpr bool grouped = false;
#endif
        if (!is_prefix && !grouped) {
            int pitch = Sk;
#ifdef QWEN_METAL_KEYS_BENCH
            pitch = dit_pipeline::pitch(Sk, dit_pipeline::current);
#endif
            launch_copy_prefix_kv_headmajor(
                d_pfx_k_cache + (size_t)i * S_prefix * DIM,
                d_pfx_v_cache + (size_t)i * S_prefix * DIM,
                d_k_full, d_v_full, HEADS, S_prefix, pitch, st);
        }

        // 1a. Attn QKV
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        const bool probe_qkv = !is_prefix && throughput::qkv_mode(throughput::experiment) &&
            (throughput::experiment != "qkv-sweep" || throughput::step == 1);
        if (probe_qkv) {
            launch_adaln_convrot256_quant_i8(d_act, s1, d_x_q8, d_x_sc, M, EPS, st);
            if (grouped) {
                if (i != throughput::qkv_calls++ || i != throughput::attention_calls++)
                    throw std::runtime_error("Unexpected split attention block");
                size_t offset = size_t(i) * S_prefix * DIM;
                throughput::overlap::run(throughput::experiment,throughput::step,i,
                    {M,Sk,d_x_q8,d_x_sc,B.d_w_qkv,B.d_s_qkv,B.d_norm_q,B.d_norm_k,rcos,rsin,
                     d_pfx_k_cache+offset,d_pfx_v_cache+offset,EPS},
                    {d_q,k_dst,v_dst,d_attn_o},d_x_q8,d_x_sc);
            } else {
                throughput::run_qkv(B, d_x_q8, d_x_sc, rcos, rsin, d_q, k_dst, v_dst, M, Sk, i);
            }
        } else
#elif defined(QWEN_METAL)
        if (fused) {
            launch_adaln_convrot256_quant_i8(d_act, s1, d_x_q8, d_x_sc, M, EPS, st);
            auto* qkv_weights = B.d_w_qkv;
#ifdef QWEN_METAL_STRIDE_BENCH
            if (dit_pipeline::padded(dit_pipeline::current, false)) qkv_weights = B.stride_qkv;
#endif
#ifdef QWEN_METAL_ZERO_BENCH
            if (!is_prefix) zero_bench::observe(i, 0, d_x_q8, qkv_weights, M);
#endif
            metal_fused_qkv(d_x_q8, d_x_sc, qkv_weights, B.d_s_qkv, d_q, k_dst, v_dst,
                            B.d_norm_q, B.d_norm_k, rcos, rsin, M, Sk, EPS);
            // The final prefix state has no consumer beyond this layer's K/V.
            if (is_prefix && i == NUM_BLOCKS - 1) return;
        } else
#endif
        if (B.use_i4_qkv) {
            const auto& P = B.i4_qkv;
            uint16_t* x_sm = P.d_lora_up ? d_x_smooth : nullptr;
            launch_adaln_convrot256_quant_i4(d_act, s1, P.d_smooth, d_x_q4, d_x_gsc, x_sm, M, EPS, i4_group_size, st);
            if (P.d_lora_up) launch_svdquant_lora_down_r32(x_sm, P.d_lora_up, d_t_lora, M, DIM, st);
            launch_gemm_i4_split_qkv(d_x_q4, d_x_gsc, P.d_w_pk, P.d_w_sc, P.d_lora_up ? d_t_lora : nullptr, P.d_lora_dn,
                                     d_q, k_dst, v_dst, M, DIM, DIM, i4_group_size, kv_stride, kv_off, st);
        } else {
            launch_adaln_convrot256_quant_i8(d_act, s1, d_x_q8, d_x_sc, M, EPS, st);
            launch_gemm_i8_split_qkv(d_x_q8, d_x_sc, B.d_w_qkv, B.d_s_qkv, d_q, k_dst, v_dst, M, DIM, DIM, kv_stride, kv_off, st);
        }

        // 1b. QK RMSNorm + 3D RoPE + FlashAttention-2 (BF16 or Native RDNA 3.5 INT4!)
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        if (!probe_qkv)
#elif defined(QWEN_METAL)
        if (!fused)
#endif
            launch_rms_rope_qk_dit(d_q, k_dst, B.d_norm_q, B.d_norm_k, rcos, rsin, M, HEADS, EPS, kv_stride, kv_off, st);
#ifdef QWEN_METAL_ATTENTION_BENCH
        if (!is_prefix && i == 0) ++attention_bench_step;
        const bool attention_quantized = !is_prefix && run_attention_experiment(d_q, k_dst, v_dst, d_attn_o,
            d_x_q8, d_x_sc, M, Sk, HEADS, i, attention_bench_step);
#elif defined(QWEN_METAL_THROUGHPUT_BENCH)
        const bool attention_quantized = grouped || (!is_prefix && throughput::attention_mode(throughput::experiment) &&
            throughput::run_sdpa(d_q, k_dst, v_dst, d_attn_o, d_x_q8, d_x_sc, M, Sk, i));
#else
        constexpr bool attention_quantized = false;
#endif
        if (!is_prefix && fa_i4_mode > 0) {
            launch_fa_dit_i4(d_q, k_dst, v_dst, d_attn_o,
                             d_fa_q4, d_fa_qsc, d_fa_k4, d_fa_ksc, d_fa_v4, d_fa_vsc,
                             d_fa_kpartial, d_fa_kmean, M, Sk, HEADS, fa_i4_mode, st);
        } else if (!attention_quantized) {
            launch_fa_dit_bf16(d_q, k_dst, v_dst, d_attn_o, M, Sk, HEADS, HEAD_DIM, is_prefix, is_prefix ? 0 : fa_variant, true, st);
        }

        // 1c. Attn Out + GateResid
        if (B.use_i4_out) {
            const auto& P = B.i4_out;
            uint16_t* x_sm = P.d_lora_up ? d_x_smooth : nullptr;
            launch_convrot256_quant_i4_bf16(d_attn_o, P.d_smooth, d_x_q4, d_x_gsc, x_sm, M, DIM, i4_group_size, st);
            if (P.d_lora_up) launch_svdquant_lora_down_r32(x_sm, P.d_lora_up, d_t_lora, M, DIM, st);
            launch_gemm_i4_gate_resid(d_x_q4, d_x_gsc, P.d_w_pk, P.d_w_sc, P.d_lora_up ? d_t_lora : nullptr, P.d_lora_dn,
                                      d_act, g1, M, DIM, DIM, i4_group_size, st);
        } else {
            if (!attention_quantized)
                launch_convrot256_quant_i8_bf16(d_attn_o, d_x_q8, d_x_sc, M, DIM, st);
#ifdef QWEN_METAL_THROUGHPUT_BENCH
            if (!is_prefix && throughput::temporal::plan.active())
                throughput::temporal::capture(throughput::step,i,d_x_q8,d_x_sc);
            if (!is_prefix && throughput::experiment == "delta-replay" && throughput::delta::sample(i))
                throughput::delta::replay(d_x_q8, d_x_sc, B.d_w_out, B.d_s_out, d_act, g1, M, i);
            else if (!is_prefix && throughput::int8_mode(throughput::experiment))
                throughput::int8_residual(d_x_q8, d_x_sc, B.d_w_out, B.d_s_out, d_act, g1, M, DIM, i);
            else
#endif
            {
#ifdef QWEN_METAL_ZERO_BENCH
                if (!is_prefix) zero_bench::observe(i, 1, d_x_q8, B.d_w_out, M);
#endif
                launch_gemm_i8_gate_resid(d_x_q8, d_x_sc, B.d_w_out, B.d_s_out, d_act, g1, M, DIM, DIM, st);
            }
        }

#ifdef QWEN_METAL_THROUGHPUT_BENCH
        } // Fresh attention
#endif
#ifdef QWEN_METAL_MLP_BENCH
        if (!is_prefix) {
            if (i == 0) ++mlp_bench_step;
            if (!mlp_down_experiment()) {
                MlpInputs inputs{d_act, s2, g2, B.d_w_gu, B.d_s_gu, B.d_w_mlp_out, B.d_s_mlp_out,
                                 d_x_q8, d_x_sc, d_swiglu, M, EPS};
                if (run_mlp_experiment(inputs, mlp_bench_step, i)) return;
            }
        }
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        uint16_t* full_act = d_act;
        if (reduced && tok::plan.mlp) {
            tok::compress(d_act,rcos,rsin);
            d_act = tok::buf->compact.data;
            M = tok::buf->n;
        }
#endif
        // 2a. MLP GateUp + SwiGLU
        if (B.use_i4_gu) {
            const auto& P = B.i4_gu;
            uint16_t* x_sm = P.d_lora_up ? d_x_smooth : nullptr;
            launch_adaln_convrot256_quant_i4(d_act, s2, P.d_smooth, d_x_q4, d_x_gsc, x_sm, M, EPS, i4_group_size, st);
            if (P.d_lora_up) launch_svdquant_lora_down_r32(x_sm, P.d_lora_up, d_t_lora, M, DIM, st);
            launch_gemm_i4_swiglu(d_x_q4, d_x_gsc, P.d_w_pk, P.d_w_sc, P.d_lora_up ? d_t_lora : nullptr, P.d_lora_dn,
                                  d_swiglu, M, INTER, DIM, i4_group_size, st);
        } else {
            launch_adaln_convrot256_quant_i8(d_act, s2, d_x_q8, d_x_sc, M, EPS, st);
#ifdef QWEN_METAL_THROUGHPUT_BENCH
            if (throughput::uses_packed())
                throughput::packed_gate(d_x_q8, d_x_sc, B.d_w_gu, B.d_s_gu, d_swiglu, M, is_prefix);
            else
#elif defined(QWEN_METAL)
            if (fused) {
                auto* gate_weights = B.d_w_gu;
#ifdef QWEN_METAL_STRIDE_BENCH
                if (dit_pipeline::padded(dit_pipeline::current, true)) gate_weights = B.stride_gate;
#endif
#ifdef QWEN_METAL_ZERO_BENCH
                if (!is_prefix) zero_bench::observe(i, 2, d_x_q8, gate_weights, M);
#endif
#ifdef QWEN_METAL_STRASSEN_BENCH
                if (!is_prefix)
                    strassen::project(i, d_x_q8, d_x_sc, gate_weights, B.d_s_gu, d_swiglu, M);
                else
#endif
                    metal_paired_gate(d_x_q8, d_x_sc, gate_weights, B.d_s_gu, d_swiglu, M);
            } else
#endif
                launch_gemm_i8_swiglu(d_x_q8, d_x_sc, B.d_w_gu, B.d_s_gu, d_swiglu, M, INTER, DIM, st);
        }

        // 2b. MLP Out + GateResid
#ifdef QWEN_METAL_MLP_BENCH
        if (mlp_down_experiment()) {
            MlpDownInputs inputs{d_swiglu, d_act, g2, d_x_q8, d_x_sc, d_x_q4, d_x_gsc, M};
            if (!mlp_down_replay()) {
                mlp_down_apply(inputs, B.mlp_down_weights);
                return;
            }
            if (!is_prefix && mlp_bench_step == 2 && i % 8 == 0)
                mlp_down_compare(inputs, B.mlp_down_weights, B.i4_mlp_out.d_w_pk, B.i4_mlp_out.d_w_sc,
                                 B.d_w_mlp_out, B.d_s_mlp_out, i);
        }
#endif
        if (B.use_i4_mlp_out) {
            const auto& P = B.i4_mlp_out;
            uint16_t* x_sm = P.d_lora_up ? d_x_smooth : nullptr;
            launch_convrot256_quant_i4_bf16(d_swiglu, P.d_smooth, d_x_q4, d_x_gsc, x_sm, M, INTER, i4_group_size, st);
            if (P.d_lora_up) launch_svdquant_lora_down_r32(x_sm, P.d_lora_up, d_t_lora, M, INTER, st);
            launch_gemm_i4_gate_resid(d_x_q4, d_x_gsc, P.d_w_pk, P.d_w_sc, P.d_lora_up ? d_t_lora : nullptr, P.d_lora_dn,
                                      d_act, g2, M, DIM, INTER, i4_group_size, st);
        } else {
#ifdef QWEN_METAL
            if (mlp_row_quant && !is_prefix && !B.use_i4_gu)
                metal_quantize_mlp_row(d_swiglu, d_x_q8, d_x_sc, M);
            else
#endif
                launch_convrot256_quant_i8_bf16(d_swiglu, d_x_q8, d_x_sc, M, INTER, st);
#ifdef QWEN_METAL_THROUGHPUT_BENCH
            if (!is_prefix && throughput::int8_mode(throughput::experiment))
                throughput::int8_residual(d_x_q8, d_x_sc, B.d_w_mlp_out, B.d_s_mlp_out, d_act, g2, M, INTER, i);
            else
#endif
            {
#ifdef QWEN_METAL_ZERO_BENCH
                if (!is_prefix)
                    zero_bench::down(i, d_x_q8, d_x_sc, B.d_w_mlp_out, B.d_s_mlp_out, d_act, g2, M);
                else
#endif
                    launch_gemm_i8_gate_resid(d_x_q8, d_x_sc, B.d_w_mlp_out, B.d_s_mlp_out, d_act, g2, M, DIM, INTER, st);
            }
        }
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        if (reduced && tok::plan.mlp) tok::restore(full_act);
#endif
    }

    // Run prefix text tokens through txt_in + all 32 blocks (t=0, causal) and fill Prefix KV Cache!
    void fill_prefix_cache(const float* d_te_out_f32, hipStream_t st = 0) {
        // txt_in: ZeroCenteredRMSNorm -> in_layer -> GELU(tanh) -> out_layer
        launch_dit_txt_norm(d_te_out_f32, d_txt_norm_w, d_pfx, S_prefix, EPS, st);
        launch_gemm_bf16(d_pfx, d_txt_in1_w, nullptr, nullptr, d_pfx_tmp, S_prefix, DIM, DIM, 1.0f, false, false, false, st);
        launch_dit_gelu(d_pfx_tmp, S_prefix * DIM, st);
        launch_gemm_bf16(d_pfx_tmp, d_txt_in2_w, nullptr, nullptr, d_pfx, S_prefix, DIM, DIM, 1.0f, false, false, false, st);

        // Compute t=0 modulation for prefix
        compute_modulation(0.0f, d_mod_prefix, false, st);
        const float* s1 = d_mod_prefix + 0 * DIM;
        const float* g1 = d_mod_prefix + 1 * DIM;
        const float* s2 = d_mod_prefix + 2 * DIM;
        const float* g2 = d_mod_prefix + 3 * DIM;

        for (int i = 0; i < NUM_BLOCKS; ++i) {
            run_block(i, d_pfx, S_prefix, s1, g1, s2, g2, true, st);
        }
        prefix_cached = true;
    }

    // Single DiT denoising step: latent_nchw [64, M_img] f32 -> out_nchw [64, M_img] f32
    void forward_step(const float* d_latent_nchw, float timestep, const float* d_te_out_f32, float* d_out_nchw, hipStream_t st = 0) {
        if (!prefix_cached) {
            fill_prefix_cache(d_te_out_f32, st);
        }
        compute_modulation(timestep, d_mod_target, true, st);
        const float* s1 = d_mod_target + 0 * DIM;
        const float* g1 = d_mod_target + 1 * DIM;
        const float* s2 = d_mod_target + 2 * DIM;
        const float* g2 = d_mod_target + 3 * DIM;
        const float* s_last = d_mod_target + 4 * DIM;

        // img_in: [64, M_img] -> [M_img, 4096] bf16
        launch_dit_img_in(d_latent_nchw, d_img_in_w, d_x, M_img, st);

#ifdef QWEN_METAL_PIPELINE_BENCH
        dit_pipeline::begin_image();
#endif
        for (int i = 0; i < NUM_BLOCKS; ++i) {
#ifdef QWEN_METAL_PIPELINE_BENCH
            if (dit_pipeline::sample(i)) {
                dit_pipeline::compare_block(*this, i, [&] {
                    run_block(i, d_x, M_img, s1, g1, s2, g2, false, st);
                });
                continue;
            }
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
            if (throughput::cache::state.boundary(throughput::step,i,d_x)) continue;
            if (throughput::skip::plan.width && throughput::skip::state.boundary(throughput::step,i,d_x))
                continue;
            namespace tok = throughput::tokens;
            if (i == tok::plan.edge && tok::plan.capture(throughput::step))
                tok::start_capture(throughput::step,d_x);
            if (!tok::plan.mlp && tok::plan.active(throughput::step,i)) {
                if (i == tok::plan.edge) tok::compress(d_x,d_rope_cos_img,d_rope_sin_img);
                run_block(i,tok::buf->compact.data,tok::buf->n,s1,g1,s2,g2,false,st);
                if (i == NUM_BLOCKS-1-tok::plan.edge) tok::restore(d_x,throughput::step);
                continue;
            }
#endif
#ifdef QWEN_METAL_ANE_BENCH
            if (i == 0) {
                run_ane_block(d_x, M_img, ++ane_step, ane_apply,
                              [&] { run_block(i, d_x, M_img, s1, g1, s2, g2, false, st); });
                continue;
            }
#endif
            run_block(i, d_x, M_img, s1, g1, s2, g2, false, st);
#ifdef QWEN_METAL_THROUGHPUT_BENCH
            if (i == NUM_BLOCKS-1-tok::plan.edge && tok::plan.capture(throughput::step))
                tok::finish_capture(throughput::step,d_x);
#endif
        }

#ifdef QWEN_METAL_THROUGHPUT_BENCH
        if (throughput::skip::plan.width)
            throughput::skip::state.boundary(throughput::step,NUM_BLOCKS,d_x);
#endif
#ifdef QWEN_METAL_PIPELINE_BENCH
        dit_pipeline::end_image();
#endif
        // Final LastLayer AdaLN + proj_out -> [64, M_img] f32
        launch_dit_last_adaln_proj_out(d_x, s_last, d_proj_out_w, d_out_nchw, M_img, EPS, st);
    }
};
