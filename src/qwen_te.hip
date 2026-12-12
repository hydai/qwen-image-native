#include "common.h"
#include "safetensors.h"
#include "kernels.h"
#ifdef QWEN_METAL_TE_BENCH
#include "bench_te_load.h"
#endif
#include <vector>
#include <string>

// =============================================================================
// Native RDNA 3.5 Qwen3-VL-8B INT8 ConvRot Text Encoder (36 layers)
// =============================================================================
struct Qwen3VLLayer {
    float*  d_in_norm;       // [4096]
    float*  d_post_norm;     // [4096]
    float*  d_q_norm;        // [128]
    float*  d_k_norm;        // [128]
    int8_t* d_w_qkv;         // packed [6144/128, 4096/64, 128, 64]
    float*  d_s_qkv;         // [6144]
    int8_t* d_w_o;           // packed [4096/128, 4096/64, 128, 64]
    float*  d_s_o;           // [4096]
    int8_t* d_w_gu;          // packed [24576/128, 4096/64, 128, 64]
    float*  d_s_gu;          // [24576]
    int8_t* d_w_down;        // packed [4096/128, 12288/64, 128, 64]
    float*  d_s_down;        // [4096]
};

struct Qwen3VLTextEncoder {
    static constexpr int NUM_LAYERS = 36;
    static constexpr int HIDDEN = 4096;
    static constexpr int INTER = 12288;
    static constexpr int HQ = 32;
    static constexpr int HKV = 8;
    static constexpr int HEAD_DIM = 128;
    static constexpr float EPS = 1e-6f;
    static constexpr float ROPE_THETA = 5000000.0f;

    int8_t* d_emb_w = nullptr;     // [151936, 4096]
    float*  d_emb_s = nullptr;     // [151936]
    std::vector<Qwen3VLLayer> layers;

    // Scratch buffers (allocated for max_seq)
    int max_seq = 0;
    size_t vocab_size = 0;
    int32_t* d_tok_ids = nullptr;
    float*   d_x = nullptr;        // [S, 4096]
    int8_t*  d_x_q8 = nullptr;     // [S, 12288]
    float*   d_x_sc = nullptr;     // [S]
    float*   d_qkv = nullptr;      // [S, 6144]
    float*   d_q = nullptr;        // [S, 32, 128]
    float*   d_k = nullptr;        // [S, 8, 128]
    float*   d_v = nullptr;        // [S, 8, 128]
    float*   d_attn_o = nullptr;   // [S, 4096]
    float*   d_gu = nullptr;       // [S, 24576]
    float*   d_splitk = nullptr;   // [4, S, 6144] deterministic Split-K partial buffer

    void load(const std::string& path, int max_s = 512) {
        SafeTensorsFile st;
        st.open_file(path);
        printf("[TE] Loading %s (36 layers, packing INT8 ConvRot tiles)...\n", path.c_str());

#ifdef QWEN_METAL_TE_BENCH
        te_load::plan.prepare(st, NUM_LAYERS);
#endif
        vocab_size = st.meta("model.embed_tokens.weight").shape.at(0);
        d_emb_w = st.upload_gpu<int8_t>("model.embed_tokens.weight");
        d_emb_s = st.upload_gpu<float>("model.embed_tokens.weight_scale");

        layers.resize(NUM_LAYERS);
        for (int pos = 0; pos < NUM_LAYERS; ++pos) {
#ifdef QWEN_METAL_TE_BENCH
            const int i = te_load::plan.next(st, pos);
#else
            const int i = pos;
#endif
            std::string p = "model.layers." + std::to_string(i) + ".";
            auto& L = layers[i];
            L.d_in_norm   = st.upload_bf16_as_f32_gpu(p + "input_layernorm.weight");
            L.d_post_norm = st.upload_bf16_as_f32_gpu(p + "post_attention_layernorm.weight");
            L.d_q_norm    = st.upload_bf16_as_f32_gpu(p + "self_attn.q_norm.weight");
            L.d_k_norm    = st.upload_bf16_as_f32_gpu(p + "self_attn.k_norm.weight");

            // Fuse Q, K, V along N -> [6144, 4096] packed
            L.d_w_qkv = pack_and_upload_i8_cat_n({
                {(const int8_t*)st.data_ptr(p + "self_attn.q_proj.weight"), 4096},
                {(const int8_t*)st.data_ptr(p + "self_attn.k_proj.weight"), 1024},
                {(const int8_t*)st.data_ptr(p + "self_attn.v_proj.weight"), 1024},
            }, 4096, 128, 64);
            L.d_s_qkv = upload_f32_cat({
                {(const float*)st.data_ptr(p + "self_attn.q_proj.weight_scale"), 4096},
                {(const float*)st.data_ptr(p + "self_attn.k_proj.weight_scale"), 1024},
                {(const float*)st.data_ptr(p + "self_attn.v_proj.weight_scale"), 1024},
            });

            L.d_w_o = pack_and_upload_i8_tiles((const int8_t*)st.data_ptr(p + "self_attn.o_proj.weight"), 4096, 4096, 128, 64);
            L.d_s_o = st.upload_gpu<float>(p + "self_attn.o_proj.weight_scale");

            // Fuse gate_proj, up_proj along N -> [24576, 4096] packed
            L.d_w_gu = pack_and_upload_i8_cat_n({
                {(const int8_t*)st.data_ptr(p + "mlp.gate_proj.weight"), 12288},
                {(const int8_t*)st.data_ptr(p + "mlp.up_proj.weight"),   12288},
            }, 4096, 128, 64);
            L.d_s_gu = upload_f32_cat({
                {(const float*)st.data_ptr(p + "mlp.gate_proj.weight_scale"), 12288},
                {(const float*)st.data_ptr(p + "mlp.up_proj.weight_scale"),   12288},
            });

            L.d_w_down = pack_and_upload_i8_tiles((const int8_t*)st.data_ptr(p + "mlp.down_proj.weight"), 4096, 12288, 128, 64);
            L.d_s_down = st.upload_gpu<float>(p + "mlp.down_proj.weight_scale");
        }

        alloc_scratch(max_s);
        printf("[TE] Loaded & packed 36 layers cleanly.\n");
    }

    void alloc_scratch(int max_s) {
        max_seq = max_s;
        HIP_CHECK(hipMalloc(&d_tok_ids, max_s * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_x,       (size_t)max_s * HIDDEN * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_x_q8,    (size_t)max_s * INTER));
        HIP_CHECK(hipMalloc(&d_x_sc,    (size_t)max_s * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_qkv,     (size_t)max_s * 6144 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_q,       (size_t)max_s * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_k,       (size_t)max_s * 1024 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_v,       (size_t)max_s * 1024 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_attn_o,  (size_t)max_s * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_gu,      (size_t)max_s * 24576 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_splitk,  (size_t)4 * max_s * 6144 * sizeof(float)));
    }

    // Encode token IDs; returns (d_out_ptr, S_keep) pointing into d_x after dropping system turn!
    // Matches QwenImage21TEModel.encode_token_weights (no final model.norm, drop before 2nd <|im_start|>=151644).
    std::pair<const float*, int> encode(const std::vector<int32_t>& tok_ids, hipStream_t st = 0) {
        int S = (int)tok_ids.size();
        if (S > max_seq) { fprintf(stderr, "[TE] S=%d > max_seq=%d\n", S, max_seq); exit(1); }
        for (int32_t id : tok_ids) {
            if (id < 0 || size_t(id) >= vocab_size)
                throw std::runtime_error("Token ID outside the text encoder vocabulary: " + std::to_string(id));
        }
        HIP_CHECK(hipMemcpyAsync(d_tok_ids, tok_ids.data(), S * sizeof(int32_t), hipMemcpyHostToDevice, st));

        launch_te_embed(d_tok_ids, d_emb_w, d_emb_s, d_x, S, st);

        for (int i = 0; i < NUM_LAYERS; ++i) {
            const auto& L = layers[i];
            // 1. Attention
            launch_te_rmsnorm_convrot_q8(d_x, L.d_in_norm, d_x_q8, d_x_sc, S, EPS, st);
            launch_gemm_i8_f32(d_x_q8, d_x_sc, L.d_w_qkv, L.d_s_qkv, d_qkv, S, 6144, HIDDEN, false, st, d_splitk);
            launch_te_qkv_rmsnorm_rope(d_qkv, L.d_q_norm, L.d_k_norm, d_q, d_k, d_v, S, EPS, ROPE_THETA, st);
            launch_fa_te_gqa_causal_f32(d_q, d_k, d_v, d_attn_o, S, HQ, HKV, st);
            launch_te_convrot_q8_f32(d_attn_o, d_x_q8, d_x_sc, S, HIDDEN, false, st);
            launch_gemm_i8_f32(d_x_q8, d_x_sc, L.d_w_o, L.d_s_o, d_x, S, HIDDEN, HIDDEN, true, st, d_splitk);

            // 2. MLP
            launch_te_rmsnorm_convrot_q8(d_x, L.d_post_norm, d_x_q8, d_x_sc, S, EPS, st);
            launch_gemm_i8_f32(d_x_q8, d_x_sc, L.d_w_gu, L.d_s_gu, d_gu, S, 2 * INTER, HIDDEN, false, st, d_splitk);
            launch_te_convrot_q8_f32(d_gu, d_x_q8, d_x_sc, S, INTER, true, st);
            launch_gemm_i8_f32(d_x_q8, d_x_sc, L.d_w_down, L.d_s_down, d_x, S, HIDDEN, INTER, true, st, d_splitk);
        }

        // Drop everything before 2nd <|im_start|> (151644)
        int drop = 0;
        int im_count = 0;
        for (int i = 0; i < S; ++i) {
            if (tok_ids[i] == 151644) {
                ++im_count;
                if (im_count == 2) { drop = i; break; }
            }
        }
        return { d_x + (size_t)drop * HIDDEN, S - drop };
    }

    void free_all() {
        auto release = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        release(d_emb_w); release(d_emb_s);
        for (auto& L : layers) {
            hipFree(L.d_in_norm); hipFree(L.d_post_norm);
            hipFree(L.d_q_norm);  hipFree(L.d_k_norm);
            hipFree(L.d_w_qkv);   hipFree(L.d_s_qkv);
            hipFree(L.d_w_o);     hipFree(L.d_s_o);
            hipFree(L.d_w_gu);    hipFree(L.d_s_gu);
            hipFree(L.d_w_down);  hipFree(L.d_s_down);
        }
        layers.clear();
        release(d_tok_ids); release(d_x); release(d_x_q8); release(d_x_sc);
        release(d_qkv); release(d_q); release(d_k); release(d_v);
        release(d_attn_o); release(d_gu); release(d_splitk);
    }
    Qwen3VLTextEncoder() = default;
    Qwen3VLTextEncoder(const Qwen3VLTextEncoder&) = delete;
    Qwen3VLTextEncoder& operator=(const Qwen3VLTextEncoder&) = delete;
    ~Qwen3VLTextEncoder() { free_all(); }
};
