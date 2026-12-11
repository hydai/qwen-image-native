#include "common.h"
#include "safetensors.h"
#include "kernels.h"
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>

// =============================================================================
// Offline BF16 3x3 Conv Weight Packers (Direct, Exact 2x2 Up2x, & Winograd F(2x2,3x3))
// =============================================================================
static uint16_t* pack_conv3x3_bf16_gpu(const uint16_t* src, int C_out, int C_in, int BN, int BK) {
    int n_tiles = (C_out + BN - 1) / BN;
    int k_tiles = C_in / BK;
    size_t total = (size_t)n_tiles * 9 * k_tiles * BN * BK;
    std::vector<uint16_t> dst(total, 0);

    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kc = 0; kc < k_tiles; ++kc) {
            for (int tap = 0; tap < 9; ++tap) {
                uint16_t* tile = dst.data() + (((size_t)nt * k_tiles + kc) * 9 + tap) * (BN * BK);
                for (int r = 0; r < BN; ++r) {
                    int oc = nt * BN + r;
                    if (oc >= C_out) continue;
                    for (int k = 0; k < BK; ++k) {
                        int ic = kc * BK + k;
                        tile[r * BK + k] = src[((size_t)oc * C_in + ic) * 9 + tap];
                    }
                }
            }
        }
    }
    uint16_t* d_ptr = nullptr;
    HIP_CHECK(hipMalloc(&d_ptr, total * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(d_ptr, dst.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice));
    return d_ptr;
}

// Exact algebraic 2x2 phase decomposition of Conv3x3(Nearest2x(X)) in FP64 -> BF16!
// Layout: [4 phases, C_out/144, 4 taps, C_in/32, 144, 32] (BK=32 -> 3 WGs/WGP = 18w/WGP!)
#ifndef QWEN_METAL
static uint16_t* pack_conv_up2x_2x2_bf16_gpu(const uint16_t* src, int C_out, int C_in) {
    constexpr int BN = 144, BK = 32;
    const int n_tiles = C_out / BN;
    const int k_tiles = C_in / BK;
    const size_t total = (size_t)4 * n_tiles * 4 * k_tiles * BN * BK;
    std::vector<uint16_t> dst(total, 0);

    // Phase tap subsets of the 9 original 3x3 taps (exact algebra, verified at all borders!)
    // tap_idx: 0=(-1,-1), 1=(-1,0), 2=(-1,+1), 3=(0,-1), 4=(0,0), 5=(0,+1), 6=(+1,-1), 7=(+1,0), 8=(+1,+1)
    auto sum_phase_tap = [&](const uint16_t* w9, int phase, int t) -> uint16_t {
        double f[9];
        for (int i = 0; i < 9; ++i) f[i] = (double)host_bf16_to_f32(w9[i]);
        double v = 0.0;
        if (phase == 0) {
            if (t == 0) v = f[0];
            else if (t == 1) v = f[1] + f[2];
            else if (t == 2) v = f[3] + f[6];
            else             v = f[4] + f[5] + f[7] + f[8];
        } else if (phase == 1) {
            if (t == 0) v = f[0] + f[1];
            else if (t == 1) v = f[2];
            else if (t == 2) v = f[3] + f[4] + f[6] + f[7];
            else             v = f[5] + f[8];
        } else if (phase == 2) {
            if (t == 0) v = f[0] + f[3];
            else if (t == 1) v = f[1] + f[2] + f[4] + f[5];
            else if (t == 2) v = f[6];
            else             v = f[7] + f[8];
        } else {
            if (t == 0) v = f[0] + f[1] + f[3] + f[4];
            else if (t == 1) v = f[2] + f[5];
            else if (t == 2) v = f[6] + f[7];
            else             v = f[8];
        }
        return host_f32_to_bf16((float)v);
    };

    for (int ph = 0; ph < 4; ++ph) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int kc = 0; kc < k_tiles; ++kc) {
                for (int tap = 0; tap < 4; ++tap) {
                    uint16_t* tile = dst.data() + ((((size_t)ph * n_tiles + nt) * k_tiles + kc) * 4 + tap) * (BN * BK);
                    for (int r = 0; r < BN; ++r) {
                        int oc = nt * BN + r;
                        for (int k = 0; k < BK; ++k) {
                            int ic = kc * BK + k;
                            const uint16_t* w9 = src + ((size_t)oc * C_in + ic) * 9;
                            tile[r * BK + k] = sum_phase_tap(w9, ph, tap);
                        }
                    }
                }
            }
        }
    }

    uint16_t* d_ptr = nullptr;
    HIP_CHECK(hipMalloc(&d_ptr, total * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(d_ptr, dst.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice));
    return d_ptr;
}

#endif

// Offline Winograd F(2x2, 3x3) filter transform U = G g G^T in FP64 -> BF16!
// Layout: [16, C_out/144, C_in/32, 144, 32] (BK=32 -> 3 WGs/WGP = 18w/WGP!)
static uint16_t* pack_conv3x3_wino2x2_bf16_gpu(const uint16_t* src, int C_out, int C_in) {
    constexpr int BN = 144, BK = 32;
    const int n_tiles = C_out / BN;
    const int k_tiles = C_in / BK;
    const size_t total = (size_t)16 * n_tiles * k_tiles * BN * BK;
    std::vector<uint16_t> dst(total, 0);

    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kc = 0; kc < k_tiles; ++kc) {
            for (int r = 0; r < BN; ++r) {
                int oc = nt * BN + r;
                for (int k = 0; k < BK; ++k) {
                    int ic = kc * BK + k;
                    const uint16_t* w9 = src + ((size_t)oc * C_in + ic) * 9;
                    double g[3][3];
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            g[i][j] = (double)host_bf16_to_f32(w9[i * 3 + j]);

                    // t = G * g (4x3)
                    double t[4][3];
                    for (int j = 0; j < 3; ++j) {
                        t[0][j] = g[0][j];
                        t[1][j] = 0.5 * (g[0][j] + g[1][j] + g[2][j]);
                        t[2][j] = 0.5 * (g[0][j] - g[1][j] + g[2][j]);
                        t[3][j] = g[2][j];
                    }
                    // U = t * G^T (4x4)
                    for (int i = 0; i < 4; ++i) {
                        double u0 = t[i][0];
                        double u1 = 0.5 * (t[i][0] + t[i][1] + t[i][2]);
                        double u2 = 0.5 * (t[i][0] - t[i][1] + t[i][2]);
                        double u3 = t[i][2];
                        double u[4] = {u0, u1, u2, u3};
                        for (int j = 0; j < 4; ++j) {
                            int p = i * 4 + j;
                            size_t off = (((size_t)p * n_tiles + nt) * k_tiles + kc) * (BN * BK) + r * BK + k;
                            dst[off] = host_f32_to_bf16((float)u[j]);
                        }
                    }
                }
            }
        }
    }

    uint16_t* d_ptr = nullptr;
    HIP_CHECK(hipMalloc(&d_ptr, total * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(d_ptr, dst.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice));
    return d_ptr;
}

// =============================================================================
// Native RDNA 3.5 Qwen-Image-2.1 WanVAE 64-ch RGBA BF16 NHWC Decoder (Wave-5)
// =============================================================================
struct VAEResBlock {
    int c_in, c_out;
    bool graph_conv = false;
    bool use_wino0 = false; // Winograd F(2x2, 3x3) when c_in >= 288
    bool use_wino1 = false; // Winograd F(2x2, 3x3) when c_out >= 288
    float*    d_g0 = nullptr;
    uint16_t* d_w0 = nullptr; // packed direct OR Winograd U[16]
    float*    d_b0 = nullptr;
    float*    d_g1 = nullptr;
    uint16_t* d_w1 = nullptr; // packed direct OR Winograd U[16]
    float*    d_b1 = nullptr;
    uint16_t* d_w_sc = nullptr;
    float*    d_b_sc = nullptr;
};

struct VAEUpStage {
    int c_in, c_out;
    bool has_up;
    int dupup_mode;
    VAEResBlock res[3];
    uint16_t* d_w_up2x = nullptr; // Exact 2x2 phase-decomposed [4, N/144, 4, K/48, 144, 48]
    float*    d_b_up = nullptr;
};

struct QwenImage21VAE {
#ifdef QWEN_METAL
    MetalVAEConvolutions mps_convs;
    const MetalVAEAttention mid_attention;
    explicit QwenImage21VAE(MetalVAEAttention attention = MetalVAEAttention::Native)
        : mid_attention(attention) {}
#endif
    float* d_lat_mean = nullptr;
    float* d_lat_std = nullptr;

    uint16_t* d_conv2_w = nullptr; float* d_conv2_b = nullptr;
    uint16_t* d_conv1_w = nullptr; float* d_conv1_b = nullptr;

    VAEResBlock mid_res0, mid_res2;
    float*    d_mid_norm = nullptr;
    uint16_t* d_mid_qkv_w = nullptr; float* d_mid_qkv_b = nullptr;
    uint16_t* d_mid_proj_w = nullptr; float* d_mid_proj_b = nullptr;

    VAEUpStage up[5];

    float*    d_head_g = nullptr;
    uint16_t* d_head_w = nullptr; float* d_head_b = nullptr;

    // Reusable NHWC activation & bounded Winograd stripe buffers
    uint16_t* d_buf_a = nullptr;
    uint16_t* d_buf_b = nullptr;
    uint16_t* d_buf_c = nullptr;
    uint16_t* d_buf_sc = nullptr;
    uint16_t* d_wino_v = nullptr;
    uint16_t* d_wino_m = nullptr;

    uint16_t* d_mid_qkv = nullptr;
    uint16_t* d_mid_q = nullptr, *d_mid_k = nullptr, *d_mid_v = nullptr;
    uint16_t* d_mid_scores = nullptr;
    uint16_t* d_out_rgba_bf16 = nullptr;
    float*    d_out_rgba_f32 = nullptr;
    uint8_t*  d_out_rgba_u8 = nullptr;

    void free_all() {
        auto f = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        auto f_res = [&](VAEResBlock& R) {
            f(R.d_g0); f(R.d_w0); f(R.d_b0);
            f(R.d_g1); f(R.d_w1); f(R.d_b1);
            f(R.d_w_sc); f(R.d_b_sc);
        };
        f(d_lat_mean); f(d_lat_std);
        f(d_conv2_w); f(d_conv2_b); f(d_conv1_w); f(d_conv1_b);
        f_res(mid_res0); f_res(mid_res2);
        f(d_mid_norm); f(d_mid_qkv_w); f(d_mid_qkv_b); f(d_mid_proj_w); f(d_mid_proj_b);
        for (int s = 0; s < 5; ++s) {
            for (int r = 0; r < 3; ++r) f_res(up[s].res[r]);
            f(up[s].d_w_up2x); f(up[s].d_b_up);
        }
        f(d_head_g); f(d_head_w); f(d_head_b);
        f(d_buf_a); f(d_buf_b); f(d_buf_c); f(d_buf_sc);
        f(d_wino_v); f(d_wino_m);
        f(d_mid_qkv); f(d_mid_q); f(d_mid_k); f(d_mid_v); f(d_mid_scores);
        f(d_out_rgba_bf16); f(d_out_rgba_f32); f(d_out_rgba_u8);
    }

    ~QwenImage21VAE() { free_all(); }

    void load(const std::string& path, unsigned mps_up_mask = 0) {
        SafeTensorsFile st;
        st.open_file(path);
#ifdef QWEN_METAL
        printf("[VAE] Loading %s (NHWC convolutions, MPSGraph up-stage mask 0x%x)...\n", path.c_str(), mps_up_mask);
#else
        printf("[VAE] Loading %s (packing Winograd F(2x2,3x3) + Exact-2x2-Up2x + NHWC WMMA tiles)...\n", path.c_str());

#endif
        static const float h_mean[64] = {
            0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
            1.8873f, -1.7177f, -0.6510f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
            2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
            -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
            -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
            -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
            -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
            0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f,
        };
        static const float h_std[64] = {
            3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
            3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
            3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
            3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
            3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
            3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
            3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
            3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
        };
        HIP_CHECK(hipMalloc(&d_lat_mean, 64 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_lat_std,  64 * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_lat_mean, h_mean, 64 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_lat_std,  h_std,  64 * sizeof(float), hipMemcpyHostToDevice));

        d_conv2_w = st.upload_gpu<uint16_t>("conv2.weight");
        d_conv2_b = st.upload_bf16_as_f32_gpu("conv2.bias");
        d_conv1_w = pack_conv3x3_bf16_gpu((const uint16_t*)st.data_ptr("decoder.conv1.weight"), 1152, 64, 64, 16);
        d_conv1_b = st.upload_bf16_as_f32_gpu("decoder.conv1.bias");

        auto load_conv = [&](const std::string& name, int co, int ci, bool winograd, bool graph) {
            if (graph) return st.upload_gpu<uint16_t>(name); // OIHW in the checkpoint
            const auto* src = static_cast<const uint16_t*>(st.data_ptr(name));
            return winograd ? pack_conv3x3_wino2x2_bf16_gpu(src, co, ci)
                            : pack_conv3x3_bf16_gpu(src, co, ci, 144, 48);
        };
        auto load_res = [&](VAEResBlock& R, const std::string& pref, int ci, int co, bool graph = false) {
            R.graph_conv = graph;
            R.c_in = ci; R.c_out = co;
            // Roofline-optimal dispatch: Winograd F(2x2,3x3) for C_in >= 576 (mid/up0/up1/up2/up3.res0);
            // 8x16-tiled Ping-Pong Direct 3x3 for C_in <= 288 (up3 288->288, up4 288->144 & 144->144)!
#ifndef QWEN_METAL
            R.use_wino0 = (ci >= 576);
            R.use_wino1 = (co >= 576);
#endif
            R.d_g0 = st.upload_bf16_as_f32_gpu(pref + "residual.0.gamma");
            R.d_w0 = load_conv(pref + "residual.2.weight", co, ci, R.use_wino0, graph);
            R.d_b0 = st.upload_bf16_as_f32_gpu(pref + "residual.2.bias");
            R.d_g1 = st.upload_bf16_as_f32_gpu(pref + "residual.3.gamma");
            R.d_w1 = load_conv(pref + "residual.6.weight", co, co, R.use_wino1, graph);
            R.d_b1 = st.upload_bf16_as_f32_gpu(pref + "residual.6.bias");
            if (ci != co) {
                R.d_w_sc = st.upload_gpu<uint16_t>(pref + "shortcut.weight");
                R.d_b_sc = st.upload_bf16_as_f32_gpu(pref + "shortcut.bias");
            }
        };

        load_res(mid_res0, "decoder.middle.0.", 1152, 1152);
        d_mid_norm   = st.upload_bf16_as_f32_gpu("decoder.middle.1.norm.gamma");
        d_mid_qkv_w  = st.upload_gpu<uint16_t>("decoder.middle.1.to_qkv.weight");
        d_mid_qkv_b  = st.upload_bf16_as_f32_gpu("decoder.middle.1.to_qkv.bias");
        d_mid_proj_w = st.upload_gpu<uint16_t>("decoder.middle.1.proj.weight");
        d_mid_proj_b = st.upload_bf16_as_f32_gpu("decoder.middle.1.proj.bias");
        load_res(mid_res2, "decoder.middle.2.", 1152, 1152);

        const int cin_s[5]  = {1152, 1152, 1152, 576, 288};
        const int cout_s[5] = {1152, 1152,  576, 288, 144};
        const int dmode[5]  = {0, 0, 1, 2, -1};
        for (int s = 0; s < 5; ++s) {
            up[s].c_in = cin_s[s];
            up[s].c_out = cout_s[s];
            up[s].has_up = (s < 4);
            up[s].dupup_mode = dmode[s];
            bool graph = (mps_up_mask & (1u << s)) != 0;
            for (int r = 0; r < 3; ++r) {
                std::string rp = "decoder.upsamples." + std::to_string(s) + ".upsamples." + std::to_string(r) + ".";
                load_res(up[s].res[r], rp, (r == 0) ? cin_s[s] : cout_s[s], cout_s[s], graph);
            }
            if (up[s].has_up) {
                std::string up_p = "decoder.upsamples." + std::to_string(s) + ".upsamples.3.resample.1.";
#ifdef QWEN_METAL
                up[s].d_w_up2x = load_conv(up_p + "weight", cout_s[s], cout_s[s], false, graph);
#else
                up[s].d_w_up2x = pack_conv_up2x_2x2_bf16_gpu((const uint16_t*)st.data_ptr(up_p + "weight"), cout_s[s], cout_s[s]);
#endif
                up[s].d_b_up = st.upload_bf16_as_f32_gpu(up_p + "bias");
            }
        }

        d_head_g = st.upload_bf16_as_f32_gpu("decoder.head.0.gamma");
        // Pack head conv3x3 (144->4) as [9 taps, 4 oc, 144 ic] (10,368 B) for LDS-pinned kernel!
        {
            const uint16_t* h_src = (const uint16_t*)st.data_ptr("decoder.head.2.weight");
            std::vector<uint16_t> h_dst(9 * 4 * 144);
            for (int oc = 0; oc < 4; ++oc)
                for (int ic = 0; ic < 144; ++ic)
                    for (int tap = 0; tap < 9; ++tap)
                        h_dst[(tap * 4 + oc) * 144 + ic] = h_src[(oc * 144 + ic) * 9 + tap];
            HIP_CHECK(hipMalloc(&d_head_w, h_dst.size() * sizeof(uint16_t)));
            HIP_CHECK(hipMemcpy(d_head_w, h_dst.data(), h_dst.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        }
        d_head_b = st.upload_bf16_as_f32_gpu("decoder.head.2.bias");
        printf("[VAE] Loaded & packed decoder cleanly.\n");
    }

    void prepare_buffers(int H, int W) {
        int lh = H / 16, lw = W / 16;
        int M0 = lh * lw;
        size_t max_elems = (size_t)H * W * 288;
        auto alloc = [](auto*& ptr, size_t bytes) {
            if (ptr) hipFree(ptr);
            HIP_CHECK(hipMalloc(&ptr, bytes));
        };
        alloc(d_buf_a,  max_elems * sizeof(uint16_t));
        alloc(d_buf_b,  max_elems * sizeof(uint16_t));
        alloc(d_buf_c,  max_elems * sizeof(uint16_t));
        alloc(d_buf_sc, max_elems * sizeof(uint16_t));

        // Compute exact max Packed-V Winograd stripe workspace across all 5 stages (P_pad multiple of 128!)
#ifndef QWEN_METAL
        size_t max_wino_v = 0, max_wino_m = 0;
        const int cin_s[5]  = {1152, 1152, 1152, 576, 288};
        const int cout_s[5] = {1152, 1152,  576, 288, 144};
        int hs = lh, ws = lw;
        for (int s = 0; s < 5; ++s) {
            int h_strip = (hs <= 152) ? hs : 64;
            size_t P = (size_t)(h_strip / 2) * (ws / 2);
            size_t P_pad = ((P + 127) / 128) * 128;
            max_wino_v = std::max(max_wino_v, (size_t)16 * P_pad * cin_s[s]);
            max_wino_m = std::max(max_wino_m, (size_t)16 * P     * cout_s[s]);
            hs *= 2; ws *= 2;
        }
        alloc(d_wino_v, max_wino_v * sizeof(uint16_t));
        alloc(d_wino_m, max_wino_m * sizeof(uint16_t));

#endif

        alloc(d_mid_qkv,    (size_t)M0 * 3456 * sizeof(uint16_t));
        alloc(d_mid_q,      (size_t)M0 * 1152 * sizeof(uint16_t));
        alloc(d_mid_k,      (size_t)M0 * 1152 * sizeof(uint16_t));
        alloc(d_mid_v,      (size_t)M0 * 1152 * sizeof(uint16_t));
        size_t score_rows = M0;
#ifdef QWEN_METAL
        if (mid_attention == MetalVAEAttention::Tiled)
            score_rows = std::min(M0, metal_vae_attention_rows);
        if (mid_attention == MetalVAEAttention::SDPA) score_rows = 0;
#endif
        if (score_rows) alloc(d_mid_scores, score_rows * M0 * sizeof(uint16_t));

        alloc(d_out_rgba_bf16, (size_t)H * W * 4 * sizeof(uint16_t));
        alloc(d_out_rgba_f32,  (size_t)H * W * 4 * sizeof(float));
        alloc(d_out_rgba_u8,   (size_t)H * W * 4 * sizeof(uint8_t));
    }

    void run_conv3x3(const uint16_t* in, const uint16_t* w, const float* b,
                     const uint16_t* resid, uint16_t* out,
                     int H, int W, int C_in, int C_out, bool use_wino, bool add_resid, hipStream_t st, bool graph = false) {
#ifdef QWEN_METAL
        if (graph) {
            mps_convs.run(in, w, b, resid, out, H, W, C_in, C_out, false);
            return;
        }
#endif
#ifndef QWEN_METAL
        if (use_wino) {
            launch_vae_conv3x3_wino2x2_144(in, w, b, resid, out, d_wino_v, d_wino_m, H, W, C_in, C_out, add_resid, st);
            return;
        }
#endif
        launch_vae_conv3x3_144(in, w, b, resid, out, H, W, C_in, C_out, false, add_resid, st);
    }

    void run_resblock(const VAEResBlock& R, uint16_t* in_ptr, uint16_t* out_ptr, int H, int W, hipStream_t st) {
        int M = H * W;
        const uint16_t* resid_ptr = in_ptr;
        if (R.c_in != R.c_out) {
            launch_gemm_bf16(in_ptr, R.d_w_sc, R.d_b_sc, nullptr, d_buf_sc, M, R.c_out, R.c_in, 1.0f, false, true, false, st);
            resid_ptr = d_buf_sc;
        }
        launch_vae_rmsnorm(in_ptr, R.d_g0, d_buf_b, M, R.c_in, true, st);
        run_conv3x3(d_buf_b, R.d_w0, R.d_b0, nullptr, out_ptr, H, W, R.c_in, R.c_out, R.use_wino0, false, st, R.graph_conv);
        launch_vae_rmsnorm(out_ptr, R.d_g1, d_buf_b, M, R.c_out, true, st);
        run_conv3x3(d_buf_b, R.d_w1, R.d_b1, resid_ptr, out_ptr, H, W, R.c_out, R.c_out, R.use_wino1, true, st, R.graph_conv);
    }

    void decode(const float* d_latent_nchw, int H, int W, bool unscale_latent, hipStream_t st = 0, bool profile = false) {
        int h = H / 16, w = W / 16;
        int M = h * w;

        using Clock = std::chrono::steady_clock;
        auto start = Clock::time_point{};
        if (profile) {
            HIP_CHECK(hipDeviceSynchronize());
            start = Clock::now();
        }
        auto finish_stage = [&](const char* name) {
            HIP_CHECK(hipDeviceSynchronize());
            auto end = Clock::now();
            printf("[VAE profile] %s %.3f ms\n", name, std::chrono::duration<double, std::milli>(end - start).count());
            start = end;
        };

        launch_vae_nchw_to_nhwc(d_latent_nchw,
                                unscale_latent ? d_lat_mean : nullptr,
                                unscale_latent ? d_lat_std  : nullptr,
                                d_buf_a, M, 64, st);
        launch_gemm_bf16(d_buf_a, d_conv2_w, d_conv2_b, nullptr, d_buf_b, M, 64, 64, 1.0f, false, true, false, st);
        launch_vae_conv3x3_gen(d_buf_b, d_conv1_w, d_conv1_b, d_buf_a, h, w, 64, 1152, st);

        run_resblock(mid_res0, d_buf_a, d_buf_c, h, w, st);
        launch_vae_rmsnorm(d_buf_c, d_mid_norm, d_buf_b, M, 1152, false, st);
        launch_gemm_bf16(d_buf_b, d_mid_qkv_w, d_mid_qkv_b, nullptr, d_mid_qkv, M, 3456, 1152, 1.0f, false, true, false, st);
        launch_vae_split_qkv(d_mid_qkv, d_mid_q, d_mid_k, d_mid_v, M, 1152, st);
        Clock::time_point attention_start;
        if (profile) {
            HIP_CHECK(hipDeviceSynchronize());
            attention_start = Clock::now();
        }
#ifdef QWEN_METAL
        if (mid_attention == MetalVAEAttention::SDPA) {
            // VAE attention has one 1152-channel head, with a contiguous row per spatial position.
            if (!metal_try_sdpa(d_mid_q, d_mid_k, d_mid_v, d_buf_b, M, M, 1, true, 1152)) {
                fprintf(stderr, "MPSGraph BF16 VAE attention is unavailable.\n");
                exit(1);
            }
        } else if (mid_attention == MetalVAEAttention::Tiled) {
            metal_vae_tiled_attention(d_mid_q, d_mid_k, d_mid_v, d_mid_scores, d_buf_b, M, 1152);
        } else
#endif
        {
            launch_gemm_bf16(d_mid_q, d_mid_k, nullptr, nullptr, d_mid_scores, M, M, 1152, 1.0f / sqrtf(1152.0f), false, false, false, st);
            launch_vae_row_softmax(d_mid_scores, M, st);
            launch_gemm_bf16(d_mid_scores, d_mid_v, nullptr, nullptr, d_buf_b, M, 1152, M, 1.0f, true, false, false, st);
        }
        if (profile) {
            HIP_CHECK(hipDeviceSynchronize());
            printf("[VAE profile] mid.attention %.3f ms\n",
                   std::chrono::duration<double, std::milli>(Clock::now() - attention_start).count());
        }
        launch_gemm_bf16(d_buf_b, d_mid_proj_w, d_mid_proj_b, d_buf_c, d_buf_a, M, 1152, 1152, 1.0f, false, true, true, st);
        run_resblock(mid_res2, d_buf_a, d_buf_c, h, w, st);
        std::swap(d_buf_a, d_buf_c);

        if (profile) finish_stage("mid");
        const char* stage_names[] = {"up0", "up1", "up2", "up3", "up4"};
        for (int s = 0; s < 5; ++s) {
            const auto& U = up[s];
#ifdef QWEN_METAL
            if (U.res[0].graph_conv) {
                // Keep graph inputs distinct from its output, including the residual.
                run_resblock(U.res[0], d_buf_a, d_buf_c, h, w, st);
                run_resblock(U.res[1], d_buf_c, d_buf_sc, h, w, st);
                run_resblock(U.res[2], d_buf_sc, d_buf_c, h, w, st);
                if (U.has_up)
                    mps_convs.run(d_buf_c, U.d_w_up2x, U.d_b_up, nullptr, d_buf_b,
                                  h, w, U.c_out, U.c_out, true);
                else
                    std::swap(d_buf_a, d_buf_c);
            } else
#endif
            if (U.has_up) {
                // Zero-copy stage ping-pong: d_buf_a stays untouched as stage input for DupUp3D!
                // res[0]: d_buf_a -> d_buf_c; res[1], res[2]: in-place on d_buf_c; up2x: d_buf_c -> d_buf_b; dupup(d_buf_a) += d_buf_b!
                run_resblock(U.res[0], d_buf_a, d_buf_c, h, w, st);
                run_resblock_safe(U.res[1], d_buf_c, d_buf_c, h, w, st);
                run_resblock_safe(U.res[2], d_buf_c, d_buf_c, h, w, st);

                launch_vae_conv_up2x_2x2_144(d_buf_c, U.d_w_up2x, U.d_b_up, d_buf_b, h, w, U.c_out, U.c_out, st);
            } else {
                run_resblock_safe(U.res[0], d_buf_a, d_buf_a, h, w, st);
                run_resblock_safe(U.res[1], d_buf_a, d_buf_a, h, w, st);
                run_resblock_safe(U.res[2], d_buf_a, d_buf_a, h, w, st);
            }
            if (U.has_up) {
                launch_vae_dupup_add(d_buf_b, d_buf_a, h, w, U.c_in, U.c_out, U.dupup_mode, st);
                h *= 2;
                w *= 2;
                std::swap(d_buf_a, d_buf_b);
                if (profile) finish_stage(stage_names[s]);
            }
        }

        launch_vae_rmsnorm(d_buf_a, d_head_g, d_buf_b, h * w, 144, true, st);
        launch_vae_head_conv3x3_144to4(d_buf_b, d_head_w, d_head_b, d_out_rgba_bf16, h, w, st);
        launch_vae_postprocess_rgba(d_out_rgba_bf16, d_out_rgba_f32, d_out_rgba_u8, h, w, st);
        if (profile) finish_stage(stage_names[4]);
    }

private:
    void run_resblock_safe(const VAEResBlock& R, uint16_t* in_ptr, uint16_t* out_ptr, int H, int W, hipStream_t st) {
        int M = H * W;
        const uint16_t* resid_ptr = in_ptr;
        if (R.c_in != R.c_out) {
            launch_gemm_bf16(in_ptr, R.d_w_sc, R.d_b_sc, nullptr, d_buf_sc, M, R.c_out, R.c_in, 1.0f, false, true, false, st);
            resid_ptr = d_buf_sc;
        } else if (in_ptr == out_ptr) {
            launch_vae_rmsnorm(in_ptr, R.d_g0, d_buf_b, M, R.c_in, true, st);
            run_conv3x3(d_buf_b, R.d_w0, R.d_b0, nullptr, d_buf_sc, H, W, R.c_in, R.c_out, R.use_wino0, false, st);
            launch_vae_rmsnorm(d_buf_sc, R.d_g1, d_buf_b, M, R.c_out, true, st);
            run_conv3x3(d_buf_b, R.d_w1, R.d_b1, in_ptr, out_ptr, H, W, R.c_out, R.c_out, R.use_wino1, true, st);
            return;
        }
        launch_vae_rmsnorm(in_ptr, R.d_g0, d_buf_b, M, R.c_in, true, st);
        run_conv3x3(d_buf_b, R.d_w0, R.d_b0, nullptr, out_ptr, H, W, R.c_in, R.c_out, R.use_wino0, false, st);
        launch_vae_rmsnorm(out_ptr, R.d_g1, d_buf_b, M, R.c_out, true, st);
        run_conv3x3(d_buf_b, R.d_w1, R.d_b1, resid_ptr, out_ptr, H, W, R.c_out, R.c_out, R.use_wino1, true, st);
    }
};
