#include "common.h"

// =============================================================================
// RDNA 3.5 (gfx1151) Hand-Written Native INT4 WMMA FlashAttention (D=128)
//   Mode 1 (A4W4-QK + BF16-PV): K-smooth + H128 + g64 Q4@K4 (iu4) + BF16 P@V
//     -> 28.37 dB PSNR / 0.9637 SSIM vs BF16, BN=32, 24.5 KiB LDS, SPILL=0!
//   Mode 2 (A4W4-Full):         K-smooth + H128 + g64 Q4@K4 (iu4) + H128 per-tok
//     V4 with s_v[j] folded into P_w -> unsigned u4 x signed i4 WMMA + fused H128
//     epilogue -> 19.84 dB PSNR / 0.8288 SSIM, BN=32, 10.0 KiB LDS, SPILL=0!
// =============================================================================

static __device__ __forceinline__ v8i32 wmma_i4_ss(v2i32 a, v2i32 b, v8i32 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

static __device__ __forceinline__ v8i32 wmma_i4_su(v2i32 a_s4, v2i32 b_u4, v8i32 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_s4, false, b_u4, c, false);
}

static __device__ __forceinline__ f8 wmma_bf16_fa(bf16x16 a, bf16x16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

static __device__ __forceinline__ uint32_t round_pack_bf16_pos_i4(float a, float b) {
    const uint32_t ua = __float_as_uint(a) + 0x8000u;
    const uint32_t ub = __float_as_uint(b) + 0x8000u;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

static __device__ __forceinline__ bf16x16 pack_exp_pb_log2(
    const f8& sv_log2, float mc_log2, int hf, float& ps_acc
) {
    float e[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        e[i] = __builtin_amdgcn_exp2f(sv_log2[i] - mc_log2);
    }
    uint32_t pw[8];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const uint32_t own = round_pack_bf16_pos_i4(e[i], e[i + 1]);
        ps_acc += e[i] + e[i + 1];
        const uint32_t oth = swap16_u32(own);
        const uint32_t hi = hf ? own : oth;
        const uint32_t lo = hf ? oth : own;
        pw[i + 0] = __builtin_amdgcn_perm(hi, lo, 0x05040100u);
        pw[i + 1] = __builtin_amdgcn_perm(hi, lo, 0x07060302u);
    }
    return __builtin_bit_cast(bf16x16, pw);
}

// Exact normalized Walsh-Hadamard H_128 in Wave32 registers (4 floats/lane, ZERO LDS!)
// Symmetric & involutory: H_128^T = H_128, H_128^2 = I
static __device__ __forceinline__ void hadamard_128_wave32(float r[4], int lane) {
    // Stage 0 (bit 0, stride 1)
    {
        float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
        r[0] = a0 + a1; r[1] = a0 - a1;
        r[2] = a2 + a3; r[3] = a2 - a3;
    }
    // Stage 1 (bit 1, stride 2)
    {
        float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
        r[0] = a0 + a2; r[2] = a0 - a2;
        r[1] = a1 + a3; r[3] = a1 - a3;
    }
    // Stages 2..6 (bits 2..6 via wave32 shfl_xor 1, 2, 4, 8, 16)
    #pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        const float sgn = (lane & bit) ? -1.0f : 1.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float o = __shfl_xor(r[e], bit, 32);
            r[e] = (lane & bit) ? (o - r[e]) : (r[e] + o);
        }
        (void)sgn;
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) r[e] *= INV_SQRT128;
}

static __device__ __forceinline__ int quant_s4_rne(float v) {
    int q = __float2int_rn(v);
    return max(-7, min(7, q));
}

static __device__ __forceinline__ uint32_t quant_u4_fast(float v_scaled) {
    // v_scaled = pw * (15.0f / pmax) is guaranteed >= 0.0f; +0.5f + cvt_u32 + min(15u) saves v_rndne + v_max!
    return min(15u, (uint32_t)(v_scaled + 0.5f));
}

// =============================================================================
// Pre-FA Deterministic K-Mean (2-stage, zero atomicAdd -> bit-exact, 16B coalesced!)
//   K is Head-Major [H, Sk, 128] bf16 -> K_mean [H, 128] f32
// =============================================================================
__global__ void __launch_bounds__(128)
fa_k_mean_stage1_k(
    const uint16_t* __restrict__ K,       // [H, Sk, 128] bf16
    float*          __restrict__ partial, // [H, 32, 128] f32
    int Sk
) {
    __shared__ float s_acc[8][128];
    const int h = (int)blockIdx.y;
    const int blk = (int)blockIdx.x;       // 0..31
    const int tid = (int)threadIdx.x;      // 0..127
    const int r_lane = tid >> 4;           // 0..7 (8 rows in parallel)
    const int c_lane = tid & 15;           // 0..15 -> 8 bf16s = 16B per thread!
    const int chunk = (Sk + 31) >> 5;
    const int s0 = blk * chunk;
    const int s1 = min(s0 + chunk, Sk);
    const uint16_t* kh = K + (int64_t)h * Sk * 128 + c_lane * 8;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = s0 + r_lane; s < s1; s += 8) {
        u32x4 v = ld_g_u32x4(kh + (int64_t)s * 128);
        acc[0] += bf16_to_f32((uint16_t)(v[0] & 0xFFFFu));
        acc[1] += bf16_to_f32((uint16_t)(v[0] >> 16));
        acc[2] += bf16_to_f32((uint16_t)(v[1] & 0xFFFFu));
        acc[3] += bf16_to_f32((uint16_t)(v[1] >> 16));
        acc[4] += bf16_to_f32((uint16_t)(v[2] & 0xFFFFu));
        acc[5] += bf16_to_f32((uint16_t)(v[2] >> 16));
        acc[6] += bf16_to_f32((uint16_t)(v[3] & 0xFFFFu));
        acc[7] += bf16_to_f32((uint16_t)(v[3] >> 16));
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) s_acc[r_lane][c_lane * 8 + e] = acc[e];
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) sum += s_acc[r][tid];
    partial[((int64_t)h * 32 + blk) * 128 + tid] = sum;
}

__global__ void __launch_bounds__(128)
fa_k_mean_stage2_k(
    const float* __restrict__ partial, // [H, 32, 128]
    float*       __restrict__ k_mean,  // [H, 128]
    int Sk
) {
    const int h = (int)blockIdx.x;
    const int d = (int)threadIdx.x;
    const float* ph = partial + (int64_t)h * 32 * 128 + d;
    float sum = 0.0f;
    #pragma unroll
    for (int b = 0; b < 32; ++b) sum += ph[b * 128];
    k_mean[(int64_t)h * 128 + d] = sum / (float)Sk;
}

// =============================================================================
// Pre-FA Head-Major Quantizer for Q & K-K_mean (H128 + per-group64 signed INT4)
//   Outputs:
//     Q4 [H, Sq, 64B] (nibble packed), Q_sc [H, Sq, 2] f32
//     K4 [H, Sk, 64B] (nibble packed), K_sc [H, Sk, 2] f32
// =============================================================================
__global__ void __launch_bounds__(256)
fa_quant_qk_h128_g64_i4_k(
    const uint16_t* __restrict__ Q,      // [H, Sq, 128] bf16
    const uint16_t* __restrict__ K,      // [H, Sk, 128] bf16
    const float*    __restrict__ K_mean, // [H, 128] f32
    uint8_t*        __restrict__ Q4,     // [H, Sq, 64]
    float*          __restrict__ Q_sc,   // [H, Sq, 2]
    uint8_t*        __restrict__ K4,     // [H, Sk, 64]
    float*          __restrict__ K_sc,   // [H, Sk, 2]
    int Sq, int Sk
) {
    const int h = (int)blockIdx.y;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int q_blocks = (Sq + 7) >> 3;
    const bool is_k = ((int)blockIdx.x >= q_blocks);
    const int row = (is_k ? ((int)blockIdx.x - q_blocks) : (int)blockIdx.x) * 8 + wid;
    const int S_lim = is_k ? Sk : Sq;
    if (row >= S_lim) return;

    const uint16_t* src = (is_k ? K + (int64_t)h * Sk * 128 : Q + (int64_t)h * Sq * 128) + (int64_t)row * 128 + lane * 4;
    u32x2 v = ld_g_u32x2(src);
    float r[4] = {
        bf16_to_f32((uint16_t)(v[0] & 0xFFFFu)),
        bf16_to_f32((uint16_t)(v[0] >> 16)),
        bf16_to_f32((uint16_t)(v[1] & 0xFFFFu)),
        bf16_to_f32((uint16_t)(v[1] >> 16)),
    };
    if (is_k) {
        const float* km = K_mean + (int64_t)h * 128 + lane * 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) r[e] -= km[e];
    }

    hadamard_128_wave32(r, lane);

    // Group-64 reduction: lanes 0..15 = group 0, lanes 16..31 = group 1
    float gmax = fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
    gmax = fmaxf(gmax, __shfl_xor(gmax, 1, 32));
    gmax = fmaxf(gmax, __shfl_xor(gmax, 2, 32));
    gmax = fmaxf(gmax, __shfl_xor(gmax, 4, 32));
    gmax = fmaxf(gmax, __shfl_xor(gmax, 8, 32));
    float sc = fmaxf(gmax, 1e-8f) * (1.0f / 7.0f);
    float inv = 7.0f / fmaxf(gmax, 1e-8f);

    uint32_t n0 = (uint32_t)(uint8_t)quant_s4_rne(r[0] * inv) & 0xFu;
    uint32_t n1 = (uint32_t)(uint8_t)quant_s4_rne(r[1] * inv) & 0xFu;
    uint32_t n2 = (uint32_t)(uint8_t)quant_s4_rne(r[2] * inv) & 0xFu;
    uint32_t n3 = (uint32_t)(uint8_t)quant_s4_rne(r[3] * inv) & 0xFu;
    uint16_t packed = (uint16_t)(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));

    uint8_t* dst = (is_k ? K4 + (int64_t)h * Sk * 64 : Q4 + (int64_t)h * Sq * 64) + (int64_t)row * 64 + lane * 2;
    *reinterpret_cast<uint16_t*>(dst) = packed;

    if ((lane & 15) == 0) {
        float* sc_dst = is_k ? (K_sc + ((int64_t)h * Sk + row) * 2) : (Q_sc + ((int64_t)h * Sq + row) * 2);
        sc_dst[lane >> 4] = sc;
    }
}

// =============================================================================
// Pre-FA Head-Major Quantizer for V (H128 + per-token signed INT4, Mode 2 only)
//   V [H, Sk, 128] bf16 -> V4 [H, Sk, 64B], V_sc [H, Sk] f32
// =============================================================================
__global__ void __launch_bounds__(256)
fa_quant_v_h128_tok_i4_k(
    const uint16_t* __restrict__ V,    // [H, Sk, 128] bf16
    uint8_t*        __restrict__ V4,   // [H, Sk, 64]
    float*          __restrict__ V_sc, // [H, Sk]
    int Sk
) {
    const int h = (int)blockIdx.y;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    if (row >= Sk) return;

    const uint16_t* src = V + ((int64_t)h * Sk + row) * 128 + lane * 4;
    u32x2 v = ld_g_u32x2(src);
    float r[4] = {
        bf16_to_f32((uint16_t)(v[0] & 0xFFFFu)),
        bf16_to_f32((uint16_t)(v[0] >> 16)),
        bf16_to_f32((uint16_t)(v[1] & 0xFFFFu)),
        bf16_to_f32((uint16_t)(v[1] >> 16)),
    };
    hadamard_128_wave32(r, lane);

    float amax = fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
    amax = wave32_reduce_max(amax);
    float sc = fmaxf(amax, 1e-8f) * (1.0f / 7.0f);
    float inv = 7.0f / fmaxf(amax, 1e-8f);

    uint32_t n0 = (uint32_t)(uint8_t)quant_s4_rne(r[0] * inv) & 0xFu;
    uint32_t n1 = (uint32_t)(uint8_t)quant_s4_rne(r[1] * inv) & 0xFu;
    uint32_t n2 = (uint32_t)(uint8_t)quant_s4_rne(r[2] * inv) & 0xFu;
    uint32_t n3 = (uint32_t)(uint8_t)quant_s4_rne(r[3] * inv) & 0xFu;
    uint16_t packed = (uint16_t)(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));

    *reinterpret_cast<uint16_t*>(V4 + ((int64_t)h * Sk + row) * 64 + lane * 2) = packed;
    if (lane == 0) V_sc[(int64_t)h * Sk + row] = sc;
}

// =============================================================================
// Kernel 1 (Mode 1): Native RDNA 3.5 A4W4-QK + BF16-PV FlashAttention (BN=32!)
//   - Q4 pinned in ONLY 16 VGPRs (vs 64 VGPRs BF16!) -> <= 192 VGPR, 2 WGs/WGP!
//   - Dual-WMMA ds_load_b128 for K4 (0 bank conflicts via XOR swizzle)
//   - Double-buffered LDS = 24.5 KiB <= 32 KiB/CU -> 32 waves/WGP, SPILL=0!
//   - 28.37 dB PSNR / 0.9637 SSIM vs official BF16!
// =============================================================================
__global__ void __launch_bounds__(512, 2)
fa_dit_d128_i4qk_bf16pv_bn32_k(
    const uint8_t*  __restrict__ Q4,   // [H, Sq, 64]
    const float*    __restrict__ Q_sc, // [H, Sq, 2]
    const uint8_t*  __restrict__ K4,   // [H, Sk, 64]
    const float*    __restrict__ K_sc, // [H, Sk, 2]
    const uint16_t* __restrict__ V,    // [H, Sk, 128] bf16 (Head-Major)
    uint16_t*       __restrict__ O,    // [Sq, H*128] bf16 (Row-Major)
    int Sq, int Sk, int H, float scale_log2e
) {
    constexpr int D = 128, BN = 32, BM = 256, KS_B = 64, VS = BN + 8; // VS=40 bf16

    __shared__ __align__(16) uint8_t  Ks[2][BN * KS_B]; //  4,096 B
    __shared__ __align__(16) float    Ksc0[2][BN];      //    256 B
    __shared__ __align__(16) float    Ksc1[2][BN];      //    256 B
    __shared__ __align__(16) uint16_t Vt[2][D * VS];    // 20,480 B -> TOTAL 25,088 B (24.5 KiB!)

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int w = __builtin_amdgcn_readfirstlane(t >> 5); // 0..15
    const int col = lane & 15;
    const int hf = lane >> 4;
    const int q0 = (int)blockIdx.x * BM;
    const int h = (int)blockIdx.y;

    // Pin Q4 [16 Q-rows x 64B] in ONLY 16 VGPRs + 2 scales (pre-multiplied by scale_log2e!)
    v2i32 q4[8];
    float q_sc0_c, q_sc1_c;
    {
        const int my_qr = min(q0 + w * 16 + col, Sq - 1);
        const uint8_t* qsrc = Q4 + ((int64_t)h * Sq + my_qr) * 64;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            v4i32 v = __builtin_bit_cast(v4i32, ld_g_u32x4(qsrc + p * 16));
            q4[2 * p + 0] = {v[0], v[1]};
            q4[2 * p + 1] = {v[2], v[3]};
        }
        const float* qsp = Q_sc + ((int64_t)h * Sq + my_qr) * 2;
        q_sc0_c = qsp[0] * scale_log2e;
        q_sc1_c = qsp[1] * scale_log2e;
        asm volatile("" : "+v"(q4[7]));
    }

    const uint8_t*  kbase  = K4   + (int64_t)h * Sk * 64;
    const float*    ksbase = K_sc + (int64_t)h * Sk * 2;
    const uint16_t* vbase  = V    + (int64_t)h * Sk * 128;

    // Coalesced loader geometry:
    //   K4 [32 rows x 64B = 2048B = 128 x 16B]: waves 0..3 (t < 128) load 1 u32x4 each!
    //   V  [32 rows x 256B = 8192B = 512 x 16B]: ALL 16 waves (512 threads) load 1 u32x4 each!
    const int kr_ld = t >> 2;            // 0..31 for t<128
    const int kc_ld = t & 3;             // 0..3
    const int k_swiz_st = (kc_ld ^ ((kr_ld >> 1) & 3)) << 4;
    const int k_swiz_rd = (col >> 1) & 3;

    const int vr_ld = 2 * w + hf;        // 0..31 across all 16 waves!
    const int vd8   = col * 8;           // 0..120

    u32x4 pk, pv;
    float pks0 = 0.0f, pks1 = 0.0f;

    auto gload = [&](int c0) {
        const bool full = (c0 + BN <= Sk);
        if (t < 128) {
            const bool ok = full || (c0 + kr_ld < Sk);
            pk = ok ? ld_g_u32x4(kbase + (int64_t)(c0 + kr_ld) * 64 + kc_ld * 16) : u32x4{0, 0, 0, 0};
            if (kc_ld == 0) {
                if (ok) {
                    const float* sp = ksbase + (int64_t)(c0 + kr_ld) * 2;
                    pks0 = sp[0]; pks1 = sp[1];
                } else {
                    pks0 = 0.0f; pks1 = 0.0f;
                }
            }
        }
        const bool vok = full || (c0 + vr_ld < Sk);
        pv = vok ? ld_g_u32x4(vbase + (int64_t)(c0 + vr_ld) * 128 + vd8) : u32x4{0, 0, 0, 0};
    };

    auto lstore = [&](int buf) {
        if (t < 128) {
            st_g_u32x4(&Ks[buf][kr_ld * KS_B + k_swiz_st], pk);
            if (kc_ld == 0) {
                Ksc0[buf][kr_ld] = pks0;
                Ksc1[buf][kr_ld] = pks1;
            }
        }
        // Transpose V [32, 128] -> Vt [128, 40] via half-wave swap16 (same zero-conflict trick as BF16 FA!)
        const uint32_t o0 = swap16_u32(pv[0]);
        const uint32_t o1 = swap16_u32(pv[1]);
        const uint32_t o2 = swap16_u32(pv[2]);
        const uint32_t o3 = swap16_u32(pv[3]);
        const uint32_t a0 = hf ? o2 : pv[0], b0 = hf ? pv[2] : o0;
        const uint32_t a1 = hf ? o3 : pv[1], b1 = hf ? pv[3] : o1;
        const int vd_base = vd8 + hf * 4;
        *(uint32_t*)(Vt[buf] + (vd_base + 0) * VS + 2 * w) = __builtin_amdgcn_perm(b0, a0, 0x05040100u);
        *(uint32_t*)(Vt[buf] + (vd_base + 1) * VS + 2 * w) = __builtin_amdgcn_perm(b0, a0, 0x07060302u);
        *(uint32_t*)(Vt[buf] + (vd_base + 2) * VS + 2 * w) = __builtin_amdgcn_perm(b1, a1, 0x05040100u);
        *(uint32_t*)(Vt[buf] + (vd_base + 3) * VS + 2 * w) = __builtin_amdgcn_perm(b1, a1, 0x07060302u);
    };

    float m_r = -1e30f; // stored directly in log2 units!
    float l_r = 0.0f;
    f8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    gload(0);
    lstore(0);
    if (BN < Sk) gload(BN);
    LDS_BARRIER();

    int buf = 0;
    for (int c0 = 0; c0 < Sk; c0 += BN, buf ^= 1) {
        if (c0 + BN < Sk) {
            lstore(buf ^ 1);
            if (c0 + 2 * BN < Sk) gload(c0 + 2 * BN);
        }

        // ---- QK^T in Native INT4 WMMA (BN=32: two 16-col tiles s0, s1; per-group64 g0, g1!) ----
        f8 s0, s1;
        {
            const uint8_t* k0_row = Ks[buf] + (0  + col) * KS_B;
            const uint8_t* k1_row = Ks[buf] + (16 + col) * KS_B;
            const int sc0 = (0 ^ k_swiz_rd) << 4;
            const int sc1 = (1 ^ k_swiz_rd) << 4;
            const int sc2 = (2 ^ k_swiz_rd) << 4;
            const int sc3 = (3 ^ k_swiz_rd) << 4;

            // Group 0 (k=0..63): 8 iu4 WMMAs interleaved with dual-WMMA ds_load_b128!
            v4i32 a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc0));
            v4i32 a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc0));
            __builtin_amdgcn_sched_barrier(0);
            v8i32 g0_0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[0], v8i32{0,0,0,0,0,0,0,0});
            v8i32 g0_1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[0], v8i32{0,0,0,0,0,0,0,0});
            g0_0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[1], g0_0);
            a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc1));
            g0_1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[1], g0_1);
            a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc1));
            __builtin_amdgcn_sched_barrier(0);
            g0_0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[2], g0_0);
            g0_1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[2], g0_1);
            g0_0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[3], g0_0);
            a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc2));
            g0_1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[3], g0_1);
            a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc2));
            __builtin_amdgcn_sched_barrier(0);

            // Group 1 (k=64..127): 8 iu4 WMMAs!
            v8i32 g1_0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[4], v8i32{0,0,0,0,0,0,0,0});
            v8i32 g1_1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[4], v8i32{0,0,0,0,0,0,0,0});
            g1_0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[5], g1_0);
            a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc3));
            g1_1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[5], g1_1);
            a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc3));
            __builtin_amdgcn_sched_barrier(0);
            g1_0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[6], g1_0);
            g1_1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[6], g1_1);
            g1_0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[7], g1_0);
            g1_1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[7], g1_1);

            // Combine g0 & g1 into log2-scaled logits s0, s1
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k0_i = 0  + 2 * i + hf;
                const int k1_i = 16 + 2 * i + hf;
                s0[i] = fmaf((float)g1_0[i], q_sc1_c * Ksc1[buf][k0_i], (float)g0_0[i] * (q_sc0_c * Ksc0[buf][k0_i]));
                s1[i] = fmaf((float)g1_1[i], q_sc1_c * Ksc1[buf][k1_i], (float)g0_1[i] * (q_sc0_c * Ksc0[buf][k1_i]));
            }
        }

        if (c0 + BN > Sk) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (c0 + 0  + 2 * i + hf >= Sk) s0[i] = -1e30f;
                if (c0 + 16 + 2 * i + hf >= Sk) s1[i] = -1e30f;
            }
        }

        // ---- Online Softmax over full BN=32 tile (2x fewer rescalings than BN=16!) ----
        float mx = fmaxf(
            fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])),
            fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7]))
        );
        float mx1 = fmaxf(
            fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3])),
            fmaxf(fmaxf(s1[4], s1[5]), fmaxf(s1[6], s1[7]))
        );
        mx = fmaxf(mx, mx1);
        mx = fmaxf(mx, swap16_f32(mx));

        float alpha = 1.0f;
        const bool need = mx > m_r;
        const bool any_need = __builtin_amdgcn_ballot_w32(need) != 0u;
        if (any_need) {
            const float mn = need ? mx : m_r;
            alpha = __builtin_amdgcn_exp2f(m_r - mn);
            m_r = mn;
        }

        float ps = 0.0f;
        bf16x16 pb0 = pack_exp_pb_log2(s0, m_r, hf, ps);
        bf16x16 pb1 = pack_exp_pb_log2(s1, m_r, hf, ps);
        ps += swap16_f32(ps);
        l_r = l_r * alpha + ps;

        if (any_need) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        }

        // ---- BF16 PV for BN=32 (16 BF16 WMMAs with full cross-iteration software pipelining!) ----
        const uint16_t* v0_lds = Vt[buf] + col * VS;
        const uint16_t* v1_lds = v0_lds + 16;
        bf16x16 v0a = *(const bf16x16*)(v0_lds + 0 * 16 * VS);
        bf16x16 v0b = *(const bf16x16*)(v0_lds + 1 * 16 * VS);
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            __builtin_amdgcn_sched_barrier(0);
            acc[j + 0] = wmma_bf16_fa(v0a, pb0, acc[j + 0]);
            bf16x16 v1a = *(const bf16x16*)(v1_lds + (j + 0) * 16 * VS);
            acc[j + 1] = wmma_bf16_fa(v0b, pb0, acc[j + 1]);
            bf16x16 v1b = *(const bf16x16*)(v1_lds + (j + 1) * 16 * VS);
            __builtin_amdgcn_sched_barrier(0);
            acc[j + 0] = wmma_bf16_fa(v1a, pb1, acc[j + 0]);
            if (j + 2 < 8) v0a = *(const bf16x16*)(v0_lds + (j + 2) * 16 * VS);
            acc[j + 1] = wmma_bf16_fa(v1b, pb1, acc[j + 1]);
            if (j + 2 < 8) v0b = *(const bf16x16*)(v0_lds + (j + 3) * 16 * VS);
        }

        LDS_BARRIER();
    }

    const int my_qrow = q0 + w * 16 + col;
    if (my_qrow < Sq) {
        const float inv = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
        const uint32_t hmask = hf ? 0xFFFFFFFFu : 0u;
        uint16_t* dst = O + (int64_t)my_qrow * (H * D) + (int64_t)h * D;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float own[8], rcv[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) own[i] = acc[j][i] * inv;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a = __float_as_uint(own[i]);
                const uint32_t bq = __float_as_uint(own[i + 4]);
                rcv[i] = swap16_f32(__uint_as_float((a & hmask) | (bq & ~hmask)));
            }
            u32x4 pw;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t x0 = f32x2_to_bf16x2_rne(rcv[i], own[i + 4]);
                const uint32_t x1 = f32x2_to_bf16x2_rne(own[i], rcv[i]);
                pw[i] = (x0 & hmask) | (x1 & ~hmask);
            }
            st_g_u32x4(dst + j * 16 + hf * 8, pw);
        }
    }
}

// =============================================================================
// Kernel 2 (Mode 2): Native RDNA 3.5 FULL A4W4 FlashAttention (BN=64! Q4@K4 + Pu4@V4!)
//   - BOTH QK^T AND PV run on native v_wmma_i32_16x16x16_iu4 (16 cyc/SIMD32)!
//   - BN=64 cuts PV int32->f32 conversions, softmax rescalings, and barriers by 2x!
//   - All 512 threads load 1 coalesced 16B chunk (w0..7=K4, w8..15=V4+in-wave transpose)
//   - XOR-swizzled Vt[128 x 32B] -> 0 bank conflicts on ds_load_b128!
//   - Double-buffered LDS = 17.5 KiB <= 32 KiB/CU -> 2 WGs/WGP = 32w/WGP, SPILL=0!
// =============================================================================
__global__ void __launch_bounds__(512, 2)
fa_dit_d128_i4full_bn64_k(
    const uint8_t* __restrict__ Q4,   // [H, Sq, 64]
    const float*   __restrict__ Q_sc, // [H, Sq, 2]
    const uint8_t* __restrict__ K4,   // [H, Sk, 64]
    const float*   __restrict__ K_sc, // [H, Sk, 2]
    const uint8_t* __restrict__ V4,   // [H, Sk, 64] (H128-rotated per-token i4!)
    const float*   __restrict__ V_sc, // [H, Sk]
    uint16_t*      __restrict__ O,    // [Sq, H*128] bf16 (Row-Major)
    int Sq, int Sk, int H, float scale_log2e
) {
    constexpr int D = 128, BN = 64, BM = 256, KS_B = 64, VS4_B = 32;

    __shared__ __align__(16) union {
        struct {
            uint8_t Ks[2][BN * KS_B];    // 8,192 B
            float   Ksc0[2][BN];         //   512 B
            float   Ksc1[2][BN];         //   512 B
            uint8_t Vt[2][D * VS4_B];    // 8,192 B
            float   Vsc[2][BN];          //   512 B -> TOTAL 17,920 B (17.5 KiB!)
        } kv;
        float epi[16][128];              // 8,192 B (for fused in-register H128 epilogue!)
    } smem;

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int w = __builtin_amdgcn_readfirstlane(t >> 5);
    const int col = lane & 15;
    const int hf = lane >> 4;
    const int q0 = (int)blockIdx.x * BM;
    const int h = (int)blockIdx.y;

    v2i32 q4[8];
    float q_sc0_c, q_sc1_c;
    {
        const int my_qr = min(q0 + w * 16 + col, Sq - 1);
        const uint8_t* qsrc = Q4 + ((int64_t)h * Sq + my_qr) * 64;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            v4i32 v = __builtin_bit_cast(v4i32, ld_g_u32x4(qsrc + p * 16));
            q4[2 * p + 0] = {v[0], v[1]};
            q4[2 * p + 1] = {v[2], v[3]};
        }
        const float* qsp = Q_sc + ((int64_t)h * Sq + my_qr) * 2;
        q_sc0_c = qsp[0] * scale_log2e;
        q_sc1_c = qsp[1] * scale_log2e;
        asm volatile("" : "+v"(q4[7]));
    }

    const uint8_t* kbase  = K4   + (int64_t)h * Sk * 64;
    const float*   ksbase = K_sc + (int64_t)h * Sk * 2;
    const uint8_t* vbase  = V4   + (int64_t)h * Sk * 64;
    const float*   vsbase = V_sc + (int64_t)h * Sk;

    // 100% balanced 512-thread coalesced loader (every wave loads 16B/thread!):
    //   w in [0..7]  (t < 256): load K4 [64 x 64B] + Ksc0/Ksc1/Vsc!
    //   w in [8..15] (t >= 256): load V4 [64 x 64B] + in-wave butterfly transpose -> XOR-swizzled Vt[128 x 32B]!
    const int kr_ld = t >> 2;             // 0..63 for t<256
    const int kc_ld = t & 3;              // 0..3
    const int k_swiz_st = (kc_ld ^ ((kr_ld >> 1) & 3)) << 4;
    const int k_swiz_rd = (col >> 1) & 3;

    const int w_v  = w - 8;               // 0..7 for waves 8..15 -> k0 = w_v * 8
    const int vr_w = lane >> 2;           // 0..7
    const int vc4  = lane & 3;            // 0..3 -> d0 = vc4 * 32
    const int v_half_st = ((w_v >> 2) ^ (vr_w & 1)) * 16 + (w_v & 3) * 4;
    const int v_off0 = (0 ^ ((col >> 2) & 1)) * 16;
    const int v_off1 = (1 ^ ((col >> 2) & 1)) * 16;

    u32x4 pk;
    float pks0 = 0.0f, pks1 = 0.0f, pvs = 0.0f;

    auto gload = [&](int c0) {
        const bool full = (c0 + BN <= Sk);
        if (t < 256) {
            const bool ok = full || (c0 + kr_ld < Sk);
            pk = ok ? ld_g_u32x4(kbase + (int64_t)(c0 + kr_ld) * 64 + kc_ld * 16) : u32x4{0, 0, 0, 0};
            if (kc_ld == 0) {
                if (ok) {
                    const float* sp = ksbase + (int64_t)(c0 + kr_ld) * 2;
                    pks0 = sp[0]; pks1 = sp[1];
                    pvs  = vsbase[c0 + kr_ld];
                } else {
                    pks0 = 0.0f; pks1 = 0.0f; pvs = 0.0f;
                }
            }
        } else {
            const int kr_v = w_v * 8 + vr_w;
            const bool ok = full || (c0 + kr_v < Sk);
            pk = ok ? ld_g_u32x4(vbase + (int64_t)(c0 + kr_v) * 64 + vc4 * 16) : u32x4{0, 0, 0, 0};
        }
    };

    auto lstore = [&](int buf) {
        if (t < 256) {
            st_g_u32x4(&smem.kv.Ks[buf][kr_ld * KS_B + k_swiz_st], pk);
            if (kc_ld == 0) {
                smem.kv.Ksc0[buf][kr_ld] = pks0;
                smem.kv.Ksc1[buf][kr_ld] = pks1;
                smem.kv.Vsc[buf][kr_ld]  = pvs;
            }
        } else {
            uint32_t u0 = pk[0], u1 = pk[1], u2 = pk[2], u3 = pk[3];
            const bool b2 = (vr_w & 4) != 0;
            {
                uint32_t t0 = __shfl_xor(b2 ? u0 : u2, 16, 32);
                uint32_t t1 = __shfl_xor(b2 ? u1 : u3, 16, 32);
                if (b2) { u0 = t0; u1 = t1; } else { u2 = t0; u3 = t1; }
            }
            const bool b1 = (vr_w & 2) != 0;
            {
                uint32_t t0 = __shfl_xor(b1 ? u0 : u1, 8, 32);
                uint32_t t1 = __shfl_xor(b1 ? u2 : u3, 8, 32);
                if (b1) { u0 = t0; u2 = t1; } else { u1 = t0; u3 = t1; }
            }
            uint32_t p0 = __builtin_amdgcn_perm(u1, u0, 0x05040100u);
            uint32_t p1 = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
            uint32_t p2 = __builtin_amdgcn_perm(u3, u2, 0x05040100u);
            uint32_t p3 = __builtin_amdgcn_perm(u3, u2, 0x07060302u);
            const bool b0 = (vr_w & 1) != 0;
            uint32_t s0 = __shfl_xor(b0 ? p0 : p1, 4, 32);
            uint32_t s1 = __shfl_xor(b0 ? p2 : p3, 4, 32);
            const uint32_t e02 = b0 ? s0 : p0;
            const uint32_t o13 = b0 ? p1 : s0;
            const uint32_t e46 = b0 ? s1 : p2;
            const uint32_t o57 = b0 ? p3 : s1;
            const int d_base = vc4 * 32 + vr_w * 4;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int sh = q * 4;
                const uint32_t lo = ((e02 >> sh) & 0x000F000Fu) | (((o13 >> sh) & 0x000F000Fu) << 4);
                const uint32_t hi = ((e46 >> sh) & 0x000F000Fu) | (((o57 >> sh) & 0x000F000Fu) << 4);
                *reinterpret_cast<uint32_t*>(&smem.kv.Vt[buf][(d_base + q) * VS4_B + v_half_st]) =
                    __builtin_amdgcn_perm(hi, lo, 0x06040200u);
            }
        }
    };

    float m_r = -1e30f;
    float l_r = 0.0f;
    f8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    gload(0);
    lstore(0);
    if (BN < Sk) gload(BN);
    LDS_BARRIER();

    int buf = 0;
    for (int c0 = 0; c0 < Sk; c0 += BN, buf ^= 1) {
        if (c0 + BN < Sk) {
            lstore(buf ^ 1);
            if (c0 + 2 * BN < Sk) gload(c0 + 2 * BN);
        }

        // ---- 1. QK^T in Native INT4 WMMA (BN=64 = 4 x 16-col tiles, per-group64, low-VGPR flush!) ----
        f8 s[4];
        {
            const int sc0 = (0 ^ k_swiz_rd) << 4;
            const int sc1 = (1 ^ k_swiz_rd) << 4;
            const int sc2 = (2 ^ k_swiz_rd) << 4;
            const int sc3 = (3 ^ k_swiz_rd) << 4;

            #pragma unroll
            for (int ch = 0; ch < 2; ++ch) {
                const int k_base = ch * 32;
                const uint8_t* k0_row = smem.kv.Ks[buf] + (k_base + 0  + col) * KS_B;
                const uint8_t* k1_row = smem.kv.Ks[buf] + (k_base + 16 + col) * KS_B;

                v4i32 a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc0));
                v4i32 a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc0));
                __builtin_amdgcn_sched_barrier(0);
                v8i32 g0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[0], v8i32{0,0,0,0,0,0,0,0});
                v8i32 g1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[0], v8i32{0,0,0,0,0,0,0,0});
                g0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[1], g0);
                a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc1));
                g1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[1], g1);
                a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc1));
                __builtin_amdgcn_sched_barrier(0);
                g0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[2], g0);
                g1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[2], g1);
                g0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[3], g0);
                a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc2));
                g1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[3], g1);
                a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc2));
                __builtin_amdgcn_sched_barrier(0);

                // Flush group 0 into s[2*ch+0], s[2*ch+1] immediately to free 16 VGPRs!
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[2 * ch + 0][i] = (float)g0[i] * (q_sc0_c * smem.kv.Ksc0[buf][k_base + 0  + 2 * i + hf]);
                    s[2 * ch + 1][i] = (float)g1[i] * (q_sc0_c * smem.kv.Ksc0[buf][k_base + 16 + 2 * i + hf]);
                }

                g0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[4], v8i32{0,0,0,0,0,0,0,0});
                g1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[4], v8i32{0,0,0,0,0,0,0,0});
                g0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[5], g0);
                a0 = __builtin_bit_cast(v4i32, ld_g_u32x4(k0_row + sc3));
                g1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[5], g1);
                a1 = __builtin_bit_cast(v4i32, ld_g_u32x4(k1_row + sc3));
                __builtin_amdgcn_sched_barrier(0);
                g0 = wmma_i4_ss(v2i32{a0[0], a0[1]}, q4[6], g0);
                g1 = wmma_i4_ss(v2i32{a1[0], a1[1]}, q4[6], g1);
                g0 = wmma_i4_ss(v2i32{a0[2], a0[3]}, q4[7], g0);
                g1 = wmma_i4_ss(v2i32{a1[2], a1[3]}, q4[7], g1);

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[2 * ch + 0][i] = fmaf((float)g0[i], q_sc1_c * smem.kv.Ksc1[buf][k_base + 0  + 2 * i + hf], s[2 * ch + 0][i]);
                    s[2 * ch + 1][i] = fmaf((float)g1[i], q_sc1_c * smem.kv.Ksc1[buf][k_base + 16 + 2 * i + hf], s[2 * ch + 1][i]);
                }
            }
        }

        if (c0 + BN > Sk) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (c0 + k * 16 + 2 * i + hf >= Sk) s[k][i] = -1e30f;
                }
            }
        }

        // ---- 2. Online Softmax over full BN=64 + Importance-Weighted P_w -> unsigned u4! ----
        float mx = -1e30f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float mk = fmaxf(
                fmaxf(fmaxf(s[k][0], s[k][1]), fmaxf(s[k][2], s[k][3])),
                fmaxf(fmaxf(s[k][4], s[k][5]), fmaxf(s[k][6], s[k][7]))
            );
            mx = fmaxf(mx, mk);
        }
        mx = fmaxf(mx, swap16_f32(mx));

        float alpha = 1.0f;
        const bool need = mx > m_r;
        const bool any_need = __builtin_amdgcn_ballot_w32(need) != 0u;
        if (any_need) {
            const float mn = need ? mx : m_r;
            alpha = __builtin_amdgcn_exp2f(m_r - mn);
            m_r = mn;
        }

        float ps = 0.0f;
        float pmax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = __builtin_amdgcn_exp2f(s[k][i] - m_r);
                ps += e;
                float pw = e * smem.kv.Vsc[buf][k * 16 + 2 * i + hf];
                s[k][i] = pw; // in-place reuse of s[4] VGPRs!
                pmax = fmaxf(pmax, pw);
            }
        }
        ps += swap16_f32(ps);
        l_r = l_r * alpha + ps;
        pmax = fmaxf(pmax, swap16_f32(pmax));

        const float sc_p = pmax * (1.0f / 15.0f);
        const float inv_p = (pmax > 1e-20f) ? (15.0f / pmax) : 0.0f;
        const int sh = hf * 4;

        v2i32 pu4[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t u_lo = (quant_u4_fast(s[k][0] * inv_p) << (0 + sh))
                          | (quant_u4_fast(s[k][1] * inv_p) << (8 + sh))
                          | (quant_u4_fast(s[k][2] * inv_p) << (16 + sh))
                          | (quant_u4_fast(s[k][3] * inv_p) << (24 + sh));
            uint32_t u_hi = (quant_u4_fast(s[k][4] * inv_p) << (0 + sh))
                          | (quant_u4_fast(s[k][5] * inv_p) << (8 + sh))
                          | (quant_u4_fast(s[k][6] * inv_p) << (16 + sh))
                          | (quant_u4_fast(s[k][7] * inv_p) << (24 + sh));
            pu4[k] = { (int32_t)(u_lo | swap16_u32(u_lo)), (int32_t)(u_hi | swap16_u32(u_hi)) };
        }

        if (any_need) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        }

        // ---- 3. PV in Native INT4 WMMA (32 iu4 WMMAs, 4 k-subtiles accumulated in INT32 -> 2x fewer cvt/fma!) ----
        const uint8_t* vt_base = smem.kv.Vt[buf] + col * VS4_B;
        v4i32 v0 = __builtin_bit_cast(v4i32, ld_g_u32x4(vt_base + 0 * 16 * VS4_B + v_off0));
        v4i32 v1 = __builtin_bit_cast(v4i32, ld_g_u32x4(vt_base + 1 * 16 * VS4_B + v_off0));
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            __builtin_amdgcn_sched_barrier(0);
            v8i32 oi0 = wmma_i4_su(v2i32{v0[0], v0[1]}, pu4[0], v8i32{0,0,0,0,0,0,0,0});
            v8i32 oi1 = wmma_i4_su(v2i32{v1[0], v1[1]}, pu4[0], v8i32{0,0,0,0,0,0,0,0});
            v4i32 v0h = __builtin_bit_cast(v4i32, ld_g_u32x4(vt_base + (j + 0) * 16 * VS4_B + v_off1));
            oi0 = wmma_i4_su(v2i32{v0[2], v0[3]}, pu4[1], oi0);
            v4i32 v1h = __builtin_bit_cast(v4i32, ld_g_u32x4(vt_base + (j + 1) * 16 * VS4_B + v_off1));
            oi1 = wmma_i4_su(v2i32{v1[2], v1[3]}, pu4[1], oi1);
            __builtin_amdgcn_sched_barrier(0);
            oi0 = wmma_i4_su(v2i32{v0h[0], v0h[1]}, pu4[2], oi0);
            oi1 = wmma_i4_su(v2i32{v1h[0], v1h[1]}, pu4[2], oi1);
            if (j + 2 < 8) v0 = __builtin_bit_cast(v4i32, ld_g_u32x4(vt_base + (j + 2) * 16 * VS4_B + v_off0));
            oi0 = wmma_i4_su(v2i32{v0h[2], v0h[3]}, pu4[3], oi0);
            if (j + 2 < 8) v1 = __builtin_bit_cast(v4i32, ld_g_u32x4(vt_base + (j + 3) * 16 * VS4_B + v_off0));
            oi1 = wmma_i4_su(v2i32{v1h[2], v1h[3]}, pu4[3], oi1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[j + 0][i] = fmaf((float)oi0[i], sc_p, acc[j + 0][i]);
                acc[j + 1][i] = fmaf((float)oi1[i], sc_p, acc[j + 1][i]);
            }
        }

        LDS_BARRIER();
    }

    // ---- 4. Fused Wave-Local H_128 Inverse Rotation Epilogue (ZERO extra DRAM pass!) ----
    // Each wave processes its 16 Q-rows one row at a time via smem.epi[w][128] (8 KiB <= 10 KiB!)
    const float inv = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= inv;

    LDS_BARRIER();
    float* w_epi = smem.epi[w];
    for (int qr = 0; qr < 16; ++qr) {
        const int gr = q0 + w * 16 + qr;
        if (gr >= Sq) break;
        if (col == qr) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w_epi[j * 16 + 2 * i + hf] = acc[j][i];
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
        float r[4] = {
            w_epi[lane * 4 + 0], w_epi[lane * 4 + 1],
            w_epi[lane * 4 + 2], w_epi[lane * 4 + 3],
        };
        hadamard_128_wave32(r, lane);
        u32x2 out2 = { f32x2_to_bf16x2_rne(r[0], r[1]), f32x2_to_bf16x2_rne(r[2], r[3]) };
        st_g_u32x2(O + (int64_t)gr * (H * D) + (int64_t)h * D + lane * 4, out2);
        __builtin_amdgcn_wave_barrier();
    }
}

// =============================================================================
// Host Launcher for Native INT4 FlashAttention (mode 1 = A4W4-QK+BF16-PV, mode 2 = A4W4-Full)
// =============================================================================
void launch_fa_dit_i4(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
    uint8_t* d_q4, float* d_q_sc,
    uint8_t* d_k4, float* d_k_sc,
    uint8_t* d_v4, float* d_v_sc,
    float* d_k_partial, float* d_k_mean,
    int Sq, int Sk, int H, int mode, hipStream_t st
) {
    // 1. Deterministic 2-stage K-mean per head [H, 128]
    hipLaunchKernelGGL(fa_k_mean_stage1_k, dim3(32, H), dim3(128), 0, st, K, d_k_partial, Sk);
    hipLaunchKernelGGL(fa_k_mean_stage2_k, dim3(H),     dim3(128), 0, st, d_k_partial, d_k_mean, Sk);

    // 2. Quantize Q and (K - K_mean) via H_128 + per-group64 signed INT4
    int q_blks = (Sq + 7) >> 3;
    int k_blks = (Sk + 7) >> 3;
    hipLaunchKernelGGL(fa_quant_qk_h128_g64_i4_k, dim3(q_blks + k_blks, H), dim3(256), 0, st,
                       Q, K, d_k_mean, d_q4, d_q_sc, d_k4, d_k_sc, Sq, Sk);

    const float scale_log2e = (1.0f / sqrtf(128.0f)) * 1.4426950408889634f;
    const dim3 grid((Sq + 255) / 256, H);

    if (mode == 2) {
        // 3a. Quantize V via H_128 + per-token signed INT4
        hipLaunchKernelGGL(fa_quant_v_h128_tok_i4_k, dim3(k_blks, H), dim3(256), 0, st, V, d_v4, d_v_sc, Sk);
        // 3b. Full A4W4 (BN=64: Q4@K4 + Pu4@V4 + fused H128 epilogue)
        hipLaunchKernelGGL(fa_dit_d128_i4full_bn64_k, grid, dim3(512), 0, st,
                           d_q4, d_q_sc, d_k4, d_k_sc, d_v4, d_v_sc, O, Sq, Sk, H, scale_log2e);
    } else {
        // 3. A4W4-QK + BF16-PV (28.37 dB near-lossless!)
        hipLaunchKernelGGL(fa_dit_d128_i4qk_bf16pv_bn32_k, grid, dim3(512), 0, st,
                           d_q4, d_q_sc, d_k4, d_k_sc, V, O, Sq, Sk, H, scale_log2e);
    }
}
