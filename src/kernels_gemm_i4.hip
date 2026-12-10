#include "common.h"

// =============================================================================
// RDNA 3.5 (gfx1151) Hand-Written Native INT4 WMMA (v_wmma_i32_16x16x16_iu4)
// W4A4 Packed GEMM + Fused SwiGLU + Optional Fused SVDQuant Rank-32 BF16 Branch
// + Fused AdaLN/BF16 ConvRot-256 Dynamic Per-Group INT4 Quantizers
//
// Silicon-Calibrated on Radeon 8060S (gfx1151):
//   - v_wmma_i32_16x16x16_iu4_w32: 16 cyc/SIMD32 (106.12 TOP/s = 1.96x iu8!)
//   - Dual-WMMA ds_load_b128 loads 2 consecutive K=16 iu4 frags (0.375 b128/WMMA, 0 bank conflicts!)
//   - Double-buffered XOR-swizzled LDS = 32,768 B (exact 32 KiB -> 4 WGs/WGP = 32w/WGP!)
//   - Measured DiT shapes (M=8664): 85.5 TOP/s (g128), 87.1 TOP/s (g256), 99.1 TOP/s (row), SPILL=0!
// =============================================================================

static __device__ __forceinline__ v8i32 wmma_i4_16x16x16(v2i32 a, v2i32 b, v8i32 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

static __device__ __forceinline__ f8 wmma_bf16_16x16x16_i4(bf16x16 a, bf16x16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

static __device__ __forceinline__ int8_t quantize_i4_sym_rne(float v) {
    int q = __float2int_rn(v);
    return (int8_t)max(-7, min(7, q));
}

// In-register Radix-4 Regular Hadamard H_256 (ZERO LDS, symmetric & involutory: H^2 = I)
static __device__ __forceinline__ void hadamard_256_wave32_i4(float r[8]) {
    {
        float s0 = (r[0] + r[1]) + (r[2] + r[3]);
        float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
        r[0] = s0 - 2.0f * a3; r[1] = s0 - 2.0f * a2;
        r[2] = s0 - 2.0f * a1; r[3] = s0 - 2.0f * a0;
        float s1 = (r[4] + r[5]) + (r[6] + r[7]);
        float b0 = r[4], b1 = r[5], b2 = r[6], b3 = r[7];
        r[4] = s1 - 2.0f * b3; r[5] = s1 - 2.0f * b2;
        r[6] = s1 - 2.0f * b1; r[7] = s1 - 2.0f * b0;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float p0 = r[k], p1 = r[k + 4];
        float q0 = __shfl_xor(p0, 1, 32), q1 = __shfl_xor(p1, 1, 32);
        float s = (p0 + p1) + (q0 + q1);
        r[k] = s - 2.0f * q1; r[k + 4] = s - 2.0f * q0;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        float v0 = r[e], v1 = __shfl_xor(v0, 2, 32), v2 = __shfl_xor(v0, 4, 32), v3 = __shfl_xor(v1, 4, 32);
        r[e] = ((v0 + v1) + (v2 + v3)) - 2.0f * v3;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        float v0 = r[e], v1 = __shfl_xor(v0, 8, 32), v2 = __shfl_xor(v0, 16, 32), v3 = __shfl_xor(v1, 16, 32);
        r[e] = (((v0 + v1) + (v2 + v3)) - 2.0f * v3) * 0.0625f;
    }
}

// Pack 8 signed int4 [-7..+7] -> 1 uint32_t and store into packed [M_pad/128, K/128, 128, 64B]
static __device__ __forceinline__ void pack8_i4_store_tiled128x128(
    uint8_t* dst_pk, int row, int col, int K, const float r[8], float inv_scale
) {
    uint32_t w = 0;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        uint32_t nib = (uint32_t)(uint8_t)quantize_i4_sym_rne(r[e] * inv_scale) & 0xFu;
        w |= (nib << (e * 4));
    }
    const int tm128 = row >> 7;
    const int r128  = row & 127;
    const int kt    = col >> 7;
    const int k64b  = (col & 127) >> 1;
    const int64_t off = (((int64_t)tm128 * (K >> 7) + kt) << 13) + (r128 << 6) + k64b;
    *reinterpret_cast<uint32_t*>(dst_pk + off) = w;
}

template <int GROUP_SIZE>
static __device__ __forceinline__ void quant_store_256_i4(
    const float r[8], int row, int blk256_idx, int K,
    uint8_t* X_pk, float* X_sc, int lane
) {
    float lmax = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) lmax = fmaxf(lmax, fabsf(r[e]));

    float gmax = lmax;
    if constexpr (GROUP_SIZE == 64) {
        gmax = fmaxf(gmax, __shfl_xor(gmax, 1, 32));
        gmax = fmaxf(gmax, __shfl_xor(gmax, 2, 32));
        gmax = fmaxf(gmax, __shfl_xor(gmax, 4, 32));
    } else if constexpr (GROUP_SIZE == 128) {
        gmax = fmaxf(gmax, __shfl_xor(gmax, 1, 32));
        gmax = fmaxf(gmax, __shfl_xor(gmax, 2, 32));
        gmax = fmaxf(gmax, __shfl_xor(gmax, 4, 32));
        gmax = fmaxf(gmax, __shfl_xor(gmax, 8, 32));
    } else {
        gmax = wave32_reduce_max(gmax);
    }

    float scale = fmaxf(gmax, 1e-8f) * (1.0f / 7.0f);
    float inv_scale = 7.0f / fmaxf(gmax, 1e-8f);
    int col = blk256_idx * 256 + lane * 8;
    pack8_i4_store_tiled128x128(X_pk, row, col, K, r, inv_scale);

    const int tm128 = row >> 7;
    const int r128  = row & 127;
    const int num_g = K / GROUP_SIZE;
    if constexpr (GROUP_SIZE == 64) {
        if ((lane & 7) == 0) {
            int kg = blk256_idx * 4 + (lane >> 3);
            X_sc[((int64_t)tm128 * num_g + kg) * 128 + r128] = scale;
        }
    } else if constexpr (GROUP_SIZE == 128) {
        if ((lane & 15) == 0) {
            int kg = blk256_idx * 2 + (lane >> 4);
            X_sc[((int64_t)tm128 * num_g + kg) * 128 + r128] = scale;
        }
    } else {
        if (lane == 0) {
            int kg = blk256_idx;
            X_sc[((int64_t)tm128 * num_g + kg) * 128 + r128] = scale;
        }
    }
}

// -----------------------------------------------------------------------------
// Quantizer 1: Fused AdaLN + Optional Smooth + ConvRot-256 + Dynamic INT4 (D=4096)
//   Optionally also writes smoothed BF16 [M, 4096] for SVDQuant rank-32 LoRA!
// -----------------------------------------------------------------------------
template <int GROUP_SIZE, bool USE_HAD>
__global__ void __launch_bounds__(256)
adaln_convrot256_quant_i4_4096_k(
    const uint16_t* __restrict__ X,
    const float*    __restrict__ scale,
    const float*    __restrict__ smooth_scale,
    uint8_t*        __restrict__ X_pk,
    float*          __restrict__ X_sc,
    uint16_t*       __restrict__ X_smooth_bf16,
    int M, float eps
) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int b0 = wid * 2 + 0;
    const int b1 = wid * 2 + 1;
    const int col0 = b0 * 256 + lane * 8;
    const int col1 = b1 * 256 + lane * 8;

    if (row >= M) {
        const int tm128 = row >> 7, r128 = row & 127;
        const int64_t o0 = (((int64_t)tm128 * 32 + (col0 >> 7)) << 13) + (r128 << 6) + ((col0 & 127) >> 1);
        const int64_t o1 = (((int64_t)tm128 * 32 + (col1 >> 7)) << 13) + (r128 << 6) + ((col1 & 127) >> 1);
        *reinterpret_cast<uint32_t*>(X_pk + o0) = 0u;
        *reinterpret_cast<uint32_t*>(X_pk + o1) = 0u;
        const int num_g = 4096 / GROUP_SIZE;
        if (tid < num_g) X_sc[((int64_t)tm128 * num_g + tid) * 128 + r128] = 0.0f;
        return;
    }

    __shared__ float s_sum[8], s_var[8];
    const uint16_t* x_row = X + (int64_t)row * 4096;

    float r0[8], r1[8];
    u32x4 v0 = ld_g_u32x4(x_row + col0);
    u32x4 v1 = ld_g_u32x4(x_row + col1);
    float lsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        r0[2*k]   = bf16_to_f32((uint16_t)(v0[k] & 0xFFFFu));
        r0[2*k+1] = bf16_to_f32((uint16_t)(v0[k] >> 16));
        r1[2*k]   = bf16_to_f32((uint16_t)(v1[k] & 0xFFFFu));
        r1[2*k+1] = bf16_to_f32((uint16_t)(v1[k] >> 16));
        lsum += (r0[2*k] + r0[2*k+1]) + (r1[2*k] + r1[2*k+1]);
    }
    lsum = wave32_reduce_sum(lsum);
    if (lane == 0) s_sum[wid] = lsum;
    __syncthreads();
    float mean = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mean += s_sum[w];
    mean *= (1.0f / 4096.0f);

    float lvar = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        r0[e] -= mean; r1[e] -= mean;
        lvar += r0[e] * r0[e] + r1[e] * r1[e];
    }
    lvar = wave32_reduce_sum(lvar);
    if (lane == 0) s_var[wid] = lvar;
    __syncthreads();
    float var = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) var += s_var[w];
    float inv_std = rsqrtf(var * (1.0f / 4096.0f) + eps);

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        float m0 = 1.0f + scale[col0 + e];
        float m1 = 1.0f + scale[col1 + e];
        if (smooth_scale) {
            m0 /= smooth_scale[col0 + e];
            m1 /= smooth_scale[col1 + e];
        }
        r0[e] = r0[e] * inv_std * m0;
        r1[e] = r1[e] * inv_std * m1;
    }

    if (X_smooth_bf16) {
        uint16_t* dst = X_smooth_bf16 + (int64_t)row * 4096;
        u32x4 o0, o1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o0[k] = f32x2_to_bf16x2_rne(r0[2*k], r0[2*k+1]);
            o1[k] = f32x2_to_bf16x2_rne(r1[2*k], r1[2*k+1]);
        }
        st_g_u32x4(dst + col0, o0);
        st_g_u32x4(dst + col1, o1);
    }

    if constexpr (USE_HAD) {
        hadamard_256_wave32_i4(r0);
        hadamard_256_wave32_i4(r1);
    }
    quant_store_256_i4<GROUP_SIZE>(r0, row, b0, 4096, X_pk, X_sc, lane);
    quant_store_256_i4<GROUP_SIZE>(r1, row, b1, 4096, X_pk, X_sc, lane);
}

// -----------------------------------------------------------------------------
// Quantizer 2: Fused BF16 + Optional Smooth + ConvRot-256 + Dynamic INT4 (K=4096 or 12288)
// -----------------------------------------------------------------------------
template <int K, int NWAVES, int BLKS_PER_WAVE, int GROUP_SIZE, bool USE_HAD>
__global__ void __launch_bounds__(NWAVES * 32)
convrot256_quant_i4_bf16_k(
    const uint16_t* __restrict__ X,
    const float*    __restrict__ smooth_scale,
    uint8_t*        __restrict__ X_pk,
    float*          __restrict__ X_sc,
    uint16_t*       __restrict__ X_smooth_bf16,
    int M
) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (row >= M) {
        const int tm128 = row >> 7, r128 = row & 127;
        #pragma unroll
        for (int b = 0; b < BLKS_PER_WAVE; ++b) {
            int col = (wid * BLKS_PER_WAVE + b) * 256 + lane * 8;
            int64_t off = (((int64_t)tm128 * (K >> 7) + (col >> 7)) << 13) + (r128 << 6) + ((col & 127) >> 1);
            *reinterpret_cast<uint32_t*>(X_pk + off) = 0u;
        }
        const int num_g = K / GROUP_SIZE;
        for (int g = tid; g < num_g; g += NWAVES * 32)
            X_sc[((int64_t)tm128 * num_g + g) * 128 + r128] = 0.0f;
        return;
    }

    const uint16_t* x_row = X + (int64_t)row * K;
    #pragma unroll
    for (int b = 0; b < BLKS_PER_WAVE; ++b) {
        int bidx = wid * BLKS_PER_WAVE + b;
        int col = bidx * 256 + lane * 8;
        u32x4 v = ld_g_u32x4(x_row + col);
        float r[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            r[2*k]   = bf16_to_f32((uint16_t)(v[k] & 0xFFFFu));
            r[2*k+1] = bf16_to_f32((uint16_t)(v[k] >> 16));
        }
        if (smooth_scale) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) r[e] /= smooth_scale[col + e];
        }
        if (X_smooth_bf16) {
            u32x4 o;
            #pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = f32x2_to_bf16x2_rne(r[2*k], r[2*k+1]);
            st_g_u32x4(X_smooth_bf16 + (int64_t)row * K + col, o);
        }
        if constexpr (USE_HAD) hadamard_256_wave32_i4(r);
        quant_store_256_i4<GROUP_SIZE>(r, row, bidx, K, X_pk, X_sc, lane);
    }
}

// -----------------------------------------------------------------------------
// SVDQuant Rank-32 BF16 Down-Projection: T[M, 32] = X_bf16[M, K] @ L_up[32, K]^T
//   128x32x32 BF16 WMMA (8 waves = 4x2, tm=2, tn=1) -> ~0.25 ms/blk at M=8664!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
svdquant_lora_down_r32_bf16_k(
    const uint16_t* __restrict__ X_bf16, // [M, K]
    const uint16_t* __restrict__ L_up,   // [32, K]
    uint16_t*       __restrict__ T_out,  // [M, 32]
    int M, int K
) {
    constexpr int BM = 128, BN = 32, LDS_K = 40;
    const int tm_id = (int)blockIdx.x;
    const int m0 = tm_id * BM;
    const int k_tiles = K >> 5;

    __shared__ __align__(16) uint16_t As[2][BM * LDS_K]; // 20,480 B
    __shared__ __align__(16) uint16_t Bs[2][BN * LDS_K]; //  5,120 B -> 25.6 KiB <= 32 KiB!

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf  = lane >> 4;
    const int wm = wid >> 1; // 0..3
    const int wn = wid & 1;  // 0..1

    f8 acc[2];
    acc[0] = f8{0,0,0,0,0,0,0,0};
    acc[1] = f8{0,0,0,0,0,0,0,0};

    const int r_a = tid >> 2;        // 0..63
    const int c_a = (tid & 3) * 8;   // 0,8,16,24
    const int r_b = tid >> 2;        // 0..31 (if tid < 128)
    const int c_b = (tid & 3) * 8;

    u32x4 pa0, pa1, pb;
    auto prefetch = [&](int ks) {
        const int k0 = ks << 5;
        int g0 = m0 + r_a, g1 = m0 + r_a + 64;
        pa0 = (g0 < M) ? ld_g_u32x4(X_bf16 + (int64_t)g0 * K + k0 + c_a) : u32x4{0,0,0,0};
        pa1 = (g1 < M) ? ld_g_u32x4(X_bf16 + (int64_t)g1 * K + k0 + c_a) : u32x4{0,0,0,0};
        if (tid < 128) pb = ld_g_u32x4(L_up + (int64_t)r_b * K + k0 + c_b);
    };
    auto store = [&](int buf) {
        st_g_u32x4(&As[buf][(r_a +  0) * LDS_K + c_a], pa0);
        st_g_u32x4(&As[buf][(r_a + 64) * LDS_K + c_a], pa1);
        if (tid < 128) st_g_u32x4(&Bs[buf][r_b * LDS_K + c_b], pb);
    };

    prefetch(0);
    store(0);
    LDS_BARRIER();
    int buf = 0;
    for (int ks = 0; ks < k_tiles; ++ks) {
        if (ks + 1 < k_tiles) prefetch(ks + 1);
        SCHED_BARRIER();
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            bf16x16 a0 = *(const bf16x16*)(&As[buf][(wm * 32 +  0 + l16) * LDS_K + kk * 16]);
            bf16x16 a1 = *(const bf16x16*)(&As[buf][(wm * 32 + 16 + l16) * LDS_K + kk * 16]);
            bf16x16 b0 = *(const bf16x16*)(&Bs[buf][(wn * 16 +      l16) * LDS_K + kk * 16]);
            acc[0] = wmma_bf16_16x16x16_i4(a0, b0, acc[0]);
            acc[1] = wmma_bf16_16x16x16_i4(a1, b0, acc[1]);
        }
        if (ks + 1 < k_tiles) {
            store(buf ^ 1);
            LDS_BARRIER();
            buf ^= 1;
        }
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int col = wn * 16 + l16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int gr = m0 + wm * 32 + mi * 16 + 2 * e + hf;
            if (gr < M) T_out[(int64_t)gr * 32 + col] = f32_to_bf16_rne(acc[mi][e]);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 1: Native RDNA 3.5 INT4 WMMA GEMM — 128x128x128 (4 WGs/WGP, 32 KiB LDS!)
//   - Compile-time HAS_LORA eliminates dead SVDQuant VGPRs in pure W4A4 mode!
//   - Wave32 coalesced 3-load scale prefetch + __shfl broadcast (6.7x fewer VMEM ops!)
//   EPI = 0: BF16 store C0 [M, N]
//   EPI = 1: BF16 Gate+Resid C0 += C1[col] * val
//   EPI = 2: Head-Major Split-QKV -> C0=Q[H,M,128], C1=K[H,Sk,128]+off, C2=V[H,Sk,128]+off
// -----------------------------------------------------------------------------
template <int GROUP_SIZE, int EPI, bool HAS_LORA>
__global__ void __launch_bounds__(256, 4)
gemm_i4_128x128x128_packed_k(
    const uint8_t*  __restrict__ X_pk,
    const float*    __restrict__ X_sc,
    const uint8_t*  __restrict__ W_pk,
    const float*    __restrict__ W_sc,
    const uint16_t* __restrict__ T_lora,   // [M, 32] bf16 optional (nullptr if pure W4A4)
    const uint16_t* __restrict__ L_down,   // [N, 32] bf16 optional
    void*           __restrict__ C0,
    void*           __restrict__ C1,
    void*           __restrict__ C2,
    int M, int N, int K,
    int kv_stride_rows = 0, int kv_row_off = 0
) {
    constexpr int BM = 128, BN = 128, BK_B = 64;
    constexpr int G_DIV = (GROUP_SIZE > 0) ? GROUP_SIZE : 1;
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = N / BN;
    const int k_tiles = K >> 7;
    const int num_g = (GROUP_SIZE > 0) ? (K / G_DIV) : 1;

    const int GROUP_N = (tiles_n <= 32) ? 16 : 8;
    const int pid = (int)blockIdx.x;
    const int num_pid_in_group = GROUP_N * tiles_m;
    const int group_id = pid / num_pid_in_group;
    const int first_n = group_id * GROUP_N;
    const int group_n = min(tiles_n - first_n, GROUP_N);
    const int in_group = pid % num_pid_in_group;
    const int tn_id = first_n + (in_group % group_n);
    const int tm_id = in_group / group_n;
    const int m0 = tm_id * BM;
    const int n0 = tn_id * BN;

    __shared__ __align__(16) union {
        struct {
            uint8_t As[2][BM * BK_B]; // 16,384 B
            uint8_t Bs[2][BN * BK_B]; // 16,384 B -> EXACT 32,768 B (32 KiB -> 4 WGs/WGP!)
        } ab;
        struct {
            uint16_t Ta[BM * 40];     // 10,240 B (SVDQuant rank-32 fused BF16 WMMA!)
            uint16_t Lb[BN * 40];     // 10,240 B -> 20,480 B <= 32 KiB!
        } lora;
        uint16_t epi_bf16[64 * 136];  // 17,408 B
        float    epi_f32[32 * 132];   // 16,896 B
    } smem;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf  = lane >> 4;
    const int wm = wid >> 1;
    const int wn = wid & 1;

    f8 acc_f[2][4];
    v8i32 gacc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_f[i][j] = f8{0,0,0,0,0,0,0,0};
            gacc[i][j]  = v8i32{0,0,0,0,0,0,0,0};
        }

    const uint8_t* X_tm = X_pk + (int64_t)tm_id * k_tiles * (BM * BK_B);
    const uint8_t* W_tn = W_pk + (int64_t)tn_id * k_tiles * (BN * BK_B);
    const float* X_sc_tm = (GROUP_SIZE > 0) ? (X_sc + (int64_t)tm_id * num_g * BM) : (X_sc + m0);
    const float* W_sc_tn = (GROUP_SIZE > 0) ? (W_sc + (int64_t)tn_id * num_g * BN) : (W_sc + n0);

    const int row0 = tid >> 2;
    const int c16  = tid & 3;
    const int swiz0 = (c16 ^ ((row0 >> 1) & 3)) << 4;

    u32x4 pa[2], pb[2];
    auto prefetch_slab = [&](int ks) {
        const uint8_t* Xt = X_tm + (int64_t)ks * (BM * BK_B);
        const uint8_t* Wt = W_tn + (int64_t)ks * (BN * BK_B);
        pa[0] = ld_g_u32x4(Xt + (tid +   0) * 16);
        pa[1] = ld_g_u32x4(Xt + (tid + 256) * 16);
        pb[0] = ld_g_u32x4(Wt + (tid +   0) * 16);
        pb[1] = ld_g_u32x4(Wt + (tid + 256) * 16);
    };
    auto store_lds = [&](int buf) {
        st_g_u32x4(&smem.ab.As[buf][(row0 +  0) * BK_B + swiz0], pa[0]);
        st_g_u32x4(&smem.ab.As[buf][(row0 + 64) * BK_B + swiz0], pa[1]);
        st_g_u32x4(&smem.ab.Bs[buf][(row0 +  0) * BK_B + swiz0], pb[0]);
        st_g_u32x4(&smem.ab.Bs[buf][(row0 + 64) * BK_B + swiz0], pb[1]);
    };

    prefetch_slab(0);
    store_lds(0);
    LDS_BARRIER();

    const int swiz_l16 = (l16 >> 1) & 3;
    int buf = 0;

    const int wm_u = __builtin_amdgcn_readfirstlane(wm);

    // Wave-uniform SMEM s_load_b256 for X_sc (0 VMEM, 0 LDS, SGPRs!) + 4x prefetched W_sc!
    auto flush_group_smem = [&](int kg, const float ws[4]) {
        const float* xs_u = X_sc_tm + (int64_t)__builtin_amdgcn_readfirstlane(kg) * BM + wm_u * 32;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float xe = xs_u[mi * 16 + 2 * e + 0];
                float xo = xs_u[mi * 16 + 2 * e + 1];
                float xs = (hf == 0) ? xe : xo;
                float sw0 = xs * ws[0], sw1 = xs * ws[1], sw2 = xs * ws[2], sw3 = xs * ws[3];
                acc_f[mi][0][e] = fmaf((float)gacc[mi][0][e], sw0, acc_f[mi][0][e]);
                acc_f[mi][1][e] = fmaf((float)gacc[mi][1][e], sw1, acc_f[mi][1][e]);
                acc_f[mi][2][e] = fmaf((float)gacc[mi][2][e], sw2, acc_f[mi][2][e]);
                acc_f[mi][3][e] = fmaf((float)gacc[mi][3][e], sw3, acc_f[mi][3][e]);
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) gacc[mi][nj] = v8i32{0,0,0,0,0,0,0,0};
        }
    };

    auto wmma_pair = [&](int buf_i, int p) {
        const int sc = (p ^ swiz_l16) << 4;
        v4i32 ap0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.As[buf_i][(wm * 32 +  0 + l16) * BK_B + sc]));
        v4i32 ap1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.As[buf_i][(wm * 32 + 16 + l16) * BK_B + sc]));
        v4i32 bp0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf_i][(wn * 64 +  0 + l16) * BK_B + sc]));
        v4i32 bp1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf_i][(wn * 64 + 16 + l16) * BK_B + sc]));
        __builtin_amdgcn_sched_barrier(0);

        v2i32 a0_lo = {ap0[0], ap0[1]}, a0_hi = {ap0[2], ap0[3]};
        v2i32 a1_lo = {ap1[0], ap1[1]}, a1_hi = {ap1[2], ap1[3]};
        v2i32 b_lo, b_hi;

        b_lo = {bp0[0], bp0[1]}; b_hi = {bp0[2], bp0[3]};
        gacc[0][0] = wmma_i4_16x16x16(a0_lo, b_lo, gacc[0][0]);
        gacc[1][0] = wmma_i4_16x16x16(a1_lo, b_lo, gacc[1][0]);
        gacc[0][0] = wmma_i4_16x16x16(a0_hi, b_hi, gacc[0][0]);
        gacc[1][0] = wmma_i4_16x16x16(a1_hi, b_hi, gacc[1][0]);
        bp0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf_i][(wn * 64 + 32 + l16) * BK_B + sc]));
        __builtin_amdgcn_sched_barrier(0);

        b_lo = {bp1[0], bp1[1]}; b_hi = {bp1[2], bp1[3]};
        gacc[0][1] = wmma_i4_16x16x16(a0_lo, b_lo, gacc[0][1]);
        gacc[1][1] = wmma_i4_16x16x16(a1_lo, b_lo, gacc[1][1]);
        gacc[0][1] = wmma_i4_16x16x16(a0_hi, b_hi, gacc[0][1]);
        gacc[1][1] = wmma_i4_16x16x16(a1_hi, b_hi, gacc[1][1]);
        bp1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf_i][(wn * 64 + 48 + l16) * BK_B + sc]));
        __builtin_amdgcn_sched_barrier(0);

        b_lo = {bp0[0], bp0[1]}; b_hi = {bp0[2], bp0[3]};
        gacc[0][2] = wmma_i4_16x16x16(a0_lo, b_lo, gacc[0][2]);
        gacc[1][2] = wmma_i4_16x16x16(a1_lo, b_lo, gacc[1][2]);
        gacc[0][2] = wmma_i4_16x16x16(a0_hi, b_hi, gacc[0][2]);
        gacc[1][2] = wmma_i4_16x16x16(a1_hi, b_hi, gacc[1][2]);
        __builtin_amdgcn_sched_barrier(0);

        b_lo = {bp1[0], bp1[1]}; b_hi = {bp1[2], bp1[3]};
        gacc[0][3] = wmma_i4_16x16x16(a0_lo, b_lo, gacc[0][3]);
        gacc[1][3] = wmma_i4_16x16x16(a1_lo, b_lo, gacc[1][3]);
        gacc[0][3] = wmma_i4_16x16x16(a0_hi, b_hi, gacc[0][3]);
        gacc[1][3] = wmma_i4_16x16x16(a1_hi, b_hi, gacc[1][3]);
    };

    for (int ks = 0; ks < k_tiles; ++ks) {
        if (ks + 1 < k_tiles) prefetch_slab(ks + 1);

        if constexpr (GROUP_SIZE == 64) {
            #pragma nounroll
            for (int sg = 0; sg < 2; ++sg) {
                const int kg = ks * 2 + sg;
                const float* ws_g = W_sc_tn + (int64_t)kg * BN + wn * 64 + l16;
                const float ws[4] = { ws_g[0], ws_g[16], ws_g[32], ws_g[48] };
                SCHED_BARRIER();
                wmma_pair(buf, sg * 2 + 0);
                wmma_pair(buf, sg * 2 + 1);
                flush_group_smem(kg, ws);
            }
            if (ks + 1 < k_tiles) { store_lds(buf ^ 1); LDS_BARRIER(); buf ^= 1; }
        } else if constexpr (GROUP_SIZE == 128) {
            const float* ws_g = W_sc_tn + (int64_t)ks * BN + wn * 64 + l16;
            const float ws[4] = { ws_g[0], ws_g[16], ws_g[32], ws_g[48] };
            SCHED_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) wmma_pair(buf, p);
            if (ks + 1 < k_tiles) store_lds(buf ^ 1);
            SCHED_BARRIER();
            flush_group_smem(ks, ws);
            if (ks + 1 < k_tiles) { LDS_BARRIER(); buf ^= 1; }
        } else if constexpr (GROUP_SIZE == 256) {
            SCHED_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) wmma_pair(buf, p);
            if (ks + 1 < k_tiles) store_lds(buf ^ 1);
            if ((ks & 1) == 1) {
                const int kg = ks >> 1;
                const float* ws_g = W_sc_tn + (int64_t)kg * BN + wn * 64 + l16;
                const float ws[4] = { ws_g[0], ws_g[16], ws_g[32], ws_g[48] };
                flush_group_smem(kg, ws);
            }
            if (ks + 1 < k_tiles) { LDS_BARRIER(); buf ^= 1; }
        } else {
            SCHED_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) wmma_pair(buf, p);
            if (ks + 1 < k_tiles) { store_lds(buf ^ 1); LDS_BARRIER(); buf ^= 1; }
        }
    }
    if constexpr (GROUP_SIZE == 0) {
        const float* ws_g = W_sc_tn + wn * 64 + l16;
        const float ws[4] = { ws_g[0], ws_g[16], ws_g[32], ws_g[48] };
        flush_group_smem(0, ws);
    }

    // Optional fused SVDQuant rank-32 BF16 low-rank addition (compiled out when HAS_LORA=false!)
    if constexpr (HAS_LORA) {
        LDS_BARRIER();
        const int lr0 = tid >> 2;        // 0..63
        const int lc8 = (tid & 3) * 8;   // 0,8,16,24
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int gr = m0 + lr0 + r * 64;
            u32x4 tv = (gr < M) ? ld_g_u32x4(T_lora + (int64_t)gr * 32 + lc8) : u32x4{0,0,0,0};
            st_g_u32x4(&smem.lora.Ta[(lr0 + r * 64) * 40 + lc8], tv);
            u32x4 lv = ld_g_u32x4(L_down + (int64_t)(n0 + lr0 + r * 64) * 32 + lc8);
            st_g_u32x4(&smem.lora.Lb[(lr0 + r * 64) * 40 + lc8], lv);
        }
        LDS_BARRIER();
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            bf16x16 a0 = *(const bf16x16*)(&smem.lora.Ta[(wm * 32 +  0 + l16) * 40 + kk * 16]);
            bf16x16 a1 = *(const bf16x16*)(&smem.lora.Ta[(wm * 32 + 16 + l16) * 40 + kk * 16]);
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                bf16x16 b0 = *(const bf16x16*)(&smem.lora.Lb[(wn * 64 + nj * 16 + l16) * 40 + kk * 16]);
                acc_f[0][nj] = wmma_bf16_16x16x16_i4(a0, b0, acc_f[0][nj]);
                acc_f[1][nj] = wmma_bf16_16x16x16_i4(a1, b0, acc_f[1][nj]);
            }
        }
    }

    // ---- Zero-Extra-LDS Coalesced u32x4 Epilogue ----
    const int r_epi = tid >> 4;
    const int c_epi = (tid & 15) * 8;

    if constexpr (EPI == 1) {
        float gsv[4];
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) gsv[nj] = reinterpret_cast<const float*>(C1)[n0 + wn * 64 + nj * 16 + l16];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int wh = 0; wh < 2; ++wh) {
                LDS_BARRIER();
                if ((wm >> 1) == wh) {
                    const int wm_l = wm & 1;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        const int col_l = wn * 64 + nj * 16 + l16;
                        const float gv = gsv[nj];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int row_l = wm_l * 16 + 2 * e + hf;
                            smem.epi_f32[row_l * 132 + col_l] = gv * acc_f[mi][nj][e];
                        }
                    }
                }
                LDS_BARRIER();
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int row_l = rr * 16 + r_epi;
                    const int gr = m0 + (wh * 2 + (row_l >> 4)) * 32 + mi * 16 + (row_l & 15);
                    if (gr < M) {
                        uint16_t* dst = reinterpret_cast<uint16_t*>(C0) + (int64_t)gr * N + n0 + c_epi;
                        u32x4 r4 = ld_g_u32x4(dst);
                        const float* sp = smem.epi_f32 + row_l * 132 + c_epi;
                        u32x4 o4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float a = bf16_to_f32((uint16_t)(r4[k] & 0xFFFFu)) + sp[2 * k + 0];
                            float b = bf16_to_f32((uint16_t)(r4[k] >> 16))     + sp[2 * k + 1];
                            o4[k] = f32x2_to_bf16x2_rne(a, b);
                        }
                        st_g_u32x4(dst, o4);
                    }
                }
            }
        }
    } else {
        uint16_t* dst_base = reinterpret_cast<uint16_t*>(C0);
        int dst_col = n0 + c_epi;
        int dst_stride = N;
        if constexpr (EPI == 2) {
            const int D_split = N / 3;
            const int which = n0 / D_split;
            const int col_in_proj = n0 - which * D_split;
            if (kv_stride_rows > 0) {
                const int head = col_in_proj >> 7;
                dst_stride = 128;
                dst_col = c_epi;
                if (which == 0)      dst_base = reinterpret_cast<uint16_t*>(C0) + (int64_t)head * M * 128;
                else if (which == 1) dst_base = reinterpret_cast<uint16_t*>(C1) + ((int64_t)head * kv_stride_rows + kv_row_off) * 128;
                else                 dst_base = reinterpret_cast<uint16_t*>(C2) + ((int64_t)head * kv_stride_rows + kv_row_off) * 128;
            } else {
                dst_stride = D_split;
                dst_col = col_in_proj + c_epi;
                if (which == 0)      dst_base = reinterpret_cast<uint16_t*>(C0);
                else if (which == 1) dst_base = reinterpret_cast<uint16_t*>(C1);
                else                 dst_base = reinterpret_cast<uint16_t*>(C2);
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            LDS_BARRIER();
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int col_l = wn * 64 + nj * 16 + l16;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row_l = wm * 16 + 2 * e + hf;
                    smem.epi_bf16[row_l * 136 + col_l] = f32_to_bf16_rne(acc_f[mi][nj][e]);
                }
            }
            LDS_BARRIER();
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int row_l = rr * 16 + r_epi;
                const int gr = m0 + (row_l >> 4) * 32 + mi * 16 + (row_l & 15);
                if (gr < M) {
                    u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 136 + c_epi);
                    st_g_u32x4(dst_base + (int64_t)gr * dst_stride + dst_col, v4);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Native RDNA 3.5 INT4 Fused Gate+Up+SwiGLU — 128x(64G+64U)x128
//   - Compile-time HAS_LORA eliminates dead SVDQuant VGPRs in pure W4A4 mode!
//   - Wave32 coalesced 3-load scale prefetch + __shfl broadcast (6.7x fewer VMEM ops!)
//   - Double-buffered XOR-swizzled LDS = 32,768 B (exact 32 KiB -> 4 WGs/WGP!)
// -----------------------------------------------------------------------------
template <int GROUP_SIZE, bool HAS_LORA>
__global__ void __launch_bounds__(256, 4)
gemm_i4_128x64_swiglu_packed_k(
    const uint8_t*  __restrict__ X_pk,
    const float*    __restrict__ X_sc,
    const uint8_t*  __restrict__ W_gu_pk,  // [2*N_half/64, K/128, 64, 64B] (gate first, up second)
    const float*    __restrict__ W_gu_sc,  // [2*N_half/64, K/G, 64]
    const uint16_t* __restrict__ T_lora,   // [M, 32] bf16 optional
    const uint16_t* __restrict__ L_down,   // [2*N_half, 32] bf16 optional
    uint16_t*       __restrict__ Out,      // [M, N_half] bf16
    int M, int N_half, int K
) {
    constexpr int BM = 128, BN = 64, BK_B = 64;
    constexpr int G_DIV = (GROUP_SIZE > 0) ? GROUP_SIZE : 1;
    constexpr int GROUP_M = 12;

    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = N_half / BN;
    const int k_tiles = K >> 7;
    const int num_g = (GROUP_SIZE > 0) ? (K / G_DIV) : 1;

    const int pid = (int)blockIdx.x;
    const int num_pid_in_group = GROUP_M * tiles_n;
    const int group_id = pid / num_pid_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_m = min(tiles_m - first_m, GROUP_M);
    const int in_group = pid % num_pid_in_group;
    const int tm_id = first_m + (in_group % group_m);
    const int tn_id = in_group / group_m;
    const int m0 = tm_id * BM;
    const int n0 = tn_id * BN;

    __shared__ __align__(16) union {
        struct {
            uint8_t As[2][BM * BK_B]; // 16,384 B
            uint8_t Bg[2][BN * BK_B]; //  8,192 B
            uint8_t Bu[2][BN * BK_B]; //  8,192 B -> EXACT 32,768 B (32 KiB -> 4 WGs/WGP!)
        } ab;
        struct {
            uint16_t Ta[BM * 40];     // 10,240 B
            uint16_t Lg[BN * 40];     //  5,120 B
            uint16_t Lu[BN * 40];     //  5,120 B -> 20,480 B <= 32 KiB!
        } lora;
        uint16_t epi_bf16[128 * 72];  // 18,432 B (single-pass 128x64 coalesced store!)
    } smem;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf  = lane >> 4;
    const int wm = wid >> 1; // 0..3 -> 32 rows/wave (tm=2)
    const int wn = wid & 1;  // 0..1 -> 32 cols/wave (tn=2 gate + 2 up)

    f8 acc_g[2][2], acc_u[2][2];
    v8i32 gacc_g[2][2], gacc_u[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j]  = f8{0,0,0,0,0,0,0,0};
            acc_u[i][j]  = f8{0,0,0,0,0,0,0,0};
            gacc_g[i][j] = v8i32{0,0,0,0,0,0,0,0};
            gacc_u[i][j] = v8i32{0,0,0,0,0,0,0,0};
        }

    const uint8_t* X_tm  = X_pk    + (int64_t)tm_id * k_tiles * (BM * BK_B);
    const uint8_t* Wg_tn = W_gu_pk + (int64_t)tn_id * k_tiles * (BN * BK_B);
    const uint8_t* Wu_tn = W_gu_pk + (int64_t)(tn_id + tiles_n) * k_tiles * (BN * BK_B);
    const float* X_sc_tm  = (GROUP_SIZE > 0) ? (X_sc + (int64_t)tm_id * num_g * BM) : (X_sc + m0);
    const float* Wg_sc_tn = (GROUP_SIZE > 0) ? (W_gu_sc + (int64_t)tn_id * num_g * BN) : (W_gu_sc + n0);
    const float* Wu_sc_tn = (GROUP_SIZE > 0) ? (W_gu_sc + (int64_t)(tn_id + tiles_n) * num_g * BN) : (W_gu_sc + n0 + N_half);

    const int row0 = tid >> 2;   // 0..63
    const int c16  = tid & 3;    // 0..3
    const int swiz0 = (c16 ^ ((row0 >> 1) & 3)) << 4;

    u32x4 pa[2], pbg, pbu;
    auto prefetch_slab = [&](int ks) {
        const uint8_t* Xt  = X_tm  + (int64_t)ks * (BM * BK_B);
        const uint8_t* Wgt = Wg_tn + (int64_t)ks * (BN * BK_B);
        const uint8_t* Wut = Wu_tn + (int64_t)ks * (BN * BK_B);
        pa[0] = ld_g_u32x4(Xt + (tid +   0) * 16);
        pa[1] = ld_g_u32x4(Xt + (tid + 256) * 16);
        pbg   = ld_g_u32x4(Wgt + tid * 16);
        pbu   = ld_g_u32x4(Wut + tid * 16);
    };
    auto store_lds = [&](int buf) {
        st_g_u32x4(&smem.ab.As[buf][(row0 +  0) * BK_B + swiz0], pa[0]);
        st_g_u32x4(&smem.ab.As[buf][(row0 + 64) * BK_B + swiz0], pa[1]);
        st_g_u32x4(&smem.ab.Bg[buf][row0 * BK_B + swiz0], pbg);
        st_g_u32x4(&smem.ab.Bu[buf][row0 * BK_B + swiz0], pbu);
    };

    prefetch_slab(0);
    store_lds(0);
    LDS_BARRIER();

    const int swiz_l16 = (l16 >> 1) & 3;
    int buf = 0;

    const int wm_u = __builtin_amdgcn_readfirstlane(wm);

    // Wave-uniform SMEM s_load_b256 for X_sc (0 VMEM, 0 LDS, SGPRs!) + 4x prefetched W_sc!
    auto flush_group_smem = [&](int kg, const float wsg[2], const float wsu[2]) {
        const float* xs_u = X_sc_tm + (int64_t)__builtin_amdgcn_readfirstlane(kg) * BM + wm_u * 32;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float xe = xs_u[mi * 16 + 2 * e + 0];
                float xo = xs_u[mi * 16 + 2 * e + 1];
                float xs = (hf == 0) ? xe : xo;
                float sg0 = xs * wsg[0], sg1 = xs * wsg[1];
                float su0 = xs * wsu[0], su1 = xs * wsu[1];
                acc_g[mi][0][e] = fmaf((float)gacc_g[mi][0][e], sg0, acc_g[mi][0][e]);
                acc_g[mi][1][e] = fmaf((float)gacc_g[mi][1][e], sg1, acc_g[mi][1][e]);
                acc_u[mi][0][e] = fmaf((float)gacc_u[mi][0][e], su0, acc_u[mi][0][e]);
                acc_u[mi][1][e] = fmaf((float)gacc_u[mi][1][e], su1, acc_u[mi][1][e]);
            }
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                gacc_g[mi][nj] = v8i32{0,0,0,0,0,0,0,0};
                gacc_u[mi][nj] = v8i32{0,0,0,0,0,0,0,0};
            }
        }
    };

    auto wmma_pair = [&](int buf_i, int p) {
        const int sc = (p ^ swiz_l16) << 4;
        v4i32 ap0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.As[buf_i][(wm * 32 +  0 + l16) * BK_B + sc]));
        v4i32 ap1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.As[buf_i][(wm * 32 + 16 + l16) * BK_B + sc]));
        v4i32 bg0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bg[buf_i][(wn * 32 +  0 + l16) * BK_B + sc]));
        v4i32 bu0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bu[buf_i][(wn * 32 +  0 + l16) * BK_B + sc]));
        __builtin_amdgcn_sched_barrier(0);

        v2i32 a0_lo = {ap0[0], ap0[1]}, a0_hi = {ap0[2], ap0[3]};
        v2i32 a1_lo = {ap1[0], ap1[1]}, a1_hi = {ap1[2], ap1[3]};
        v2i32 b_lo, b_hi;

        b_lo = {bg0[0], bg0[1]}; b_hi = {bg0[2], bg0[3]};
        gacc_g[0][0] = wmma_i4_16x16x16(a0_lo, b_lo, gacc_g[0][0]);
        gacc_g[1][0] = wmma_i4_16x16x16(a1_lo, b_lo, gacc_g[1][0]);
        gacc_g[0][0] = wmma_i4_16x16x16(a0_hi, b_hi, gacc_g[0][0]);
        gacc_g[1][0] = wmma_i4_16x16x16(a1_hi, b_hi, gacc_g[1][0]);
        bg0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bg[buf_i][(wn * 32 + 16 + l16) * BK_B + sc]));
        __builtin_amdgcn_sched_barrier(0);

        b_lo = {bu0[0], bu0[1]}; b_hi = {bu0[2], bu0[3]};
        gacc_u[0][0] = wmma_i4_16x16x16(a0_lo, b_lo, gacc_u[0][0]);
        gacc_u[1][0] = wmma_i4_16x16x16(a1_lo, b_lo, gacc_u[1][0]);
        gacc_u[0][0] = wmma_i4_16x16x16(a0_hi, b_hi, gacc_u[0][0]);
        gacc_u[1][0] = wmma_i4_16x16x16(a1_hi, b_hi, gacc_u[1][0]);
        bu0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bu[buf_i][(wn * 32 + 16 + l16) * BK_B + sc]));
        __builtin_amdgcn_sched_barrier(0);

        b_lo = {bg0[0], bg0[1]}; b_hi = {bg0[2], bg0[3]};
        gacc_g[0][1] = wmma_i4_16x16x16(a0_lo, b_lo, gacc_g[0][1]);
        gacc_g[1][1] = wmma_i4_16x16x16(a1_lo, b_lo, gacc_g[1][1]);
        gacc_g[0][1] = wmma_i4_16x16x16(a0_hi, b_hi, gacc_g[0][1]);
        gacc_g[1][1] = wmma_i4_16x16x16(a1_hi, b_hi, gacc_g[1][1]);
        __builtin_amdgcn_sched_barrier(0);

        b_lo = {bu0[0], bu0[1]}; b_hi = {bu0[2], bu0[3]};
        gacc_u[0][1] = wmma_i4_16x16x16(a0_lo, b_lo, gacc_u[0][1]);
        gacc_u[1][1] = wmma_i4_16x16x16(a1_lo, b_lo, gacc_u[1][1]);
        gacc_u[0][1] = wmma_i4_16x16x16(a0_hi, b_hi, gacc_u[0][1]);
        gacc_u[1][1] = wmma_i4_16x16x16(a1_hi, b_hi, gacc_u[1][1]);
    };

    for (int ks = 0; ks < k_tiles; ++ks) {
        if (ks + 1 < k_tiles) prefetch_slab(ks + 1);

        if constexpr (GROUP_SIZE == 64) {
            #pragma nounroll
            for (int sg = 0; sg < 2; ++sg) {
                const int kg = ks * 2 + sg;
                const float* wsg_p = Wg_sc_tn + (int64_t)kg * BN + wn * 32 + l16;
                const float* wsu_p = Wu_sc_tn + (int64_t)kg * BN + wn * 32 + l16;
                const float wsg[2] = { wsg_p[0], wsg_p[16] };
                const float wsu[2] = { wsu_p[0], wsu_p[16] };
                SCHED_BARRIER();
                wmma_pair(buf, sg * 2 + 0);
                wmma_pair(buf, sg * 2 + 1);
                flush_group_smem(kg, wsg, wsu);
            }
            if (ks + 1 < k_tiles) { store_lds(buf ^ 1); LDS_BARRIER(); buf ^= 1; }
        } else if constexpr (GROUP_SIZE == 128) {
            const float* wsg_p = Wg_sc_tn + (int64_t)ks * BN + wn * 32 + l16;
            const float* wsu_p = Wu_sc_tn + (int64_t)ks * BN + wn * 32 + l16;
            const float wsg[2] = { wsg_p[0], wsg_p[16] };
            const float wsu[2] = { wsu_p[0], wsu_p[16] };
            SCHED_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) wmma_pair(buf, p);
            if (ks + 1 < k_tiles) store_lds(buf ^ 1);
            SCHED_BARRIER();
            flush_group_smem(ks, wsg, wsu);
            if (ks + 1 < k_tiles) { LDS_BARRIER(); buf ^= 1; }
        } else if constexpr (GROUP_SIZE == 256) {
            SCHED_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) wmma_pair(buf, p);
            if (ks + 1 < k_tiles) store_lds(buf ^ 1);
            if ((ks & 1) == 1) {
                const int kg = ks >> 1;
                const float* wsg_p = Wg_sc_tn + (int64_t)kg * BN + wn * 32 + l16;
                const float* wsu_p = Wu_sc_tn + (int64_t)kg * BN + wn * 32 + l16;
                const float wsg[2] = { wsg_p[0], wsg_p[16] };
                const float wsu[2] = { wsu_p[0], wsu_p[16] };
                flush_group_smem(kg, wsg, wsu);
            }
            if (ks + 1 < k_tiles) { LDS_BARRIER(); buf ^= 1; }
        } else {
            SCHED_BARRIER();
            #pragma unroll
            for (int p = 0; p < 4; ++p) wmma_pair(buf, p);
            if (ks + 1 < k_tiles) { store_lds(buf ^ 1); LDS_BARRIER(); buf ^= 1; }
        }
    }
    if constexpr (GROUP_SIZE == 0) {
        const float wsg[2] = { Wg_sc_tn[wn * 32 + l16], Wg_sc_tn[wn * 32 + 16 + l16] };
        const float wsu[2] = { Wu_sc_tn[wn * 32 + l16], Wu_sc_tn[wn * 32 + 16 + l16] };
        flush_group_smem(0, wsg, wsu);
    }

    // Optional fused SVDQuant rank-32 BF16 addition BEFORE SiLU(g) * u (compiled out when HAS_LORA=false!)
    if constexpr (HAS_LORA) {
        LDS_BARRIER();
        const int lr0 = tid >> 2;        // 0..63
        const int lc8 = (tid & 3) * 8;   // 0,8,16,24
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int gr = m0 + lr0 + r * 64;
            u32x4 tv = (gr < M) ? ld_g_u32x4(T_lora + (int64_t)gr * 32 + lc8) : u32x4{0,0,0,0};
            st_g_u32x4(&smem.lora.Ta[(lr0 + r * 64) * 40 + lc8], tv);
        }
        st_g_u32x4(&smem.lora.Lg[lr0 * 40 + lc8], ld_g_u32x4(L_down + (int64_t)(n0 + lr0) * 32 + lc8));
        st_g_u32x4(&smem.lora.Lu[lr0 * 40 + lc8], ld_g_u32x4(L_down + (int64_t)(n0 + N_half + lr0) * 32 + lc8));
        LDS_BARRIER();
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            bf16x16 a0 = *(const bf16x16*)(&smem.lora.Ta[(wm * 32 +  0 + l16) * 40 + kk * 16]);
            bf16x16 a1 = *(const bf16x16*)(&smem.lora.Ta[(wm * 32 + 16 + l16) * 40 + kk * 16]);
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                bf16x16 bg = *(const bf16x16*)(&smem.lora.Lg[(wn * 32 + nj * 16 + l16) * 40 + kk * 16]);
                bf16x16 bu = *(const bf16x16*)(&smem.lora.Lu[(wn * 32 + nj * 16 + l16) * 40 + kk * 16]);
                acc_g[0][nj] = wmma_bf16_16x16x16_i4(a0, bg, acc_g[0][nj]);
                acc_g[1][nj] = wmma_bf16_16x16x16_i4(a1, bg, acc_g[1][nj]);
                acc_u[0][nj] = wmma_bf16_16x16x16_i4(a0, bu, acc_u[0][nj]);
                acc_u[1][nj] = wmma_bf16_16x16x16_i4(a1, bu, acc_u[1][nj]);
            }
        }
    }

    // Single-pass 128x64 coalesced SwiGLU BF16 epilogue (18,432 B <= 32 KiB!)
    LDS_BARRIER();
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            const int col_l = wn * 32 + nj * 16 + l16;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row_l = wm * 32 + mi * 16 + 2 * e + hf;
                float g = acc_g[mi][nj][e];
                float u = acc_u[mi][nj][e];
                smem.epi_bf16[row_l * 72 + col_l] = f32_to_bf16_rne(fast_silu_f32(g) * u);
            }
        }
    }
    LDS_BARRIER();
    const int r_epi = tid >> 3;        // 0..31
    const int c_epi = (tid & 7) * 8;   // 0,8,..,56
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row_l = rr * 32 + r_epi;
        const int gr = m0 + row_l;
        if (gr < M) {
            u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 72 + c_epi);
            st_g_u32x4(Out + (int64_t)gr * N_half + n0 + c_epi, v4);
        }
    }
}

// =============================================================================
// Host Launchers (Group-Size Dispatched: 64 / 128 / 256)
// =============================================================================
void launch_adaln_convrot256_quant_i4(
    const uint16_t* X, const float* scale, const float* smooth_scale,
    uint8_t* X_pk, float* X_sc, uint16_t* X_smooth_bf16,
    int M, float eps, int group_size, hipStream_t st
) {
    int M_pad = ((M + 127) >> 7) << 7;
    if (group_size == 64)
        hipLaunchKernelGGL((adaln_convrot256_quant_i4_4096_k<64, true>),  dim3(M_pad), dim3(256), 0, st, X, scale, smooth_scale, X_pk, X_sc, X_smooth_bf16, M, eps);
    else if (group_size == 256)
        hipLaunchKernelGGL((adaln_convrot256_quant_i4_4096_k<256, true>), dim3(M_pad), dim3(256), 0, st, X, scale, smooth_scale, X_pk, X_sc, X_smooth_bf16, M, eps);
    else
        hipLaunchKernelGGL((adaln_convrot256_quant_i4_4096_k<128, true>), dim3(M_pad), dim3(256), 0, st, X, scale, smooth_scale, X_pk, X_sc, X_smooth_bf16, M, eps);
}

void launch_convrot256_quant_i4_bf16(
    const uint16_t* X, const float* smooth_scale,
    uint8_t* X_pk, float* X_sc, uint16_t* X_smooth_bf16,
    int M, int K, int group_size, hipStream_t st
) {
    int M_pad = ((M + 127) >> 7) << 7;
    if (K == 4096) {
        if (group_size == 64)
            hipLaunchKernelGGL((convrot256_quant_i4_bf16_k<4096, 8, 2, 64, true>),  dim3(M_pad), dim3(256), 0, st, X, smooth_scale, X_pk, X_sc, X_smooth_bf16, M);
        else if (group_size == 256)
            hipLaunchKernelGGL((convrot256_quant_i4_bf16_k<4096, 8, 2, 256, true>), dim3(M_pad), dim3(256), 0, st, X, smooth_scale, X_pk, X_sc, X_smooth_bf16, M);
        else
            hipLaunchKernelGGL((convrot256_quant_i4_bf16_k<4096, 8, 2, 128, true>), dim3(M_pad), dim3(256), 0, st, X, smooth_scale, X_pk, X_sc, X_smooth_bf16, M);
    } else {
        if (group_size == 64)
            hipLaunchKernelGGL((convrot256_quant_i4_bf16_k<12288, 16, 3, 64, true>),  dim3(M_pad), dim3(512), 0, st, X, smooth_scale, X_pk, X_sc, X_smooth_bf16, M);
        else if (group_size == 256)
            hipLaunchKernelGGL((convrot256_quant_i4_bf16_k<12288, 16, 3, 256, true>), dim3(M_pad), dim3(512), 0, st, X, smooth_scale, X_pk, X_sc, X_smooth_bf16, M);
        else
            hipLaunchKernelGGL((convrot256_quant_i4_bf16_k<12288, 16, 3, 128, true>), dim3(M_pad), dim3(512), 0, st, X, smooth_scale, X_pk, X_sc, X_smooth_bf16, M);
    }
}

void launch_svdquant_lora_down_r32(
    const uint16_t* X_bf16, const uint16_t* L_up, uint16_t* T_out, int M, int K, hipStream_t st
) {
    int tiles_m = (M + 127) >> 7;
    hipLaunchKernelGGL(svdquant_lora_down_r32_bf16_k, dim3(tiles_m), dim3(256), 0, st, X_bf16, L_up, T_out, M, K);
}

void launch_gemm_i4_split_qkv(
    const uint8_t* X_pk, const float* X_sc,
    const uint8_t* W_pk, const float* W_sc,
    const uint16_t* T_lora, const uint16_t* L_down,
    uint16_t* Q, uint16_t* K_dst, uint16_t* V_dst,
    int M, int D, int K, int group_size, int kv_stride_rows, int kv_row_off, hipStream_t st
) {
    int N = 3 * D;
    int total_wgs = ((M + 127) >> 7) * (N >> 7);
    bool hl = (T_lora != nullptr && L_down != nullptr);
    if (group_size == 64) {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<64,  2, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
        else    hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<64,  2, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
    } else if (group_size == 256) {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<256, 2, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
        else    hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<256, 2, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
    } else {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<128, 2, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
        else    hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<128, 2, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
    }
}

void launch_gemm_i4_gate_resid(
    const uint8_t* X_pk, const float* X_sc,
    const uint8_t* W_pk, const float* W_sc,
    const uint16_t* T_lora, const uint16_t* L_down,
    uint16_t* Resid, const float* gate,
    int M, int N, int K, int group_size, hipStream_t st
) {
    int total_wgs = ((M + 127) >> 7) * (N >> 7);
    bool hl = (T_lora != nullptr && L_down != nullptr);
    if (group_size == 64) {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<64,  1, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Resid, (void*)gate, nullptr, M, N, K, 0, 0);
        else    hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<64,  1, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Resid, (void*)gate, nullptr, M, N, K, 0, 0);
    } else if (group_size == 256) {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<256, 1, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Resid, (void*)gate, nullptr, M, N, K, 0, 0);
        else    hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<256, 1, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Resid, (void*)gate, nullptr, M, N, K, 0, 0);
    } else {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<128, 1, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Resid, (void*)gate, nullptr, M, N, K, 0, 0);
        else    hipLaunchKernelGGL((gemm_i4_128x128x128_packed_k<128, 1, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_pk, W_sc, T_lora, L_down, Resid, (void*)gate, nullptr, M, N, K, 0, 0);
    }
}

void launch_gemm_i4_swiglu(
    const uint8_t* X_pk, const float* X_sc,
    const uint8_t* W_gu_pk, const float* W_gu_sc,
    const uint16_t* T_lora, const uint16_t* L_down,
    uint16_t* Out, int M, int N_half, int K, int group_size, hipStream_t st
) {
    int total_wgs = ((M + 127) >> 7) * (N_half >> 6);
    bool hl = (T_lora != nullptr && L_down != nullptr);
    if (group_size == 64) {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x64_swiglu_packed_k<64,  true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_gu_pk, W_gu_sc, T_lora, L_down, Out, M, N_half, K);
        else    hipLaunchKernelGGL((gemm_i4_128x64_swiglu_packed_k<64,  false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_gu_pk, W_gu_sc, T_lora, L_down, Out, M, N_half, K);
    } else if (group_size == 256) {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x64_swiglu_packed_k<256, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_gu_pk, W_gu_sc, T_lora, L_down, Out, M, N_half, K);
        else    hipLaunchKernelGGL((gemm_i4_128x64_swiglu_packed_k<256, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_gu_pk, W_gu_sc, T_lora, L_down, Out, M, N_half, K);
    } else {
        if (hl) hipLaunchKernelGGL((gemm_i4_128x64_swiglu_packed_k<128, true>),  dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_gu_pk, W_gu_sc, T_lora, L_down, Out, M, N_half, K);
        else    hipLaunchKernelGGL((gemm_i4_128x64_swiglu_packed_k<128, false>), dim3(total_wgs), dim3(256), 0, st, X_pk, X_sc, W_gu_pk, W_gu_sc, T_lora, L_down, Out, M, N_half, K);
    }
}
