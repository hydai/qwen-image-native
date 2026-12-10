#include "common.h"

// =============================================================================
// RDNA 3.5 (gfx1151) In-Register Radix-4 Regular Hadamard H_256 (ZERO LDS!)
//
// H_4 = [[ 1, 1, 1,-1],
//        [ 1, 1,-1, 1],
//        [ 1,-1, 1, 1],
//        [-1, 1, 1, 1]]
// H_256 = (H_4 (x) H_4 (x) H_4 (x) H_4) / 16.0  (symmetric & involutory: H^2 = I)
//
// One wave32 owns 256 contiguous elements: lane l (0..31) holds r[0..7] = elem[l*8 .. l*8+7].
// =============================================================================
static __device__ __forceinline__ void hadamard_256_wave32(float r[8]) {
    // Stage 0 (d0: stride 1, completely in-register!)
    {
        float s0 = (r[0] + r[1]) + (r[2] + r[3]);
        float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
        r[0] = s0 - 2.0f * a3;
        r[1] = s0 - 2.0f * a2;
        r[2] = s0 - 2.0f * a1;
        r[3] = s0 - 2.0f * a0;

        float s1 = (r[4] + r[5]) + (r[6] + r[7]);
        float b0 = r[4], b1 = r[5], b2 = r[6], b3 = r[7];
        r[4] = s1 - 2.0f * b3;
        r[5] = s1 - 2.0f * b2;
        r[6] = s1 - 2.0f * b1;
        r[7] = s1 - 2.0f * b0;
    }
    // Stage 1 (d1: stride 4 -> bit b2 in reg [0..3 vs 4..7], bit b3 = lane & 1)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float p0 = r[k];
        float p1 = r[k + 4];
        float q0 = __shfl_xor(p0, 1, 32);
        float q1 = __shfl_xor(p1, 1, 32);
        float s = (p0 + p1) + (q0 + q1);
        r[k]     = s - 2.0f * q1;
        r[k + 4] = s - 2.0f * q0;
    }
    // Stage 2 (d2: stride 16 -> bits (l2, l1), shfl_xor masks 2 & 4)
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        float v0 = r[e];
        float v1 = __shfl_xor(v0, 2, 32);
        float v2 = __shfl_xor(v0, 4, 32);
        float v3 = __shfl_xor(v1, 4, 32); // lane ^ 6 -> 3 - d2
        float s = (v0 + v1) + (v2 + v3);
        r[e] = s - 2.0f * v3;
    }
    // Stage 3 (d3: stride 64 -> bits (l4, l3), shfl_xor masks 8 & 16) + 1/16 norm
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        float v0 = r[e];
        float v1 = __shfl_xor(v0, 8, 32);
        float v2 = __shfl_xor(v0, 16, 32);
        float v3 = __shfl_xor(v1, 16, 32); // lane ^ 24 -> 3 - d3
        float s = (v0 + v1) + (v2 + v3);
        r[e] = (s - 2.0f * v3) * 0.0625f;
    }
}

static __device__ __forceinline__ void pack_8_i8_store(int8_t* dst, const float r[8], float inv_scale) {
    uint32_t w0 = 0, w1 = 0;
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[0] * inv_scale);
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[1] * inv_scale) << 8;
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[2] * inv_scale) << 16;
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[3] * inv_scale) << 24;
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[4] * inv_scale);
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[5] * inv_scale) << 8;
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[6] * inv_scale) << 16;
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[7] * inv_scale) << 24;
    st_g_u32x2(dst, u32x2{w0, w1});
}

// Store 8 quantized int8 values into packed [M/128, K/64, 128, 64] layout!
static __device__ __forceinline__ void pack_8_i8_store_tiled128x64(
    int8_t* dst_packed, int row, int col, int K, const float r[8], float inv_scale
) {
    uint32_t w0 = 0, w1 = 0;
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[0] * inv_scale);
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[1] * inv_scale) << 8;
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[2] * inv_scale) << 16;
    w0 |= (uint32_t)(uint8_t)quantize_i8_rne(r[3] * inv_scale) << 24;
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[4] * inv_scale);
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[5] * inv_scale) << 8;
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[6] * inv_scale) << 16;
    w1 |= (uint32_t)(uint8_t)quantize_i8_rne(r[7] * inv_scale) << 24;
    const int tm128 = row >> 7;
    const int r128  = row & 127;
    const int kt    = col >> 6;
    const int k64   = col & 63;
    const int64_t off = (((int64_t)tm128 * (K >> 6) + kt) << 13) + (r128 << 6) + k64;
    st_g_u32x2(dst_packed + off, u32x2{w0, w1});
}

// =============================================================================
// 1. Fused AdaLN + ConvRot-256 + Int8 RowQuant (Single DRAM Pass! D = 4096)
//    TILED_OUT=true writes [M_pad/128, K/64, 128, 64] contiguous 8KB tiles!
//    Launching M_pad blocks auto-zeros tail rows [M..M_pad-1] for branchless GEMM!
// =============================================================================
template <bool TILED_OUT>
__global__ void __launch_bounds__(256)
adaln_convrot256_quant_i8_4096_k(
    const uint16_t* __restrict__ X,        // [M, 4096] bf16
    const float*    __restrict__ scale,    // [4096] f32 (AdaLN scale)
    int8_t*         __restrict__ X_q8,     // [M, 4096] or packed [M_pad/128, 64, 128, 64]
    float*          __restrict__ x_scale,  // [M_pad] f32
    int M, float eps
) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int col0 = (wid * 2 + 0) * 256 + lane * 8;
    const int col1 = (wid * 2 + 1) * 256 + lane * 8;

    if (row >= M) {
        if constexpr (TILED_OUT) {
            if (tid == 0) x_scale[row] = 0.0f;
            const int tm128 = row >> 7, r128 = row & 127;
            int64_t off0 = (((int64_t)tm128 * 64 + (col0 >> 6)) << 13) + (r128 << 6) + (col0 & 63);
            int64_t off1 = (((int64_t)tm128 * 64 + (col1 >> 6)) << 13) + (r128 << 6) + (col1 & 63);
            st_g_u32x2(X_q8 + off0, u32x2{0u, 0u});
            st_g_u32x2(X_q8 + off1, u32x2{0u, 0u});
        }
        return;
    }

    __shared__ float s_sum[8];
    __shared__ float s_var[8];
    __shared__ float s_max[8];

    const uint16_t* x_row = X + (int64_t)row * 4096;

    float r0[8], r1[8];
    {
        u32x4 v0 = ld_g_u32x4(x_row + col0);
        u32x4 v1 = ld_g_u32x4(x_row + col1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r0[2*i+0] = bf16_to_f32((uint16_t)(v0[i] & 0xFFFFu));
            r0[2*i+1] = bf16_to_f32((uint16_t)(v0[i] >> 16));
            r1[2*i+0] = bf16_to_f32((uint16_t)(v1[i] & 0xFFFFu));
            r1[2*i+1] = bf16_to_f32((uint16_t)(v1[i] >> 16));
        }
    }

    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lsum += r0[i] + r1[i];
    lsum = wave32_reduce_sum(lsum);
    if (lane == 0) s_sum[wid] = lsum;
    __syncthreads();

    float mean = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mean += s_sum[w];
    mean *= (1.0f / 4096.0f);

    float lvar = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d0 = r0[i] - mean;
        float d1 = r1[i] - mean;
        r0[i] = d0;
        r1[i] = d1;
        lvar += d0 * d0 + d1 * d1;
    }
    lvar = wave32_reduce_sum(lvar);
    if (lane == 0) s_var[wid] = lvar;
    __syncthreads();

    float var = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) var += s_var[w];
    float inv_std = rsqrtf(var * (1.0f / 4096.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r0[i] = r0[i] * inv_std * (1.0f + scale[col0 + i]);
        r1[i] = r1[i] * inv_std * (1.0f + scale[col1 + i]);
    }

    // In-register H_256 ConvRot
    hadamard_256_wave32(r0);
    hadamard_256_wave32(r1);

    // Row absmax reduction
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fmaxf(fabsf(r0[i]), fabsf(r1[i])));
    lmax = wave32_reduce_max(lmax);
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();

    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_max[w]);
    float sc = fmaxf(amax / 127.0f, 1e-12f);
    float inv_sc = 1.0f / sc;

    if (tid == 0) x_scale[row] = sc;
    if constexpr (TILED_OUT) {
        pack_8_i8_store_tiled128x64(X_q8, row, col0, 4096, r0, inv_sc);
        pack_8_i8_store_tiled128x64(X_q8, row, col1, 4096, r1, inv_sc);
    } else {
        int8_t* dst_row = X_q8 + (int64_t)row * 4096;
        pack_8_i8_store(dst_row + col0, r0, inv_sc);
        pack_8_i8_store(dst_row + col1, r1, inv_sc);
    }
}

// =============================================================================
// 2. Standalone Single-Pass ConvRot-256 + Int8 RowQuant (K = 4096 or 12288)
//    TILED_OUT=true writes [M_pad/128, K/64, 128, 64] contiguous 8KB tiles!
// =============================================================================
template <int K_DIM, int NW, int G_PER_W, bool TILED_OUT>
__global__ void __launch_bounds__(NW * 32)
convrot256_quant_i8_bf16_k(
    const uint16_t* __restrict__ X,        // [M, K_DIM] bf16
    int8_t*         __restrict__ X_q8,     // [M, K_DIM] or packed [M_pad/128, K/64, 128, 64]
    float*          __restrict__ x_scale,  // [M_pad] f32
    int M
) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (row >= M) {
        if constexpr (TILED_OUT) {
            if (tid == 0) x_scale[row] = 0.0f;
            const int tm128 = row >> 7, r128 = row & 127;
            #pragma unroll
            for (int g = 0; g < G_PER_W; ++g) {
                const int col = (wid * G_PER_W + g) * 256 + lane * 8;
                int64_t off = (((int64_t)tm128 * (K_DIM >> 6) + (col >> 6)) << 13) + (r128 << 6) + (col & 63);
                st_g_u32x2(X_q8 + off, u32x2{0u, 0u});
            }
        }
        return;
    }

    __shared__ float s_max[NW];

    const uint16_t* x_row = X + (int64_t)row * K_DIM;
    float r[G_PER_W][8];
    float lmax = 0.0f;

    #pragma unroll
    for (int g = 0; g < G_PER_W; ++g) {
        const int col = (wid * G_PER_W + g) * 256 + lane * 8;
        u32x4 v = ld_g_u32x4(x_row + col);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[g][2*i+0] = bf16_to_f32((uint16_t)(v[i] & 0xFFFFu));
            r[g][2*i+1] = bf16_to_f32((uint16_t)(v[i] >> 16));
        }
        hadamard_256_wave32(r[g]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(r[g][i]));
    }

    lmax = wave32_reduce_max(lmax);
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();

    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) amax = fmaxf(amax, s_max[w]);
    float sc = fmaxf(amax / 127.0f, 1e-12f);
    float inv_sc = 1.0f / sc;

    if (tid == 0) x_scale[row] = sc;
    if constexpr (TILED_OUT) {
        #pragma unroll
        for (int g = 0; g < G_PER_W; ++g) {
            const int col = (wid * G_PER_W + g) * 256 + lane * 8;
            pack_8_i8_store_tiled128x64(X_q8, row, col, K_DIM, r[g], inv_sc);
        }
    } else {
        int8_t* dst_row = X_q8 + (int64_t)row * K_DIM;
        #pragma unroll
        for (int g = 0; g < G_PER_W; ++g) {
            const int col = (wid * G_PER_W + g) * 256 + lane * 8;
            pack_8_i8_store(dst_row + col, r[g], inv_sc);
        }
    }
}

// =============================================================================
// 3. Fused QK Per-Head RMSNorm + Interleaved 3D RoPE In-Place (DiT, D=128)
//    One wave32 handles one (token, head) of Q and K simultaneously (4 dims/lane)!
//    rope_cos, rope_sin: [M, 64] f32 (each pair (2k, 2k+1) rotates by cos[k], sin[k])
// =============================================================================
__global__ void __launch_bounds__(256)
rms_rope_qk_dit_bf16_k(
    uint16_t*       __restrict__ Q,        // [M, H, 128] or head-major [H, M, 128]
    uint16_t*       __restrict__ K,        // [M, H, 128] or head-major [H, k_stride_rows, 128]
    const float*    __restrict__ norm_q,   // [128] f32
    const float*    __restrict__ norm_k,   // [128] f32
    const float*    __restrict__ rope_cos, // [M, 64] f32
    const float*    __restrict__ rope_sin, // [M, 64] f32
    int M, int H, float eps,
    int k_stride_rows, int k_row_off
) {
    const int wave_global = ((int)blockIdx.x * 8) + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    const int total = M * H;
    if (wave_global >= total) return;

    int tok, h;
    int64_t q_off, k_off;
    if (k_stride_rows > 0) {
        // Head-major contiguous traversal: consecutive waves read contiguous tokens of same head!
        h = wave_global / M;
        tok = wave_global % M;
        q_off = ((int64_t)h * M + tok) * 128 + lane * 4;
        k_off = ((int64_t)h * k_stride_rows + k_row_off + tok) * 128 + lane * 4;
    } else {
        tok = wave_global / H;
        h = wave_global % H;
        q_off = ((int64_t)tok * H + h) * 128 + lane * 4;
        k_off = q_off;
    }

    // Load 4 bf16 elements (= 2 pairs) for Q and K
    u32x2 qraw = ld_g_u32x2(Q + q_off);
    u32x2 kraw = ld_g_u32x2(K + k_off);

    float q0 = bf16_to_f32((uint16_t)(qraw[0] & 0xFFFFu));
    float q1 = bf16_to_f32((uint16_t)(qraw[0] >> 16));
    float q2 = bf16_to_f32((uint16_t)(qraw[1] & 0xFFFFu));
    float q3 = bf16_to_f32((uint16_t)(qraw[1] >> 16));

    float k0 = bf16_to_f32((uint16_t)(kraw[0] & 0xFFFFu));
    float k1 = bf16_to_f32((uint16_t)(kraw[0] >> 16));
    float k2 = bf16_to_f32((uint16_t)(kraw[1] & 0xFFFFu));
    float k3 = bf16_to_f32((uint16_t)(kraw[1] >> 16));

    float qss = wave32_reduce_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    float kss = wave32_reduce_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3);
    float qinv = rsqrtf(qss * (1.0f / 128.0f) + eps);
    float kinv = rsqrtf(kss * (1.0f / 128.0f) + eps);

    const int d = lane * 4;
    q0 *= qinv * norm_q[d + 0];
    q1 *= qinv * norm_q[d + 1];
    q2 *= qinv * norm_q[d + 2];
    q3 *= qinv * norm_q[d + 3];

    k0 *= kinv * norm_k[d + 0];
    k1 *= kinv * norm_k[d + 1];
    k2 *= kinv * norm_k[d + 2];
    k3 *= kinv * norm_k[d + 3];

    const int p = lane * 2;
    const float c0 = rope_cos[(int64_t)tok * 64 + p + 0];
    const float s0 = rope_sin[(int64_t)tok * 64 + p + 0];
    const float c1 = rope_cos[(int64_t)tok * 64 + p + 1];
    const float s1 = rope_sin[(int64_t)tok * 64 + p + 1];

    float rq0 = q0 * c0 - q1 * s0;
    float rq1 = q0 * s0 + q1 * c0;
    float rq2 = q2 * c1 - q3 * s1;
    float rq3 = q2 * s1 + q3 * c1;

    float rk0 = k0 * c0 - k1 * s0;
    float rk1 = k0 * s0 + k1 * c0;
    float rk2 = k2 * c1 - k3 * s1;
    float rk3 = k2 * s1 + k3 * c1;

    st_g_u32x2(Q + q_off, u32x2{f32x2_to_bf16x2_rne(rq0, rq1), f32x2_to_bf16x2_rne(rq2, rq3)});
    st_g_u32x2(K + k_off, u32x2{f32x2_to_bf16x2_rne(rk0, rk1), f32x2_to_bf16x2_rne(rk2, rk3)});
}

// Fast 4-us copy of prefix KV cache [H, S_prefix, 128] -> head-major [H, 0..S_prefix-1, 128]
__global__ void __launch_bounds__(256)
copy_prefix_kv_headmajor_k(
    const uint16_t* __restrict__ pfx_k,
    const uint16_t* __restrict__ pfx_v,
    uint16_t*       __restrict__ k_full,
    uint16_t*       __restrict__ v_full,
    int H, int S_prefix, int Sk
) {
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int row_idx = tid >> 4; // 16 threads per 128-bf16 row (u32x4 = 8 bf16)
    const int d8 = (tid & 15) * 8;
    if (row_idx >= H * S_prefix) return;
    const int h = row_idx / S_prefix;
    const int s = row_idx % S_prefix;
    const int64_t src_off = ((int64_t)h * S_prefix + s) * 128 + d8;
    const int64_t dst_off = ((int64_t)h * Sk + s) * 128 + d8;
    st_g_u32x4(k_full + dst_off, ld_g_u32x4(pfx_k + src_off));
    st_g_u32x4(v_full + dst_off, ld_g_u32x4(pfx_v + src_off));
}

// =============================================================================
// 4. DiT Head & Conditioning Kernels
//    - img_in:  [M, 64] f32/bf16 @ [4096, 64]^T bf16 -> [M, 4096] bf16
//    - proj_out: [M, 4096] bf16 (after LastLayer AdaLN) @ [64, 4096]^T bf16 -> [M, 64] f32
//    - LastLayer AdaLN: LayerNorm(x, eps) * (1 + scale) -> bf16
// =============================================================================
__global__ void __launch_bounds__(256)
dit_img_in_k(
    const float*    __restrict__ latent_nchw, // [64, H, W] f32
    const uint16_t* __restrict__ W_img_in,    // [4096, 64] bf16
    uint16_t*       __restrict__ Out,         // [M, 4096] bf16 (M = H*W)
    int M
) {
    // Each block computes 16 tokens x 64 output channels (4 waves x 64 threads? Simple: 1 thread per (tok, out_c)!)
    // M = 8664, N = 4096, K = 64 -> 8664*4096*64*2 = 4.5 GFLOPs (<0.2 ms!)
    const int n = (int)blockIdx.x * 32 + ((int)threadIdx.x & 31);
    const int m = (int)blockIdx.y * 8 + ((int)threadIdx.x >> 5);
    if (m >= M || n >= 4096) return;

    const uint16_t* wrow = W_img_in + (int64_t)n * 64;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 64; ++c) {
        // Match ComfyUI bf16 compute dtype: latent cast to bf16 then dot with bf16 weight
        float xv = bf16_to_f32(f32_to_bf16_rne(latent_nchw[(int64_t)c * M + m]));
        acc = fmaf(xv, bf16_to_f32(wrow[c]), acc);
    }
    Out[(int64_t)m * 4096 + n] = f32_to_bf16_rne(acc);
}

__global__ void __launch_bounds__(256)
dit_last_adaln_proj_out_k(
    const uint16_t* __restrict__ X,          // [M, 4096] bf16
    const float*    __restrict__ scale,      // [4096] f32
    const uint16_t* __restrict__ W_proj_out, // [64, 4096] bf16
    float*          __restrict__ Out_nchw,   // [64, M] f32
    int M, float eps
) {
    // One WG (256 threads = 8 waves) per token m:
    //   1. Compute LayerNorm(X[m]) * (1 + scale) into shared float buf[4096] (16 KB LDS!)
    //   2. Compute 64 dot products with W_proj_out[c, 4096] (each wave does 8 output channels!)
    const int m = (int)blockIdx.x;
    if (m >= M) return;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_x[4096];
    __shared__ float s_sum[8];
    __shared__ float s_var[8];

    const uint16_t* xrow = X + (int64_t)m * 4096;
    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = tid + i * 256;
        float v = bf16_to_f32(xrow[col]);
        s_x[col] = v;
        lsum += v;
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
    for (int i = 0; i < 16; ++i) {
        int col = tid + i * 256;
        float d = s_x[col] - mean;
        s_x[col] = d;
        lvar += d * d;
    }
    lvar = wave32_reduce_sum(lvar);
    if (lane == 0) s_var[wid] = lvar;
    __syncthreads();

    float var = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) var += s_var[w];
    float inv_std = rsqrtf(var * (1.0f / 4096.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = tid + i * 256;
        s_x[col] = s_x[col] * inv_std * (1.0f + scale[col]);
    }
    __syncthreads();

    // Each wave computes 8 output channels c = wid*8 .. wid*8+7
    for (int k = 0; k < 8; ++k) {
        int c = wid * 8 + k;
        const uint16_t* wrow = W_proj_out + (int64_t)c * 4096;
        float acc = 0.0f;
        for (int col = lane; col < 4096; col += 32) {
            acc = fmaf(s_x[col], bf16_to_f32(wrow[col]), acc);
        }
        acc = wave32_reduce_sum(acc);
        if (lane == 0) Out_nchw[(int64_t)c * M + m] = acc;
    }
}

// =============================================================================
// 5. Text Encoder (Qwen3-VL-8B) Fused RDNA 3.5 Kernels (FP32 activations + INT8 ConvRot)
// =============================================================================

// 5a. INT8 ConvRot Embedding Gather + Un-Rotate H_256 -> FP32 [S, 4096]
__global__ void __launch_bounds__(256)
te_embed_convrot_gather_f32_k(
    const int32_t* __restrict__ tok_ids,   // [S]
    const int8_t*  __restrict__ emb_w,     // [vocab, 4096] int8 (ConvRot-256 rotated!)
    const float*   __restrict__ emb_scale, // [vocab] f32
    float*         __restrict__ Out,       // [S, 4096] f32
    int S
) {
    const int row = (int)blockIdx.x;
    if (row >= S) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int tok = tok_ids[row];
    const float sc = emb_scale[tok];
    const int8_t* src = emb_w + (int64_t)tok * 4096;
    float* dst = Out + (int64_t)row * 4096;

    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int col = (wid * 2 + g) * 256 + lane * 8;
        float r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = (float)src[col + i] * sc;
        // H_256 is involutory (H^T = H, H^2 = I) -> un-rotating is exact same H_256!
        hadamard_256_wave32(r);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[col + i] = r[i];
    }
}

// 5b. Fused TE RMSNorm (FP32) + ConvRot-256 + Int8 RowQuant (K = 4096)
__global__ void __launch_bounds__(256)
te_rmsnorm_convrot256_q8_4096_k(
    const float*    __restrict__ X,        // [S, 4096] f32
    const float*    __restrict__ weight,   // [4096] f32
    int8_t*         __restrict__ X_q8,     // [S, 4096] int8
    float*          __restrict__ x_scale,  // [S] f32
    int S, float eps
) {
    const int row = (int)blockIdx.x;
    if (row >= S) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_ss[8];
    __shared__ float s_max[8];

    const float* xrow = X + (int64_t)row * 4096;
    const int col0 = (wid * 2 + 0) * 256 + lane * 8;
    const int col1 = (wid * 2 + 1) * 256 + lane * 8;

    float r0[8], r1[8];
    float lss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r0[i] = xrow[col0 + i];
        r1[i] = xrow[col1 + i];
        lss += r0[i] * r0[i] + r1[i] * r1[i];
    }
    lss = wave32_reduce_sum(lss);
    if (lane == 0) s_ss[wid] = lss;
    __syncthreads();

    float ss = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) ss += s_ss[w];
    float inv_rms = rsqrtf(ss * (1.0f / 4096.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r0[i] = r0[i] * inv_rms * weight[col0 + i];
        r1[i] = r1[i] * inv_rms * weight[col1 + i];
    }
    hadamard_256_wave32(r0);
    hadamard_256_wave32(r1);

    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fmaxf(fabsf(r0[i]), fabsf(r1[i])));
    lmax = wave32_reduce_max(lmax);
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();

    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_max[w]);
    float sc = fmaxf(amax / 127.0f, 1e-12f);
    float inv_sc = 1.0f / sc;

    if (tid == 0) x_scale[row] = sc;
    int8_t* dst = X_q8 + (int64_t)row * 4096;
    pack_8_i8_store(dst + col0, r0, inv_sc);
    pack_8_i8_store(dst + col1, r1, inv_sc);
}

// 5c. Standalone FP32 ConvRot-256 + Int8 RowQuant (for TE attn_out K=4096 & SwiGLU K=12288)
template <int K_DIM, int NW, int G_PER_W, bool DO_SWIGLU>
__global__ void __launch_bounds__(NW * 32)
te_convrot256_q8_f32_k(
    const float* __restrict__ X,       // [S, K_DIM] (or [S, 2*K_DIM] if DO_SWIGLU)
    int8_t*      __restrict__ X_q8,    // [S, K_DIM]
    float*       __restrict__ x_scale, // [S]
    int S
) {
    const int row = (int)blockIdx.x;
    if (row >= S) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_max[NW];

    const float* xrow = X + (int64_t)row * (DO_SWIGLU ? 2 * K_DIM : K_DIM);
    float r[G_PER_W][8];
    float lmax = 0.0f;

    #pragma unroll
    for (int g = 0; g < G_PER_W; ++g) {
        const int col = (wid * G_PER_W + g) * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (DO_SWIGLU) {
                float gv = xrow[col + i];
                float uv = xrow[K_DIM + col + i];
                r[g][i] = (gv / (1.0f + expf(-gv))) * uv;
            } else {
                r[g][i] = xrow[col + i];
            }
        }
        hadamard_256_wave32(r[g]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(r[g][i]));
    }

    lmax = wave32_reduce_max(lmax);
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();

    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) amax = fmaxf(amax, s_max[w]);
    float sc = fmaxf(amax / 127.0f, 1e-12f);
    float inv_sc = 1.0f / sc;

    if (tid == 0) x_scale[row] = sc;
    int8_t* dst = X_q8 + (int64_t)row * K_DIM;
    #pragma unroll
    for (int g = 0; g < G_PER_W; ++g) {
        const int col = (wid * G_PER_W + g) * 256 + lane * 8;
        pack_8_i8_store(dst + col, r[g], inv_sc);
    }
}

// 5d. Qwen3-VL-8B QK-RMSNorm + Split-Half 1D RoPE (D=128, rope_theta=5000000.0)
//     Splits fused QKV [S, 6144] -> Q [S, 32, 128], K [S, 8, 128], V [S, 8, 128]
__global__ void __launch_bounds__(128)
te_qkv_rmsnorm_split_rope_f32_k(
    const float* __restrict__ QKV,    // [S, 6144] (4096 Q + 1024 K + 1024 V)
    const float* __restrict__ q_norm, // [128]
    const float* __restrict__ k_norm, // [128]
    float*       __restrict__ Q_out,  // [S, 32, 128]
    float*       __restrict__ K_out,  // [S, 8, 128]
    float*       __restrict__ V_out,  // [S, 8, 128]
    int S, float eps, float rope_theta
) {
    // Each wave32 handles one (pos, head) across 48 heads (32 Q + 8 K + 8 V)
    const int wave_global = ((int)blockIdx.x * 4) + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    if (wave_global >= S * 48) return;

    const int pos = wave_global / 48;
    const int hid = wave_global % 48;
    const float* src_tok = QKV + (int64_t)pos * 6144;

    if (hid >= 40) {
        // V copy
        int hv = hid - 40;
        const float* sv = src_tok + 5120 + hv * 128;
        float* dv = V_out + ((int64_t)pos * 8 + hv) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dv[lane * 4 + i] = sv[lane * 4 + i];
        return;
    }

    const bool is_q = (hid < 32);
    const int h = is_q ? hid : (hid - 32);
    const float* sptr = is_q ? (src_tok + h * 128) : (src_tok + 4096 + h * 128);
    const float* wnorm = is_q ? q_norm : k_norm;
    float* dptr = is_q ? (Q_out + ((int64_t)pos * 32 + h) * 128)
                       : (K_out + ((int64_t)pos * 8 + h) * 128);

    // Split-half pairing: lane l (0..31) owns pairs (2*l, 2*l+64) and (2*l+1, 2*l+1+64)!
    const int i0 = lane * 2 + 0;
    const int i1 = lane * 2 + 1;
    float lo0 = sptr[i0],      hi0 = sptr[i0 + 64];
    float lo1 = sptr[i1],      hi1 = sptr[i1 + 64];

    float ss = wave32_reduce_sum(lo0*lo0 + hi0*hi0 + lo1*lo1 + hi1*hi1);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    lo0 *= inv_rms * wnorm[i0];
    hi0 *= inv_rms * wnorm[i0 + 64];
    lo1 *= inv_rms * wnorm[i1];
    hi1 *= inv_rms * wnorm[i1 + 64];

    // freq[j] = 1.0 / (theta ^ (2*j / 128))
    float freq0 = powf(rope_theta, -(float)(2 * i0) / 128.0f);
    float freq1 = powf(rope_theta, -(float)(2 * i1) / 128.0f);
    float a0 = (float)pos * freq0;
    float a1 = (float)pos * freq1;
    float c0 = cosf(a0), sn0 = sinf(a0);
    float c1 = cosf(a1), sn1 = sinf(a1);

    dptr[i0]      = lo0 * c0 - hi0 * sn0;
    dptr[i0 + 64] = hi0 * c0 + lo0 * sn0;
    dptr[i1]      = lo1 * c1 - hi1 * sn1;
    dptr[i1 + 64] = hi1 * c1 + lo1 * sn1;
}

// =============================================================================
// 6. Flow-Matching Euler Step (x += (sigma_next - sigma) * model_out)
// =============================================================================
__global__ void __launch_bounds__(256)
euler_step_f32_k(float* __restrict__ x, const float* __restrict__ v, float dt, int N) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < N) x[idx] += dt * v[idx];
}

// =============================================================================
// Host Launchers
// =============================================================================
void launch_adaln_convrot256_quant_i8(const uint16_t* X, const float* scale, int8_t* X_q8, float* x_scale, int M, float eps, hipStream_t st) {
    if (M > 128) {
        int M_pad = ((M + 255) / 256) * 256;
        hipLaunchKernelGGL((adaln_convrot256_quant_i8_4096_k<true>), dim3(M_pad), dim3(256), 0, st, X, scale, X_q8, x_scale, M, eps);
    } else {
        hipLaunchKernelGGL((adaln_convrot256_quant_i8_4096_k<false>), dim3(M), dim3(256), 0, st, X, scale, X_q8, x_scale, M, eps);
    }
}

void launch_convrot256_quant_i8_bf16(const uint16_t* X, int8_t* X_q8, float* x_scale, int M, int K, hipStream_t st) {
    bool tiled = (M > 128);
    int M_grid = tiled ? (((M + 255) / 256) * 256) : M;
    if (K == 4096) {
        if (tiled) hipLaunchKernelGGL((convrot256_quant_i8_bf16_k<4096, 8, 2, true>),  dim3(M_grid), dim3(256), 0, st, X, X_q8, x_scale, M);
        else       hipLaunchKernelGGL((convrot256_quant_i8_bf16_k<4096, 8, 2, false>), dim3(M_grid), dim3(256), 0, st, X, X_q8, x_scale, M);
    } else if (K == 12288) {
        if (tiled) hipLaunchKernelGGL((convrot256_quant_i8_bf16_k<12288, 16, 3, true>),  dim3(M_grid), dim3(512), 0, st, X, X_q8, x_scale, M);
        else       hipLaunchKernelGGL((convrot256_quant_i8_bf16_k<12288, 16, 3, false>), dim3(M_grid), dim3(512), 0, st, X, X_q8, x_scale, M);
    } else {
        fprintf(stderr, "Unsupported convrot K=%d\n", K); exit(1);
    }
}

void launch_rms_rope_qk_dit(uint16_t* Q, uint16_t* K, const float* nq, const float* nk,
                            const float* rcos, const float* rsin, int M, int H, float eps,
                            int k_stride_rows, int k_row_off, hipStream_t st) {
    int total = M * H;
    hipLaunchKernelGGL(rms_rope_qk_dit_bf16_k, dim3((total + 7) / 8), dim3(256), 0, st,
                       Q, K, nq, nk, rcos, rsin, M, H, eps, k_stride_rows, k_row_off);
}

void launch_copy_prefix_kv_headmajor(
    const uint16_t* pfx_k, const uint16_t* pfx_v,
    uint16_t* k_full, uint16_t* v_full,
    int H, int S_prefix, int Sk, hipStream_t st
) {
    int total_u32x4 = H * S_prefix * 16;
    hipLaunchKernelGGL(copy_prefix_kv_headmajor_k, dim3((total_u32x4 + 255) / 256), dim3(256), 0, st,
                       pfx_k, pfx_v, k_full, v_full, H, S_prefix, Sk);
}

void launch_dit_img_in(const float* latent_nchw, const uint16_t* W, uint16_t* Out, int M, hipStream_t st) {
    dim3 grid(4096 / 32, (M + 7) / 8);
    hipLaunchKernelGGL(dit_img_in_k, grid, dim3(256), 0, st, latent_nchw, W, Out, M);
}

void launch_dit_last_adaln_proj_out(const uint16_t* X, const float* scale, const uint16_t* W, float* Out_nchw, int M, float eps, hipStream_t st) {
    hipLaunchKernelGGL(dit_last_adaln_proj_out_k, dim3(M), dim3(256), 0, st, X, scale, W, Out_nchw, M, eps);
}

void launch_te_embed(const int32_t* tok_ids, const int8_t* emb_w, const float* emb_scale, float* Out, int S, hipStream_t st) {
    hipLaunchKernelGGL(te_embed_convrot_gather_f32_k, dim3(S), dim3(256), 0, st, tok_ids, emb_w, emb_scale, Out, S);
}

void launch_te_rmsnorm_convrot_q8(const float* X, const float* weight, int8_t* X_q8, float* x_scale, int S, float eps, hipStream_t st) {
    hipLaunchKernelGGL(te_rmsnorm_convrot256_q8_4096_k, dim3(S), dim3(256), 0, st, X, weight, X_q8, x_scale, S, eps);
}

void launch_te_convrot_q8_f32(const float* X, int8_t* X_q8, float* x_scale, int S, int K, bool do_swiglu, hipStream_t st) {
    if (K == 4096 && !do_swiglu) {
        hipLaunchKernelGGL((te_convrot256_q8_f32_k<4096, 8, 2, false>), dim3(S), dim3(256), 0, st, X, X_q8, x_scale, S);
    } else if (K == 12288 && do_swiglu) {
        hipLaunchKernelGGL((te_convrot256_q8_f32_k<12288, 16, 3, true>), dim3(S), dim3(512), 0, st, X, X_q8, x_scale, S);
    } else {
        fprintf(stderr, "Unsupported TE convrot K=%d swiglu=%d\n", K, (int)do_swiglu); exit(1);
    }
}

void launch_te_qkv_rmsnorm_rope(const float* QKV, const float* qn, const float* kn, float* Q, float* K, float* V, int S, float eps, float theta, hipStream_t st) {
    int total = S * 48;
    hipLaunchKernelGGL(te_qkv_rmsnorm_split_rope_f32_k, dim3((total + 3) / 4), dim3(128), 0, st, QKV, qn, kn, Q, K, V, S, eps, theta);
}

void launch_euler_step(float* x, const float* v, float dt, int N, hipStream_t st) {
    hipLaunchKernelGGL(euler_step_f32_k, dim3((N + 255) / 256), dim3(256), 0, st, x, v, dt, N);
}

__global__ void __launch_bounds__(256)
dit_zero_centered_rmsnorm_4096_k(
    const float* __restrict__ X,     // [S, 4096] f32
    const float* __restrict__ w_raw, // [4096] f32 (stored as scale - 1!)
    uint16_t*    __restrict__ Out,   // [S, 4096] bf16
    int S, float eps
) {
    const int row = (int)blockIdx.x;
    if (row >= S) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];

    const float* xrow = X + (int64_t)row * 4096;
    float lss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = xrow[tid + i * 256];
        lss += v * v;
    }
    lss = wave32_reduce_sum(lss);
    if (lane == 0) s_red[wid] = lss;
    __syncthreads();
    float ss = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) ss += s_red[w];
    float inv_rms = rsqrtf(ss * (1.0f / 4096.0f) + eps);

    uint16_t* orow = Out + (int64_t)row * 4096;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = tid + i * 256;
        float v = xrow[col] * inv_rms * (w_raw[col] + 1.0f);
        orow[col] = f32_to_bf16_rne(v);
    }
}

__global__ void __launch_bounds__(256)
dit_gelu_tanh_inplace_bf16_k(uint16_t* __restrict__ X, int N) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < N) X[idx] = f32_to_bf16_rne(fast_gelu_tanh_f32(bf16_to_f32(X[idx])));
}

void launch_dit_txt_norm(const float* x, const float* weight, uint16_t* out, int rows, float eps, hipStream_t st) {
    hipLaunchKernelGGL(dit_zero_centered_rmsnorm_4096_k, dim3(rows), dim3(256), 0, st, x, weight, out, rows, eps);
}

void launch_dit_gelu(uint16_t* x, int count, hipStream_t st) {
    hipLaunchKernelGGL(dit_gelu_tanh_inplace_bf16_k, dim3((count + 255) / 256), dim3(256), 0, st, x, count);
}
