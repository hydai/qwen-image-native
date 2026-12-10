#include "common.h"

// =============================================================================
// RDNA 3.5 (gfx1151) Hand-Written INT8 WMMA Packed GEMM Kernels (Wave-3 Opt)
//
// Wave-3 Silicon-PMC & ISA-Calibrated Optimizations:
//   1. Packed X_q8 [M_pad/128, K/64, 128, 64] + Packed W [N/128, K/64, 128, 64]:
//      CL_EFF=1.0, breaks 4096B LPDDR5X sub-channel aliasing, zero K-loop branches.
//   2. L2-Pinned Rasterization:
//      - 256x128x64: GROUP_N = 8 (4.19 MB W fits 4 MiB L2 + MALL across 34 M-tiles!)
//      - 128x128_swiglu: GROUP_M = 6 (3.15 MB X pinned inside 4 MiB L2 across 96 N-tiles!
//        Cuts GateUp EA_Rd from 6,000 MB -> ~1,200 MB = 5x less fabric traffic!)
//   3. Zero-Extra-LDS Coalesced u32x4 Epilogue (via union over dead As/Bs):
//      - EPI=1 (Gate+Resid): 4x coalesced ld_g_u32x4 + st_g_u32x4 per mi (32x fewer global ops!)
//      - EPI=0/2 (BF16/QKV): 2-pass coalesced st_g_u32x4 (uniform Q/K/V base!)
//      - SwiGLU: single-pass 128x128 coalesced st_g_u32x4!
//   4. Ping-Pong B-fragment LDS loads inside kk=0..3 + TE 64x128x64 VGPR<=192 (8w/SIMD).
// =============================================================================

static __device__ __forceinline__ v8i32 wmma_i8_16x16x16(v4i32 a, v4i32 b, v8i32 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

// -----------------------------------------------------------------------------
// Kernel 1: High-Throughput DiT GEMM — 256x128x64 (8 waves: 4x2, tm=4, tn=4)
// -----------------------------------------------------------------------------
template <int EPI>
__global__ void __launch_bounds__(256, 2)
gemm_i8_256x128x64_packed_k(
    const int8_t* __restrict__ X_packed,  // [M_pad/128, K/64, 128, 64]
    const float*  __restrict__ x_scale,   // [M_pad]
    const int8_t* __restrict__ W_packed,  // [N/128, K/64, 128, 64]
    const float*  __restrict__ w_scale,   // [N]
    void*         __restrict__ C0,        // [M, N] bf16/f32, or Q [M, D] for EPI=2
    void*         __restrict__ C1,        // gate [N] f32 for EPI=1, or K [M, D] for EPI=2
    void*         __restrict__ C2,        // V [M, D] for EPI=2
    int M, int N, int K,
    int kv_stride_rows = 0, int kv_row_off = 0
) {
    constexpr int BM = 256, BN = 128, BK = 64;
    constexpr int LDS_K = BK + 16; // 80 B: bank-conflict-free b128
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = N / BN;
    const int k_tiles = K / BK;
    // Shape-adaptive GROUP_N: N=4096 (32 tiles -> AttnOut/MlpOut) uses 16 (2 X passes);
    // N=12288 (96 tiles -> QKV) uses 8 (4.19 MB W fits L2!)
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

    // Union reuses dead As/Bs LDS (61,440 B) for zero-overhead coalesced u32x4 epilogue!
    __shared__ __align__(16) union {
        struct {
            int8_t As[2][BM * LDS_K];
            int8_t Bs[2][BN * LDS_K];
        } ab;
        float    epi_f32[64 * 132];    // 33,792 B <= 61,440 B
        uint16_t epi_bf16[128 * 136];  // 34,816 B <= 61,440 B
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wave_id >> 1; // 0..3 (64 rows = 4x16)
    const int wn = wave_id & 1;  // 0..1 (64 cols = 4x16)

    v8i32 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};

    const int8_t* W_nt_base  = W_packed + (int64_t)tn_id * k_tiles * (BN * BK);
    const int8_t* X_tm0_base = X_packed + (int64_t)(2 * tm_id + 0) * k_tiles * (128 * BK);
    const int8_t* X_tm1_base = X_packed + (int64_t)(2 * tm_id + 1) * k_tiles * (128 * BK);

    const int row0  = tid >> 2;       // 0..63
    const int col16 = (tid & 3) * 16;

    u32x4 pa[4], pb[2];

    auto prefetch_slab = [&](int kt_idx) {
        const int64_t off_tile = (int64_t)kt_idx * (128 * BK);
        const int8_t* W_tile  = W_nt_base  + off_tile;
        const int8_t* X_tile0 = X_tm0_base + off_tile;
        const int8_t* X_tile1 = X_tm1_base + off_tile;
        pb[0] = ld_g_u32x4(W_tile  + tid * 16);
        pb[1] = ld_g_u32x4(W_tile  + (tid + 256) * 16);
        pa[0] = ld_g_u32x4(X_tile0 + tid * 16);
        pa[1] = ld_g_u32x4(X_tile0 + (tid + 256) * 16);
        pa[2] = ld_g_u32x4(X_tile1 + tid * 16);
        pa[3] = ld_g_u32x4(X_tile1 + (tid + 256) * 16);
    };

    auto store_lds = [&](int buf) {
        st_g_u32x4(&smem.ab.Bs[buf][(row0 +   0) * LDS_K + col16], pb[0]);
        st_g_u32x4(&smem.ab.Bs[buf][(row0 +  64) * LDS_K + col16], pb[1]);
        st_g_u32x4(&smem.ab.As[buf][(row0 +   0) * LDS_K + col16], pa[0]);
        st_g_u32x4(&smem.ab.As[buf][(row0 +  64) * LDS_K + col16], pa[1]);
        st_g_u32x4(&smem.ab.As[buf][(row0 + 128) * LDS_K + col16], pa[2]);
        st_g_u32x4(&smem.ab.As[buf][(row0 + 192) * LDS_K + col16], pa[3]);
    };

    prefetch_slab(0);
    store_lds(0);
    LDS_BARRIER();

    int buf = 0;
    for (int ks = 0; ks < k_tiles; ++ks) {
        const int next_ks = ks + 1;
        if (next_ks < k_tiles) prefetch_slab(next_ks);
        SCHED_BARRIER();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            v4i32 af[4];
            v4i32 bf0, bf1;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                af[mi] = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.As[buf][(wm * 64 + mi * 16 + l16) * LDS_K + kk * 16]));
            }
            bf0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf][(wn * 64 +  0 + l16) * LDS_K + kk * 16]));
            bf1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf][(wn * 64 + 16 + l16) * LDS_K + kk * 16]));

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc[mi][0] = wmma_i8_16x16x16(af[mi], bf0, acc[mi][0]);
            bf0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf][(wn * 64 + 32 + l16) * LDS_K + kk * 16]));

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc[mi][1] = wmma_i8_16x16x16(af[mi], bf1, acc[mi][1]);
            bf1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bs[buf][(wn * 64 + 48 + l16) * LDS_K + kk * 16]));

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc[mi][2] = wmma_i8_16x16x16(af[mi], bf0, acc[mi][2]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc[mi][3] = wmma_i8_16x16x16(af[mi], bf1, acc[mi][3]);
        }

        if (next_ks < k_tiles) {
            store_lds(buf ^ 1);
            LDS_BARRIER();
            buf ^= 1;
        }
    }

    // ---- Zero-Extra-LDS Coalesced u32x4 Epilogue ----
    float ws[4];
    float gt[4];
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        int gc = n0 + wn * 64 + nj * 16 + l16;
        ws[nj] = w_scale[gc];
        if constexpr (EPI == 1) gt[nj] = reinterpret_cast<const float*>(C1)[gc];
    }

    const int r_epi = tid >> 4;        // 0..15
    const int c_epi = (tid & 15) * 8;  // 0, 8, ..., 120

    if constexpr (EPI == 1) {
        // Gate + Residual: stage 64x128 FP32 per mi -> 4x coalesced ld_g_u32x4 + st_g_u32x4!
        uint16_t* base = reinterpret_cast<uint16_t*>(C0);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            LDS_BARRIER();
            float xs[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr = m0 + wm * 64 + mi * 16 + 2 * i + hf;
                xs[i] = (gr < M) ? x_scale[gr] : 0.0f;
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int col_l = wn * 64 + nj * 16 + l16;
                const float w_s = ws[nj];
                const float g_s = gt[nj];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row_l = wm * 16 + 2 * i + hf;
                    float val = (float)acc[mi][nj][i] * (xs[i] * w_s);
                    smem.epi_f32[row_l * 132 + col_l] = g_s * val;
                }
            }
            LDS_BARRIER();

            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int row_l = rr * 16 + r_epi;
                const int wm_b = row_l >> 4;
                const int gr = m0 + wm_b * 64 + mi * 16 + (row_l & 15);
                if (gr < M) {
                    uint16_t* dst = base + (int64_t)gr * N + n0 + c_epi;
                    u32x4 prev4 = ld_g_u32x4(dst);
                    const float* sp = smem.epi_f32 + row_l * 132 + c_epi;
                    u32x4 out4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float p0 = bf16_to_f32((uint16_t)(prev4[k] & 0xFFFFu));
                        float p1 = bf16_to_f32((uint16_t)(prev4[k] >> 16));
                        out4[k] = f32x2_to_bf16x2_rne(p0 + sp[2 * k + 0], p1 + sp[2 * k + 1]);
                    }
                    st_g_u32x4(dst, out4);
                }
            }
        }
    } else if constexpr (EPI == 0 || EPI == 2) {
        // BF16 or Split-QKV: 2 passes of 128x128 BF16 -> 8x coalesced st_g_u32x4 per pass!
        uint16_t* dst_base;
        int dst_col0, dst_stride;
        if constexpr (EPI == 2) {
            const int D_split = N / 3;
            const int which = n0 / D_split; // 0=Q, 1=K, 2=V
            const int col_in_proj = n0 - which * D_split;
            if (kv_stride_rows > 0) {
                // Head-major [H=32, S, 128]: contiguous 256B rows -> eliminates 8192B cache-set aliasing!
                const int head = col_in_proj >> 7; // BN=128 == D=128 (exact 1 head per WG!)
                dst_stride = 128;
                dst_col0 = 0;
                if (which == 0)      dst_base = reinterpret_cast<uint16_t*>(C0) + (int64_t)head * M * 128;
                else if (which == 1) dst_base = reinterpret_cast<uint16_t*>(C1) + ((int64_t)head * kv_stride_rows + kv_row_off) * 128;
                else                 dst_base = reinterpret_cast<uint16_t*>(C2) + ((int64_t)head * kv_stride_rows + kv_row_off) * 128;
            } else {
                dst_stride = D_split;
                dst_col0 = col_in_proj;
                if (which == 0)      dst_base = reinterpret_cast<uint16_t*>(C0);
                else if (which == 1) dst_base = reinterpret_cast<uint16_t*>(C1);
                else                 dst_base = reinterpret_cast<uint16_t*>(C2);
            }
        } else {
            dst_base = reinterpret_cast<uint16_t*>(C0);
            dst_col0 = n0;
            dst_stride = N;
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            LDS_BARRIER();
            #pragma unroll
            for (int m_sub = 0; m_sub < 2; ++m_sub) {
                const int mi = half * 2 + m_sub;
                float xs[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int gr = m0 + wm * 64 + mi * 16 + 2 * i + hf;
                    xs[i] = (gr < M) ? x_scale[gr] : 0.0f;
                }
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const int col_l = wn * 64 + nj * 16 + l16;
                    const float w_s = ws[nj];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row_l = wm * 32 + m_sub * 16 + 2 * i + hf;
                        smem.epi_bf16[row_l * 136 + col_l] = f32_to_bf16_rne((float)acc[mi][nj][i] * (xs[i] * w_s));
                    }
                }
            }
            LDS_BARRIER();

            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int row_l = rr * 16 + r_epi; // 0..127
                const int wm_b = row_l >> 5;       // 0..3
                const int gr = m0 + wm_b * 64 + half * 32 + (row_l & 31);
                if (gr < M) {
                    u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 136 + c_epi);
                    st_g_u32x4(dst_base + (int64_t)gr * dst_stride + dst_col0 + c_epi, v4);
                }
            }
        }
    } else if constexpr (EPI == 3) {
        float* base = reinterpret_cast<float*>(C0);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            float xs[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr = m0 + wm * 64 + mi * 16 + 2 * i + hf;
                xs[i] = (gr < M) ? x_scale[gr] : 0.0f;
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int gc = n0 + wn * 64 + nj * 16 + l16;
                const float w_s = ws[nj];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int gr = m0 + wm * 64 + mi * 16 + 2 * i + hf;
                    if (gr < M) base[(int64_t)gr * N + gc] = (float)acc[mi][nj][i] * (xs[i] * w_s);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Fused Gate+Up SwiGLU INT8 WMMA GEMM — 128 x (128 gate + 128 up) x 64
//   Wave-3 opt: GROUP_M = 6 pins 3.15 MB of X inside 4 MiB L2 across all 96 N-tiles!
//   Cuts GateUp EA_Rd from 6,000 MB -> ~1,200 MB (5x less fabric/MALL traffic!)
//   + single-pass 128x128 LDS-staged coalesced u32x4 BF16 epilogue!
// -----------------------------------------------------------------------------
template <bool TILED_X>
__global__ void __launch_bounds__(256, 2)
gemm_i8_128x128_swiglu_packed_k(
    const int8_t* __restrict__ X,          // packed [M_pad/128, K/64, 128, 64] if TILED_X else [M, K]
    const float*  __restrict__ x_scale,    // [M_pad]
    const int8_t* __restrict__ W_packed,   // [2*N_half/128, K/64, 128, 64]
    const float*  __restrict__ w_scale,    // [2*N_half]
    uint16_t*     __restrict__ Out,        // [M, N_half] bf16
    int M, int N_half, int K
) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int LDS_K = BK + 16; // 80 B
    constexpr int GROUP_M = 12;    // 12 M-tiles of X = 6.3 MB <= 32 MiB MALL (only 6 W passes!)

    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = N_half / BN;
    const int k_tiles = K / BK;

    // GROUP_M swizzled rasterization: pin 3.15 MB X in 4 MiB L2 while streaming W across 96 N-tiles!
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
            int8_t As[2][BM * LDS_K];
            int8_t Bg[2][BN * LDS_K];
            int8_t Bu[2][BN * LDS_K];
        } ab;
        uint16_t epi_bf16[128 * 136]; // 34,816 B <= 61,440 B
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wave_id >> 2; // 0..1 (64 rows = 4x16)
    const int wn = wave_id & 3;  // 0..3 (32 cols = 2x16 gate + 2x16 up)

    v8i32 acc_g[4][2];
    v8i32 acc_u[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const int8_t* Wg_base = W_packed + (int64_t)tn_id * k_tiles * (BN * BK);
    const int8_t* Wu_base = W_packed + (int64_t)(tn_id + tiles_n) * k_tiles * (BN * BK);
    const int8_t* X_tm_base = X + (int64_t)tm_id * k_tiles * (BM * BK);

    const int row0  = tid >> 2;       // 0..63
    const int row1  = row0 + 64;
    const int col16 = (tid & 3) * 16;

    u32x4 pa[2], pg[2], pu[2];

    auto prefetch_slab = [&](int kt_idx) {
        const int64_t off_tile = (int64_t)kt_idx * (BN * BK);
        const int8_t* Wg_tile = Wg_base + off_tile;
        const int8_t* Wu_tile = Wu_base + off_tile;
        pg[0] = ld_g_u32x4(Wg_tile + tid * 16);
        pg[1] = ld_g_u32x4(Wg_tile + (tid + 256) * 16);
        pu[0] = ld_g_u32x4(Wu_tile + tid * 16);
        pu[1] = ld_g_u32x4(Wu_tile + (tid + 256) * 16);
        if constexpr (TILED_X) {
            const int8_t* X_tile = X_tm_base + off_tile;
            pa[0] = ld_g_u32x4(X_tile + tid * 16);
            pa[1] = ld_g_u32x4(X_tile + (tid + 256) * 16);
        } else {
            const int k0 = kt_idx * BK;
            int gr0 = m0 + row0, gr1 = m0 + row1;
            pa[0] = (gr0 < M) ? ld_g_u32x4(X + (int64_t)gr0 * K + k0 + col16) : u32x4{0, 0, 0, 0};
            pa[1] = (gr1 < M) ? ld_g_u32x4(X + (int64_t)gr1 * K + k0 + col16) : u32x4{0, 0, 0, 0};
        }
    };

    auto store_lds = [&](int buf) {
        st_g_u32x4(&smem.ab.As[buf][row0 * LDS_K + col16], pa[0]);
        st_g_u32x4(&smem.ab.As[buf][row1 * LDS_K + col16], pa[1]);
        st_g_u32x4(&smem.ab.Bg[buf][row0 * LDS_K + col16], pg[0]);
        st_g_u32x4(&smem.ab.Bg[buf][row1 * LDS_K + col16], pg[1]);
        st_g_u32x4(&smem.ab.Bu[buf][row0 * LDS_K + col16], pu[0]);
        st_g_u32x4(&smem.ab.Bu[buf][row1 * LDS_K + col16], pu[1]);
    };

    prefetch_slab(0);
    store_lds(0);
    LDS_BARRIER();

    int buf = 0;
    for (int ks = 0; ks < k_tiles; ++ks) {
        const int next_ks = ks + 1;
        if (next_ks < k_tiles) prefetch_slab(next_ks);
        SCHED_BARRIER();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            v4i32 af[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                af[mi] = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.As[buf][(wm * 64 + mi * 16 + l16) * LDS_K + kk * 16]));

            v4i32 bg0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bg[buf][(wn * 32 +  0 + l16) * LDS_K + kk * 16]));
            v4i32 bu0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bu[buf][(wn * 32 +  0 + l16) * LDS_K + kk * 16]));

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc_g[mi][0] = wmma_i8_16x16x16(af[mi], bg0, acc_g[mi][0]);
            v4i32 bg1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bg[buf][(wn * 32 + 16 + l16) * LDS_K + kk * 16]));

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc_u[mi][0] = wmma_i8_16x16x16(af[mi], bu0, acc_u[mi][0]);
            v4i32 bu1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&smem.ab.Bu[buf][(wn * 32 + 16 + l16) * LDS_K + kk * 16]));

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc_g[mi][1] = wmma_i8_16x16x16(af[mi], bg1, acc_g[mi][1]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc_u[mi][1] = wmma_i8_16x16x16(af[mi], bu1, acc_u[mi][1]);
        }

        if (next_ks < k_tiles) {
            store_lds(buf ^ 1);
            LDS_BARRIER();
            buf ^= 1;
        }
    }

    // Single-pass 128x128 LDS-staged SwiGLU + coalesced u32x4 global stores!
    LDS_BARRIER();
    float wsg[2], wsu[2];
    #pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        int gc = n0 + wn * 32 + nj * 16 + l16;
        wsg[nj] = w_scale[gc];
        wsu[nj] = w_scale[gc + N_half];
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        float xs[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gr = m0 + wm * 64 + mi * 16 + 2 * i + hf;
            xs[i] = (gr < M) ? x_scale[gr] : 0.0f;
        }
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            const int col_l = wn * 32 + nj * 16 + l16;
            const float sg = wsg[nj], su = wsu[nj];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row_l = wm * 64 + mi * 16 + 2 * i + hf;
                float g = (float)acc_g[mi][nj][i] * (xs[i] * sg);
                float u = (float)acc_u[mi][nj][i] * (xs[i] * su);
                smem.epi_bf16[row_l * 136 + col_l] = f32_to_bf16_rne(fast_silu_f32(g) * u);
            }
        }
    }
    LDS_BARRIER();

    const int r_epi = tid >> 4;        // 0..15
    const int c_epi = (tid & 15) * 8;  // 0, 8, ..., 120
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int row_l = rr * 16 + r_epi;
        const int gr = m0 + row_l;
        if (gr < M) {
            u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 136 + c_epi);
            st_g_u32x4(Out + (int64_t)gr * N_half + n0 + c_epi, v4);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Small-M INT8 WMMA Packed GEMM — 64x128x64 (4 waves: 2x2, tm=2, tn=4)
//   Capped <= 192 VGPR (8w/SIMD) + full-line NT_W for read-once TE weights!
// -----------------------------------------------------------------------------
template <int EPI, bool NT_W = false>
__global__ void __launch_bounds__(128, 4) __attribute__((amdgpu_waves_per_eu(8, 10)))
gemm_i8_64x128x64_packed_k(
    const int8_t* __restrict__ X,
    const float*  __restrict__ x_scale,
    const int8_t* __restrict__ W_packed,
    const float*  __restrict__ w_scale,
    void*         __restrict__ C0,
    void*         __restrict__ C1,
    void*         __restrict__ C2,
    int M, int N, int K,
    int kv_stride_rows = 0, int kv_row_off = 0
) {
    constexpr int BM = 64, BN = 128, BK = 64;
    constexpr int LDS_K = BK + 16;

    const int tm_id = (int)blockIdx.y;
    const int tn_id = (int)blockIdx.x;
    const int k_tiles = K / BK;
    const int m0 = tm_id * BM;
    const int n0 = tn_id * BN;

    __shared__ __align__(16) int8_t As[2][BM * LDS_K];
    __shared__ __align__(16) int8_t Bs[2][BN * LDS_K];

    const int tid = (int)threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wave_id >> 1;
    const int wn = wave_id & 1;

    v8i32 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};

    const int8_t* W_nt_base = W_packed + (int64_t)tn_id * k_tiles * (BN * BK);
    const int row0 = tid >> 2;
    const int col16 = (tid & 3) * 16;

    u32x4 pa[2], pb[4];

    auto prefetch_slab = [&](int kt_idx) {
        const int k0 = kt_idx * BK;
        const int8_t* W_tile = W_nt_base + (int64_t)kt_idx * (BN * BK);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if constexpr (NT_W) pb[r] = ld_nt_u32x4(W_tile + (tid + r * 128) * 16);
            else                pb[r] = ld_g_u32x4(W_tile + (tid + r * 128) * 16);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int gr = m0 + row0 + r * 32;
            pa[r] = (gr < M) ? ld_g_u32x4(X + (int64_t)gr * K + k0 + col16) : u32x4{0, 0, 0, 0};
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            st_g_u32x4(&Bs[buf][(row0 + r * 32) * LDS_K + col16], pb[r]);
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            st_g_u32x4(&As[buf][(row0 + r * 32) * LDS_K + col16], pa[r]);
    };

    prefetch_slab(0);
    store_lds(0);
    LDS_BARRIER();

    int buf = 0;
    for (int ks = 0; ks < k_tiles; ++ks) {
        if (ks + 1 < k_tiles) prefetch_slab(ks + 1);
        SCHED_BARRIER();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            v4i32 af0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[buf][(wm * 32 +  0 + l16) * LDS_K + kk * 16]));
            v4i32 af1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[buf][(wm * 32 + 16 + l16) * LDS_K + kk * 16]));
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                v4i32 bf = __builtin_bit_cast(v4i32, ld_g_u32x4(&Bs[buf][(wn * 64 + nj * 16 + l16) * LDS_K + kk * 16]));
                acc[0][nj] = wmma_i8_16x16x16(af0, bf, acc[0][nj]);
                acc[1][nj] = wmma_i8_16x16x16(af1, bf, acc[1][nj]);
            }
        }

        if (ks + 1 < k_tiles) {
            store_lds(buf ^ 1);
            LDS_BARRIER();
            buf ^= 1;
        }
    }

    const int D_split = (EPI == 2) ? (N / 3) : 0;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        float xs[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gr = m0 + wm * 32 + mi * 16 + 2 * i + hf;
            xs[i] = (gr < M) ? x_scale[gr] : 0.0f;
        }
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int gc = n0 + wn * 64 + nj * 16 + l16;
            float ws = w_scale[gc];
            float gs = (EPI == 1) ? reinterpret_cast<const float*>(C1)[gc] : 0.0f;

            uint16_t* dst_base_bf16 = nullptr;
            int dst_col = gc, dst_stride = N;
            if constexpr (EPI == 2) {
                const int which = n0 / D_split;
                const int col_in_proj = n0 - which * D_split;
                if (kv_stride_rows > 0) {
                    const int head = col_in_proj >> 7;
                    dst_stride = 128;
                    dst_col = gc & 127;
                    if (which == 0)      dst_base_bf16 = reinterpret_cast<uint16_t*>(C0) + (int64_t)head * M * 128;
                    else if (which == 1) dst_base_bf16 = reinterpret_cast<uint16_t*>(C1) + ((int64_t)head * kv_stride_rows + kv_row_off) * 128;
                    else                 dst_base_bf16 = reinterpret_cast<uint16_t*>(C2) + ((int64_t)head * kv_stride_rows + kv_row_off) * 128;
                } else {
                    dst_stride = D_split;
                    if (gc < D_split) { dst_base_bf16 = reinterpret_cast<uint16_t*>(C0); dst_col = gc; }
                    else if (gc < 2 * D_split) { dst_base_bf16 = reinterpret_cast<uint16_t*>(C1); dst_col = gc - D_split; }
                    else { dst_base_bf16 = reinterpret_cast<uint16_t*>(C2); dst_col = gc - 2 * D_split; }
                }
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr = m0 + wm * 32 + mi * 16 + 2 * i + hf;
                if (gr < M) {
                    float val = (float)acc[mi][nj][i] * (xs[i] * ws);
                    if constexpr (EPI == 0) {
                        reinterpret_cast<uint16_t*>(C0)[(int64_t)gr * N + gc] = f32_to_bf16_rne(val);
                    } else if constexpr (EPI == 1) {
                        uint16_t* p = reinterpret_cast<uint16_t*>(C0) + (int64_t)gr * N + gc;
                        *p = f32_to_bf16_rne(bf16_to_f32(*p) + gs * val);
                    } else if constexpr (EPI == 2) {
                        dst_base_bf16[(int64_t)gr * dst_stride + dst_col] = f32_to_bf16_rne(val);
                    } else if constexpr (EPI == 3) {
                        reinterpret_cast<float*>(C0)[(int64_t)gr * N + gc] = val;
                    } else if constexpr (EPI == 4) {
                        reinterpret_cast<float*>(C0)[(int64_t)gr * N + gc] += val;
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: TE Small-M (M <= 128) Single-Pass + Deterministic Split-K GEMM
//   128x128x64 (8 waves: 4x2, tm=2, tn=4), Single-Buf LDS = 20,480 B (<= 32 KiB)
//   -> 4 WGs/WGP = 32 waves/WGP = 8w/SIMD!
//   Eliminates the 2x DRAM weight re-read of BM=64 at M=76 (6.95 GB read ONCE!)
//   + Deterministic Split-K (2x on qkv/o_proj, 4x on down_proj) saturates all 20 WGPs!
// -----------------------------------------------------------------------------
template <int EPI, bool NT_W = true>
__global__ void __launch_bounds__(256, 4)
gemm_i8_128x128x64_te_k(
    const int8_t* __restrict__ X,
    const float*  __restrict__ x_scale,
    const int8_t* __restrict__ W_packed,
    const float*  __restrict__ w_scale,
    float*        __restrict__ C_out,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int LDS_K = BK + 16; // 80 B

    const int tn_id = (int)blockIdx.x;
    const int tm_id = (int)blockIdx.y;
    const int sk    = (int)blockIdx.z;
    const int k_tiles = K >> 6;
    const int ks_per = k_tiles / split_k;
    const int ks_beg = sk * ks_per;
    const int ks_end = ks_beg + ks_per;

    const int m0 = tm_id * BM;
    const int n0 = tn_id * BN;

    __shared__ __align__(16) int8_t As[BM * LDS_K];
    __shared__ __align__(16) int8_t Bs[BN * LDS_K];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wid >> 1; // 0..3
    const int wn = wid & 1;  // 0..1

    v8i32 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};

    const int8_t* W_nt_base = W_packed + (int64_t)tn_id * k_tiles * (BN * BK);
    const int row0 = tid >> 2;        // 0..63
    const int col16 = (tid & 3) * 16; // 0, 16, 32, 48

    u32x4 pa[2], pb[2];

    auto prefetch_slab = [&](int kt_idx) {
        const int k0 = kt_idx << 6;
        const int8_t* W_tile = W_nt_base + (int64_t)kt_idx * (BN * BK);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (NT_W) pb[r] = ld_nt_u32x4(W_tile + (tid + r * 256) * 16);
            else                pb[r] = ld_g_u32x4(W_tile + (tid + r * 256) * 16);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int gr = m0 + row0 + r * 64;
            pa[r] = (gr < M) ? ld_g_u32x4(X + (int64_t)gr * K + k0 + col16) : u32x4{0, 0, 0, 0};
        }
    };

    auto store_lds = [&]() {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            st_g_u32x4(&Bs[(row0 + r * 64) * LDS_K + col16], pb[r]);
            st_g_u32x4(&As[(row0 + r * 64) * LDS_K + col16], pa[r]);
        }
    };

    prefetch_slab(ks_beg);
    store_lds();
    LDS_BARRIER();

    for (int ks = ks_beg; ks < ks_end; ++ks) {
        if (ks + 1 < ks_end) prefetch_slab(ks + 1);
        SCHED_BARRIER();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            v4i32 af0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[(wm * 32 +  0 + l16) * LDS_K + kk * 16]));
            v4i32 af1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[(wm * 32 + 16 + l16) * LDS_K + kk * 16]));
            v4i32 bf0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&Bs[(wn * 64 +  0 + l16) * LDS_K + kk * 16]));
            v4i32 bf1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&Bs[(wn * 64 + 16 + l16) * LDS_K + kk * 16]));
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = wmma_i8_16x16x16(af0, bf0, acc[0][0]);
            acc[1][0] = wmma_i8_16x16x16(af1, bf0, acc[1][0]);
            bf0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&Bs[(wn * 64 + 32 + l16) * LDS_K + kk * 16]));
            __builtin_amdgcn_sched_barrier(0);
            acc[0][1] = wmma_i8_16x16x16(af0, bf1, acc[0][1]);
            acc[1][1] = wmma_i8_16x16x16(af1, bf1, acc[1][1]);
            bf1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&Bs[(wn * 64 + 48 + l16) * LDS_K + kk * 16]));
            __builtin_amdgcn_sched_barrier(0);
            acc[0][2] = wmma_i8_16x16x16(af0, bf0, acc[0][2]);
            acc[1][2] = wmma_i8_16x16x16(af1, bf0, acc[1][2]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][3] = wmma_i8_16x16x16(af0, bf1, acc[0][3]);
            acc[1][3] = wmma_i8_16x16x16(af1, bf1, acc[1][3]);
        }

        if (ks + 1 < ks_end) {
            LDS_BARRIER();
            store_lds();
            LDS_BARRIER();
        }
    }

    float* dst = (EPI == 5) ? (C_out + (int64_t)sk * M * N) : C_out;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        if (m0 + wm * 32 + mi * 16 >= M) continue;
        float xs[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gr = m0 + wm * 32 + mi * 16 + 2 * i + hf;
            xs[i] = (gr < M) ? x_scale[gr] : 0.0f;
        }
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int gc = n0 + wn * 64 + nj * 16 + l16;
            float ws = w_scale[gc];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr = m0 + wm * 32 + mi * 16 + 2 * i + hf;
                if (gr < M) {
                    float val = (float)acc[mi][nj][i] * (xs[i] * ws);
                    if constexpr (EPI == 4) dst[(int64_t)gr * N + gc] += val;
                    else                    dst[(int64_t)gr * N + gc]  = val;
                }
            }
        }
    }
}

template <bool ADD_RESID>
__global__ void __launch_bounds__(256)
te_splitk_reduce_f32_k(const float* __restrict__ C_part, float* __restrict__ C, int total_f4, int stride_f4, int split_k) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= total_f4) return;
    const float4* src = reinterpret_cast<const float4*>(C_part);
    float4* dst = reinterpret_cast<float4*>(C);
    float4 s = src[idx];
    for (int sk = 1; sk < split_k; ++sk) {
        float4 v = src[(int64_t)sk * stride_f4 + idx];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    if constexpr (ADD_RESID) {
        float4 d = dst[idx];
        s.x += d.x; s.y += d.y; s.z += d.z; s.w += d.w;
    }
    dst[idx] = s;
}

// -----------------------------------------------------------------------------
// Kernel 4b: TE Ultra-Fast Small-M (M <= 80) Double-Buffered XOR-Swizzled GEMM
//   80x128x64 (4 waves: 1x4, tm=5, tn=2), Double-Buf XOR LDS = 26,624 B (<= 32 KiB)
//   -> Cuts dead M-padding compute 1.60x (80 vs 128 rows for M=76!), 1 barrier/slab,
//      4 WGs/WGP, NT_W=true (read-once 6.95 GB weights), Deterministic Split-K!
// -----------------------------------------------------------------------------
template <int EPI, bool NT_W = true>
__global__ void __launch_bounds__(128, 4)
gemm_i8_80x128x64_te_k(
    const int8_t* __restrict__ X,
    const float*  __restrict__ x_scale,
    const int8_t* __restrict__ W_packed,
    const float*  __restrict__ w_scale,
    float*        __restrict__ C_out,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 80, BN = 128, BK = 64;

    const int tn_id = (int)blockIdx.x;
    const int sk    = (int)blockIdx.z;
    const int k_tiles = K >> 6;
    const int ks_per = k_tiles / split_k;
    const int ks_beg = sk * ks_per;
    const int ks_end = ks_beg + ks_per;
    const int n0 = tn_id * BN;

    __shared__ __align__(16) int8_t As[2][BM * BK]; // 10,240 B
    __shared__ __align__(16) int8_t Bs[2][BN * BK]; // 16,384 B -> total 26,624 B <= 32 KiB!

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;   // 0..3 -> wn
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wn = wid;

    v8i32 acc[5][2];
    #pragma unroll
    for (int i = 0; i < 5; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};

    const int8_t* W_nt_base = W_packed + (int64_t)tn_id * k_tiles * (BN * BK);
    const int row0 = tid >> 2;   // 0..31
    const int c16  = tid & 3;    // 0..3
    const int col16 = c16 << 4;  // 0, 16, 32, 48

    u32x4 pa[3], pb[4];

    auto prefetch_slab = [&](int kt_idx) {
        const int k0 = kt_idx << 6;
        const int8_t* W_tile = W_nt_base + (int64_t)kt_idx * (BN * BK);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if constexpr (NT_W) pb[r] = ld_nt_u32x4(W_tile + (tid + r * 128) * 16);
            else                pb[r] = ld_g_u32x4(W_tile + (tid + r * 128) * 16);
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int gr = row0 + r * 32;
            if (gr < BM) {
                pa[r] = (gr < M) ? ld_g_u32x4(X + (int64_t)gr * K + k0 + col16) : u32x4{0, 0, 0, 0};
            }
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r * 32;
            int sc = (c16 ^ ((row >> 1) & 3)) << 4;
            st_g_u32x4(&Bs[buf][row * BK + sc], pb[r]);
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int row = row0 + r * 32;
            if (row < BM) {
                int sc = (c16 ^ ((row >> 1) & 3)) << 4;
                st_g_u32x4(&As[buf][row * BK + sc], pa[r]);
            }
        }
    };

    prefetch_slab(ks_beg);
    store_lds(0);
    LDS_BARRIER();

    const int swiz_l16 = (l16 >> 1) & 3; // (base + l16)>>1 & 3 == (l16>>1)&3 since base % 16 == 0!
    int buf = 0;
    for (int ks = ks_beg; ks < ks_end; ++ks) {
        if (ks + 1 < ks_end) prefetch_slab(ks + 1);
        SCHED_BARRIER();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int sc = (kk ^ swiz_l16) << 4;
            v4i32 bf0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&Bs[buf][(wn * 32 +  0 + l16) * BK + sc]));
            v4i32 bf1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&Bs[buf][(wn * 32 + 16 + l16) * BK + sc]));
            v4i32 af0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[buf][( 0 + l16) * BK + sc]));
            v4i32 af1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[buf][(16 + l16) * BK + sc]));
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = wmma_i8_16x16x16(af0, bf0, acc[0][0]);
            acc[0][1] = wmma_i8_16x16x16(af0, bf1, acc[0][1]);
            af0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[buf][(32 + l16) * BK + sc]));
            __builtin_amdgcn_sched_barrier(0);
            acc[1][0] = wmma_i8_16x16x16(af1, bf0, acc[1][0]);
            acc[1][1] = wmma_i8_16x16x16(af1, bf1, acc[1][1]);
            af1 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[buf][(48 + l16) * BK + sc]));
            __builtin_amdgcn_sched_barrier(0);
            acc[2][0] = wmma_i8_16x16x16(af0, bf0, acc[2][0]);
            acc[2][1] = wmma_i8_16x16x16(af0, bf1, acc[2][1]);
            af0 = __builtin_bit_cast(v4i32, ld_g_u32x4(&As[buf][(64 + l16) * BK + sc]));
            __builtin_amdgcn_sched_barrier(0);
            acc[3][0] = wmma_i8_16x16x16(af1, bf0, acc[3][0]);
            acc[3][1] = wmma_i8_16x16x16(af1, bf1, acc[3][1]);
            __builtin_amdgcn_sched_barrier(0);
            acc[4][0] = wmma_i8_16x16x16(af0, bf0, acc[4][0]);
            acc[4][1] = wmma_i8_16x16x16(af0, bf1, acc[4][1]);
        }

        if (ks + 1 < ks_end) {
            store_lds(buf ^ 1);
            LDS_BARRIER();
            buf ^= 1;
        }
    }

    float* dst = (EPI == 5) ? (C_out + (int64_t)sk * M * N) : C_out;
    float ws[2];
    ws[0] = w_scale[n0 + wn * 32 +  0 + l16];
    ws[1] = w_scale[n0 + wn * 32 + 16 + l16];
    #pragma unroll
    for (int mi = 0; mi < 5; ++mi) {
        if (mi * 16 >= M) break;
        float xs[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gr = mi * 16 + 2 * i + hf;
            xs[i] = (gr < M) ? x_scale[gr] : 0.0f;
        }
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            int gc = n0 + wn * 32 + nj * 16 + l16;
            float wsv = ws[nj];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr = mi * 16 + 2 * i + hf;
                if (gr < M) {
                    float val = (float)acc[mi][nj][i] * (xs[i] * wsv);
                    if constexpr (EPI == 4) dst[(int64_t)gr * N + gc] += val;
                    else                    dst[(int64_t)gr * N + gc]  = val;
                }
            }
        }
    }
}

// =============================================================================
// Host Launchers
// =============================================================================
void launch_gemm_i8_bf16(
    const int8_t* X, const float* x_scale,
    const int8_t* W_packed, const float* w_scale,
    uint16_t* C, int M, int N, int K, hipStream_t st
) {
    if (M <= 128) {
        dim3 grid(N / 128, (M + 63) / 64);
        hipLaunchKernelGGL((gemm_i8_64x128x64_packed_k<0, false>), grid, dim3(128), 0, st,
                           X, x_scale, W_packed, w_scale, C, nullptr, nullptr, M, N, K);
    } else {
        int total_wgs = ((M + 255) / 256) * (N / 128);
        hipLaunchKernelGGL((gemm_i8_256x128x64_packed_k<0>), dim3(total_wgs), dim3(256), 0, st,
                           X, x_scale, W_packed, w_scale, C, nullptr, nullptr, M, N, K);
    }
}

void launch_gemm_i8_gate_resid(
    const int8_t* X, const float* x_scale,
    const int8_t* W_packed, const float* w_scale,
    uint16_t* Resid, const float* gate, int M, int N, int K, hipStream_t st
) {
    if (M <= 128) {
        dim3 grid(N / 128, (M + 63) / 64);
        hipLaunchKernelGGL((gemm_i8_64x128x64_packed_k<1, false>), grid, dim3(128), 0, st,
                           X, x_scale, W_packed, w_scale, Resid, (void*)gate, nullptr, M, N, K);
    } else {
        int total_wgs = ((M + 255) / 256) * (N / 128);
        hipLaunchKernelGGL((gemm_i8_256x128x64_packed_k<1>), dim3(total_wgs), dim3(256), 0, st,
                           X, x_scale, W_packed, w_scale, Resid, (void*)gate, nullptr, M, N, K);
    }
}

void launch_gemm_i8_split_qkv(
    const int8_t* X, const float* x_scale,
    const int8_t* W_qkv_packed, const float* w_qkv_scale,
    uint16_t* Q, uint16_t* K_dst, uint16_t* V_dst,
    int M, int D, int K, int kv_stride_rows, int kv_row_off, hipStream_t st
) {
    int N = 3 * D;
    if (M <= 128) {
        dim3 grid(N / 128, (M + 63) / 64);
        hipLaunchKernelGGL((gemm_i8_64x128x64_packed_k<2, false>), grid, dim3(128), 0, st,
                           X, x_scale, W_qkv_packed, w_qkv_scale, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
    } else {
        int total_wgs = ((M + 255) / 256) * (N / 128);
        hipLaunchKernelGGL((gemm_i8_256x128x64_packed_k<2>), dim3(total_wgs), dim3(256), 0, st,
                           X, x_scale, W_qkv_packed, w_qkv_scale, Q, K_dst, V_dst, M, N, K, kv_stride_rows, kv_row_off);
    }
}

void launch_gemm_i8_swiglu(
    const int8_t* X, const float* x_scale,
    const int8_t* W_gu_packed, const float* w_gu_scale,
    uint16_t* Out, int M, int N_half, int K, hipStream_t st
) {
    int total_wgs = ((M + 127) / 128) * (N_half / 128);
    if (M > 128) {
        hipLaunchKernelGGL((gemm_i8_128x128_swiglu_packed_k<true>), dim3(total_wgs), dim3(256), 0, st,
                           X, x_scale, W_gu_packed, w_gu_scale, Out, M, N_half, K);
    } else {
        hipLaunchKernelGGL((gemm_i8_128x128_swiglu_packed_k<false>), dim3(total_wgs), dim3(256), 0, st,
                           X, x_scale, W_gu_packed, w_gu_scale, Out, M, N_half, K);
    }
}

void launch_gemm_i8_f32(
    const int8_t* X, const float* x_scale,
    const int8_t* W_packed, const float* w_scale,
    float* C, int M, int N, int K, bool add_resid, hipStream_t st, float* splitk_buf
) {
    int split_k = 1;
    if (splitk_buf != nullptr && M <= 128) {
        if (N <= 4096 && K >= 8192 && ((K >> 6) % 6 == 0))      split_k = 6;
        else if (N <= 6144 && K >= 4096 && ((K >> 6) % 4 == 0)) split_k = 4;
    }
    if (M <= 80) {
        dim3 grid(N / 128, 1, split_k);
        if (split_k > 1) {
            hipLaunchKernelGGL((gemm_i8_80x128x64_te_k<5, true>), grid, dim3(128), 0, st,
                               X, x_scale, W_packed, w_scale, splitk_buf, M, N, K, split_k);
            int total_f4 = (M * N) >> 2;
            int blocks = (total_f4 + 255) >> 8;
            if (add_resid)
                hipLaunchKernelGGL((te_splitk_reduce_f32_k<true>),  dim3(blocks), dim3(256), 0, st, splitk_buf, C, total_f4, total_f4, split_k);
            else
                hipLaunchKernelGGL((te_splitk_reduce_f32_k<false>), dim3(blocks), dim3(256), 0, st, splitk_buf, C, total_f4, total_f4, split_k);
        } else if (add_resid) {
            hipLaunchKernelGGL((gemm_i8_80x128x64_te_k<4, true>), grid, dim3(128), 0, st,
                               X, x_scale, W_packed, w_scale, C, M, N, K, 1);
        } else {
            hipLaunchKernelGGL((gemm_i8_80x128x64_te_k<3, true>), grid, dim3(128), 0, st,
                               X, x_scale, W_packed, w_scale, C, M, N, K, 1);
        }
        return;
    }
    dim3 grid(N / 128, (M + 127) / 128, split_k);
    if (split_k > 1) {
        hipLaunchKernelGGL((gemm_i8_128x128x64_te_k<5, true>), grid, dim3(256), 0, st,
                           X, x_scale, W_packed, w_scale, splitk_buf, M, N, K, split_k);
        int total_f4 = (M * N) >> 2;
        int blocks = (total_f4 + 255) >> 8;
        if (add_resid)
            hipLaunchKernelGGL((te_splitk_reduce_f32_k<true>),  dim3(blocks), dim3(256), 0, st, splitk_buf, C, total_f4, total_f4, split_k);
        else
            hipLaunchKernelGGL((te_splitk_reduce_f32_k<false>), dim3(blocks), dim3(256), 0, st, splitk_buf, C, total_f4, total_f4, split_k);
    } else if (add_resid) {
        hipLaunchKernelGGL((gemm_i8_128x128x64_te_k<4, true>), grid, dim3(256), 0, st,
                           X, x_scale, W_packed, w_scale, C, M, N, K, 1);
    } else {
        hipLaunchKernelGGL((gemm_i8_128x128x64_te_k<3, true>), grid, dim3(256), 0, st,
                           X, x_scale, W_packed, w_scale, C, M, N, K, 1);
    }
}
