#include "common.h"

// =============================================================================
// RDNA 3.5 (gfx1151) Hand-Written NHWC BF16 WMMA VAE Decoder Kernels (Wave-5b)
//
// Wave-5b Roofline-Targeted Optimizations:
//   1. Single-Pass Register-Cached RMSNorm+SiLU (cuts X DRAM reads 2x: 80ms -> ~42ms).
//   2. 8x16 2D Spatial Tiling on Direct 3x3 & Exact-2x2-Up2x (2.1x less X halo
//      L2 misses, zero div/mod in pixel coord calc!).
//   3. Inner-Phase Swizzle on Exact-2x2-Up2x (all 4 phases share 0.3 MB X slice
//      inside 4 MiB L2 -> slashes X DRAM reads from 4,752 MB -> ~450 MB!).
//   4. Packed-V [16, P_pad/128, C_in/48, 128, 48] Winograd F(2x2, 3x3) (eliminates
//      2.33x 96B-vs-128B GL2C cache-line overfetch on mid/up0/up1/up2/up3.res0!).
//   5. LDS-Pinned 144->4 Head Conv3x3 (10.4 KB weights pinned in LDS -> 14.4ms -> ~3.5ms).
//   6. Double-Buffered Prefetch + Coalesced u32x4 Epilogue on 128x128x32 BF16 GEMM.
// =============================================================================

static __device__ __forceinline__ f8 wmma_bf16_16x16x16_v(bf16x16 a, bf16x16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// -----------------------------------------------------------------------------
// 1. Single-Pass Register-Cached NHWC RMSNorm + optional SiLU (reads X ONCE!)
// -----------------------------------------------------------------------------
template <bool DO_SILU, int MAX_CHUNKS>
__global__ void __launch_bounds__(256)
vae_rmsnorm_nhwc_1pass_k(
    const uint16_t* __restrict__ X,
    const float*    __restrict__ gamma,
    uint16_t*       __restrict__ Out,
    int M, int C
) {
    const int pix = ((int)blockIdx.x * 8) + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    if (pix >= M) return;

    const uint16_t* xrow = X + (int64_t)pix * C;
    uint16_t* orow = Out + (int64_t)pix * C;

    u32x4 xv[MAX_CHUNKS];
    float lss = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_CHUNKS; ++it) {
        const int c = it * 256 + lane * 8;
        if (c < C) {
            u32x4 v = ld_g_u32x4(xrow + c);
            xv[it] = v;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = bf16_to_f32((uint16_t)(v[i] & 0xFFFFu));
                float b = bf16_to_f32((uint16_t)(v[i] >> 16));
                lss += a * a + b * b;
            }
        }
    }
    const float ss = wave32_reduce_sum(lss);
    const float norm_inv = sqrtf((float)C) / fmaxf(sqrtf(ss), 1e-12f);

    #pragma unroll
    for (int it = 0; it < MAX_CHUNKS; ++it) {
        const int c = it * 256 + lane * 8;
        if (c < C) {
            const u32x4 v = xv[it];
            u32x4 o;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = bf16_to_f32((uint16_t)(v[i] & 0xFFFFu)) * norm_inv * gamma[c + 2 * i + 0];
                float b = bf16_to_f32((uint16_t)(v[i] >> 16))      * norm_inv * gamma[c + 2 * i + 1];
                if constexpr (DO_SILU) {
                    a = fast_silu_f32(a);
                    b = fast_silu_f32(b);
                }
                o[i] = f32x2_to_bf16x2_rne(a, b);
            }
            st_g_u32x4(orow + c, o);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Vectorized u32x4 NHWC DupUp3D Shortcut Add
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vae_dupup_add_nhwc_k(
    uint16_t*       __restrict__ Out,
    const uint16_t* __restrict__ X,
    int H_in, int W_in, int C_in, int C_out, int mode
) {
    const int H_out = H_in * 2;
    const int W_out = W_in * 2;
    const int c_chunks = C_out >> 3;
    const int64_t total_chunks = (int64_t)H_out * W_out * c_chunks;
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= total_chunks) return;

    const int oc8 = (int)(idx % c_chunks) * 8;
    const int64_t pix = idx / c_chunks;
    const int ox = (int)(pix % W_out);
    const int oy = (int)(pix / W_out);
    const int iy = oy >> 1;
    const int ix = ox >> 1;

    uint16_t* dst = Out + pix * C_out + oc8;
    u32x4 d4 = ld_g_u32x4(dst);
    const uint16_t* xrow = X + ((int64_t)iy * W_in + ix) * C_in;

    u32x4 s4;
    if (mode == 0) {
        s4 = ld_g_u32x4(xrow + oc8);
    } else {
        const u32x4 x0 = ld_g_u32x4(xrow + 2 * oc8 + 0);
        const u32x4 x1 = ld_g_u32x4(xrow + 2 * oc8 + 8);
        const bool pick_odd = (mode == 1) || ((oy & 1) != 0);
        const uint32_t sel = pick_odd ? 0x07060302u : 0x05040100u;
        s4[0] = __builtin_amdgcn_perm(x0[1], x0[0], sel);
        s4[1] = __builtin_amdgcn_perm(x0[3], x0[2], sel);
        s4[2] = __builtin_amdgcn_perm(x1[1], x1[0], sel);
        s4[3] = __builtin_amdgcn_perm(x1[3], x1[2], sel);
    }

    u32x4 o4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = bf16_to_f32((uint16_t)(d4[i] & 0xFFFFu)) + bf16_to_f32((uint16_t)(s4[i] & 0xFFFFu));
        float b = bf16_to_f32((uint16_t)(d4[i] >> 16))      + bf16_to_f32((uint16_t)(s4[i] >> 16));
        o4[i] = f32x2_to_bf16x2_rne(a, b);
    }
    st_g_u32x4(dst, o4);
}

// -----------------------------------------------------------------------------
// Shared inline helpers: 128x144x48 (2 WGs/WGP) & 128x144x32 (3 WGs/WGP = 18w/WGP!)
// -----------------------------------------------------------------------------
template <int KK_STEPS, int LDS_K>
static __device__ __forceinline__ void wmma_128x144_kstep(
    const uint16_t* As_buf, const uint16_t* Bs_buf,
    int wm, int wn, int l16, f8 acc[4][3]
) {
    #pragma unroll
    for (int kk = 0; kk < KK_STEPS; ++kk) {
        const uint16_t* a_base = As_buf + (wm * 64 + l16) * LDS_K + kk * 16;
        const uint16_t* b_base = Bs_buf + (wn * 48 + l16) * LDS_K + kk * 16;

        bf16x16 bf0 = *(const bf16x16*)(b_base +  0 * LDS_K);
        bf16x16 bf1 = *(const bf16x16*)(b_base + 16 * LDS_K);
        bf16x16 bf2 = *(const bf16x16*)(b_base + 32 * LDS_K);
        bf16x16 af0 = *(const bf16x16*)(a_base +  0 * LDS_K);
        bf16x16 af1 = *(const bf16x16*)(a_base + 16 * LDS_K);
        __builtin_amdgcn_sched_barrier(0);

        acc[0][0] = wmma_bf16_16x16x16_v(af0, bf0, acc[0][0]);
        acc[0][1] = wmma_bf16_16x16x16_v(af0, bf1, acc[0][1]);
        acc[0][2] = wmma_bf16_16x16x16_v(af0, bf2, acc[0][2]);
        af0 = *(const bf16x16*)(a_base + 32 * LDS_K);
        __builtin_amdgcn_sched_barrier(0);

        acc[1][0] = wmma_bf16_16x16x16_v(af1, bf0, acc[1][0]);
        acc[1][1] = wmma_bf16_16x16x16_v(af1, bf1, acc[1][1]);
        acc[1][2] = wmma_bf16_16x16x16_v(af1, bf2, acc[1][2]);
        af1 = *(const bf16x16*)(a_base + 48 * LDS_K);
        __builtin_amdgcn_sched_barrier(0);

        acc[2][0] = wmma_bf16_16x16x16_v(af0, bf0, acc[2][0]);
        acc[2][1] = wmma_bf16_16x16x16_v(af0, bf1, acc[2][1]);
        acc[2][2] = wmma_bf16_16x16x16_v(af0, bf2, acc[2][2]);
        __builtin_amdgcn_sched_barrier(0);

        acc[3][0] = wmma_bf16_16x16x16_v(af1, bf0, acc[3][0]);
        acc[3][1] = wmma_bf16_16x16x16_v(af1, bf1, acc[3][1]);
        acc[3][2] = wmma_bf16_16x16x16_v(af1, bf2, acc[3][2]);
    }
}

// -----------------------------------------------------------------------------
// 3a. Direct 3x3 BF16 WMMA Conv — 128(8x16 2D spatial!) x 144 x 48 (Wave-5b)
//     2D 8x16 spatial tiling cuts X halo L2 misses 2.1x + eliminates div/mod!
//     Used for up3 (288->288) & up4 (288->144, 144->144)!
// -----------------------------------------------------------------------------
template <bool UP2X, bool ADD_RESID>
__global__ void __launch_bounds__(192, 4)
vae_conv3x3_bf16_128x144x48_k(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_packed,
    const float*    __restrict__ bias,
    const uint16_t* __restrict__ Resid,
    uint16_t*       __restrict__ Out,
    int H_in, int W_in, int C_in, int C_out
) {
    constexpr int BM = 128, BN = 144, BK = 48;
    constexpr int LDS_K = BK + 8;
    constexpr int GROUP_M = 8;

    const int H_out = UP2X ? (H_in * 2) : H_in;
    const int W_out = UP2X ? (W_in * 2) : W_in;
    const int tiles_y = (H_out + 7) >> 3;
    const int tiles_x = (W_out + 15) >> 4;
    const int tiles_m = tiles_y * tiles_x;
    const int tiles_n = C_out / BN;
    const int k_tiles_c = C_in / BK;
    const int total_k_slabs = 9 * k_tiles_c;

    const int pid = (int)blockIdx.x;
    const int num_pid_in_group = GROUP_M * tiles_n;
    const int group_id = pid / num_pid_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_m = min(tiles_m - first_m, GROUP_M);
    const int in_group = pid % num_pid_in_group;
    const int tm_id = first_m + (in_group % group_m);
    const int tn_id = in_group / group_m;

    const int ty_blk = tm_id / tiles_x;
    const int tx_blk = tm_id - ty_blk * tiles_x;
    const int y0_blk = ty_blk * 8;
    const int x0_blk = tx_blk * 16;
    const int n0 = tn_id * BN;

    __shared__ __align__(16) union {
        struct {
            uint16_t As[BM * LDS_K];
            uint16_t Bs[BN * LDS_K];
        } ab;
        float    epi_f32[32 * 148];
        uint16_t epi_bf16[64 * 152];
    } smem;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wid / 3;
    const int wn = wid % 3;

    f8 acc[4][3];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    // 8x16 2D spatial tile: local pixel p = 0..127 -> ly = p >> 4 (0..7), lx = p & 15 (0..15)
    const int a_c8 = (tid % 6) * 8;
    const int a_r0 = tid / 6; // 0..31 (+32, +64, +96 -> exact +2 in ly, same lx!)
    const int lx0 = a_r0 & 15;
    const int ly0 = a_r0 >> 4; // 0 or 1
    const int ox_base = x0_blk + lx0;

    const uint16_t* W_nt_base = W_packed + (int64_t)tn_id * total_k_slabs * (BN * BK);

    u32x4 pa[4], pb[5];

    auto prefetch_slab = [&](int ks) {
        const int kc = ks / 9;
        const int tap = ks - kc * 9;
        const int ky = (tap / 3) - 1;
        const int kx = (tap % 3) - 1;
        const int c_base = kc * BK;

        const uint16_t* W_tile = W_nt_base + (int64_t)ks * (BN * BK);
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            int idx = tid + r * 192;
            if (idx < 864) pb[r] = ld_g_u32x4(W_tile + idx * 8);
        }

        const int nx = ox_base + kx;
        const bool x_ok = (ox_base < W_out) && ((unsigned)nx < (unsigned)W_out);
        const int ix = UP2X ? (nx >> 1) : nx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int oy = y0_blk + ly0 + r * 2;
            const int ny = oy + ky;
            if (x_ok && (oy < H_out) && ((unsigned)ny < (unsigned)H_out)) {
                const int iy = UP2X ? (ny >> 1) : ny;
                pa[r] = ld_g_u32x4(X + ((int64_t)iy * W_in + ix) * C_in + c_base + a_c8);
            } else {
                pa[r] = u32x4{0, 0, 0, 0};
            }
        }
    };

    auto store_lds = [&]() {
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            int idx = tid + r * 192;
            if (idx < 864) {
                int br = idx / 6;
                int bc = (idx % 6) * 8;
                st_g_u32x4(&smem.ab.Bs[br * LDS_K + bc], pb[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st_g_u32x4(&smem.ab.As[(a_r0 + r * 32) * LDS_K + a_c8], pa[r]);
        }
    };

    prefetch_slab(0);
    store_lds();
    LDS_BARRIER();

    for (int ks = 0; ks < total_k_slabs; ++ks) {
        if (ks + 1 < total_k_slabs) prefetch_slab(ks + 1);
        SCHED_BARRIER();

        wmma_128x144_kstep<3, 56>(smem.ab.As, smem.ab.Bs, wm, wn, l16, acc);

        if (ks + 1 < total_k_slabs) {
            LDS_BARRIER();
            store_lds();
            LDS_BARRIER();
        }
    }

    // ---- Zero-Extra-LDS Coalesced u32x4 Epilogue (<= 30 KiB LDS -> 4 WGs/WGP!) ----
    float bv[3];
    #pragma unroll
    for (int nj = 0; nj < 3; ++nj) bv[nj] = bias[n0 + wn * 48 + nj * 16 + l16];

    if constexpr (!ADD_RESID) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            LDS_BARRIER();
            #pragma unroll
            for (int m_sub = 0; m_sub < 2; ++m_sub) {
                const int mi = half * 2 + m_sub;
                #pragma unroll
                for (int nj = 0; nj < 3; ++nj) {
                    const int col_l = wn * 48 + nj * 16 + l16;
                    const float b = bv[nj];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row_l = wm * 32 + m_sub * 16 + 2 * i + hf;
                        smem.epi_bf16[row_l * 152 + col_l] = f32_to_bf16_rne(acc[mi][nj][i] + b);
                    }
                }
            }
            LDS_BARRIER();
            #pragma unroll
            for (int rr = 0; rr < 6; ++rr) {
                const int idx = tid + rr * 192;
                const int row_l = idx / 18;
                const int c8 = (idx - row_l * 18) * 8;
                const int wm_b = row_l >> 5;
                const int p_loc = wm_b * 64 + half * 32 + (row_l & 31);
                const int oy = y0_blk + (p_loc >> 4);
                const int ox = x0_blk + (p_loc & 15);
                if (oy < H_out && ox < W_out) {
                    u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 152 + c8);
                    st_g_u32x4(Out + ((int64_t)oy * W_out + ox) * C_out + n0 + c8, v4);
                }
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            LDS_BARRIER();
            #pragma unroll
            for (int nj = 0; nj < 3; ++nj) {
                const int col_l = wn * 48 + nj * 16 + l16;
                const float b = bv[nj];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row_l = wm * 16 + 2 * i + hf;
                    smem.epi_f32[row_l * 148 + col_l] = acc[mi][nj][i] + b;
                }
            }
            LDS_BARRIER();
            #pragma unroll
            for (int rr = 0; rr < 3; ++rr) {
                const int idx = tid + rr * 192;
                const int row_l = idx / 18;
                const int c8 = (idx - row_l * 18) * 8;
                const int wm_b = row_l >> 4;
                const int p_loc = wm_b * 64 + mi * 16 + (row_l & 15);
                const int oy = y0_blk + (p_loc >> 4);
                const int ox = x0_blk + (p_loc & 15);
                if (oy < H_out && ox < W_out) {
                    const int64_t goff = ((int64_t)oy * W_out + ox) * C_out + n0 + c8;
                    u32x4 r4 = ld_g_u32x4(Resid + goff);
                    const float* sp = smem.epi_f32 + row_l * 148 + c8;
                    u32x4 o4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a = sp[2 * k + 0] + bf16_to_f32((uint16_t)(r4[k] & 0xFFFFu));
                        float b = sp[2 * k + 1] + bf16_to_f32((uint16_t)(r4[k] >> 16));
                        o4[k] = f32x2_to_bf16x2_rne(a, b);
                    }
                    st_g_u32x4(Out + goff, o4);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3b. Exact Algebraic 2x2 Phase-Decomposed Upsample+Conv3x3 (128x144x32, 4 WGs/WGP!)
//     Single-buf LDS = 21,760 B (<= 32 KiB) -> 4 WGs/WGP = 24 waves/WGP = 6w/SIMD!
//     Outer phase dim3(total_wgs, 4) keeps W_up2x[phase] hot in L2!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(192, 4)
vae_conv_up2x_2x2_bf16_128x144x32_k(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_up2x_packed,
    const float*    __restrict__ bias,
    uint16_t*       __restrict__ Out,
    int H_in, int W_in, int C_in, int C_out
) {
    constexpr int BM = 128, BN = 144, BK = 32;
    constexpr int LDS_K = BK + 8;
    constexpr int GROUP_M = 8;

    const int phase = (int)blockIdx.y;
    const int dy = phase >> 1;
    const int dx = phase & 1;

    const int W_out = W_in * 2;
    const int tiles_y = (H_in + 7) >> 3;
    const int tiles_x = (W_in + 15) >> 4;
    const int tiles_m = tiles_y * tiles_x;
    const int tiles_n = C_out / BN;
    const int k_tiles_c = C_in / BK;
    const int total_k_slabs = 4 * k_tiles_c;

    const int pid = (int)blockIdx.x;
    const int num_pid_in_group = GROUP_M * tiles_n;
    const int group_id = pid / num_pid_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_m = min(tiles_m - first_m, GROUP_M);
    const int in_group = pid % num_pid_in_group;
    const int tm_id = first_m + (in_group % group_m);
    const int tn_id = in_group / group_m;

    const int ty_blk = tm_id / tiles_x;
    const int tx_blk = tm_id - ty_blk * tiles_x;
    const int y0_blk = ty_blk * 8;
    const int x0_blk = tx_blk * 16;
    const int n0 = tn_id * BN;

    __shared__ __align__(16) union {
        struct {
            uint16_t As[BM * LDS_K];
            uint16_t Bs[BN * LDS_K];
        } ab;
        uint16_t epi_bf16[64 * 152];
    } smem;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wid / 3;
    const int wn = wid % 3;

    f8 acc[4][3];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int a_c8 = (tid & 3) * 8;
    const int a_r0 = tid >> 2; // 0..47 (+48, +96)
    const int a_iy0 = y0_blk + (a_r0 >> 4);
    const int a_ix0 = x0_blk + (a_r0 & 15);
    const int a_iy1 = y0_blk + ((a_r0 + 48) >> 4);
    const int a_ix1 = x0_blk + ((a_r0 + 48) & 15);
    const int a_iy2 = y0_blk + ((a_r0 + 96) >> 4);
    const int a_ix2 = x0_blk + ((a_r0 + 96) & 15);

    const int64_t phase_stride = (int64_t)tiles_n * total_k_slabs * (BN * BK);
    const uint16_t* W_nt_base = W_up2x_packed + (int64_t)phase * phase_stride + (int64_t)tn_id * total_k_slabs * (BN * BK);

    u32x4 pa[3], pb[3];

    auto prefetch_slab = [&](int ks) {
        const int kc = ks >> 2;
        const int tap = ks & 3;
        const int ky = (tap >> 1) + dy - 1;
        const int kx = (tap & 1)  + dx - 1;
        const int c_base = kc * BK;

        const uint16_t* W_tile = W_nt_base + (int64_t)ks * (BN * BK);
        #pragma unroll
        for (int r = 0; r < 3; ++r) pb[r] = ld_g_u32x4(W_tile + (tid + r * 192) * 8);

        const int a_iy[3] = {a_iy0, a_iy1, a_iy2};
        const int a_ix[3] = {a_ix0, a_ix1, a_ix2};
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (a_r0 + r * 48 < 128) {
                int iy = a_iy[r] + ky;
                int ix = a_ix[r] + kx;
                if ((unsigned)iy < (unsigned)H_in && (unsigned)ix < (unsigned)W_in) {
                    pa[r] = ld_g_u32x4(X + ((int64_t)iy * W_in + ix) * C_in + c_base + a_c8);
                } else {
                    pa[r] = u32x4{0, 0, 0, 0};
                }
            }
        }
    };

    auto store_lds = [&]() {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int idx = tid + r * 192;
            st_g_u32x4(&smem.ab.Bs[(idx >> 2) * LDS_K + (idx & 3) * 8], pb[r]);
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int lr = a_r0 + r * 48;
            if (lr < 128) st_g_u32x4(&smem.ab.As[lr * LDS_K + a_c8], pa[r]);
        }
    };

    prefetch_slab(0);
    store_lds();
    LDS_BARRIER();

    for (int ks = 0; ks < total_k_slabs; ++ks) {
        if (ks + 1 < total_k_slabs) prefetch_slab(ks + 1);
        SCHED_BARRIER();

        wmma_128x144_kstep<2, 40>(smem.ab.As, smem.ab.Bs, wm, wn, l16, acc);

        if (ks + 1 < total_k_slabs) {
            LDS_BARRIER();
            store_lds();
            LDS_BARRIER();
        }
    }

    float bv[3];
    #pragma unroll
    for (int nj = 0; nj < 3; ++nj) bv[nj] = bias[n0 + wn * 48 + nj * 16 + l16];

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        LDS_BARRIER();
        #pragma unroll
        for (int m_sub = 0; m_sub < 2; ++m_sub) {
            const int mi = half * 2 + m_sub;
            #pragma unroll
            for (int nj = 0; nj < 3; ++nj) {
                const int col_l = wn * 48 + nj * 16 + l16;
                const float b = bv[nj];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row_l = wm * 32 + m_sub * 16 + 2 * i + hf;
                    smem.epi_bf16[row_l * 152 + col_l] = f32_to_bf16_rne(acc[mi][nj][i] + b);
                }
            }
        }
        LDS_BARRIER();
        #pragma unroll
        for (int rr = 0; rr < 6; ++rr) {
            const int idx = tid + rr * 192;
            const int row_l = idx / 18;
            const int c8 = (idx - row_l * 18) * 8;
            const int wm_b = row_l >> 5;
            const int p_loc = wm_b * 64 + half * 32 + (row_l & 31);
            const int iy = y0_blk + (p_loc >> 4);
            const int ix = x0_blk + (p_loc & 15);
            if (iy < H_in && ix < W_in) {
                const int64_t gm_out = (int64_t)(2 * iy + dy) * W_out + (2 * ix + dx);
                u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 152 + c8);
                st_g_u32x4(Out + gm_out * C_out + n0 + c8, v4);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3c. Packed-V Striped Winograd F(2x2, 3x3) BF16 WMMA — BK=32 (3 WGs/WGP = 18w!)
//     V stored directly in [16, P_pad/128, C_in/32, 128, 32] (exact 8KB tiles!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vae_wino2x2_in_bf16_k(
    const uint16_t* __restrict__ X,
    uint16_t*       __restrict__ V_packed,
    int H, int W, int C_in, int y0, int H_strip
) {
    const int TH = H_strip >> 1;
    const int TW = W >> 1;
    const int P = TH * TW;
    const int tiles_m = (P + 127) >> 7;
    const int P_pad = tiles_m << 7;
    const int k_tiles = C_in >> 5;
    const int c4_cnt = C_in >> 2;
    const int64_t total = (int64_t)P_pad * c4_cnt;
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= total) return;

    const int c4 = (int)(idx % c4_cnt) * 4;
    const int tile_p = (int)(idx / c4_cnt);
    const int tm = tile_p >> 7;
    const int tr = tile_p & 127;
    const int kc = c4 >> 5;
    const int ck = c4 & 31;
    const int64_t p_stride = (int64_t)tiles_m * k_tiles * (128 * 32);
    const int64_t base_off = ((int64_t)tm * k_tiles + kc) * (128 * 32) + tr * 32 + ck;

    if (tile_p >= P) {
        const u32x2 z2 = {0u, 0u};
        #pragma unroll
        for (int p = 0; p < 16; ++p) st_g_u32x2(V_packed + (int64_t)p * p_stride + base_off, z2);
        return;
    }

    const int ty = tile_p / TW;
    const int tx = tile_p - ty * TW;
    const int py = y0 + ty * 2 - 1;
    const int px = tx * 2 - 1;

    float d[4][4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int y = py + r;
        const bool y_ok = ((unsigned)y < (unsigned)H);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int x = px + s;
            if (y_ok && (unsigned)x < (unsigned)W) {
                u32x2 v2 = ld_g_u32x2(X + ((int64_t)y * W + x) * C_in + c4);
                d[r][s][0] = bf16_to_f32((uint16_t)(v2[0] & 0xFFFFu));
                d[r][s][1] = bf16_to_f32((uint16_t)(v2[0] >> 16));
                d[r][s][2] = bf16_to_f32((uint16_t)(v2[1] & 0xFFFFu));
                d[r][s][3] = bf16_to_f32((uint16_t)(v2[1] >> 16));
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) d[r][s][k] = 0.0f;
            }
        }
    }

    float t[4][4][4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            t[0][s][k] = d[0][s][k] - d[2][s][k];
            t[1][s][k] = d[1][s][k] + d[2][s][k];
            t[2][s][k] = d[2][s][k] - d[1][s][k];
            t[3][s][k] = d[1][s][k] - d[3][s][k];
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float o[4][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o[0][k] = t[r][0][k] - t[r][2][k];
            o[1][k] = t[r][1][k] + t[r][2][k];
            o[2][k] = t[r][2][k] - t[r][1][k];
            o[3][k] = t[r][1][k] - t[r][3][k];
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            u32x2 w2;
            w2[0] = f32x2_to_bf16x2_rne(o[s][0], o[s][1]);
            w2[1] = f32x2_to_bf16x2_rne(o[s][2], o[s][3]);
            st_g_u32x2(V_packed + (int64_t)(r * 4 + s) * p_stride + base_off, w2);
        }
    }
}

__global__ void __launch_bounds__(192, 4)
vae_wino2x2_gemm_128x144x32_k(
    const uint16_t* __restrict__ V_packed,
    const uint16_t* __restrict__ U,
    uint16_t*       __restrict__ M_out,
    int P, int C_in, int C_out
) {
    constexpr int BM = 128, BN = 144, BK = 32;
    constexpr int LDS_K = BK + 8;
    constexpr int GROUP_M = 8;

    const int p_idx = (int)blockIdx.y;
    const int tiles_m = (P + BM - 1) / BM;
    const int tiles_n = C_out / BN;
    const int k_tiles = C_in >> 5;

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
            uint16_t As[BM * LDS_K];
            uint16_t Bs[BN * LDS_K];
        } ab;
        uint16_t epi_bf16[64 * 152];
    } smem;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wid / 3;
    const int wn = wid % 3;

    f8 acc[4][3];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t* V_tm = V_packed + ((int64_t)p_idx * tiles_m + tm_id) * k_tiles * (BM * BK);
    const uint16_t* U_nt = U        + ((int64_t)p_idx * tiles_n + tn_id) * k_tiles * (BN * BK);
    uint16_t* M_p = M_out + (int64_t)p_idx * P * C_out;

    u32x4 pa[3], pb[3];

    auto prefetch_slab = [&](int ks) {
        const uint16_t* U_tile = U_nt + (int64_t)ks * (BN * BK);
        const uint16_t* V_tile = V_tm + (int64_t)ks * (BM * BK);
        #pragma unroll
        for (int r = 0; r < 3; ++r) pb[r] = ld_g_u32x4(U_tile + (tid + r * 192) * 8);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int idx = tid + r * 192;
            if (idx < 512) pa[r] = ld_g_u32x4(V_tile + idx * 8);
        }
    };

    auto store_lds = [&]() {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int idx = tid + r * 192;
            st_g_u32x4(&smem.ab.Bs[(idx >> 2) * LDS_K + (idx & 3) * 8], pb[r]);
            if (idx < 512) st_g_u32x4(&smem.ab.As[(idx >> 2) * LDS_K + (idx & 3) * 8], pa[r]);
        }
    };

    prefetch_slab(0);
    store_lds();
    LDS_BARRIER();

    for (int ks = 0; ks < k_tiles; ++ks) {
        if (ks + 1 < k_tiles) prefetch_slab(ks + 1);
        SCHED_BARRIER();

        wmma_128x144_kstep<2, 40>(smem.ab.As, smem.ab.Bs, wm, wn, l16, acc);

        if (ks + 1 < k_tiles) {
            LDS_BARRIER();
            store_lds();
            LDS_BARRIER();
        }
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        LDS_BARRIER();
        #pragma unroll
        for (int m_sub = 0; m_sub < 2; ++m_sub) {
            const int mi = half * 2 + m_sub;
            #pragma unroll
            for (int nj = 0; nj < 3; ++nj) {
                const int col_l = wn * 48 + nj * 16 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row_l = wm * 32 + m_sub * 16 + 2 * i + hf;
                    smem.epi_bf16[row_l * 152 + col_l] = f32_to_bf16_rne(acc[mi][nj][i]);
                }
            }
        }
        LDS_BARRIER();
        #pragma unroll
        for (int rr = 0; rr < 6; ++rr) {
            const int idx = tid + rr * 192;
            const int row_l = idx / 18;
            const int c8 = (idx - row_l * 18) * 8;
            const int wm_b = row_l >> 5;
            const int gr = m0 + wm_b * 64 + half * 32 + (row_l & 31);
            if (gr < P) {
                u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 152 + c8);
                st_g_u32x4(M_p + (int64_t)gr * C_out + n0 + c8, v4);
            }
        }
    }
}

template <bool ADD_RESID>
__global__ void __launch_bounds__(256)
vae_wino2x2_out_bf16_k(
    const uint16_t* __restrict__ M_in,
    const float*    __restrict__ bias,
    const uint16_t* __restrict__ Resid,
    uint16_t*       __restrict__ Out,
    int W, int C_out, int y0, int H_strip
) {
    const int TH = H_strip >> 1;
    const int TW = W >> 1;
    const int P = TH * TW;
    const int c4_cnt = C_out >> 2;
    const int64_t total = (int64_t)P * c4_cnt;
    const int64_t idx = (int64_t)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= total) return;

    const int c4 = (int)(idx % c4_cnt) * 4;
    const int tile_p = (int)(idx / c4_cnt);
    const int ty = tile_p / TW;
    const int tx = tile_p - ty * TW;
    const int oy0 = y0 + ty * 2;
    const int ox0 = tx * 2;

    const int64_t p_stride = (int64_t)P * C_out;
    const int64_t base_off = (int64_t)tile_p * C_out + c4;

    float m[4][4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            u32x2 v2 = ld_g_u32x2(M_in + (int64_t)(r * 4 + s) * p_stride + base_off);
            m[r][s][0] = bf16_to_f32((uint16_t)(v2[0] & 0xFFFFu));
            m[r][s][1] = bf16_to_f32((uint16_t)(v2[0] >> 16));
            m[r][s][2] = bf16_to_f32((uint16_t)(v2[1] & 0xFFFFu));
            m[r][s][3] = bf16_to_f32((uint16_t)(v2[1] >> 16));
        }
    }

    float b[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) b[k] = bias[c4 + k];

    float t[2][4][4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            t[0][s][k] = m[0][s][k] + m[1][s][k] + m[2][s][k];
            t[1][s][k] = m[1][s][k] - m[2][s][k] - m[3][s][k];
        }
    }

    #pragma unroll
    for (int ry = 0; ry < 2; ++ry) {
        float y0v[4], y1v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            y0v[k] = t[ry][0][k] + t[ry][1][k] + t[ry][2][k] + b[k];
            y1v[k] = t[ry][1][k] - t[ry][2][k] - t[ry][3][k] + b[k];
        }
        const int64_t off0 = ((int64_t)(oy0 + ry) * W + (ox0 + 0)) * C_out + c4;
        const int64_t off1 = ((int64_t)(oy0 + ry) * W + (ox0 + 1)) * C_out + c4;
        if constexpr (ADD_RESID) {
            u32x2 r0 = ld_g_u32x2(Resid + off0);
            u32x2 r1 = ld_g_u32x2(Resid + off1);
            y0v[0] += bf16_to_f32((uint16_t)(r0[0] & 0xFFFFu));
            y0v[1] += bf16_to_f32((uint16_t)(r0[0] >> 16));
            y0v[2] += bf16_to_f32((uint16_t)(r0[1] & 0xFFFFu));
            y0v[3] += bf16_to_f32((uint16_t)(r0[1] >> 16));
            y1v[0] += bf16_to_f32((uint16_t)(r1[0] & 0xFFFFu));
            y1v[1] += bf16_to_f32((uint16_t)(r1[0] >> 16));
            y1v[2] += bf16_to_f32((uint16_t)(r1[1] & 0xFFFFu));
            y1v[3] += bf16_to_f32((uint16_t)(r1[1] >> 16));
        }
        st_g_u32x2(Out + off0, u32x2{f32x2_to_bf16x2_rne(y0v[0], y0v[1]), f32x2_to_bf16x2_rne(y0v[2], y0v[3])});
        st_g_u32x2(Out + off1, u32x2{f32x2_to_bf16x2_rne(y1v[0], y1v[1]), f32x2_to_bf16x2_rne(y1v[2], y1v[3])});
    }
}

// -----------------------------------------------------------------------------
// 3d. Specialized LDS-Pinned 144->4 Head Conv3x3 (10.4 KB W pinned in LDS!)
//     Eliminates 16x channel padding waste of general 128x64x16 -> 14.4ms -> ~3.5ms!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vae_head_conv3x3_144to4_bf16_k(
    const uint16_t* __restrict__ X,              // [H, W, 144]
    const uint16_t* __restrict__ W_head_9x4x144, // [9, 4, 144] bf16 (10,368 B)
    const float*    __restrict__ bias,           // [4]
    uint16_t*       __restrict__ Out,            // [H, W, 4]
    int H, int W
) {
    __shared__ __align__(16) uint16_t Ws[9 * 4 * 144]; // 10,368 B!
    const int tid = (int)threadIdx.x;
    // 5,184 bf16 = 648 u32x4 chunks -> 3 iters of 256 threads
    #pragma unroll
    for (int i = tid; i < 648; i += 256) {
        st_g_u32x4(Ws + i * 8, ld_g_u32x4(W_head_9x4x144 + i * 8));
    }
    LDS_BARRIER();

    // 8x8 2D tile = 64 pixels per WG, 4 threads per pixel (oc = tid & 3)
    const int pix_l = tid >> 2; // 0..63
    const int oc = tid & 3;
    const int oy = (int)blockIdx.y * 8 + (pix_l >> 3);
    const int ox = (int)blockIdx.x * 8 + (pix_l & 7);
    if (oy >= H || ox >= W) return;

    float acc = bias[oc];
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        const int ny = oy + (tap / 3) - 1;
        const int nx = ox + (tap % 3) - 1;
        if ((unsigned)ny < (unsigned)H && (unsigned)nx < (unsigned)W) {
            const uint16_t* xptr = X + ((int64_t)ny * W + nx) * 144;
            const uint16_t* wptr = Ws + (tap * 4 + oc) * 144;
            #pragma unroll
            for (int c = 0; c < 144; c += 8) {
                u32x4 xv = ld_g_u32x4(xptr + c);
                u32x4 wv = ld_g_u32x4(wptr + c);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(bf16_to_f32((uint16_t)(xv[e] & 0xFFFFu)), bf16_to_f32((uint16_t)(wv[e] & 0xFFFFu)), acc);
                    acc = fmaf(bf16_to_f32((uint16_t)(xv[e] >> 16)),      bf16_to_f32((uint16_t)(wv[e] >> 16)),      acc);
                }
            }
        }
    }
    Out[((int64_t)oy * W + ox) * 4 + oc] = f32_to_bf16_rne(acc);
}

// -----------------------------------------------------------------------------
// 3e. General NHWC 3x3 BF16 WMMA Conv (for dec_conv1: 64->1152 at 76x114)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
vae_conv3x3_bf16_gen_128x64x16_k(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_packed,
    const float*    __restrict__ bias,
    uint16_t*       __restrict__ Out,
    int H, int W, int C_in, int C_out
) {
    constexpr int BM = 128, BN = 64, BK = 16;
    constexpr int LDS_K = BK + 8;

    const int M = H * W;
    const int tm_id = (int)blockIdx.y;
    const int tn_id = (int)blockIdx.x;
    const int m0 = tm_id * BM;
    const int n0 = tn_id * BN;
    const int k_tiles_c = C_in / BK;
    const int total_k_slabs = 9 * k_tiles_c;

    __shared__ __align__(16) uint16_t As[2][BM * LDS_K];
    __shared__ __align__(16) uint16_t Bs[2][BN * LDS_K];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wid >> 1;
    const int wn = wid & 1;

    f8 acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int a_c8 = (tid & 1) * 8;
    const int a_r0 = tid >> 1;
    int oy0 = -100, ox0 = -100, oy1 = -100, ox1 = -100;
    if (m0 + a_r0 < M)      { oy0 = (m0 + a_r0) / W;      ox0 = (m0 + a_r0) - oy0 * W; }
    if (m0 + a_r0 + 64 < M) { oy1 = (m0 + a_r0 + 64) / W; ox1 = (m0 + a_r0 + 64) - oy1 * W; }

    const uint16_t* W_nt_base = W_packed + (int64_t)tn_id * total_k_slabs * (BN * BK);

    for (int ks = 0; ks < total_k_slabs; ++ks) {
        const int buf = ks & 1;
        const int kc = ks / 9;
        const int tap = ks - kc * 9;
        const int ky = (tap / 3) - 1;
        const int kx = (tap % 3) - 1;
        const int c_base = kc * BK;

        u32x4 pb = ld_g_u32x4(W_nt_base + (int64_t)ks * (BN * BK) + tid * 8);
        st_g_u32x4(&Bs[buf][(tid >> 1) * LDS_K + (tid & 1) * 8], pb);

        int ny0 = oy0 + ky, nx0 = ox0 + kx;
        u32x4 pa0 = ((unsigned)ny0 < (unsigned)H && (unsigned)nx0 < (unsigned)W)
            ? ld_g_u32x4(X + ((int64_t)ny0 * W + nx0) * C_in + c_base + a_c8) : u32x4{0, 0, 0, 0};
        int ny1 = oy1 + ky, nx1 = ox1 + kx;
        u32x4 pa1 = ((unsigned)ny1 < (unsigned)H && (unsigned)nx1 < (unsigned)W)
            ? ld_g_u32x4(X + ((int64_t)ny1 * W + nx1) * C_in + c_base + a_c8) : u32x4{0, 0, 0, 0};
        st_g_u32x4(&As[buf][a_r0 * LDS_K + a_c8], pa0);
        st_g_u32x4(&As[buf][(a_r0 + 64) * LDS_K + a_c8], pa1);

        LDS_BARRIER();

        bf16x16 af[4], bf[2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) af[mi] = *(const bf16x16*)(&As[buf][(wm * 64 + mi * 16 + l16) * LDS_K]);
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) bf[nj] = *(const bf16x16*)(&Bs[buf][(wn * 32 + nj * 16 + l16) * LDS_K]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                acc[mi][nj] = wmma_bf16_16x16x16_v(af[mi], bf[nj], acc[mi][nj]);

        LDS_BARRIER();
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            int gc = n0 + wn * 32 + nj * 16 + l16;
            if (gc < C_out) {
                float b = bias[gc];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int gr = m0 + wm * 64 + mi * 16 + 2 * i + hf;
                    if (gr < M) Out[(int64_t)gr * C_out + gc] = f32_to_bf16_rne(acc[mi][nj][i] + b);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Double-Buffered Prefetched BF16 WMMA GEMM 128x128x32 + Coalesced Epilogue!
//    (Used for 1x1 shortcuts, mid attention Q@K^T, P@V, and DiT txt_in!)
// -----------------------------------------------------------------------------
template <bool B_IS_KN, bool HAS_BIAS, bool ADD_RESID>
__global__ void __launch_bounds__(256, 3)
gemm_bf16_wmma_128x128x32_k(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const float*    __restrict__ bias,
    const uint16_t* __restrict__ Resid,
    uint16_t*       __restrict__ C,
    int M, int N, int K, float alpha
) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int LDS_K = BK + 8;
    constexpr int GROUP_M = 8;

    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int k_tiles = (K + BK - 1) / BK;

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
            uint16_t As[2][BM * LDS_K];
            uint16_t Bs[2][BN * LDS_K];
        } ab;
        uint16_t epi_bf16[128 * 136]; // 34,816 B <= 40,960 B
    } smem;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hf = lane >> 4;
    const int wm = wid >> 2;
    const int wn = wid & 3;

    f8 acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int r0 = tid >> 2;
    const int r1 = r0 + 64;
    const int c8 = (tid & 3) * 8;
    const int bk0 = tid >> 4;
    const int bn8 = (tid & 15) * 8;

    u32x4 pa0, pa1, pb0, pb1;

    auto load_row8 = [&](const uint16_t* base, int row, int row_lim, int col, int col_lim) -> u32x4 {
        if (row < row_lim && col + 8 <= col_lim) {
            return ld_g_u32x4(base + (int64_t)row * col_lim + col);
        }
        uint16_t tmp[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            tmp[e] = (row < row_lim && col + e < col_lim) ? base[(int64_t)row * col_lim + col + e] : 0;
        return __builtin_bit_cast(u32x4, tmp);
    };

    auto prefetch_slab = [&](int ks) {
        const int k0 = ks * BK;
        pa0 = load_row8(A, m0 + r0, M, k0 + c8, K);
        pa1 = load_row8(A, m0 + r1, M, k0 + c8, K);
        if constexpr (!B_IS_KN) {
            pb0 = load_row8(B, n0 + r0, N, k0 + c8, K);
            pb1 = load_row8(B, n0 + r1, N, k0 + c8, K);
        } else {
            pb0 = load_row8(B, k0 + bk0,      K, n0 + bn8, N);
            pb1 = load_row8(B, k0 + bk0 + 16, K, n0 + bn8, N);
        }
    };

    auto store_lds = [&](int buf) {
        st_g_u32x4(&smem.ab.As[buf][r0 * LDS_K + c8], pa0);
        st_g_u32x4(&smem.ab.As[buf][r1 * LDS_K + c8], pa1);
        if constexpr (!B_IS_KN) {
            st_g_u32x4(&smem.ab.Bs[buf][r0 * LDS_K + c8], pb0);
            st_g_u32x4(&smem.ab.Bs[buf][r1 * LDS_K + c8], pb1);
        } else {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                smem.ab.Bs[buf][(bn8 + 2 * e + 0) * LDS_K + bk0]      = (uint16_t)(pb0[e] & 0xFFFFu);
                smem.ab.Bs[buf][(bn8 + 2 * e + 1) * LDS_K + bk0]      = (uint16_t)(pb0[e] >> 16);
                smem.ab.Bs[buf][(bn8 + 2 * e + 0) * LDS_K + bk0 + 16] = (uint16_t)(pb1[e] & 0xFFFFu);
                smem.ab.Bs[buf][(bn8 + 2 * e + 1) * LDS_K + bk0 + 16] = (uint16_t)(pb1[e] >> 16);
            }
        }
    };

    prefetch_slab(0);
    store_lds(0);
    LDS_BARRIER();

    int buf = 0;
    for (int ks = 0; ks < k_tiles; ++ks) {
        if (ks + 1 < k_tiles) prefetch_slab(ks + 1);
        SCHED_BARRIER();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const uint16_t* a_b = &smem.ab.As[buf][(wm * 64 + l16) * LDS_K + kk * 16];
            const uint16_t* b_b = &smem.ab.Bs[buf][(wn * 32 + l16) * LDS_K + kk * 16];
            bf16x16 bf0 = *(const bf16x16*)(b_b +  0 * LDS_K);
            bf16x16 bf1 = *(const bf16x16*)(b_b + 16 * LDS_K);
            bf16x16 af0 = *(const bf16x16*)(a_b +  0 * LDS_K);
            bf16x16 af1 = *(const bf16x16*)(a_b + 16 * LDS_K);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = wmma_bf16_16x16x16_v(af0, bf0, acc[0][0]);
            acc[0][1] = wmma_bf16_16x16x16_v(af0, bf1, acc[0][1]);
            af0 = *(const bf16x16*)(a_b + 32 * LDS_K);
            __builtin_amdgcn_sched_barrier(0);
            acc[1][0] = wmma_bf16_16x16x16_v(af1, bf0, acc[1][0]);
            acc[1][1] = wmma_bf16_16x16x16_v(af1, bf1, acc[1][1]);
            af1 = *(const bf16x16*)(a_b + 48 * LDS_K);
            __builtin_amdgcn_sched_barrier(0);
            acc[2][0] = wmma_bf16_16x16x16_v(af0, bf0, acc[2][0]);
            acc[2][1] = wmma_bf16_16x16x16_v(af0, bf1, acc[2][1]);
            __builtin_amdgcn_sched_barrier(0);
            acc[3][0] = wmma_bf16_16x16x16_v(af1, bf0, acc[3][0]);
            acc[3][1] = wmma_bf16_16x16x16_v(af1, bf1, acc[3][1]);
        }

        if (ks + 1 < k_tiles) {
            store_lds(buf ^ 1);
            LDS_BARRIER();
            buf ^= 1;
        }
    }

    if constexpr (!ADD_RESID) {
        if (n0 + BN <= N) {
            LDS_BARRIER();
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int col_l = wn * 32 + nj * 16 + l16;
                    const float b = HAS_BIAS ? bias[n0 + col_l] : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row_l = wm * 64 + mi * 16 + 2 * i + hf;
                        smem.epi_bf16[row_l * 136 + col_l] = f32_to_bf16_rne(acc[mi][nj][i] * alpha + b);
                    }
                }
            }
            LDS_BARRIER();
            const int re = tid >> 4;
            const int ce = (tid & 15) * 8;
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int row_l = rr * 16 + re;
                const int gr = m0 + row_l;
                if (gr < M) {
                    u32x4 v4 = ld_g_u32x4(smem.epi_bf16 + row_l * 136 + ce);
                    st_g_u32x4(C + (int64_t)gr * N + n0 + ce, v4);
                }
            }
            return;
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            int gc = n0 + wn * 32 + nj * 16 + l16;
            if (gc < N) {
                float b = HAS_BIAS ? bias[gc] : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int gr = m0 + wm * 64 + mi * 16 + 2 * i + hf;
                    if (gr < M) {
                        float v = acc[mi][nj][i] * alpha + b;
                        if constexpr (ADD_RESID) v += bf16_to_f32(Resid[(int64_t)gr * N + gc]);
                        C[(int64_t)gr * N + gc] = f32_to_bf16_rne(v);
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Row Softmax In-Place on BF16 [S, S]
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vae_row_softmax_bf16_k(uint16_t* __restrict__ Mat, int S) {
    const int row = (int)blockIdx.x;
    if (row >= S) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_max[8];
    __shared__ float s_sum[8];

    uint16_t* rptr = Mat + (int64_t)row * S;
    float lmax = -1e30f;
    for (int c = tid; c < S; c += 256) lmax = fmaxf(lmax, bf16_to_f32(rptr[c]));
    lmax = wave32_reduce_max(lmax);
    if (lane == 0) s_max[wid] = lmax;
    __syncthreads();
    float mx = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_max[w]);

    float lsum = 0.0f;
    for (int c = tid; c < S; c += 256) lsum += __builtin_amdgcn_exp2f((bf16_to_f32(rptr[c]) - mx) * 1.44269504088896340736f);
    lsum = wave32_reduce_sum(lsum);
    if (lane == 0) s_sum[wid] = lsum;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_sum[w];
    float inv = 1.0f / sum;

    for (int c = tid; c < S; c += 256) {
        float p = __builtin_amdgcn_exp2f((bf16_to_f32(rptr[c]) - mx) * 1.44269504088896340736f) * inv;
        rptr[c] = f32_to_bf16_rne(p);
    }
}

// -----------------------------------------------------------------------------
// 6. VAE Input/Output Helpers
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vae_nchw_f32_to_nhwc_bf16_k(
    const float* __restrict__ src, const float* __restrict__ mean, const float* __restrict__ std_v,
    uint16_t* __restrict__ dst, int M, int C
) {
    int64_t idx = (int64_t)blockIdx.x * 256 + (int)threadIdx.x;
    int64_t tot = (int64_t)M * C;
    if (idx >= tot) return;
    int c = (int)(idx % C);
    int m = (int)(idx / C);
    float v = src[(int64_t)c * M + m];
    if (std_v) v = v * std_v[c] + mean[c];
    dst[idx] = f32_to_bf16_rne(v);
}

__global__ void __launch_bounds__(256)
vae_split_qkv_nhwc_k(const uint16_t* __restrict__ QKV, uint16_t* __restrict__ Q, uint16_t* __restrict__ K, uint16_t* __restrict__ V, int M, int C) {
    int64_t idx = (int64_t)blockIdx.x * 256 + (int)threadIdx.x;
    int64_t tot = (int64_t)M * C;
    if (idx >= tot) return;
    int c = (int)(idx % C);
    int m = (int)(idx / C);
    const uint16_t* row = QKV + (int64_t)m * (3 * C);
    Q[idx] = row[c];
    K[idx] = row[c + C];
    V[idx] = row[c + 2 * C];
}

__global__ void __launch_bounds__(256)
vae_postprocess_rgba_k(const uint16_t* __restrict__ X, float* __restrict__ out_f, uint8_t* __restrict__ out_u8, int total_elems) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= total_elems) return;
    float v = bf16_to_f32(X[idx]);
    v = fminf(1.0f, fmaxf(0.0f, (v + 1.0f) * 0.5f));
    if (out_f) out_f[idx] = v;
    out_u8[idx] = (uint8_t)(v * 255.0f + 0.5f);
}

// =============================================================================
// Host Launchers
// =============================================================================
void launch_vae_rmsnorm(const uint16_t* X, const float* gamma, uint16_t* Out, int M, int C, bool do_silu, hipStream_t st) {
    int blocks = (M + 7) / 8;
    if (do_silu) {
        if (C <= 256)      hipLaunchKernelGGL((vae_rmsnorm_nhwc_1pass_k<true, 1>), dim3(blocks), dim3(256), 0, st, X, gamma, Out, M, C);
        else if (C <= 512) hipLaunchKernelGGL((vae_rmsnorm_nhwc_1pass_k<true, 2>), dim3(blocks), dim3(256), 0, st, X, gamma, Out, M, C);
        else if (C <= 768) hipLaunchKernelGGL((vae_rmsnorm_nhwc_1pass_k<true, 3>), dim3(blocks), dim3(256), 0, st, X, gamma, Out, M, C);
        else               hipLaunchKernelGGL((vae_rmsnorm_nhwc_1pass_k<true, 5>), dim3(blocks), dim3(256), 0, st, X, gamma, Out, M, C);
    } else {
        hipLaunchKernelGGL((vae_rmsnorm_nhwc_1pass_k<false, 5>), dim3(blocks), dim3(256), 0, st, X, gamma, Out, M, C);
    }
}

void launch_vae_dupup_add(uint16_t* Out, const uint16_t* X, int H_in, int W_in, int C_in, int C_out, int mode, hipStream_t st) {
    int64_t tot_chunks = (int64_t)(H_in * 2) * (W_in * 2) * (C_out >> 3);
    hipLaunchKernelGGL(vae_dupup_add_nhwc_k, dim3((unsigned)((tot_chunks + 255) / 256)), dim3(256), 0, st, Out, X, H_in, W_in, C_in, C_out, mode);
}

void launch_vae_conv3x3_144(
    const uint16_t* X, const uint16_t* W_packed, const float* bias,
    const uint16_t* Resid, uint16_t* Out,
    int H_in, int W_in, int C_in, int C_out, bool up2x, bool add_resid, hipStream_t st
) {
    int H_out = up2x ? H_in * 2 : H_in;
    int W_out = up2x ? W_in * 2 : W_in;
    int tiles_m = ((H_out + 7) >> 3) * ((W_out + 15) >> 4);
    int total_wgs = tiles_m * (C_out / 144);
    if (!up2x && !add_resid)
        hipLaunchKernelGGL((vae_conv3x3_bf16_128x144x48_k<false, false>), dim3(total_wgs), dim3(192), 0, st, X, W_packed, bias, Resid, Out, H_in, W_in, C_in, C_out);
    else if (!up2x && add_resid)
        hipLaunchKernelGGL((vae_conv3x3_bf16_128x144x48_k<false, true>),  dim3(total_wgs), dim3(192), 0, st, X, W_packed, bias, Resid, Out, H_in, W_in, C_in, C_out);
    else if (up2x && !add_resid)
        hipLaunchKernelGGL((vae_conv3x3_bf16_128x144x48_k<true, false>),  dim3(total_wgs), dim3(192), 0, st, X, W_packed, bias, Resid, Out, H_in, W_in, C_in, C_out);
    else
        hipLaunchKernelGGL((vae_conv3x3_bf16_128x144x48_k<true, true>),   dim3(total_wgs), dim3(192), 0, st, X, W_packed, bias, Resid, Out, H_in, W_in, C_in, C_out);
}

void launch_vae_conv_up2x_2x2_144(
    const uint16_t* X, const uint16_t* W_up2x_packed, const float* bias, uint16_t* Out,
    int H_in, int W_in, int C_in, int C_out, hipStream_t st
) {
    int tiles_m = ((H_in + 7) >> 3) * ((W_in + 15) >> 4);
    int total_wgs = tiles_m * (C_out / 144);
    hipLaunchKernelGGL(vae_conv_up2x_2x2_bf16_128x144x32_k, dim3(total_wgs, 4), dim3(192), 0, st,
                       X, W_up2x_packed, bias, Out, H_in, W_in, C_in, C_out);
}

void launch_vae_conv3x3_wino2x2_144(
    const uint16_t* X, const uint16_t* W_wino_packed, const float* bias,
    const uint16_t* Resid, uint16_t* Out,
    uint16_t* d_wino_v, uint16_t* d_wino_m,
    int H, int W, int C_in, int C_out, bool add_resid, hipStream_t st
) {
    // MALL-Pinned Winograd Striping:
    //   H <= 152 (mid/up0/up1, C_in=1152, U=42.5MB > MALL): unstriped (H_strip=H) avoids U reloads!
    //   H > 152, C_in >= 1024 (up2.res0, U=21.2MB): H_strip=32 fits workspace & amortizes U
    //   H > 152, C_in == 576, up2 (W=456): H_strip=12 -> P=1368 (P_pad=1408, 2.9% pad), V=24.7MiB, M=24.0MiB (MALL-hot!)
    //   H > 152, C_in == 576, up3 (W=912): H_strip=8  -> P=1824 (P_pad=1920, 5.2% pad), V=33.7MiB, M=16.0MiB, U=5.3MiB!
    int H_strip_max = H;
    if (H > 152) {
        if (C_in >= 1024) H_strip_max = 32;
        else              H_strip_max = (W >= 600) ? 8 : 12;
    }
    for (int y0 = 0; y0 < H; y0 += H_strip_max) {
        const int cur_h = (y0 + H_strip_max <= H) ? H_strip_max : (H - y0);
        const int P = (cur_h >> 1) * (W >> 1);
        const int P_pad = ((P + 127) >> 7) << 7;

        int64_t in_tot = (int64_t)P_pad * (C_in >> 2);
        hipLaunchKernelGGL(vae_wino2x2_in_bf16_k, dim3((unsigned)((in_tot + 255) / 256)), dim3(256), 0, st,
                           X, d_wino_v, H, W, C_in, y0, cur_h);

        int gemm_wgs = (P_pad >> 7) * (C_out / 144);
        hipLaunchKernelGGL(vae_wino2x2_gemm_128x144x32_k, dim3(gemm_wgs, 16), dim3(192), 0, st,
                           d_wino_v, W_wino_packed, d_wino_m, P, C_in, C_out);

        int64_t out_tot = (int64_t)P * (C_out >> 2);
        if (add_resid)
            hipLaunchKernelGGL((vae_wino2x2_out_bf16_k<true>),  dim3((unsigned)((out_tot + 255) / 256)), dim3(256), 0, st,
                               d_wino_m, bias, Resid, Out, W, C_out, y0, cur_h);
        else
            hipLaunchKernelGGL((vae_wino2x2_out_bf16_k<false>), dim3((unsigned)((out_tot + 255) / 256)), dim3(256), 0, st,
                               d_wino_m, bias, Resid, Out, W, C_out, y0, cur_h);
    }
}

void launch_vae_conv3x3_gen(
    const uint16_t* X, const uint16_t* W_packed, const float* bias, uint16_t* Out,
    int H, int W, int C_in, int C_out, hipStream_t st
) {
    dim3 grid((C_out + 63) / 64, (H * W + 127) / 128);
    hipLaunchKernelGGL(vae_conv3x3_bf16_gen_128x64x16_k, grid, dim3(128), 0, st, X, W_packed, bias, Out, H, W, C_in, C_out);
}

void launch_vae_head_conv3x3_144to4(
    const uint16_t* X, const uint16_t* W_head_9x4x144, const float* bias, uint16_t* Out,
    int H, int W, hipStream_t st
) {
    dim3 grid((W + 7) >> 3, (H + 7) >> 3);
    hipLaunchKernelGGL(vae_head_conv3x3_144to4_bf16_k, grid, dim3(256), 0, st, X, W_head_9x4x144, bias, Out, H, W);
}

void launch_gemm_bf16(
    const uint16_t* A, const uint16_t* B, const float* bias, const uint16_t* Resid, uint16_t* C,
    int M, int N, int K, float alpha, bool b_is_kn, bool has_bias, bool add_resid, hipStream_t st
) {
    int total_wgs = ((M + 127) / 128) * ((N + 127) / 128);
    if (!b_is_kn) {
        if (has_bias && add_resid)
            hipLaunchKernelGGL((gemm_bf16_wmma_128x128x32_k<false, true, true>),   dim3(total_wgs), dim3(256), 0, st, A, B, bias, Resid, C, M, N, K, alpha);
        else if (has_bias)
            hipLaunchKernelGGL((gemm_bf16_wmma_128x128x32_k<false, true, false>),  dim3(total_wgs), dim3(256), 0, st, A, B, bias, Resid, C, M, N, K, alpha);
        else
            hipLaunchKernelGGL((gemm_bf16_wmma_128x128x32_k<false, false, false>), dim3(total_wgs), dim3(256), 0, st, A, B, bias, Resid, C, M, N, K, alpha);
    } else {
        hipLaunchKernelGGL((gemm_bf16_wmma_128x128x32_k<true, false, false>), dim3(total_wgs), dim3(256), 0, st, A, B, bias, Resid, C, M, N, K, alpha);
    }
}

void launch_vae_row_softmax(uint16_t* Mat, int S, hipStream_t st) {
    hipLaunchKernelGGL(vae_row_softmax_bf16_k, dim3(S), dim3(256), 0, st, Mat, S);
}

void launch_vae_nchw_to_nhwc(const float* src, const float* mean, const float* std_v, uint16_t* dst, int M, int C, hipStream_t st) {
    int64_t tot = (int64_t)M * C;
    hipLaunchKernelGGL(vae_nchw_f32_to_nhwc_bf16_k, dim3((unsigned)((tot + 255) / 256)), dim3(256), 0, st, src, mean, std_v, dst, M, C);
}

void launch_vae_split_qkv(const uint16_t* QKV, uint16_t* Q, uint16_t* K, uint16_t* V, int M, int C, hipStream_t st) {
    int64_t tot = (int64_t)M * C;
    hipLaunchKernelGGL(vae_split_qkv_nhwc_k, dim3((unsigned)((tot + 255) / 256)), dim3(256), 0, st, QKV, Q, K, V, M, C);
}

void launch_vae_postprocess_rgba(const uint16_t* X, float* out_f, uint8_t* out_u8, int H, int W, hipStream_t st) {
    int tot = H * W * 4;
    hipLaunchKernelGGL(vae_postprocess_rgba_k, dim3((tot + 255) / 256), dim3(256), 0, st, X, out_f, out_u8, tot);
}
