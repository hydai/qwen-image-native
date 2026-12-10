#include "common.h"

// =============================================================================
// RDNA 3.5 (gfx1151) Hand-Written BF16 WMMA FlashAttention Kernels (Wave-4b)
//
// Head-Major [H=32, S, D=128] Q/K/V layout (256B contiguous stride -> 87% L2Hit!)
// A/B Variants (ALL <= 192 VGPR, full 8w/SIMD, SPILL = 0):
//   - var=0: NW=16, BN=16, waves 0..7 load coalesced K+V (waves 8..15 overlap QK^T!) + ping-pong
//   - var=1: NW=16, BN=16, waves 0..7 K / waves 0..3 V (waves 8..15 overlap QK^T!) + ping-pong
//   - var=2: NW=16, BN=32, Head-Major 2x fewer barriers + streamed pb + ping-pong
// =============================================================================

struct FAParams {
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    uint16_t* o;
    int64_t ldq, ldk, ldv, ldo;
    int64_t hsq, hsk, hsv;
    int Sq, Sk, H;
    float scale_log2e; // (1/sqrt(D)) * log2(e)
};

static __device__ __forceinline__ f8 wmma_bf16_16x16x16(bf16x16 a, bf16x16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

static __device__ __forceinline__ uint32_t round_pack_bf16_pos(float a, float b) {
    const uint32_t ua = __float_as_uint(a) + 0x8000u;
    const uint32_t ub = __float_as_uint(b) + 0x8000u;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

static __device__ __forceinline__ bf16x16 pack_exp_pb(
    const f8& sv, float c, float mc, int hf, float& ps_acc
) {
    float e[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        e[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(sv[i], c, -mc));
    }
    uint32_t pw[8];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const uint32_t own = round_pack_bf16_pos(e[i], e[i + 1]);
        ps_acc += e[i] + e[i + 1];
        const uint32_t oth = swap16_u32(own);
        const uint32_t hi = hf ? own : oth;
        const uint32_t lo = hf ? oth : own;
        pw[i + 0] = __builtin_amdgcn_perm(hi, lo, 0x05040100u);
        pw[i + 1] = __builtin_amdgcn_perm(hi, lo, 0x07060302u);
    }
    return __builtin_bit_cast(bf16x16, pw);
}

// MODE=0: waves 0..7 load BOTH coalesced K & V (1 u32x4 each + swap16 V^T), waves 8..15 overlap QK^T!
// MODE=1: waves 0..7 load K, waves 0..3 load 2xV (no swap16), waves 8..15 overlap QK^T!
template <bool CAUSAL, int MODE, bool PINGPONG>
__device__ __forceinline__ void fa_bf16_nw16_bn16_body(const FAParams& p) {
    constexpr int D = 128, BN = 16, BM = 256;
    constexpr int KS = D + 8;  // 136 bf16
    constexpr int VS = BN + 8; // 24 bf16

    __shared__ __align__(16) uint16_t Ks[2][BN * KS];
    __shared__ __align__(16) uint16_t Vt[2][D * VS];

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int w = __builtin_amdgcn_readfirstlane(t >> 5);
    const int col = lane & 15;
    const int hf = lane >> 4;
    const int q0 = (int)blockIdx.x * BM;
    const int h = (int)blockIdx.y;
    const int Sq = p.Sq;
    const int Sk = p.Sk;
    const float c = p.scale_log2e;

    bf16x16 qb[8];
    {
        const int row = min(q0 + w * 16 + col, Sq - 1);
        const uint16_t* src = p.q + (int64_t)row * p.ldq + (int64_t)h * p.hsq;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            u32x4 x0 = ld_g_u32x4(src + kk * 16);
            u32x4 x1 = ld_g_u32x4(src + kk * 16 + 8);
            uint32_t tmp[8] = {x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]};
            qb[kk] = __builtin_bit_cast(bf16x16, tmp);
        }
        if constexpr (PINGPONG) asm volatile("" : "+v"(qb[7]));
    }

    const int64_t ldk = p.ldk;
    const int64_t ldv = p.ldv;
    const uint16_t* kbase = p.k + (int64_t)h * p.hsk;
    const uint16_t* vbase = p.v + (int64_t)h * p.hsv;

    u32x4 pk;
    u32x4 pv0, pv1;

    const int k_row = 2 * w + hf;    // 0..15 for w<8
    const int k_d8  = col * 8;       // 0..120
    const int vp_v2 = t & 7;         // 0..7 for w<4 (MODE=1)
    const int vd_v2 = (t >> 3) * 8;  // 0..120 for w<4 (MODE=1)

    const uint16_t* k_tile_ptr = kbase + (int64_t)k_row * ldk + k_d8;
    const uint16_t* v_tile_ptr = (MODE == 0)
        ? (vbase + (int64_t)k_row * ldv + k_d8)
        : (vbase + (int64_t)(2 * vp_v2) * ldv + vd_v2);

    auto gload = [&](int c0) {
        const bool full = (c0 + BN <= Sk);
        const int64_t k_off = (int64_t)c0 * ldk;
        const int64_t v_off = (int64_t)c0 * ldv;
        if constexpr (MODE == 0) {
            if (w < 8) {
                const bool ok = full || (c0 + k_row < Sk);
                pk  = ok ? ld_g_u32x4(k_tile_ptr + k_off) : u32x4{0, 0, 0, 0};
                pv0 = ok ? ld_g_u32x4(v_tile_ptr + v_off) : u32x4{0, 0, 0, 0};
            }
        } else {
            if (w < 8) {
                pk = (full || c0 + k_row < Sk) ? ld_g_u32x4(k_tile_ptr + k_off) : u32x4{0, 0, 0, 0};
            }
            if (w < 4) {
                const uint16_t* vp = v_tile_ptr + v_off;
                pv0 = (full || c0 + 2 * vp_v2 + 0 < Sk) ? ld_g_u32x4(vp) : u32x4{0, 0, 0, 0};
                pv1 = (full || c0 + 2 * vp_v2 + 1 < Sk) ? ld_g_u32x4(vp + ldv) : u32x4{0, 0, 0, 0};
            }
        }
    };

    auto lstore = [&](int buf) {
        if constexpr (MODE == 0) {
            if (w < 8) {
                st_g_u32x4(Ks[buf] + k_row * KS + k_d8, pk);
                const uint32_t o0 = swap16_u32(pv0[0]);
                const uint32_t o1 = swap16_u32(pv0[1]);
                const uint32_t o2 = swap16_u32(pv0[2]);
                const uint32_t o3 = swap16_u32(pv0[3]);
                const uint32_t a0 = hf ? o2 : pv0[0], b0 = hf ? pv0[2] : o0;
                const uint32_t a1 = hf ? o3 : pv0[1], b1 = hf ? pv0[3] : o1;
                const int vd_base = k_d8 + hf * 4;
                *(uint32_t*)(Vt[buf] + (vd_base + 0) * VS + 2 * w) = __builtin_amdgcn_perm(b0, a0, 0x05040100u);
                *(uint32_t*)(Vt[buf] + (vd_base + 1) * VS + 2 * w) = __builtin_amdgcn_perm(b0, a0, 0x07060302u);
                *(uint32_t*)(Vt[buf] + (vd_base + 2) * VS + 2 * w) = __builtin_amdgcn_perm(b1, a1, 0x05040100u);
                *(uint32_t*)(Vt[buf] + (vd_base + 3) * VS + 2 * w) = __builtin_amdgcn_perm(b1, a1, 0x07060302u);
            }
        } else {
            if (w < 8) {
                st_g_u32x4(Ks[buf] + k_row * KS + k_d8, pk);
            }
            if (w < 4) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    *(uint32_t*)(Vt[buf] + (vd_v2 + 2 * e + 0) * VS + 2 * vp_v2) = __builtin_amdgcn_perm(pv1[e], pv0[e], 0x05040100u);
                    *(uint32_t*)(Vt[buf] + (vd_v2 + 2 * e + 1) * VS + 2 * vp_v2) = __builtin_amdgcn_perm(pv1[e], pv0[e], 0x07060302u);
                }
            }
        }
    };

    float m_r = -1e30f;
    float l_r = 0.0f;
    f8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int sk_end = CAUSAL ? min(Sk, q0 + BM) : Sk;
    gload(0);
    lstore(0);
    if (BN < sk_end) gload(BN);
    LDS_BARRIER();

    int buf = 0;
    for (int c0 = 0; c0 < sk_end; c0 += BN, buf ^= 1) {
        if (c0 + BN < sk_end) {
            lstore(buf ^ 1);
            if (c0 + 2 * BN < sk_end) gload(c0 + 2 * BN);
        }

        // ---- QK^T ----
        f8 s0 = f8{0, 0, 0, 0, 0, 0, 0, 0};
        const uint16_t* k_row_lds = Ks[buf] + col * KS;
        if constexpr (PINGPONG) {
            bf16x16 a0 = *(const bf16x16*)(k_row_lds + 0 * 16);
            bf16x16 a1 = *(const bf16x16*)(k_row_lds + 1 * 16);
            __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a0, qb[0], s0); a0 = *(const bf16x16*)(k_row_lds + 2 * 16); __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a1, qb[1], s0); a1 = *(const bf16x16*)(k_row_lds + 3 * 16); __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a0, qb[2], s0); a0 = *(const bf16x16*)(k_row_lds + 4 * 16); __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a1, qb[3], s0); a1 = *(const bf16x16*)(k_row_lds + 5 * 16); __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a0, qb[4], s0); a0 = *(const bf16x16*)(k_row_lds + 6 * 16); __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a1, qb[5], s0); a1 = *(const bf16x16*)(k_row_lds + 7 * 16); __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a0, qb[6], s0); __builtin_amdgcn_sched_barrier(0);
            s0 = wmma_bf16_16x16x16(a1, qb[7], s0);
        } else {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                bf16x16 a = *(const bf16x16*)(k_row_lds + kk * 16);
                s0 = wmma_bf16_16x16x16(a, qb[kk], s0);
            }
        }

        if (CAUSAL || (c0 + BN > Sk)) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kv_idx = c0 + 2 * i + hf;
                bool masked = (kv_idx >= Sk);
                if constexpr (CAUSAL) masked = masked || (kv_idx > (q0 + w * 16 + col));
                if (masked) s0[i] = -1e30f;
            }
        }

        float m0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
        float m1 = fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7]));
        float mx = fmaxf(m0, m1);
        mx = fmaxf(mx, swap16_f32(mx));

        float alpha = 1.0f;
        const bool need = mx > m_r;
        const bool any_need = __builtin_amdgcn_ballot_w32(need) != 0u;
        if (any_need) {
            const float mn = need ? mx : m_r;
            alpha = __builtin_amdgcn_exp2f((m_r - mn) * c);
            m_r = mn;
        }
        const float mc = m_r * c;

        float ps = 0.0f;
        bf16x16 pb = pack_exp_pb(s0, c, mc, hf, ps);
        ps += swap16_f32(ps);
        l_r = l_r * alpha + ps;

        if (any_need) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        }

        // ---- PV ----
        const uint16_t* v_col_lds = Vt[buf] + col * VS;
        if constexpr (PINGPONG) {
            bf16x16 v0 = *(const bf16x16*)(v_col_lds + 0 * 16 * VS);
            bf16x16 v1 = *(const bf16x16*)(v_col_lds + 1 * 16 * VS);
            __builtin_amdgcn_sched_barrier(0);
            acc[0] = wmma_bf16_16x16x16(v0, pb, acc[0]); v0 = *(const bf16x16*)(v_col_lds + 2 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[1] = wmma_bf16_16x16x16(v1, pb, acc[1]); v1 = *(const bf16x16*)(v_col_lds + 3 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[2] = wmma_bf16_16x16x16(v0, pb, acc[2]); v0 = *(const bf16x16*)(v_col_lds + 4 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[3] = wmma_bf16_16x16x16(v1, pb, acc[3]); v1 = *(const bf16x16*)(v_col_lds + 5 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[4] = wmma_bf16_16x16x16(v0, pb, acc[4]); v0 = *(const bf16x16*)(v_col_lds + 6 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[5] = wmma_bf16_16x16x16(v1, pb, acc[5]); v1 = *(const bf16x16*)(v_col_lds + 7 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[6] = wmma_bf16_16x16x16(v0, pb, acc[6]); __builtin_amdgcn_sched_barrier(0);
            acc[7] = wmma_bf16_16x16x16(v1, pb, acc[7]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                bf16x16 v = *(const bf16x16*)(v_col_lds + j * 16 * VS);
                acc[j] = wmma_bf16_16x16x16(v, pb, acc[j]);
            }
        }

        LDS_BARRIER();
    }

    const int my_qrow = q0 + w * 16 + col;
    if (my_qrow < Sq) {
        const float inv = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
        const uint32_t hmask = hf ? 0xFFFFFFFFu : 0u;
        uint16_t* dst = p.o + (int64_t)my_qrow * p.ldo + (int64_t)h * D;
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
// Variant 2: NW=16, BN=32 Head-Major (2x fewer barriers, streamed pb, SPILL=0!)
//   Single-buffered Ks[32*136] + Vt[128*40] = 18.9 KB LDS (fits 2 WGs/WGP easily!)
//   OR Double-buffered = 37.9 KB LDS (2 WGs/WGP = 75.8 KB <= 128 KB)!
//   Let's use Double-buffered 37.9 KB with zero spills (vgpr<=192)!
// =============================================================================
__device__ __forceinline__ void fa_bf16_nw16_bn32_body(const FAParams& p) {
    constexpr int D = 128, BN = 32, BM = 256;
    constexpr int KS = D + 8;  // 136 bf16
    constexpr int VS = BN + 8; // 40 bf16

    __shared__ __align__(16) uint16_t Ks[2][BN * KS];
    __shared__ __align__(16) uint16_t Vt[2][D * VS];

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int w = __builtin_amdgcn_readfirstlane(t >> 5);
    const int col = lane & 15;
    const int hf = lane >> 4;
    const int q0 = (int)blockIdx.x * BM;
    const int h = (int)blockIdx.y;
    const int Sq = p.Sq;
    const int Sk = p.Sk;
    const float c = p.scale_log2e;

    bf16x16 qb[8];
    {
        const int row = min(q0 + w * 16 + col, Sq - 1);
        const uint16_t* src = p.q + (int64_t)row * p.ldq + (int64_t)h * p.hsq;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            u32x4 x0 = ld_g_u32x4(src + kk * 16);
            u32x4 x1 = ld_g_u32x4(src + kk * 16 + 8);
            uint32_t tmp[8] = {x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]};
            qb[kk] = __builtin_bit_cast(bf16x16, tmp);
        }
        asm volatile("" : "+v"(qb[7]));
    }

    const int64_t ldk = p.ldk;
    const int64_t ldv = p.ldv;
    const int kv_row = 2 * w + hf; // 0..31
    const int kv_d8  = col * 8;
    const uint16_t* k_tile_ptr = p.k + (int64_t)h * p.hsk + (int64_t)kv_row * ldk + kv_d8;
    const uint16_t* v_tile_ptr = p.v + (int64_t)h * p.hsv + (int64_t)kv_row * ldv + kv_d8;

    u32x4 pk, pv;

    auto gload = [&](int c0) {
        const bool ok = (c0 + BN <= Sk) || (c0 + kv_row < Sk);
        pk = ok ? ld_g_u32x4(k_tile_ptr + (int64_t)c0 * ldk) : u32x4{0, 0, 0, 0};
        pv = ok ? ld_g_u32x4(v_tile_ptr + (int64_t)c0 * ldv) : u32x4{0, 0, 0, 0};
    };

    auto lstore = [&](int buf) {
        st_g_u32x4(Ks[buf] + kv_row * KS + kv_d8, pk);
        const uint32_t o0 = swap16_u32(pv[0]);
        const uint32_t o1 = swap16_u32(pv[1]);
        const uint32_t o2 = swap16_u32(pv[2]);
        const uint32_t o3 = swap16_u32(pv[3]);
        const uint32_t a0 = hf ? o2 : pv[0], b0 = hf ? pv[2] : o0;
        const uint32_t a1 = hf ? o3 : pv[1], b1 = hf ? pv[3] : o1;
        const int vd_base = kv_d8 + hf * 4;
        *(uint32_t*)(Vt[buf] + (vd_base + 0) * VS + 2 * w) = __builtin_amdgcn_perm(b0, a0, 0x05040100u);
        *(uint32_t*)(Vt[buf] + (vd_base + 1) * VS + 2 * w) = __builtin_amdgcn_perm(b0, a0, 0x07060302u);
        *(uint32_t*)(Vt[buf] + (vd_base + 2) * VS + 2 * w) = __builtin_amdgcn_perm(b1, a1, 0x05040100u);
        *(uint32_t*)(Vt[buf] + (vd_base + 3) * VS + 2 * w) = __builtin_amdgcn_perm(b1, a1, 0x07060302u);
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

        f8 s0 = f8{0, 0, 0, 0, 0, 0, 0, 0};
        f8 s1 = f8{0, 0, 0, 0, 0, 0, 0, 0};
        const uint16_t* k0_lds = Ks[buf] + col * KS;
        const uint16_t* k1_lds = k0_lds + 16 * KS;

        bf16x16 a0 = *(const bf16x16*)(k0_lds + 0);
        bf16x16 a1 = *(const bf16x16*)(k1_lds + 0);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            s0 = wmma_bf16_16x16x16(a0, qb[kk], s0);
            if (kk + 1 < 8) a0 = *(const bf16x16*)(k0_lds + (kk + 1) * 16);
            __builtin_amdgcn_sched_barrier(0);
            s1 = wmma_bf16_16x16x16(a1, qb[kk], s1);
            if (kk + 1 < 8) a1 = *(const bf16x16*)(k1_lds + (kk + 1) * 16);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (c0 + BN > Sk) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (c0 +      2 * i + hf >= Sk) s0[i] = -1e30f;
                if (c0 + 16 + 2 * i + hf >= Sk) s1[i] = -1e30f;
            }
        }

        float mx = s0[0];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { mx = fmaxf(mx, s0[i]); mx = fmaxf(mx, s1[i]); }
        mx = fmaxf(mx, swap16_f32(mx));

        float alpha = 1.0f;
        const bool need = mx > m_r;
        const bool any_need = __builtin_amdgcn_ballot_w32(need) != 0u;
        if (any_need) {
            const float mn = need ? mx : m_r;
            alpha = __builtin_amdgcn_exp2f((m_r - mn) * c);
            m_r = mn;
        }
        const float mc = m_r * c;

        if (any_need) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        }

        float ps = 0.0f;
        const uint16_t* v_col_lds = Vt[buf] + col * VS;
        {
            bf16x16 pb = pack_exp_pb(s0, c, mc, hf, ps);
            bf16x16 v0 = *(const bf16x16*)(v_col_lds + 0 * 16 * VS);
            bf16x16 v1 = *(const bf16x16*)(v_col_lds + 1 * 16 * VS);
            __builtin_amdgcn_sched_barrier(0);
            acc[0] = wmma_bf16_16x16x16(v0, pb, acc[0]); v0 = *(const bf16x16*)(v_col_lds + 2 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[1] = wmma_bf16_16x16x16(v1, pb, acc[1]); v1 = *(const bf16x16*)(v_col_lds + 3 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[2] = wmma_bf16_16x16x16(v0, pb, acc[2]); v0 = *(const bf16x16*)(v_col_lds + 4 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[3] = wmma_bf16_16x16x16(v1, pb, acc[3]); v1 = *(const bf16x16*)(v_col_lds + 5 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[4] = wmma_bf16_16x16x16(v0, pb, acc[4]); v0 = *(const bf16x16*)(v_col_lds + 6 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[5] = wmma_bf16_16x16x16(v1, pb, acc[5]); v1 = *(const bf16x16*)(v_col_lds + 7 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[6] = wmma_bf16_16x16x16(v0, pb, acc[6]); __builtin_amdgcn_sched_barrier(0);
            acc[7] = wmma_bf16_16x16x16(v1, pb, acc[7]);
        }
        {
            bf16x16 pb = pack_exp_pb(s1, c, mc, hf, ps);
            const uint16_t* v1_col = v_col_lds + 16;
            bf16x16 v0 = *(const bf16x16*)(v1_col + 0 * 16 * VS);
            bf16x16 v1 = *(const bf16x16*)(v1_col + 1 * 16 * VS);
            __builtin_amdgcn_sched_barrier(0);
            acc[0] = wmma_bf16_16x16x16(v0, pb, acc[0]); v0 = *(const bf16x16*)(v1_col + 2 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[1] = wmma_bf16_16x16x16(v1, pb, acc[1]); v1 = *(const bf16x16*)(v1_col + 3 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[2] = wmma_bf16_16x16x16(v0, pb, acc[2]); v0 = *(const bf16x16*)(v1_col + 4 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[3] = wmma_bf16_16x16x16(v1, pb, acc[3]); v1 = *(const bf16x16*)(v1_col + 5 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[4] = wmma_bf16_16x16x16(v0, pb, acc[4]); v0 = *(const bf16x16*)(v1_col + 6 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[5] = wmma_bf16_16x16x16(v1, pb, acc[5]); v1 = *(const bf16x16*)(v1_col + 7 * 16 * VS); __builtin_amdgcn_sched_barrier(0);
            acc[6] = wmma_bf16_16x16x16(v0, pb, acc[6]); __builtin_amdgcn_sched_barrier(0);
            acc[7] = wmma_bf16_16x16x16(v1, pb, acc[7]);
        }
        ps += swap16_f32(ps);
        l_r = l_r * alpha + ps;

        LDS_BARRIER();
    }

    const int my_qrow = q0 + w * 16 + col;
    if (my_qrow < Sq) {
        const float inv = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
        const uint32_t hmask = hf ? 0xFFFFFFFFu : 0u;
        uint16_t* dst = p.o + (int64_t)my_qrow * p.ldo + (int64_t)h * D;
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

__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 8)))
fa_dit_d128_bf16_nw16_bn16_w8kv_k(const FAParams p) { fa_bf16_nw16_bn16_body<false, 0, true>(p); }

__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 8)))
fa_dit_d128_bf16_nw16_bn16_pp_k(const FAParams p) { fa_bf16_nw16_bn16_body<false, 1, true>(p); }

__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(6, 8)))
fa_dit_d128_bf16_nw16_bn32_k(const FAParams p) { fa_bf16_nw16_bn32_body(p); }

__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 8)))
fa_dit_d128_bf16_causal_k(const FAParams p) { fa_bf16_nw16_bn16_body<true, 0, false>(p); }

// =============================================================================
// Qwen3-VL-8B Text Encoder Causal GQA Attention (FP32, D=128, Hq=32, Hkv=8)
// =============================================================================
__global__ void __launch_bounds__(128)
fa_te_gqa_causal_f32_k(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    int S, int Hq, int Hkv, float scale
) {
    const int wave_global = ((int)blockIdx.x * 4) + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    const int total = S * Hq;
    if (wave_global >= total) return;

    const int q_pos = wave_global / Hq;
    const int hq = wave_global % Hq;
    const int hkv = hq / (Hq / Hkv);

    const float* q_ptr = Q + ((int64_t)q_pos * Hq + hq) * 128;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = q_ptr[lane * 4 + i];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int kv_pos = 0; kv_pos <= q_pos; ++kv_pos) {
        const float* k_ptr = K + ((int64_t)kv_pos * Hkv + hkv) * 128;
        const float* v_ptr = V + ((int64_t)kv_pos * Hkv + hkv) * 128;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * k_ptr[lane * 4 + i];
        dot = wave32_reduce_sum(dot) * scale;

        float new_m = fmaxf(m_max, dot);
        float alpha = expf(m_max - new_m);
        float p = expf(dot - new_m);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * v_ptr[lane * 4 + i];
    }

    float inv = 1.0f / l_sum;
    float* o_ptr = O + ((int64_t)q_pos * Hq + hq) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o_ptr[lane * 4 + i] = acc[i] * inv;
}

void launch_fa_dit_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
    int Sq, int Sk, int H, int D, bool causal, int variant, bool head_major, hipStream_t st
) {
    FAParams p;
    p.q = Q; p.k = K; p.v = V; p.o = O;
    if (head_major) {
        p.ldq = D; p.ldk = D; p.ldv = D;
        p.hsq = (int64_t)Sq * D; p.hsk = (int64_t)Sk * D; p.hsv = (int64_t)Sk * D;
    } else {
        p.ldq = (int64_t)H * D; p.ldk = (int64_t)H * D; p.ldv = (int64_t)H * D;
        p.hsq = D; p.hsk = D; p.hsv = D;
    }
    p.ldo = (int64_t)H * D;
    p.Sq = Sq; p.Sk = Sk; p.H = H;
    p.scale_log2e = (1.0f / sqrtf((float)D)) * 1.44269504088896340736f;

    dim3 grid((Sq + 255) / 256, H);
    if (causal) {
        hipLaunchKernelGGL(fa_dit_d128_bf16_causal_k, grid, dim3(512), 0, st, p);
    } else if (variant == 1) {
        hipLaunchKernelGGL(fa_dit_d128_bf16_nw16_bn32_k, grid, dim3(512), 0, st, p);
    } else if (variant == 2) {
        hipLaunchKernelGGL(fa_dit_d128_bf16_nw16_bn16_w8kv_k, grid, dim3(512), 0, st, p);
    } else {
        // Default winner (var=0): NW=16, BN=16, Head-Major + zero-swap16 V + ping-pong (35.5 ms, 87.5% L2Hit!)
        hipLaunchKernelGGL(fa_dit_d128_bf16_nw16_bn16_pp_k, grid, dim3(512), 0, st, p);
    }
}

void launch_fa_te_gqa_causal_f32(
    const float* Q, const float* K, const float* V, float* O,
    int S, int Hq, int Hkv, hipStream_t st
) {
    int total = S * Hq;
    int blocks = (total + 3) / 4;
    hipLaunchKernelGGL(fa_te_gqa_causal_f32_k, dim3(blocks), dim3(128), 0, st,
                       Q, K, V, O, S, Hq, Hkv, 1.0f / sqrtf(128.0f));
}
