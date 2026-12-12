#ifndef QWEN_METAL_PARAMETERS_H
#include "parameters.h"
#endif
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Store BF16 explicitly so the same checkpoint runs on all Apple silicon.
inline float unpack(ushort x) { return as_type<float>(uint(x) << 16); }
inline ushort pack(float x) {
    uint bits = as_type<uint>(x);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
inline float sigmoid(float x) {
    float e = exp(-abs(x));
    return (x >= 0.f ? 1.f : e) / (1.f + e);
}
inline float silu(float x) { return x * sigmoid(x); }
inline int nibble(uchar byte, uint k) { return int(((byte >> ((k & 1) * 4)) & 15) ^ 8) - 8; }

#define BUF(i) [[buffer(i)]]
#define GROUP [[threadgroup_position_in_grid]]
#define LANE [[thread_index_in_threadgroup]]
#define INDEX [[thread_position_in_grid]]
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)

// Four radix-4 stages, with the negative coefficient on the opposite
// diagonal of each H4 factor. The checkpoints use this regular H256.
inline float convrot(float v, uint tid, threadgroup float* tile) {
    for (uint stride = 1; stride <= 64; stride *= 4) {
        tile[tid] = v;
        SYNC;
        float a = tile[tid ^ stride], b = tile[tid ^ (2 * stride)];
        float c = tile[tid ^ (3 * stride)];
        v = (v + a) + (b - c);
        SYNC;
    }
    return v * 0.0625f;
}

inline float group_sum(float x, uint tid, threadgroup float* sums) {
    float s = simd_sum(x);
    if (!(tid % 32))
        sums[tid / 32] = s;
    SYNC;
    s = simd_sum(tid % 32 < 8 ? sums[tid % 32] : 0.f);
    SYNC;
    return s;
}

kernel void embed(device const int* ids BUF(0), device const char* weights BUF(1),
                  device const float* scales BUF(2), device float* out BUF(3), uint2 pos GROUP,
                  uint tid LANE) {
    threadgroup float tile[256];
    uint col = pos.x * 256 + tid, token = ids[pos.y];
    float v = float(weights[token * 4096 + col]) * scales[token];
    out[pos.y * 4096 + col] = convrot(v, tid, tile);
}

// One group owns a token. INT8 has a scale per row, INT4 per group.
kernel void quantize(device const void* input BUF(0), device const float* weight BUF(1),
                     device const float* smooth BUF(2), device uchar* output BUF(3),
                     device float* scales BUF(4), device ushort* smoothed BUF(5), constant int& K BUF(6),
                     constant int& kind BUF(7), constant int& group_size BUF(8), constant float& eps BUF(9),
                     constant int& smooth_input BUF(10), constant int& save_smoothed BUF(11),
                     uint row GROUP, uint tid LANE, uint grid_rows [[threadgroups_per_grid]]) {
    threadgroup float tile[256], sums[8];
    float values[48]; // max K = 12288
    float sum = 0.f;
    for (int k = tid; k < K; k += 256) {
        uint base = row * K;
        float v;
#ifdef QWEN_METAL_ATTENTION_BENCH
        if (kind == HeadMajorBF16)
            v = unpack(((device const ushort*)input)[((k / 128) * grid_rows + row) * 128 + k % 128]);
        else
#endif
        if (kind == BF16 || kind == AdaLN)
            v = unpack(((device const ushort*)input)[base + k]);
        else {
            device const float* f = (device const float*)input;
            v = kind == SwiGLU ? silu(f[2 * base + k]) * f[2 * base + K + k] : f[base + k];
        }
        values[k / 256] = v;
        sum += v;
    }
    float mean = kind == AdaLN ? group_sum(sum, tid, sums) / K : 0.f;
    float inv = 1;
    if (kind == AdaLN || kind == RMSNorm) {
        float ss = 0;
        for (int j = 0; j < K / 256; ++j) {
            values[j] -= mean;
            ss += values[j] * values[j];
        }
        inv = rsqrt(group_sum(ss, tid, sums) / K + eps);
    }
    float maxabs = 0;
    for (int k = tid; k < K; k += 256) {
        float v = values[k / 256];
        if (kind == AdaLN)
            v *= inv * (1 + weight[k]);
        if (kind == RMSNorm)
            v *= inv * weight[k];
        if (smooth_input)
            v /= smooth[k];
        if (save_smoothed)
            smoothed[row * K + k] = pack(v);
        v = convrot(v, tid, tile);
        if (group_size) {
            float mx = simd_max(abs(v));
            if (!(tid % 32))
                sums[tid / 32] = mx;
            SYNC;
            uint first = tid / group_size * (group_size / 32);
            mx = 1e-8f;
            for (int s = 0; s < group_size / 32; ++s)
                mx = max(mx, sums[first + s]);
            float scale = mx / 7.f;
            if (!(tid % group_size))
                scales[(row * K + k) / group_size] = scale;
            tile[tid] = rint(clamp(v / scale, -7.f, 7.f));
            SYNC;
            if (!(tid % 2))
                output[(row * K + k) / 2] = (int(tile[tid]) & 15) | ((int(tile[tid + 1]) & 15) << 4);
            SYNC;
        } else {
            values[k / 256] = v;
            maxabs = max(maxabs, abs(v));
        }
    }
    if (!group_size) {
        float mx = simd_max(maxabs);
        if (!(tid % 32))
            sums[tid / 32] = mx;
        SYNC;
        mx = simd_max(tid % 32 < 8 ? sums[tid % 32] : 0.f);
        float scale = max(mx / 127.f, 1e-12f);
        if (tid == 0)
            scales[row] = scale;
        for (int k = tid; k < K; k += 256)
            ((device char*)output)[row * K + k] = char(rint(clamp(values[k / 256] / scale, -127.f, 127.f)));
    }
}

// Specialize the BF16 row quantizer for the image MLP. Rotate each 256-value
// segment as it is read, then apply the maximum across the full 12288 channels.
template <int threads>
kernel void mlp_rotate_quant(device const ushort* gated BUF(0), device char* q BUF(1),
                             device float* scales BUF(2), uint row GROUP, uint tid LANE) {
    constexpr int width = 12288, chunks = width / threads, warps = threads / 32;
    threadgroup float tile[threads], peaks[warps];
    float values[chunks], mx = 0.f;
    for (int i = 0; i < chunks; ++i) {
        float v = convrot(unpack(gated[row * width + i * threads + tid]), tid % 256, tile + tid / 256 * 256);
        values[i] = v;
        mx = max(mx, abs(v));
    }
    mx = simd_max(mx);
    if (!(tid % 32)) peaks[tid / 32] = mx;
    SYNC;
    float scale = max(simd_max(tid % 32 < warps ? peaks[tid % 32] : 0.f) / 127.f, 1e-12f);
    if (!tid) scales[row] = scale;
    for (int i = 0; i < chunks; ++i)
        q[row * width + i * threads + tid] = char(rint(clamp(values[i] / scale, -127.f, 127.f)));
}
template [[host_name("mlp_row512")]] kernel void mlp_rotate_quant<512>(
    device const ushort*, device char*, device float*, uint, uint);

inline void store_gated_residual(device ushort* dst, device const float* gate, int idx, int n, float v) {
    dst[idx] = pack(unpack(dst[idx]) + v * gate[n]);
}

inline void store_projection(device void* out, device void* second, device ushort* third,
                             constant Projection& p, int m, int n, float v, int part, thread float& gate) {
    int idx = m * p.n + n;
    switch (p.epilogue) {
    case StoreF32:
        ((device float*)out)[idx] = v;
        break;
    case ResidualF32:
        ((device float*)out)[idx] += v;
        break;
    case GatedResidual:
        store_gated_residual((device ushort*)out, (device const float*)second, idx, n, v);
        break;
    case SplitQKV: {
        int dim = p.n / 3, which = n / dim, c = n % dim;
        device ushort* dst =
            which == 0 ? (device ushort*)out : (which == 1 ? (device ushort*)second : third);
        int stride = which == 0 ? p.m : p.kv_stride;
        int row = m + (which == 0 ? 0 : p.kv_offset);
        int off = p.kv_stride ? (c / 128 * stride + row) * 128 + c % 128 : m * dim + c;
        dst[off] = pack(v);
        break;
    }
    case GateUp:
        if (!part)
            gate = silu(v);
        else
            ((device ushort*)out)[idx - p.n] = pack(gate * v);
        break;
    case StoreBF16:
        ((device ushort*)out)[idx] = pack(v);
    }
}

// Four SIMD-groups share a 32x32 tile. Each computes four 8x8 products.
// Checkpoint weights use the same offline tile packers as HIP. Every
// group of INT4 products gets its own activation and weight scales.
kernel void project(device const uchar* x BUF(0), device const float* xs BUF(1), device const uchar* w BUF(2),
                    device const float* ws BUF(3), device void* out BUF(4), device void* second BUF(5),
                    device ushort* third BUF(6), device const ushort* low_rank BUF(7),
                    device const ushort* down BUF(8), constant Projection& p BUF(9), uint2 tile GROUP,
                    uint lane LANE) {
    threadgroup half a[32 * 32], b[32 * 32];
    threadgroup float product[32 * 32];
    float gate[8];
    const int k_tile = p.group_size ? 128 : 64;
    const int step = p.group_size ? p.group_size : p.k;
    const int m0 = tile.y * 32;
    const int warp = lane / 32, wm = (warp / 2) * 16, wn = (warp % 2) * 16;
    for (int part = 0; part < (p.epilogue == GateUp ? 2 : 1); ++part) {
        const int n0 = tile.x * 32 + part * p.n;
        float values[8] = {};
        for (int g = 0; g < p.k; g += step) {
            simdgroup_float8x8 acc[2][2];
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = simdgroup_float8x8(0.f);
            for (int k = g; k < g + step; k += 32) {
                int r = lane / 4, c = (lane % 4) * 8;
                int m = m0 + r, n = n0 + r, col = k + c;
                uint wi =
                    ((n / p.tile_n * (p.k / k_tile) + col / k_tile) * p.tile_n + n % p.tile_n) * k_tile +
                    col % k_tile;
                uint xi = m * p.k + col;
                for (int j = 0; j < 8; ++j) {
                    int ai = 0, bi;
                    if (p.group_size) {
                        if (m < p.m)
                            ai = nibble(x[(xi + j) / 2], j);
                        bi = nibble(w[(wi + j) / 2], j);
                    } else {
                        if (m < p.m)
                            ai = ((device const char*)x)[xi + j];
                        bi = ((device const char*)w)[wi + j];
                    }
                    a[r * 32 + c + j] = half(ai);
                    b[r * 32 + c + j] = half(bi);
                }
                SYNC;
                for (int kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 lhs[2], rhs[2];
                    for (int i = 0; i < 2; ++i) {
                        simdgroup_load(lhs[i], a + (wm + 8 * i) * 32 + kk, 32);
                        simdgroup_load(rhs[i], b + (wn + 8 * i) * 32 + kk, 32, ulong2(0), true);
                    }
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs[j], acc[i][j]);
                }
                SYNC;
            }
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_store(acc[i][j], product + (wm + 8 * i) * 32 + wn + 8 * j, 32);
            SYNC;
            for (int j = 0; j < 8; ++j) {
                int i = lane + j * 128, m = m0 + i / 32, n = n0 + i % 32;
                if (m < p.m) {
                    int wi =
                        p.group_size ? (n / p.tile_n * (p.k / step) + g / step) * p.tile_n + n % p.tile_n : n;
                    float scale = xs[m * (p.k / step) + g / step] * ws[wi];
                    values[j] += product[i] * scale;
                }
            }
            SYNC;
        }
        for (int j = 0; j < 8; ++j) {
            int i = lane + j * 128, m = m0 + i / 32, n = n0 + i % 32;
            if (m >= p.m)
                continue;
            float v = values[j];
            if (p.has_low_rank) {
                for (int k = 0; k < 32; ++k)
                    v += unpack(low_rank[m * 32 + k]) * unpack(down[n * 32 + k]);
            }
            store_projection(out, second, third, p, m, n, v, part, gate[j]);
        }
    }
}

#ifdef QWEN_TENSOR_INT8
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Keep both operands in checkpoint precision all the way to the integer dot
// product. The cooperative tile feeds the same epilogues as the SIMD path.
template <int BN>
kernel void project_int8_tile(device int8_t* x BUF(0), device const float* xs BUF(1),
                         device int8_t* w BUF(2), device const float* ws BUF(3),
                         device void* out BUF(4), device void* second BUF(5), device ushort* third BUF(6),
                         constant Projection& p BUF(7), uint2 tile GROUP, uint lane LANE) {
    constexpr int BM = 64;
    if constexpr (BN == 128) {
        // Visit adjacent token tiles before moving along the weight matrix.
        constexpr uint group_rows = 8;
        uint cols = (p.n + BN - 1) / BN, rows = (p.m + BM - 1) / BM;
        uint linear = tile.y * cols + tile.x;
        uint first = linear / (group_rows * cols) * group_rows;
        uint height = min(group_rows, rows - first);
        uint local_index = linear % (group_rows * cols);
        tile = uint2(local_index / height, first + local_index % height);
    }
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto lhs = Matrix(x, dextents<int, 2>(p.k, p.m)).slice(0, int(tile.y) * BM);
    matmul2d<matmul2d_descriptor(BM, BN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> op;
    int parts = p.epilogue == GateUp ? 2 : 1;
    auto weights = Matrix(w, dextents<int, 2>(p.k, p.n * parts));
    threadgroup int sums[BM * BN];
    auto result = tensor<threadgroup int, extents<int, BN, BM>, tensor_inline>(sums, extents<int, BN, BM>());
    float gate[BM * BN / 128];
    for (int part = 0; part < parts; ++part) {
        int n0 = int(tile.x) * BN + part * p.n;
        auto rhs = weights.slice(0, n0);
        op.run(lhs, rhs, result);
        SYNC;
        for (int i = lane; i < BM * BN; i += 128) {
            int m = int(tile.y) * BM + i / BN, n = n0 + i % BN;
            if (m < p.m && n < (part + 1) * p.n)
                store_projection(out, second, third, p, m, n, float(sums[i]) * (xs[m] * ws[n]), part, gate[i / 128]);
        }
        SYNC;
    }
}
template [[host_name("project_int8")]]
kernel void project_int8_tile<64>(device int8_t*, device const float*, device int8_t*, device const float*,
                                  device void*, device void*, device ushort*, constant Projection&, uint2, uint);
template [[host_name("project_int8_wide_down")]]
kernel void project_int8_tile<128>(device int8_t*, device const float*, device int8_t*, device const float*,
                                   device void*, device void*, device ushort*, constant Projection&, uint2, uint);

// Materialize at most one stripe of BF16 scores. QK and PV round to BF16 at
// the same boundaries as the native VAE. PV reads V in token-major order.
template <bool QK>
kernel void vae_attention_product(device bfloat* lhs BUF(0), device bfloat* rhs BUF(1),
                                  device ushort* output BUF(2), constant int& m BUF(3),
                                  constant int& n BUF(4), constant int& k BUF(5),
                                  constant float& scale BUF(6), uint2 tile GROUP, uint lane LANE) {
    constexpr int rows = 32, cols = 64;
    using Matrix = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    int row = int(tile.y) * rows, col = int(tile.x) * cols;
    auto a = Matrix(lhs, dextents<int, 2>(k, m)).slice(0, row);
    auto b = Matrix(rhs, dextents<int, 2>(QK ? k : n, QK ? n : k)).slice(QK ? 0 : col, QK ? col : 0);
    matmul2d<matmul2d_descriptor(rows, cols, dynamic_extent, false, QK, false,
                                 matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> op;
    threadgroup float sums[rows * cols];
    using Shape = extents<int, cols, rows>;
    auto result = tensor<threadgroup float, Shape, tensor_inline>(sums, Shape());
    op.run(a, b, result);
    SYNC;
    for (int i = lane; i < rows * cols; i += 128) {
        int y = row + i / cols, x = col + i % cols;
        if (y < m && x < n) output[y * n + x] = pack(sums[i] * scale);
    }
}
template [[host_name("vae_attention_qk")]]
kernel void vae_attention_product<true>(device bfloat*, device bfloat*, device ushort*,
    constant int&, constant int&, constant int&, constant float&, uint2, uint);
template [[host_name("vae_attention_pv")]]
kernel void vae_attention_product<false>(device bfloat*, device bfloat*, device ushort*,
    constant int&, constant int&, constant int&, constant float&, uint2, uint);

#endif

kernel void te_rope(device const float* qkv BUF(0), device const float* qn BUF(1),
                    device const float* kn BUF(2), device float* q BUF(3), device float* k BUF(4),
                    device float* v BUF(5), constant float& eps BUF(6), constant float& theta BUF(7),
                    uint2 pos GROUP, uint lane LANE) {
    uint h = pos.x, row = pos.y;
    device const float* src = qkv + row * 6144 + h * 128;
    device float* dst = h < 32 ? q + (row * 32 + h) * 128
                               : (h < 40 ? k + (row * 8 + h - 32) * 128 : v + (row * 8 + h - 40) * 128);
    if (h >= 40) {
        for (uint c = lane; c < 128; c += 32)
            dst[c] = src[c];
        return;
    }
    float ss = 0;
    for (uint c = lane; c < 128; c += 32)
        ss += src[c] * src[c];
    float inv = rsqrt(simd_sum(ss) / 128 + eps);
    device const float* norm = h < 32 ? qn : kn;
    for (uint c = lane; c < 64; c += 32) {
        float lo = src[c] * inv * norm[c], hi = src[c + 64] * inv * norm[c + 64];
        float angle = float(row) * pow(theta, -float(c) / 64.f);
        dst[c] = lo * cos(angle) - hi * sin(angle);
        dst[c + 64] = lo * sin(angle) + hi * cos(angle);
    }
}

kernel void dit_rope(device ushort* x BUF(0), device const float* norm BUF(1),
                     device const float* cosine BUF(2), device const float* sine BUF(3),
                     constant int& rows BUF(4), constant int& heads BUF(5), constant int& stride BUF(6),
                     constant int& offset BUF(7), constant float& eps BUF(8), uint2 pos GROUP,
                     uint lane LANE) {
    uint row = pos.x, h = pos.y;
    device ushort* head = x + (stride ? h * stride + offset + row : row * heads + h) * 128;
    float ss = 0;
    for (uint c = lane; c < 128; c += 32)
        ss += unpack(head[c]) * unpack(head[c]);
    float inv = rsqrt(simd_sum(ss) / 128 + eps);
    for (uint j = lane; j < 64; j += 32) {
        float lo = unpack(head[2 * j]) * inv * norm[2 * j],
              hi = unpack(head[2 * j + 1]) * inv * norm[2 * j + 1];
        float cs = cosine[row * 64 + j], sn = sine[row * 64 + j];
        head[2 * j] = pack(lo * cs - hi * sn);
        head[2 * j + 1] = pack(lo * sn + hi * cs);
    }
}

kernel void prefix_kv(device const ushort* pk BUF(0), device const ushort* pv BUF(1), device ushort* k BUF(2),
                      device ushort* v BUF(3), constant int& prefix BUF(4), constant int& stride BUF(5),
                      uint i INDEX) {
    uint span = prefix * 128, dst = i / span * stride * 128 + i % span;
    k[dst] = pk[i];
    v[dst] = pv[i];
}

// Streaming softmax. Each lane owns four channels of a 128-wide head.
kernel void attention(device const void* q BUF(0), device const void* k BUF(1), device const void* v BUF(2),
                      device void* out BUF(3), constant int& sq BUF(4), constant int& sk BUF(5),
                      constant int& hq BUF(6), constant int& hkv BUF(7), constant int& causal BUF(8),
                      constant int& head_major BUF(9), constant int& fp32 BUF(10), uint2 pos GROUP,
                      uint lane LANE) {
    uint t = pos.x, h = pos.y, g = h / (hq / hkv);
    uint qi = (head_major ? h * sq + t : t * hq + h) * 128 + 4 * lane;
    float4 query, acc = 0;
    for (int j = 0; j < 4; ++j)
        query[j] = fp32 ? ((device const float*)q)[qi + j] : unpack(((device const ushort*)q)[qi + j]);
    float mx = -INFINITY, sum = 0;
    uint end = causal ? min(uint(sk), t + 1) : uint(sk);
    for (uint s = 0; s < end; ++s) {
        uint ki = (head_major ? g * sk + s : s * hkv + g) * 128 + 4 * lane;
        float4 key, value;
        for (int j = 0; j < 4; ++j) {
            key[j] = fp32 ? ((device const float*)k)[ki + j] : unpack(((device const ushort*)k)[ki + j]);
            value[j] = fp32 ? ((device const float*)v)[ki + j] : unpack(((device const ushort*)v)[ki + j]);
        }
        float score = simd_sum(dot(query, key)) * rsqrt(128.f);
        float next = max(mx, score), old = exp(mx - next), prob = exp(score - next);
        sum = sum * old + prob;
        acc = acc * old + prob * value;
        mx = next;
    }
    uint oi = (t * hq + h) * 128 + lane * 4;
    for (int j = 0; j < 4; ++j) {
        if (fp32)
            ((device float*)out)[oi + j] = acc[j] / sum;
        else
            ((device ushort*)out)[oi + j] = pack(acc[j] / sum);
    }
}

kernel void txt_norm(device const float* x BUF(0), device const float* w BUF(1), device ushort* out BUF(2),
                     constant float& eps BUF(3), uint row GROUP, uint lane LANE) {
    float ss = 0;
    for (uint c = lane; c < 4096; c += 32)
        ss += x[row * 4096 + c] * x[row * 4096 + c];
    float inv = rsqrt(simd_sum(ss) / 4096 + eps);
    for (uint c = lane; c < 4096; c += 32)
        out[row * 4096 + c] = pack(x[row * 4096 + c] * inv * (1 + w[c]));
}
kernel void gelu(device ushort* x BUF(0), uint i INDEX) {
    float v = unpack(x[i]);
    // The text projection has outliers above 60. Express tanh GELU via
    // sigmoid so that fast-math tanh cannot overflow its exponential.
    x[i] = pack(v * sigmoid(1.5957691216f * (v + 0.044715f * v * v * v)));
}
kernel void img_in(device const float* x BUF(0), device const ushort* w BUF(1), device ushort* out BUF(2),
                   constant int& rows BUF(3), uint i INDEX) {
    uint m = i / 4096, n = i % 4096;
    float v = 0;
    for (int k = 0; k < 64; ++k)
        v += unpack(pack(x[k * rows + m])) * unpack(w[n * 64 + k]);
    out[i] = pack(v);
}
kernel void img_out(device const ushort* x BUF(0), device const float* scale BUF(1),
                    device const ushort* w BUF(2), device float* out BUF(3), constant int& rows BUF(4),
                    constant float& eps BUF(5), uint2 pos GROUP, uint lane LANE) {
    uint row = pos.x, channel = pos.y;
    float sum = 0;
    for (uint k = lane; k < 4096; k += 32)
        sum += unpack(x[row * 4096 + k]);
    float mean = simd_sum(sum) / 4096, ss = 0, dotp = 0;
    for (uint k = lane; k < 4096; k += 32) {
        float z = unpack(x[row * 4096 + k]) - mean;
        ss += z * z;
        dotp += z * (1 + scale[k]) * unpack(w[channel * 4096 + k]);
    }
    float value = simd_sum(dotp) * rsqrt(simd_sum(ss) / 4096 + eps);
    if (!lane)
        out[channel * rows + row] = value;
}
kernel void euler(device float* x BUF(0), device const float* v BUF(1), constant float& dt BUF(2),
                  uint i INDEX) {
    x[i] += dt * v[i];
}

// Both the dense VAE projections and the spatial convolutions use FP32
// accumulation. Spatial mode gathers NHWC pixels directly, including zero
// padding and nearest-neighbour upsampling, without materializing im2col.
kernel void dense(device const ushort* a BUF(0), device const ushort* b BUF(1),
                  device const float* bias BUF(2), device const ushort* resid BUF(3),
                  device ushort* dst BUF(4), constant Dense& p BUF(5),
                  constant int& has_bias BUF(6), constant int& add_resid BUF(7), uint2 tile GROUP, uint lane LANE) {
    threadgroup float lhs[64], rhs[64], output[64];
    simdgroup_float8x8 acc(0.f);
    int m0 = p.row_start + tile.y * 8, n0 = tile.x * 8;
    for (int tap = 0; tap < (p.width ? 9 : 1); ++tap) {
        for (int k = 0; k < p.k; k += 8) {
            for (int i = lane; i < 64; i += 32) {
                int m = m0 + i / 8, n = n0 + i / 8, c = k + i % 8;
                int pixel = m;
                if (p.width) {
                    int ow = p.width * (p.up + 1);
                    int y = m / ow + tap / 3 - 1, x = m % ow + tap % 3 - 1;
                    pixel = x >= 0 && y >= 0 && x < ow && y < p.height * (p.up + 1)
                                ? (y / (p.up + 1)) * p.width + x / (p.up + 1)
                                : -1;
                }
                lhs[i] = m < p.m && c < p.k && pixel >= 0 ? unpack(a[pixel * p.k + c]) : 0;
                uint bi;
                if (!p.width)
                    bi = p.transpose_b ? c * p.n + n : n * p.k + c;
                else if (p.tile_n == 4)
                    bi = (tap * 4 + n) * p.k + c;
                else
                    bi = ((((n / p.tile_n * (p.k / p.tile_k) + c / p.tile_k) * 9 + tap) * p.tile_n +
                           n % p.tile_n) *
                              p.tile_k +
                          c % p.tile_k);
                rhs[i] = n < p.n && c < p.k ? unpack(b[bi]) : 0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, lhs, 8);
            simdgroup_load(mb, rhs, 8, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc, output, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = lane; i < 64; i += 32) {
        int m = m0 + i / 8, n = n0 + i % 8;
        if (m < p.m && n < p.n) {
            float v = output[i] * p.alpha;
            if (has_bias)
                v += bias[n];
            if (add_resid)
                v += unpack(resid[m * p.n + n]);
            dst[m * p.n + n] = pack(v);
        }
    }
}

kernel void vae_norm(device const ushort* x BUF(0), device const float* gamma BUF(1),
                     device ushort* dst BUF(2), constant int& channels BUF(3), constant int& activate BUF(4),
                     uint row GROUP, uint lane LANE) {
    float ss = 0;
    for (uint c = lane; c < uint(channels); c += 32) {
        float v = unpack(x[row * channels + c]);
        ss += v * v;
    }
    float inv = sqrt(float(channels)) / max(sqrt(simd_sum(ss)), 1e-12f);
    for (uint c = lane; c < uint(channels); c += 32) {
        float v = unpack(x[row * channels + c]) * inv * gamma[c];
        dst[row * channels + c] = pack(activate ? silu(v) : v);
    }
}
kernel void shortcut(device ushort* dst BUF(0), device const ushort* x BUF(1), constant int& width BUF(2),
                     constant int& ci BUF(3), constant int& co BUF(4), constant int& mode BUF(5),
                     uint i INDEX) {
    uint c = i % co, ox = (i / co) % (2 * width), oy = (i / co) / (2 * width);
    uint ic = mode == 0 ? c : 2 * c + uint(mode == 1 || (oy & 1));
    dst[i] = pack(unpack(dst[i]) + unpack(x[((oy / 2) * width + ox / 2) * ci + ic]));
}
kernel void softmax_rows(device ushort* x BUF(0), constant int& size BUF(1), uint row GROUP, uint lane LANE) {
    device ushort* ptr = x + row * size;
    float mx = -INFINITY;
    for (uint i = lane; i < uint(size); i += 32)
        mx = max(mx, unpack(ptr[i]));
    mx = simd_max(mx);
    float sum = 0;
    for (uint i = lane; i < uint(size); i += 32)
        sum += exp(unpack(ptr[i]) - mx);
    sum = simd_sum(sum);
    for (uint i = lane; i < uint(size); i += 32)
        ptr[i] = pack(exp(unpack(ptr[i]) - mx) / sum);
}
kernel void layout(device const float* x BUF(0), device const float* mean BUF(1),
                   device const float* sd BUF(2), device ushort* dst BUF(3), constant int& rows BUF(4),
                   constant int& channels BUF(5), constant int& unscale BUF(6), uint i INDEX) {
    uint c = i % channels;
    float v = x[c * rows + i / channels];
    dst[i] = pack(unscale ? v * sd[c] + mean[c] : v);
}
kernel void split_vae(device const ushort* src BUF(0), device ushort* q BUF(1), device ushort* k BUF(2),
                      device ushort* v BUF(3), constant int& channels BUF(4), uint i INDEX) {
    uint base = (i / channels) * 3 * channels + i % channels;
    q[i] = src[base];
    k[i] = src[base + channels];
    v[i] = src[base + 2 * channels];
}
kernel void rgba(device const ushort* x BUF(0), device float* f BUF(1), device uchar* bytes BUF(2),
                 constant int& save_float BUF(3), uint i INDEX) {
    float v = clamp((unpack(x[i]) + 1) * 0.5f, 0.f, 1.f);
    if (save_float)
        f[i] = v;
    bytes[i] = uchar(v * 255 + 0.5f);
}

inline float4 walsh128(float4 v, uint lane) {
    float4 t = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t.xy + t.zw, t.xy - t.zw);
    for (ushort bit = 1; bit < 32; bit *= 2) {
        float4 peer = simd_shuffle_xor(v, bit);
        v = (lane & bit) ? peer - v : v + peer;
    }
    return v * rsqrt(128.f);
}
kernel void key_mean(device const ushort* k BUF(0), device float* mean BUF(1), constant int& rows BUF(2),
                     uint i INDEX) {
    float sum = 0;
    for (int s = 0; s < rows; ++s)
        sum += unpack(k[(i / 128 * rows + s) * 128 + i % 128]);
    mean[i] = sum / rows;
}
kernel void attention_quant(device const ushort* x BUF(0), device const float* mean BUF(1),
                            device uchar* bytes BUF(2), device float* scales BUF(3),
                            constant int& rows BUF(4), constant int& per_token BUF(5), constant int& center BUF(6), uint2 pos GROUP,
                            uint lane LANE) {
    uint row = pos.y * rows + pos.x;
    float4 v;
    for (uint j = 0; j < 4; ++j)
        v[j] = unpack(x[row * 128 + lane * 4 + j]) - (center ? mean[pos.y * 128 + lane * 4 + j] : 0.f);
    v = walsh128(v, lane);
    float4 av = abs(v);
    float mx = max(max(av.x, av.y), max(av.z, av.w));
    for (ushort bit = 1; bit < (per_token ? 32 : 16); bit *= 2)
        mx = max(mx, simd_shuffle_xor(mx, bit));
    float sc = max(mx, 1e-8f) / 7;
    if (per_token) {
        if (!lane)
            scales[row] = sc;
    } else if (!(lane % 16))
        scales[row * 2 + lane / 16] = sc;
    int4 q = int4(rint(clamp(v / sc, -7.f, 7.f)));
    bytes[row * 64 + 2 * lane] = (q.x & 15) | ((q.y & 15) << 4);
    bytes[row * 64 + 2 * lane + 1] = (q.z & 15) | ((q.w & 15) << 4);
}
kernel void attention_i4(device const uchar* q BUF(0), device const float* qs BUF(1),
                         device const uchar* k BUF(2), device const float* ks BUF(3),
                         device const ushort* v BUF(4), device const uchar* v4 BUF(5),
                         device const float* vs BUF(6), device ushort* out BUF(7), constant int& sq BUF(8),
                         constant int& sk BUF(9), constant int& heads BUF(10), constant int& mode BUF(11),
                         uint2 pos GROUP, uint lane LANE) {
    uint qr = pos.y * sq + pos.x, group = lane / 16;
    int4 query;
    for (int j = 0; j < 4; ++j)
        query[j] = nibble(q[qr * 64 + lane * 2 + j / 2], j);
    float4 acc = 0;
    float mx = -INFINITY, denom = 0;
    int block = mode == 2 ? 64 : 32;
    threadgroup float scores[64];
    for (int start = 0; start < sk; start += block) {
        int count = min(block, sk - start);
        float next = mx;
        for (int i = 0; i < count; ++i) {
            uint kr = pos.y * sk + start + i;
            int total = 0;
            for (int j = 0; j < 4; ++j)
                total += query[j] * nibble(k[kr * 64 + lane * 2 + j / 2], j);
            float score = simd_sum(float(total) * qs[qr * 2 + group] * ks[kr * 2 + group]) * rsqrt(128.f);
            if (!lane)
                scores[i] = score;
            next = max(next, score);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float old = exp(mx - next);
        acc *= old;
        denom *= old;
        mx = next;
        float pmax = 0;
        for (int i = 0; i < count; ++i) {
            float prob = exp(scores[i] - mx);
            denom += prob;
            if (mode == 2)
                pmax = max(pmax, prob * vs[pos.y * sk + start + i]);
        }
        for (int i = 0; i < count; ++i) {
            uint vr = pos.y * sk + start + i;
            float prob = exp(scores[i] - mx);
            if (mode == 2) {
                float weighted = prob * vs[vr];
                float coeff = pmax > 1e-20f ? floor(weighted * (15.f / pmax) + 0.5f) * (pmax / 15.f) : 0.f;
                for (int j = 0; j < 4; ++j)
                    acc[j] += coeff * nibble(v4[vr * 64 + lane * 2 + j / 2], j);
            } else {
                for (int j = 0; j < 4; ++j)
                    acc[j] += unpack(pack(prob)) * unpack(v[vr * 128 + lane * 4 + j]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (mode == 2)
        acc = walsh128(acc, lane);
    for (int j = 0; j < 4; ++j)
        out[(pos.x * heads + pos.y) * 128 + lane * 4 + j] = pack(acc[j] / denom);
}

#ifdef QWEN_TENSOR_INT8
// The decoder head packs four rows of 144 BF16 weights per spatial tap.
// Reuse those rows across 32 adjacent pixels. Only left/right image borders
// need a gather, all interior 8-pixel loads can read NHWC directly.
kernel void vae_head32(device const bfloat* x BUF(0), device const bfloat2* weights BUF(1),
                       device const float* bias BUF(2), device ushort* dst BUF(3),
                       constant int& width BUF(4), constant int& height BUF(5),
                       uint2 tile GROUP, uint lane LANE) {
    int x0 = int(tile.x) * 32, y = int(tile.y);
    simdgroup_float8x8 acc[4];
    for (int i = 0; i < 4; ++i) acc[i] = simdgroup_float8x8(0.f);
    threadgroup bfloat2 padded[8 * 72], patch[128];
    for (int tap = 0; tap < 9; ++tap) {
        int yy = y + tap / 3 - 1, xx = x0 + tap % 3 - 1;
        if (yy < 0 || yy >= height) continue;
        bool border = xx < 0 || xx + 32 > width;
        // Zero the unused half of the RHS without changing the weight format.
        for (int j = lane; j < 4 * 72; j += 32) {
            padded[j] = weights[tap * 4 * 72 + j];
            padded[j + 4 * 72] = bfloat2(bfloat(0.f));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 144; k += 8) {
            simdgroup_bfloat8x8 rhs, lhs[4];
            simdgroup_load(rhs, (threadgroup bfloat*)padded + k, 144, ulong2(0), true);
            if (border) {
                for (int i = 0; i < 4; ++i) {
                    int col = xx + i * 8 + int(lane) / 4;
                    int idx = (yy * width + col) * 144 + k + int(lane % 4) * 2;
                    patch[i * 32 + lane] = col >= 0 && col < width ?
                        ((device const bfloat2*)x)[idx / 2] : bfloat2(bfloat(0.f));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = 0; i < 4; ++i)
                    simdgroup_load(lhs[i], (threadgroup bfloat*)patch + i * 64, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (int i = 0; i < 4; ++i)
                    simdgroup_load(lhs[i], x + ((yy * width + xx + i * 8) * 144 + k), 144);
            }
            for (int i = 0; i < 4; ++i)
                simdgroup_multiply_accumulate(acc[i], lhs[i], rhs, acc[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float results[256];
    for (int i = 0; i < 4; ++i) simdgroup_store(acc[i], results + i * 64, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 4; ++i) {
        uint pixel = i * 8 + lane / 4, c = lane % 4;
        dst[(y * width + x0 + pixel) * 4 + c] = pack(results[pixel * 8 + c] + bias[c]);
    }
}

// Preserve the tap and K reduction order of dense. Reuse each BF16 tile
// across four neighboring 8x8 outputs before rounding the FP32 result.
template <bool spatial>
kernel void dense_block(device const bfloat* a BUF(0), device const bfloat* b BUF(1),
                        device const float* bias BUF(2), device const ushort* resid BUF(3),
                        device ushort* dst BUF(4), constant Dense& p BUF(5),
                        constant int& has_bias BUF(6), constant int& add_resid BUF(7),
                        uint2 tile GROUP, uint lane LANE) {
    constexpr int blocks = 4, edge = 8 * blocks;
    int m0 = p.row_start + int(tile.y) * edge, n0 = int(tile.x) * edge;
    simdgroup_float8x8 acc[blocks][blocks];
    for (int i = 0; i < blocks; ++i)
        for (int j = 0; j < blocks; ++j)
            acc[i][j] = simdgroup_float8x8(0.f);
    threadgroup bfloat2 patch[edge * 4];
    for (int tap = 0; tap < (spatial ? 9 : 1); ++tap) {
        int pixels[blocks];
        if constexpr (spatial) {
            for (int i = 0; i < blocks; ++i) {
                int m = m0 + i * 8 + int(lane) / 4;
                int y = m / p.width + tap / 3 - 1, x = m % p.width + tap % 3 - 1;
                pixels[i] = m < p.m && x >= 0 && x < p.width && y >= 0 && y < p.height
                            ? (y * p.width + x) * p.k : -1;
            }
        }
        for (int k = 0; k < p.k; k += 8) {
            simdgroup_bfloat8x8 lhs[blocks], rhs[blocks];
            if constexpr (spatial) {
                for (int i = 0; i < blocks; ++i) {
                    int index = pixels[i] + k + int(lane % 4) * 2;
                    patch[i * 32 + lane] = pixels[i] >= 0 ? ((device const bfloat2*)a)[index / 2] : bfloat2(bfloat(0.f));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int i = 0; i < blocks; ++i) {
                int m = min(m0 + 8 * i, p.m - 8), n = min(n0 + 8 * i, p.n - 8);
                if constexpr (spatial) {
                    simdgroup_load(lhs[i], (threadgroup bfloat*)patch + i * 64, 8);
                    int idx = (((n / p.tile_n * (p.k / p.tile_k) + k / p.tile_k) * 9 + tap)
                                * p.tile_n + n % p.tile_n) * p.tile_k + k % p.tile_k;
                    simdgroup_load(rhs[i], b + idx, p.tile_k, ulong2(0), true);
                } else {
                    simdgroup_load(lhs[i], a + m * p.k + k, p.k);
                    if (p.transpose_b)
                        simdgroup_load(rhs[i], b + k * p.n + n, p.n);
                    else
                        simdgroup_load(rhs[i], b + n * p.k + k, p.k, ulong2(0), true);
                }
            }
            if constexpr (spatial) simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < blocks; ++i)
                for (int j = 0; j < blocks; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs[j], acc[i][j]);
        }
    }
    threadgroup float tile_out[edge * edge];
    for (int i = 0; i < blocks; ++i)
        for (int j = 0; j < blocks; ++j)
            simdgroup_store(acc[i][j], tile_out + i * 8 * edge + j * 8, edge);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    int n = n0 + int(lane);
    for (int r = 0; r < edge; ++r) {
        int m = m0 + r;
        if (m < p.m && n < p.n) {
            float v = tile_out[r * edge + lane] * p.alpha;
            if (has_bias) v += bias[n];
            if (add_resid) v += unpack(resid[m * p.n + n]);
            dst[m * p.n + n] = pack(v);
        }
    }
}
template [[host_name("dense_block_mm")]] kernel void dense_block<false>(
    device const bfloat*, device const bfloat*, device const float*, device const ushort*,
    device ushort*, constant Dense&, constant int&, constant int&, uint2, uint);
template [[host_name("dense_block_conv")]] kernel void dense_block<true>(
    device const bfloat*, device const bfloat*, device const float*, device const ushort*,
    device ushort*, constant Dense&, constant int&, constant int&, uint2, uint);
#endif

#ifdef QWEN_TENSOR_INT8
// 16 adjacent lanes hold a complete H256 segment. The first two stages
// exchange values across lanes, the last two only use registers.
inline void local_h4(thread float& a, thread float& b, thread float& c, thread float& d) {
    #pragma clang fp reassociate(off)
    float ab = a + b, cd = c + d;
    float diff_ab = a - b, diff_cd = c - d;
    a = ab + diff_cd;
    b = ab - diff_cd;
    c = cd + diff_ab;
    d = cd - diff_ab;
}
// Match the observed final-stage rounding of the scalar Metal kernel on
// M5 Max. Pairing the two sums here changed real row scales and INT8 codes.
inline void final_h4(thread float& a, thread float& b, thread float& c, thread float& d) {
    #pragma clang fp reassociate(off)
    float ab = a + b, cd = c + d;
    float x = (ab + c) - d;
    float y = (ab + d) - c;
    float z = (cd + a) - b;
    float w = (cd + b) - a;
    a = x; b = y; c = z; d = w;
}
template <int width, bool norm>
kernel void rotate_row(device const ushort* x BUF(0), device const float* w BUF(1),
                       device char* q BUF(2), device float* scales BUF(3), constant float& eps BUF(4),
                       uint row GROUP, uint tid LANE) {
    constexpr int threads = width / 16;
    constexpr int warps = threads / 32;
    threadgroup float peaks[warps];
    float v[16];
    uint base = row * width;
    uint offset = (tid / 16) * 256 + tid % 16;
    if constexpr (norm) {
        // Match the reduction order of the original 256-thread AdaLN.
        threadgroup float normalized[4096];
        float sum = 0;
        for (int i = 0; i < 16; ++i) {
            v[i] = unpack(x[base + i * 256 + tid]);
            sum += v[i];
        }
        float mean = group_sum(sum, tid, peaks) / width, ss = 0;
        for (int i = 0; i < 16; ++i) {
            v[i] -= mean;
            ss += v[i] * v[i];
        }
        float inv = rsqrt(group_sum(ss, tid, peaks) / width + eps);
        for (int i = 0; i < 16; ++i) {
            uint k = i * 256 + tid;
            normalized[k] = v[i] * (inv * (1 + w[k]));
        }
        SYNC;
        for (int i = 0; i < 16; ++i) v[i] = normalized[offset + i * 16];
    } else {
        for (int i = 0; i < 16; ++i) v[i] = unpack(x[base + offset + i * 16]);
    }
    for (int i = 0; i < 16; ++i) {
        for (ushort stride = 1; stride <= 4; stride *= 4) {
            #pragma clang fp reassociate(off)
            float a = simd_shuffle_xor(v[i], stride), b = simd_shuffle_xor(v[i], 2 * stride);
            float c = simd_shuffle_xor(v[i], 3 * stride);
            v[i] = (v[i] + a) + (b - c);
        }
    }
    for (int i = 0; i < 16; i += 4) local_h4(v[i], v[i+1], v[i+2], v[i+3]);
    for (int i = 0; i < 4; ++i) final_h4(v[i], v[i+4], v[i+8], v[i+12]);
    float mx = 0;
    for (int i = 0; i < 16; ++i) {
        v[i] *= 0.0625f;
        mx = max(mx, abs(v[i]));
    }
    mx = simd_max(mx);
    if (!(tid % 32)) peaks[tid / 32] = mx;
    SYNC;
    float scale = max(simd_max(tid % 32 < warps ? peaks[tid % 32] : 0.f) / 127.f, 1e-12f);
    if (!tid) scales[row] = scale;
    for (int i = 0; i < 16; ++i)
        q[base + offset + i * 16] = char(rint(clamp(v[i] / scale, -127.f, 127.f)));
}
template [[host_name("rotate_ada")]] kernel void rotate_row<4096, true>(
    device const ushort*, device const float*, device char*, device float*, constant float&, uint, uint);
template [[host_name("rotate_out")]] kernel void rotate_row<4096, false>(
    device const ushort*, device const float*, device char*, device float*, constant float&, uint, uint);
template [[host_name("rotate_mlp")]] kernel void rotate_row<12288, false>(
    device const ushort*, device const float*, device char*, device float*, constant float&, uint, uint);
#endif
