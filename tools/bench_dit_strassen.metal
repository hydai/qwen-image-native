// One Strassen level for X W^T. The physical quadrants of X and W are
// numbered in row-major order. W is already in paired 64-channel panels.
#ifdef QWEN_TENSOR_INT8
constant int sk_half = 2048;

kernel void sk_prepare(device const int8_t* src BUF(0), device int8_t* low BUF(1),
                       device short* transposed BUF(2), device short* carries BUF(3),
                       device uint* counts BUF(4), constant int& rows BUF(5),
                       constant int& rhs BUF(6), uint2 pos GROUP, uint tid LANE) {
    threadgroup atomic_uint next;
    if (tid == 0) atomic_store_explicit(&next, 0u, memory_order_relaxed);
    SYNC;
    int r = pos.x, p = pos.y, index = p * rows + r;
    for (int j = tid; j < sk_half; j += 256) {
        int i = r * (2 * sk_half) + j;
        int a = src[i], b = src[i + sk_half];
        int c = src[i + rows * (2 * sk_half)], d = src[i + (2 * rows + 1) * sk_half];
        int value;
        switch (p) {
            case 0: value = a + d; break;
            case 1: value = rhs ? a : c + d; break;
            case 2: value = rhs ? c - d : a; break;
            case 3: value = rhs ? b - a : d; break;
            case 4: value = rhs ? d : a + b; break;
            case 5: value = rhs ? a + c : c - a; break;
            default: value = rhs ? b + d : b - d;
        }
        int v = ((value + 128) & 255) - 128;
        low[index * sk_half + j] = int8_t(v);
        transposed[(p * sk_half + j) * rows + r] = short(rhs ? value : v);
        if (value != v) {
            uint slot = atomic_fetch_add_explicit(&next, 1u, memory_order_relaxed);
            carries[index * sk_half + slot] = short(value > v ? j + 1 : -j - 1);
        }
    }
    SYNC;
    if (tid == 0) counts[index] = atomic_load_explicit(&next, memory_order_relaxed);
}

// Also used with one plane at full shape for the independent dense reference.
kernel void sk_dots(device int8_t* x BUF(0), device int8_t* w BUF(1), device int* products BUF(2),
                    constant int& rows BUF(3), constant int& cols BUF(4), constant int& k BUF(5),
                    uint3 tile GROUP, uint tid LANE) {
    constexpr int bm = 64, bn = 128;
    int tiles = cols / bn, linear = tile.y * tiles + tile.x, p = tile.z;
    int first = linear / (8 * tiles) * 8, height = min(8, (rows + bm - 1) / bm - first);
    int local = linear % (8 * tiles);
    int row = (first + local % height) * bm, col = local / height * bn;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x + p * rows * k, dextents<int, 2>(k, rows)).slice(0, row);
    auto b = Matrix(w + p * cols * k, dextents<int, 2>(k, cols)).slice(0, col);
    matmul2d<matmul2d_descriptor(bm, bn, dynamic_extent, false, true), execution_simdgroups<4>> op;
    threadgroup int sums[bm * bn];
    using Shape = extents<int, bn, bm>;
    auto out = tensor<threadgroup int, Shape, tensor_inline>(sums, Shape());
    op.run(a, b, out);
    SYNC;
    for (int i = 0; i < bm && row + i < rows; ++i)
        products[((p * rows + row + i) * cols) + col + tid] = sums[i * bn + tid];
}

// X W^T = x8 w8^T + 256 (carryX W^T + x8 carryW^T) on each transformed
// plane. Reading the full RHS here includes the double carry exactly once.
inline int4 sk_sum(device const short* list, uint count, device const short4* other, int pitch) {
    int4 sum = 0;
    for (uint i = 0; i < count; ++i) {
        int v = list[i];
        int4 term = int4(other[(int(abs(v)) - 1) * pitch]);
        sum += v > 0 ? term : -term;
    }
    return sum * 256;
}

kernel void sk_fix_x(device int4* products BUF(0), device const short* list BUF(1),
                     device const uint* counts BUF(2), device const short4* wt BUF(3),
                     constant int& m BUF(4), constant int& n BUF(5), uint3 pos INDEX) {
    int p = pos.z, index = p * m + pos.y;
    uint count = counts[index];
    if (!count) return;
    products[index * (n / 4) + pos.x] += sk_sum(list + index * sk_half, count,
        wt + p * sk_half * (n / 4) + pos.x, n / 4);
}

// A SIMD group gathers 128 adjacent rows from the transposed left operand.
// Transpose the corrections within a group before updating row-major P.
kernel void sk_fix_w(device int* products BUF(0), device const short* list BUF(1),
                     device const uint* counts BUF(2), device const short4* xt BUF(3),
                     constant int& m BUF(4), constant int& n BUF(5), uint3 tile GROUP, uint tid LANE) {
    int p = tile.z, first = tile.x * 128, col = tile.y * 8;
    if (p == 1 || p == 4) return;
    int r = tid % 32, c = tid / 32, index = p * n + col + c;
    threadgroup int tmp[128][9];
    int4 correction = 0;
    if (first + 4 * r < m)
        correction = sk_sum(list + index * sk_half, counts[index],
            xt + (p * sk_half * m + first) / 4 + r, m / 4);
    for (int i = 0; i < 4; ++i) tmp[4 * r + i][c] = correction[i];
    SYNC;
    for (int i = tid / 8; i < 128 && first + i < m; i += 32)
        products[(p * m + first + i) * n + col + tid % 8] += tmp[i][tid % 8];
}

inline int sk_result(device const int* products, int row, int col, int m, int n) {
    int plane = m * n;
    auto ptr = products + (row % m) * n + col % n;
    if (row < m) {
        if (col < n) return ptr[0] + ptr[3 * plane] - ptr[4 * plane] + ptr[6 * plane];
        return ptr[2 * plane] + ptr[4 * plane];
    }
    if (col < n) return ptr[plane] + ptr[3 * plane];
    return ptr[0] - ptr[plane] + ptr[2 * plane] + ptr[5 * plane];
}

kernel void sk_gate(device const int* products BUF(0), device const float* xs BUF(1),
                    device const float* ws BUF(2), device ushort* dst BUF(3),
                    constant int& m BUF(4), constant int& n BUF(5), uint2 pos INDEX) {
    #pragma clang fp reassociate(off)
    int r = pos.y, g = pos.x, col = g / 64 * 128 + g % 64;
    float gate = (float(sk_result(products, r, col, m, n)) * xs[r]) * ws[g];
    float up = (float(sk_result(products, r, col + 64, m, n)) * xs[r]) * ws[g + n];
    dst[r * n + g] = pack(silu(gate) * up);
}

kernel void sk_check(device const int* products BUF(0), device const int* dense BUF(1),
                     device atomic_uint* errors BUF(2), constant int& m BUF(3),
                     constant int& n BUF(4), uint2 pos INDEX) {
    if (sk_result(products, pos.y, pos.x, m, n) != dense[pos.y * (2 * n) + pos.x])
        atomic_fetch_add_explicit(errors, 1u, memory_order_relaxed);
}
#endif

// One group owns the same tile in all four output quadrants. Reuse a
// single product tile and finish each quadrant as soon as its sum is ready.
#ifdef QWEN_TENSOR_INT8
inline void sk_store(int4 gate, int4 up, int row, int channel, int n,
                     device const float* xs, device const float* ws, device ushort4* dst,
                     int check, device const int4* dense, thread uint2& stats) {
    #pragma clang fp reassociate(off)
    if (check) {
        int i = (row * (2 * n) + channel / 64 * 128 + channel % 64) / 4;
        stats.x += 8;
        stats.y += any(gate != dense[i]) || any(up != dense[i + 16]);
    }
    ushort4 out;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g = (float(gate[j]) * xs[row]) * ws[channel + j];
        float u = (float(up[j]) * xs[row]) * ws[channel + j + n];
        out[j] = pack(silu(g) * u);
    }
    dst[(row * n + channel) / 4] = out;
}

template<int bm, bool repair>
kernel void sk_local(device int8_t* x BUF(0), device int8_t* w BUF(1),
                     device const short4* xt BUF(2), device const short4* wt BUF(3),
                     device const short* xl BUF(4), device const short* wl BUF(5),
                     device const uint* xc BUF(6), device const uint* wc BUF(7),
                     device const float* xs BUF(8), device const float* ws BUF(9),
                     device ushort4* dst BUF(10), constant int& m BUF(11), constant int& n BUF(12),
                     constant int& check BUF(13), device const int4* dense BUF(14),
                     device atomic_uint* counts BUF(15), uint2 tile GROUP, uint tid LANE) {
    constexpr int bn = 128, threads = bm * 4;
    int tiles = n / bn, linear = tile.y * tiles + tile.x;
    int first = linear / (8 * tiles) * 8, height = min(8, (m + bm - 1) / bm - first);
    int local = linear % (8 * tiles);
    int row = (first + local % height) * bm, col = local / height * bn;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using Shape = extents<int, bn, bm>;
    matmul2d<matmul2d_descriptor(bm, bn, dynamic_extent, false, true),
             execution_simdgroups<threads / 32>> op;
    threadgroup int4 scratch[bm * (bn / 4)];
    auto sums = reinterpret_cast<threadgroup int*>(scratch);
    auto out = tensor<threadgroup int, Shape, tensor_inline>(sums, Shape());

    // Four rows per lane, four paired channels per row. P3 and P5 finish
    // C12, then P2 and P4 finish C21. Only the diagonal sums survive P4.
    int4 tl[8], br[8], saved[8];
    uint2 stats = 0;
    constexpr int order[] = {2, 4, 1, 3, 0, 5, 6};
    #pragma unroll
    for (int step = 0; step < 7; ++step) {
        int p = order[step];
        auto a = Matrix(x + p * m * sk_half, dextents<int, 2>(sk_half, m)).slice(0, row);
        auto b = Matrix(w + p * n * sk_half, dextents<int, 2>(sk_half, n)).slice(0, col);
        op.run(a, b, out);
        SYNC;
        if (repair && p != 1 && p != 4) {
            // Assign adjacent rows of a single weight column to adjacent
            // lanes, then let the row-major consumers read the corrected tile.
            int r = (tid % (bm / 4)) * 4;
            if (row + r < m) {
                auto left = xt + (p * m * sk_half + row + r) / 4;
                for (int c = tid / (bm / 4); c < bn; c += threads / (bm / 4)) {
                    int idx = p * n + col + c;
                    int4 fix = sk_sum(wl + idx * sk_half, wc[idx], left, m / 4);
                    for (int j = 0; j < 4; ++j) sums[(r + j) * bn + c] += fix[j];
                }
            }
            SYNC;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = tid / 16 + i * (threads / 16), c = tid % 16;
            if (row + r >= m) continue;
            int channel = col / 2 + c * 4;
            int4 pair[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int off = c + j * 16, t = i * 2 + j;
                int4 value = scratch[r * 32 + off];
                if (repair && p != 2 && p != 3) {
                    int idx = p * m + row + r;
                    auto right = wt + (p * n * sk_half + col) / 4 + off;
                    value += sk_sum(xl + idx * sk_half, xc[idx], right, n / 4);
                }
                switch (p) {
                    case 2: br[t] = value; break;
                    case 4: tl[t] = -value; pair[j] = br[t] + value; break;
                    case 1: saved[t] = value; br[t] -= value; break;
                    case 3: tl[t] += value; pair[j] = saved[t] + value; break;
                    case 0: tl[t] += value; br[t] += value; break;
                    case 5: pair[j] = br[t] + value; break;
                    case 6: pair[j] = tl[t] + value; break;
                }
            }
            if (p == 4 || p == 3 || p == 5 || p == 6) {
                int y = row + r + ((p == 3 || p == 5) ? m : 0);
                int g = channel + ((p == 4 || p == 5) ? n / 2 : 0);
                sk_store(pair[0], pair[1], y, g, n, xs, ws, dst, check, dense, stats);
            }
        }
        // No lane may overwrite the tile while another is still reading it.
        SYNC;
    }
    if (check) {
        uint2 total = simd_sum(stats);
        if (tid % 32 == 0) {
            atomic_fetch_add_explicit(counts, total.x, memory_order_relaxed);
            atomic_fetch_add_explicit(counts + 1, total.y, memory_order_relaxed);
        }
    }
}
#define SK_LOCAL(name, bm, repair) \
    template [[host_name(name)]] kernel void sk_local<bm, repair>( \
        device int8_t*, device int8_t*, device const short4*, device const short4*, \
        device const short*, device const short*, device const uint*, device const uint*, \
        device const float*, device const float*, device ushort4*, constant int&, constant int&, \
        constant int&, device const int4*, device atomic_uint*, uint2, uint)
SK_LOCAL("sk_local32", 32, true);
SK_LOCAL("sk_local64", 64, true);
SK_LOCAL("sk_partial32", 32, false);
SK_LOCAL("sk_partial64", 64, false);
#undef SK_LOCAL
#endif
