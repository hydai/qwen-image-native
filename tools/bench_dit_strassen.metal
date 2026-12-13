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
