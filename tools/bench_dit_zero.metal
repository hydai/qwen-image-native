// Benchmark only. Count nonzero codes by reduction channel on each real
// row tile, or just build a fast live mask for the 24 MLP down strips.
#ifdef QWEN_TENSOR_INT8
template<bool detailed>
kernel void zero_strips(device const char4* a BUF(0), device uint* flags BUF(1),
                        device uchar4* counts BUF(2), constant int& rows BUF(3),
                        constant int& depth BUF(4), constant int& height BUF(5),
                        uint2 tile GROUP, uint tid LANE) {
    int base = tile.y * height, end = min(rows, base + height);
    int col = tile.x * 128 + tid;
    uchar4 count = 0;
    uint bits = 0;
    for (int r = base; r < end; ++r) {
        char4 v = a[r * (depth / 4) + col];
        if constexpr (detailed) count += select(uchar4(0), uchar4(1), v != 0);
        else bits |= as_type<uint>(v);
    }
    if constexpr (detailed) {
        counts[tile.y * (depth / 4) + col] = count;
        bits = as_type<uint>(count);
    }
    threadgroup uint active[4];
    uint value = simd_or(bits);
    if (!(tid % 32)) active[tid / 32] = value;
    SYNC;
    if (!tid) flags[tile.y * (depth / 512) + tile.x] =
        (active[0] | active[1] | active[2] | active[3]) != 0;
}
#define ZERO_STRIPS(name, count) \
    template [[host_name(name)]] kernel void zero_strips<count>( \
        device const char4*, device uint*, device uchar4*, constant int&, constant int&, \
        constant int&, uint2, uint)
ZERO_STRIPS("zero_counts", true);
ZERO_STRIPS("zero_flags", false);
#undef ZERO_STRIPS

kernel void zero_pack(device const uint* flags BUF(0), device uint* masks BUF(1),
                      uint tile GROUP, uint tid LANE) {
    uint active = tid < 24 ? flags[tile * 24 + tid] << tid : 0;
    uint mask = simd_or(active);
    if (!tid) masks[tile] = mask;
}

// Narrow the dynamic reduction for an empty prefix. For holes, accumulate
// only live strips in INT32 before applying the original residual epilogue.
kernel void zero_down(device int8_t* x BUF(0), device const float* xs BUF(1),
                      device int8_t* w BUF(2), device const float* ws BUF(3),
                      device ushort* dst BUF(4), device const float* gate BUF(5),
                      device const uint* xm BUF(6), device const uint* wm BUF(7),
                      constant int& rows BUF(8), constant int& cols BUF(9),
                      device int* raw BUF(10), constant int& capture BUF(11),
                      uint2 tile GROUP, uint tid LANE) {
    // Match the activation-first rounding of the wide INT8 epilogue.
    #pragma clang fp reassociate(off)
    constexpr int bm = 64, bn = 128, depth = 12288;
    int width = cols / bn, linear = tile.y * width + tile.x;
    int first = linear / (8 * width) * 8, height = min(8, (rows + bm - 1) / bm - first);
    int pos = linear % (8 * width);
    int row = (first + pos % height) * bm, col = pos / height * bn;
    uint live = xm[row / bm] & wm[col / bn];
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(depth, rows));
    auto b = Matrix(w, dextents<int, 2>(depth, cols));
    using Shape = extents<int, bn, bm>;
    threadgroup int sums[bm * bn];
    auto result = tensor<threadgroup int, Shape, tensor_inline>(sums, Shape());
    matmul2d<matmul2d_descriptor(bm, bn, dynamic_extent, false, true), execution_simdgroups<4>> op;
    int acc[bm] = {};
    if (live && (live | (live - 1)) == 0xffffffu) {
        int start = int(ctz(live)) * 512;
        auto lhs = a.slice(start, row);
        auto rhs = b.slice(start, col);
        op.run(lhs, rhs, result);
        SYNC;
        for (int j = 0; j < bm && row + j < rows; ++j) acc[j] = sums[j * bn + tid];
    } else {
        while (live) {
            int start = int(ctz(live)) * 512;
            auto lhs = a.slice<512, dynamic_extent>(start, row);
            auto rhs = b.slice<512, dynamic_extent>(start, col);
            op.run(lhs, rhs, result);
            SYNC;
            for (int j = 0; j < bm && row + j < rows; ++j) acc[j] += sums[j * bn + tid];
            SYNC;
            live &= live - 1;
        }
    }
    int c = col + tid;
    for (int j = 0; j < bm && row + j < rows; ++j) {
        int index = (row + j) * cols + c;
        if (capture) raw[index] = acc[j];
        store_gated_residual(dst, gate, index, c, (float(acc[j]) * xs[row + j]) * ws[c]);
    }
}

// Controlled inputs are prepared outside both timers.
kernel void zero_pattern(device const uint4* x BUF(0), device uint4* out BUF(1),
                         constant uint& clear BUF(2), uint i INDEX) {
    out[i] = (clear & (1u << ((i / 32) % 24))) ? uint4(0) : x[i];
}
#endif
