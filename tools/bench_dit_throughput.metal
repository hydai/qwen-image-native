#ifdef QWEN_TENSOR_INT8
// Probe dot-product throughput only. Every result participates in a checksum
// so no output tile can be dropped. For repeated operands all threadgroups
// read the same pair of input tiles. The live variant traverses the full
// activation and weight matrices, including the partial last token tile.
template<typename T, typename Acc, int BM, int BN, int SG, bool live, bool registers>
kernel void throughput_product(device T* x BUF(0), device T* w BUF(1), device uint* checks BUF(2),
                               constant int& rows BUF(3), constant int& cols BUF(4),
                               constant int& depth BUF(5), uint2 group GROUP, uint tid LANE) {
    int row = live ? int(group.y) * BM : 0;
    int col = live ? int(group.x) * BN : 0;
    using Matrix = tensor<device T, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(depth, live ? rows : BM)).slice(0, row);
    auto b = Matrix(w, dextents<int, 2>(depth, live ? cols : BN)).slice(0, col);
    matmul2d<matmul2d_descriptor(BM, BN, dynamic_extent, false, true),
             execution_simdgroups<SG>> op;
    uint sum = 0;
    if constexpr (registers) {
        auto result = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), Acc>();
        op.run(a, b, result);
        #pragma unroll
        for (ushort j = 0; j < result.get_capacity(); ++j)
            if (result.is_valid_element(j)) sum += uint(int(result[j]));
    } else {
        threadgroup Acc product[BM * BN];
        using Shape = extents<int, BN, BM>;
        auto result = tensor<threadgroup Acc, Shape, tensor_inline>(product, Shape());
        op.run(a, b, result);
        SYNC;
        for (int j = tid; j < BM * BN; j += SG * 32)
            if (!live || (row + j / BN < rows && col + j % BN < cols))
                sum += uint(int(product[j]));
    }
    sum = simd_sum(sum);
    uint tile = group.y * ((cols + BN - 1) / BN) + group.x;
    if (!(tid % 32)) checks[tile * SG + tid / 32] = sum;
}
#define PRODUCT(name, T, Acc, BM, BN, SG, live, reg) \
    template [[host_name(name)]] kernel void throughput_product<T, Acc, BM, BN, SG, live, reg>( \
        device T*, device T*, device uint*, constant int&, constant int&, constant int&, uint2, uint)
#define REPEAT(tag, BM, BN, SG, reg) \
    PRODUCT("i8_" tag, int8_t, int, BM, BN, SG, false, reg); \
    PRODUCT("bf_" tag, bfloat, float, BM, BN, SG, false, reg)
REPEAT("64x64", 64, 64, 4, false);
REPEAT("64x128", 64, 128, 4, false);
REPEAT("128x64", 128, 64, 4, false);
REPEAT("reg64x64", 64, 64, 4, true);
REPEAT("reg128x64", 128, 64, 4, true);
REPEAT("reg128x128", 128, 128, 8, true);
PRODUCT("live64", int8_t, int, 64, 64, 4, true, false);
PRODUCT("live128", int8_t, int, 64, 128, 4, true, false);
#undef REPEAT
#undef PRODUCT
#endif

#ifdef QWEN_TENSOR_INT8
// Test the live product with all the outputs restored. Specialize the
// epilogue, keep the checkpoint layout and visit tiles in linear order.
// Each supported output width is a multiple of both 64 and 128.
template<int BM, int BN, int epilogue>
kernel void trial_project(device int8_t* x BUF(0), device const float* xs BUF(1),
                          device int8_t* w BUF(2), device const float* ws BUF(3),
                          device ushort* dst BUF(4), device void* second BUF(5),
                          device ushort* third BUF(6), constant Projection& p BUF(7),
                          uint2 tile GROUP, uint tid LANE) {
    #pragma clang fp reassociate(off)
    constexpr int parts = epilogue == GateUp ? 2 : 1;
    int row = int(tile.y) * BM, col = int(tile.x) * BN;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(p.k, p.m)).slice(0, row);
    auto weights = Matrix(w, dextents<int, 2>(p.k, p.n * parts));
    matmul2d<matmul2d_descriptor(BM, BN, dynamic_extent, false, true),
             execution_simdgroups<4>> op;
    threadgroup int sums[BM * BN];
    using Shape = extents<int, BN, BM>;
    auto result = tensor<threadgroup int, Shape, tensor_inline>(sums, Shape());
    float gate[BM * BN / 128];
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        int n0 = col + part * p.n;
        auto b = weights.slice(0, n0);
        op.run(a, b, result);
        SYNC;
        int c = tid % BN;
        #pragma unroll
        for (int j = 0; j < BM * BN / 128; ++j) {
            int idx = tid + j * 128, m = row + idx / BN;
            if (m >= p.m) continue;
            int n = col + c;
            // This ordering reproduces the compiled generic kernel on M5 Max.
            // Multiplying the scales together first changes BF16 roundoff.
            float v = (float(sums[idx]) * xs[m]) * ws[n0 + c];
            if constexpr (epilogue == SplitQKV) {
                int which = n / 4096, ch = n % 4096;
                device ushort* out = !which ? dst : (which == 1 ? (device ushort*)second : third);
                int stride = !which ? p.m : p.kv_stride;
                int t = !which ? m : m + p.kv_offset;
                out[(ch / 128 * stride + t) * 128 + ch % 128] = pack(v);
            } else if constexpr (epilogue == GatedResidual) {
                store_gated_residual(dst, (device const float*)second, m * p.n + n, n, v);
            } else {
                if (!part) gate[j] = silu(v);
                else dst[m * p.n + n] = pack(gate[j] * v);
            }
        }
        if (part + 1 < parts) { SYNC; }
    }
}
#define TRIAL_TILE(name, BM, BN, epilogue) \
    template [[host_name(name)]] kernel void trial_project<BM, BN, epilogue>( \
        device int8_t*, device const float*, device int8_t*, device const float*, \
        device ushort*, device void*, device ushort*, constant Projection&, uint2, uint)
#define TRIAL_SET(tag, BM, BN) \
    TRIAL_TILE("qkv_" tag, BM, BN, SplitQKV); \
    TRIAL_TILE("resid_" tag, BM, BN, GatedResidual); \
    TRIAL_TILE("gate_up_" tag, BM, BN, GateUp)
TRIAL_SET("square", 64, 64);
TRIAL_SET("wide", 64, 128);
TRIAL_SET("tall", 128, 64);
#undef TRIAL_SET
#undef TRIAL_TILE
#endif

#ifdef QWEN_TENSOR_INT8
// Keep both products in threadgroup storage until the pointwise epilogue.
// The paired variant reads adjacent 64-row gate/up panels as a single RHS.
// The dual variants keep the original checkpoint layout.
template<bool paired, bool grouped>
kernel void combined_gate(device int8_t* x BUF(0), device const float* xs BUF(1),
                          device int8_t* w BUF(2), device const float* ws BUF(3),
                          device ushort* dst BUF(4), constant int& rows BUF(5),
                          uint2 tile GROUP, uint tid LANE) {
    #pragma clang fp reassociate(off)
    constexpr int bm = 64, bn = 64, k = 4096, n = 12288;
    if constexpr (grouped) {
        constexpr uint group_rows = 8, cols = n / bn;
        uint linear = tile.y * cols + tile.x;
        uint first = linear / (group_rows * cols) * group_rows;
        uint height = min(group_rows, (uint(rows) + bm - 1) / bm - first);
        uint local = linear % (group_rows * cols);
        tile = uint2(local / height, first + local % height);
    }
    int row = int(tile.y) * bm, col = int(tile.x) * bn;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(k, rows)).slice(0, row);
    auto weights = Matrix(w, dextents<int, 2>(k, 2*n));
    constexpr int width = paired ? 2*bn : bn;
    matmul2d<matmul2d_descriptor(bm, width, dynamic_extent, false, true),
             execution_simdgroups<4>> op;
    threadgroup int sums[2 * bm * bn];
    using Shape = extents<int, width, bm>;
    using Acc = tensor<threadgroup int, Shape, tensor_inline>;
    auto g = weights.slice(0, paired ? 2 * col : col);
    auto result = Acc(sums, Shape());
    op.run(a, g, result);
    if constexpr (!paired) {
        auto u = weights.slice(0, col + n);
        auto up = Acc(sums + bm * bn, Shape());
        op.run(a, u, up);
    }
    SYNC;
    int c = tid % bn;
    float gs = ws[col+c], us = ws[col+c+n];
    #pragma unroll
    for (int r = tid / bn; r < bm; r += 128 / bn) {
        if (row + r >= rows) continue;
        float s = xs[row+r];
        int index = r * width + c;
        float gate = (float(sums[index]) * s) * gs;
        float up = (float(sums[index + (paired ? bn : bm*bn)]) * s) * us;
        dst[(row+r)*n+col+c] = pack(silu(gate)*up);
    }
}
#define COMBINED(name, paired, grouped) \
    template [[host_name(name)]] kernel void combined_gate<paired, grouped>( \
        device int8_t*, device const float*, device int8_t*, device const float*, \
        device ushort*, constant int&, uint2, uint)
COMBINED("gate_dual", false, false);
COMBINED("gate_dual_grouped", false, true);
COMBINED("gate_paired", true, false);
COMBINED("gate_paired_grouped", true, true);
#undef COMBINED
#endif
