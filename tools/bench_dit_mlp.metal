#ifdef QWEN_TENSOR_INT8
template [[host_name("mlp_row256")]] kernel void mlp_rotate_quant<256>(
    device const ushort*, device char*, device float*, uint, uint);
template [[host_name("mlp_row1024")]] kernel void mlp_rotate_quant<1024>(
    device const ushort*, device char*, device float*, uint, uint);

// One group produces every column needed by one H256 transform for 16 tokens.
// Global row quantization uses the 48 partial maxima in a second dispatch.
kernel void mlp_gate_rotate(device int8_t* x BUF(0), device const float* xs BUF(1),
                            device int8_t* w BUF(2), device const float* ws BUF(3),
                            device float* rotated BUF(4), device float* peaks BUF(5),
                            device ushort* check_gated BUF(6), constant int& m BUF(7),
                            constant int& check BUF(8), uint2 tile GROUP, uint tid LANE) {
    constexpr int bm = 16, bn = 256, k = 4096, n = 12288;
    int row = int(tile.y) * bm, col = int(tile.x) * bn;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto lhs = Matrix(x, dextents<int, 2>(k, m)).slice(0, row);
    auto weights = Matrix(w, dextents<int, 2>(k, 2 * n));
    matmul2d<matmul2d_descriptor(bm, bn, dynamic_extent, false, true, false,
             matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> op;
    threadgroup int sums[bm * bn];
    using Shape = extents<int, bn, bm>;
    auto result = tensor<threadgroup int, Shape, tensor_inline>(sums, Shape());
    auto gate_weights = weights.slice(0, col);
    op.run(lhs, gate_weights, result);
    SYNC;
    float gate[bm];
    int c = col + tid;
    for (int r = 0; r < bm && row + r < m; ++r)
        gate[r] = silu(float(sums[r * bn + tid]) * (xs[row + r] * ws[c]));
    SYNC;
    auto up_weights = weights.slice(0, col + n);
    op.run(lhs, up_weights, result);
    SYNC;
    threadgroup float rotate_tile[256], maxima[8];
    for (int r = 0; r < bm && row + r < m; ++r) {
        float up = float(sums[r * bn + tid]) * (xs[row + r] * ws[n + c]);
        ushort bf = pack(gate[r] * up);
        if (check) check_gated[(row + r) * n + c] = bf;
        float v = convrot(unpack(bf), tid, rotate_tile);
        rotated[(row + r) * n + c] = v;
        float mx = simd_max(abs(v));
        if (!(tid % 32)) maxima[tid / 32] = mx;
        SYNC;
        if (!tid) {
            float maximum = maxima[0];
            for (int i = 1; i < 8; ++i) maximum = max(maximum, maxima[i]);
            peaks[(row + r) * (n / bn) + tile.x] = maximum;
        }
        SYNC;
    }
}

kernel void mlp_finish_quant(device const float* rotated BUF(0), device const float* peaks BUF(1),
                             device char* q BUF(2), device float* scales BUF(3),
                             uint row GROUP, uint tid LANE) {
    constexpr int n = 12288, parts = n / 256;
    uint lane = tid % 32;
    float mx = peaks[row * parts + lane];
    if (lane + 32 < parts) mx = max(mx, peaks[row * parts + lane + 32]);
    float scale = max(simd_max(mx) / 127.f, 1e-12f);
    if (!tid) scales[row] = scale;
    for (int c = tid; c < n; c += 256)
        q[row * n + c] = char(rint(clamp(rotated[row * n + c] / scale, -127.f, 127.f)));
}
#endif

#ifdef QWEN_TENSOR_INT8
// Preserve the signed A4 codes, storing them in the INT8 tensor operand.
kernel void mlp_down_widen(device const uchar* packed BUF(0), device int8_t* widened BUF(1),
                           uint index [[thread_position_in_grid]]) {
    uchar pair = packed[index];
    widened[index * 2] = int8_t(nibble(pair, 0));
    widened[index * 2 + 1] = int8_t(nibble(pair, 1));
}

// Requantize one weight scale group from the row-major ConvRot INT8 weights.
kernel void mlp_down_quant_weights(device const int8_t* w BUF(0), device const float* ws BUF(1),
                                   device uchar* codes BUF(2), device float* scales BUF(3),
                                   constant int& group BUF(4), uint2 tile GROUP, uint tid LANE) {
    constexpr int K = 12288;
    threadgroup int peaks[8];
    int row = tile.y, begin = row * K + tile.x * group;
    int peak = 1;
    for (int col = tid; col < group; col += 256)
        peak = max(peak, abs(int(w[begin + col])));
    peak = simd_max(peak);
    if (!(tid % 32)) peaks[tid / 32] = peak;
    SYNC;
    peak = simd_max(tid % 32 < 8 ? peaks[tid % 32] : 1);
    if (!tid) scales[row * (K / group) + tile.x] = (float(peak) / 7.f) * ws[row];
    float factor = 7.f / float(peak);
    for (int col = tid * 2; col < group; col += 512) {
        int lo = int(rint(float(w[begin + col]) * factor));
        int hi = int(rint(float(w[begin + col + 1]) * factor));
        codes[(begin + col) / 2] = uchar((lo & 15) | ((hi & 15) << 4));
    }
}

template<int Group, bool GroupedActivations>
void mlp_down_tensor(device int8_t* x, device const float* xs, device uchar* w, device const float* ws,
                     device ushort* out, device const float* gate, int rows, uint2 tile, uint lane,
                     threadgroup int* partial) {
    constexpr int BM = 64, BN = 64, N = 4096, K = 12288, groups = K / Group;
    using A = tensor<device int8_t, extents<int, K, dynamic_extent>, tensor_inline>;
    using W = tensor<device int4b_format, extents<int, K, N>, tensor_inline>;
    auto lhs = A(x, extents<int, K, dynamic_extent>(rows)).slice(0, tile.y * BM);
    auto rhs = W(reinterpret_cast<W::data_handle_type>(w), extents<int, K, N>()).slice(0, tile.x * BN);
    constexpr auto desc = matmul2d_descriptor(BM, BN, Group, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using Shape = extents<int, BN, BM>;
    auto result = tensor<threadgroup int, Shape, tensor_inline>(partial, Shape());
    float acc[BM * BN / 128] = {};
    for (int g = 0; g < groups; ++g) {
        auto a = lhs.template slice<Group, dynamic_extent>(g * Group, 0);
        auto b = rhs.template slice<Group, dynamic_extent>(g * Group, 0);
        op.run(a, b, result);
        SYNC;
        for (int i = lane; i < BM * BN; i += 128) {
            int m = tile.y * BM + i / BN, n = tile.x * BN + i % BN;
            if (m < rows) {
                float xscale = GroupedActivations ? xs[m * groups + g] : xs[m];
                acc[i / 128] += float(partial[i]) * (xscale * ws[n * groups + g]);
            }
        }
        SYNC;
    }
    for (int i = lane; i < BM * BN; i += 128) {
        int m = tile.y * BM + i / BN, n = tile.x * BN + i % BN;
        if (m < rows)
            store_gated_residual(out, gate, m * N + n, n, acc[i / 128]);
    }
}

#define MLP_DOWN_ENTRY(NAME, GROUP_SIZE, GROUPED_X) \
kernel void NAME(device int8_t* x BUF(0), device const float* xs BUF(1), device uchar* w BUF(2), \
                 device const float* ws BUF(3), device ushort* out BUF(4), device const float* gate BUF(5), \
                 constant int& rows BUF(6), uint2 tile GROUP, uint lane LANE) { \
    threadgroup int partial[64 * 64]; \
    mlp_down_tensor<GROUP_SIZE, GROUPED_X>(x, xs, w, ws, out, gate, rows, tile, lane, partial); \
}
MLP_DOWN_ENTRY(mlp_down_a4, 128, true)
MLP_DOWN_ENTRY(mlp_down_a8_g128, 128, false)
MLP_DOWN_ENTRY(mlp_down_a8_g256, 256, false)
MLP_DOWN_ENTRY(mlp_down_a8_channel, 12288, false)
#undef MLP_DOWN_ENTRY
#endif
