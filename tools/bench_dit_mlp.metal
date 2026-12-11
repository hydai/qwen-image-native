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
