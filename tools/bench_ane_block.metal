// The CVPixelBuffer width is the token tile, its height is the channel count.
kernel void ane_pack(device const char* x BUF(0), constant int& rows BUF(1),
                     constant int& channels BUF(2), constant int& offset BUF(3),
                     texture2d<half, access::write> tile [[texture(0)]], uint2 idx INDEX) {
    uint row = offset + idx.y;
    half v = row < uint(rows) ? half(x[row * channels + idx.x]) * half(1.f / 128.f) : half(0);
    tile.write(half4(v), idx.yx);
}

kernel void ane_pack_a4(device const uchar* x BUF(0), constant int& rows BUF(1),
                        constant int& channels BUF(2), constant int& offset BUF(3),
                        device const float* scales BUF(4), texture2d<half, access::write> tile [[texture(0)]],
                        uint2 idx INDEX) {
    constexpr int group = 128;
    uint row = offset + idx.y, col = idx.x;
    half value = 0;
    if (row < uint(rows)) {
        uchar code = x[(row * channels + col) / 2];
        value = half(float(nibble(code, col)) * scales[row * (channels / group) + col / group]);
    }
    tile.write(half4(value), idx.yx);
}

kernel void ane_unpack(device void* out BUF(0), device void* second BUF(1), device ushort* third BUF(2),
                       device const float* xs BUF(3), device const float* ws BUF(4),
                       constant Projection& p BUF(5), constant int& offset BUF(6),
                       texture2d<half, access::read> y0 [[texture(0)]],
                       texture2d<half, access::read> y1 [[texture(1)]], uint2 idx INDEX) {
    int m = int(idx.y) + offset, n = int(idx.x);
    float value = float(y0.read(idx.yx).x);
    if (!p.group_size) value *= 16384.f * (xs[m] * ws[n]);
    float gate = 0;
    store_projection(out, second, third, p, m, n, value, 0, gate);
    if (p.epilogue == GateUp) {
        n += p.n;
        value = float(y1.read(idx.yx).x) * 16384.f * (xs[m] * ws[n]);
        store_projection(out, second, third, p, m, n, value, 1, gate);
    }
}
