#ifdef QWEN_TENSOR_INT8
// Group adjacent rows of token tiles before moving along the weight matrix.
template<int panel>
struct I8Panel {
    static uint2 map(uint2 tile, uint cols, uint rows) {
        const uint linear = tile.y * cols + tile.x;
        const uint first = linear / (panel * cols) * panel;
        const uint height = min(uint(panel), rows - first);
        const uint i = linear % (panel * cols);
        return uint2(i / height, first + i % height);
    }
};

// Compare direct accumulator access with the existing threadgroup store.
// Keep the right matrix in its original [output channel, depth] order.
template<int BM, int BN, int SG, int panel, bool registers, int vec = 1, class Order = I8Panel<panel>>
kernel void i8_residual(device int8_t* x BUF(0), device const float* xs BUF(1),
                        device int8_t* w BUF(2), device const float* ws BUF(3),
                        device ushort* dst BUF(4), device const float* gate BUF(5),
                        constant int& rows BUF(6), constant int& depth BUF(7),
                        uint2 tile GROUP, uint tid LANE) {
    #pragma clang fp reassociate(off)
    constexpr uint width = 4096, cols = width / BN;
    tile = Order::map(tile, cols, (uint(rows)+BM-1)/BM);
    int row = tile.y * BM, col = tile.x * BN;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(depth, rows)).slice(0, row);
    auto b = Matrix(w, dextents<int, 2>(depth, width)).slice(0, col);
    matmul2d<matmul2d_descriptor(BM, BN, dynamic_extent, false, true), execution_simdgroups<SG>> op;
    if constexpr (registers) {
        auto sums = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int>();
        op.run(a, b, sums);
        #pragma unroll
        for (ushort j = 0; j < sums.get_capacity(); ++j) {
            if (!sums.is_valid_element(j)) continue;
            auto index = sums.get_multidimensional_index(j);
            int m = row + index[1], n = col + index[0];
            if (m < rows) {
                float v = (float(sums[j]) * xs[m]) * ws[n];
                store_gated_residual(dst, gate, m*width + n, n, v);
            }
        }
    } else {
        threadgroup int temporary[BM*BN];
        using Shape = extents<int, BN, BM>;
        auto sums = tensor<threadgroup int, Shape, tensor_inline>(temporary, Shape());
        op.run(a, b, sums);
        SYNC;
        constexpr int lanes = SG*32;
        int offset = (tid*vec) % BN;
        #pragma unroll
        for (int r = (tid*vec)/BN; r < BM; r += lanes*vec/BN) {
            int m = row + r;
            if (m < rows) {
                float scale = xs[m];
                #pragma unroll
                for (int j = 0; j < vec; ++j) {
                    int n = col + offset+j;
                    float v = (float(temporary[r*BN+offset+j]) * scale) * ws[n];
                    store_gated_residual(dst, gate, m*width + n, n, v);
                }
            }
        }
    }
}
#define I8_RESID_IMPL(name, bm, bn, sg, p, reg, vec) \
    template [[host_name(name)]] kernel void i8_residual<bm,bn,sg,p,reg,vec>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device const float*, constant int&, constant int&, uint2, uint)
#define I8_RESID(name, bm, bn, sg, p, reg) I8_RESID_IMPL(name,bm,bn,sg,p,reg,1)
I8_RESID("tg64",       64,  64, 4, 8, false);
I8_RESID("tgwide",     64, 128, 4, 8, false);
I8_RESID("tgtall",    128,  64, 4, 8, false);
I8_RESID("regwide",    64, 128, 4, 8, true);
I8_RESID("regtall",   128,  64, 4, 8, true);
I8_RESID("reg128",    128, 128, 8, 8, true);
I8_RESID("reg128_4",  128, 128, 4, 8, true);
I8_RESID("reg128_2p", 128, 128, 8, 2, true);
I8_RESID("reg256",    128, 256, 8, 8, true);
I8_RESID("reg256t",   256, 128, 8, 8, true);
#define I8_LAYOUT(tag, bn) \
    I8_RESID_IMPL(tag "_p2", 64,bn,4,2,false,1); \
    I8_RESID_IMPL(tag "_p4", 64,bn,4,4,false,1); \
    I8_RESID_IMPL(tag "_p16",64,bn,4,16,false,1); \
    I8_RESID_IMPL(tag "_v2", 64,bn,4,8,false,2); \
    I8_RESID_IMPL(tag "_v4", 64,bn,4,8,false,4); \
    I8_RESID_IMPL(tag "_v8", 64,bn,4,8,false,8)
I8_LAYOUT("out",64);
I8_LAYOUT("down",128);
#undef I8_LAYOUT
#undef I8_RESID
#undef I8_RESID_IMPL
#endif

#ifdef QWEN_TENSOR_INT8
// Use the same adjacent 64-channel panels as the paired gate control.
// One 64x128 product still emits 64 complete SwiGLU channels per token.
template<int SG, int panel, bool fixed_k, int vec, class Order = I8Panel<panel>>
kernel void i8_gate(device int8_t* x BUF(0), device const float* xs BUF(1),
                    device int8_t* w BUF(2), device const float* ws BUF(3),
                    device ushort* dst BUF(4), constant int& rows BUF(5),
                    uint2 tile GROUP, uint tid LANE) {
    #pragma clang fp reassociate(off)
    constexpr int k = 4096, n = 12288, bm = 64, bn = 64, cols = n / bn;
    tile = Order::map(tile, cols, (uint(rows)+bm-1)/bm);
    int row = tile.y * bm, col = tile.x * bn;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(k, rows)).slice(0, row);
    auto b = Matrix(w, dextents<int, 2>(k, n*2)).slice(0, 2*col);
    matmul2d<matmul2d_descriptor(bm, 2*bn, fixed_k ? k : dynamic_extent, false, true),
             execution_simdgroups<SG>> op;
    threadgroup int sums[bm*bn*2];
    using Shape = extents<int, 2*bn, bm>;
    auto result = tensor<threadgroup int, Shape, tensor_inline>(sums, Shape());
    op.run(a, b, result);
    SYNC;
    int c = (tid * vec) % bn;
    #pragma unroll
    for (int r = tid*vec / bn; r < bm; r += SG*32*vec / bn) {
        if (row+r >= rows) continue;
        float s = xs[row+r];
        int offset = r*2*bn+c;
        #pragma unroll
        for (int j = 0; j < vec; ++j) {
            float g = (float(sums[offset+j])*s) * ws[col+c+j];
            float u = (float(sums[offset+bn+j])*s) * ws[n+col+c+j];
            dst[(row+r)*n+col+c+j] = pack(silu(g)*u);
        }
    }
}
#define I8_GATE(name, sg, p, fixed, vec) \
    template [[host_name(name)]] kernel void i8_gate<sg,p,fixed,vec>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        constant int&, uint2, uint)
I8_GATE("gu2",    4,  2, false, 1);
I8_GATE("gu4",    4,  4, false, 1);
I8_GATE("gu16",   4, 16, false, 1);
I8_GATE("gu32",   4, 32, false, 1);
I8_GATE("gu2sg",  2,  8, false, 1);
I8_GATE("gu8sg",  8,  8, false, 1);
I8_GATE("guvec",  4,  8, false, 2);
I8_GATE("gufix",  4,  8, true, 1);
I8_GATE("guvec4", 4,  8, false, 4);
I8_GATE("guvec8", 4,  8, false, 8);
I8_GATE("guv2p4", 4,  4, false, 2);
I8_GATE("guv2p16",4, 16, false, 2);
I8_GATE("guv2fix",4,  8, true, 2);
#undef I8_GATE
#endif

#ifdef QWEN_TENSOR_INT8
// A paired panel places matching gate/up channels 64 columns apart.
// On the measured M5 Max these can be in the same lane of one cooperative
// tensor. Check the coordinates before using that device-specific pairing.
// Missing stores fail the poisoned-output comparison in the replay.
template<int pair, int vec, class T>
inline void write_gate_pair(thread T& g, thread T& u, device const float* xs, device const float* ws,
                            device ushort* dst, int row, int col, int rows) {
    #pragma clang fp reassociate(off)
    constexpr int n = 12288;
    #pragma unroll
    for (ushort i = 0; i < g.get_capacity(); i += vec) {
        if ((i & pair) || i + pair + vec > g.get_capacity()) continue;
        if (!g.is_valid_element(i) || !u.is_valid_element(i + pair)) continue;
        auto a = g.get_multidimensional_index(i);
        auto b = u.get_multidimensional_index(i + pair);
        int m = row + a[1], c = col + a[0];
        if (m >= rows || a[1] != b[1] || a[0] + vec > 64 || a[0] % vec ||
            b[0] != a[0] + (pair ? 64 : 0)) continue;
        float scale = xs[m];
        #pragma unroll
        for (ushort j = 0; j < vec; ++j) {
            float gate = (float(g[i+j]) * scale) * ws[c+j];
            float up = (float(u[i+pair+j]) * scale) * ws[n+c+j];
            dst[m*n+c+j] = pack(silu(gate) * up);
        }
    }
}

// A zero pair offset uses two independent 64-column products. Both
// cooperative tensors use the same coordinates. All cases keep INT32 sums.
template<int bm, int groups, int pair, int vec>
kernel void register_gate(device int8_t* x BUF(0), device const float* xs BUF(1),
                          device int8_t* w BUF(2), device const float* ws BUF(3),
                          device ushort* dst BUF(4), constant int& rows BUF(5), uint2 tile GROUP) {
    constexpr int depth = 4096, n = 12288, width = pair ? 128 : 64;
    constexpr uint panel = 8, cols = n / 64;
    uint linear = tile.y * cols + tile.x;
    uint first = linear / (panel * cols) * panel;
    uint height = min(panel, (uint(rows)+bm-1)/bm - first);
    uint pos = linear % (panel * cols);
    int row = (first + pos % height) * bm, col = (pos / height) * 64;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(depth, rows)).slice(0, row);
    auto weights = Matrix(w, dextents<int, 2>(depth, 2*n));
    auto b = weights.slice(0, 2*col);
    matmul2d<matmul2d_descriptor(bm,width,dynamic_extent,false,true), execution_simdgroups<groups>> op;
    auto g = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int>();
    op.run(a,b,g);
    if constexpr (pair) {
        write_gate_pair<pair,vec>(g,g,xs,ws,dst,row,col,rows);
    } else {
        auto b2 = weights.slice(0, 2*col+64);
        auto u = op.template get_destination_cooperative_tensor<decltype(a), decltype(b2), int>();
        op.run(a,b2,u);
        write_gate_pair<0,vec>(g,u,xs,ws,dst,row,col,rows);
    }
}
#define REG_GATE(name, m, sg, p, v) \
    template [[host_name(name)]] kernel void register_gate<m,sg,p,v>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        constant int&, uint2)
REG_GATE("greg64",     64, 4, 16, 1);
REG_GATE("greg64v4",   64, 4, 16, 4);
REG_GATE("greg64x8",   64, 8,  8, 4);
REG_GATE("greg128",   128, 8, 16, 1);
REG_GATE("greg128v4", 128, 8, 16, 4);
REG_GATE("greg128x4", 128, 4, 16, 4);
REG_GATE("gdual64",    64, 4,  0, 4);
REG_GATE("gdual128",  128, 4,  0, 4);
#undef REG_GATE
#endif
