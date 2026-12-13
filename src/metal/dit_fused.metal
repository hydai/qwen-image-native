// Shared by the generation trial and the throughput sweeps. Only the two
// grouped variants below are instantiated in the generation library.
#ifdef QWEN_TENSOR_INT8
// Keep both products in threadgroup storage until the pointwise epilogue.
// The paired variant reads adjacent 64-row gate/up panels as a single RHS.
// The dual variants keep the original checkpoint layout.
// Benchmark-only instantiations set a physical pitch and slice exactly k
// logical elements per row. The generation path retains dynamic slices.
template<bool paired, bool grouped, int gap = 0, size_t... shape>
kernel void combined_gate(device int8_t* x BUF(0), device const float* xs BUF(1),
                          device int8_t* w BUF(2), device const float* ws BUF(3),
                          device ushort* dst BUF(4), constant int& rows BUF(5),
                          uint2 tile GROUP, uint tid LANE) {
    #pragma clang fp reassociate(off)
    constexpr int bm = 64, bn = 64, k = 4096, n = 12288;
    static_assert(gap == 0 || (paired && gap > 0 && sizeof...(shape) == 2));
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
    auto weights = Matrix(w, dextents<int, 2>(k + gap, 2*n));
    constexpr int width = paired ? 2*bn : bn;
    matmul2d<matmul2d_descriptor(bm, width, dynamic_extent, false, true),
             execution_simdgroups<4>> op;
    threadgroup int sums[2 * bm * bn];
    using Shape = extents<int, width, bm>;
    using Acc = tensor<threadgroup int, Shape, tensor_inline>;
    auto g = weights.slice<shape...>(0, paired ? 2 * col : col);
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
template [[host_name("gate_paired_grouped")]] kernel void combined_gate<true, true>(
    device int8_t*, device const float*, device int8_t*, device const float*,
    device ushort*, constant int&, uint2, uint);

// Reproduce both INT8 dequantization and the intermediate BF16 rounding
// before Q/K normalization. Each 64x128 product spans a single head.
inline ushort attention_bf16(int dot, float xs, float ws) {
    #pragma clang fp reassociate(off)
    return pack((float(dot) * xs) * ws);
}

template<bool grouped, bool shuffle, int vec = 1, uint panel = 8, bool fixed = false, int heads = 32,
         int kv_alignment = 1, int gap = 0, size_t... shape>
kernel void attention_qkv(device int8_t* x BUF(0), device const float* xs BUF(1),
                          device int8_t* weights BUF(2), device const float* ws BUF(3),
                          device ushort* q BUF(4), device ushort* key BUF(5), device ushort* val BUF(6),
                          device const float* qnorm BUF(7), device const float* knorm BUF(8),
                          device const float* cosine BUF(9), device const float* sine BUF(10),
                          constant int& rows BUF(11), constant int& keys BUF(12), constant float& eps BUF(13),
                          uint2 tile GROUP, uint tid LANE) {
    constexpr int bm = 64, bn = 128, dim = 4096;
    static_assert(gap == 0 || (gap > 0 && sizeof...(shape) == 2));
    if constexpr (grouped) {
        constexpr uint cols = 3 * heads;
        uint linear = tile.y * cols + tile.x;
        uint first = linear / (panel * cols) * panel;
        uint height = min(panel, (uint(rows)+bm-1)/bm - first);
        uint i = linear % (panel * cols);
        tile = uint2(i / height, first + i % height);
    }
    // A benchmark slice binds weights/scales at its first head. The distance
    // between the Q, K and V panels is still the full model width.
    int part = tile.x / heads, h = tile.x % heads;
    int row = tile.y * bm, col = part * dim + h * bn;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(dim, rows)).slice(0, row);
    auto b = Matrix(weights, dextents<int, 2>(dim + gap, 2*dim + heads*bn))
                 .slice<shape...>(0, col);
    matmul2d<matmul2d_descriptor(bm,bn,fixed ? dim : dynamic_extent,false,true), execution_simdgroups<4>> op;
    threadgroup int sums[bm * bn];
    using Shape = extents<int,bn,bm>;
    auto result = tensor<threadgroup int,Shape,tensor_inline>(sums,Shape());
    op.run(a,b,result);
    SYNC;
    // A benchmark may leave masked rows at the end of each K/V head.
    // The prefix and image still occupy the first "keys" rows.
    int stride = keys;
    if constexpr (kv_alignment > 1)
        stride = ((keys + kv_alignment - 1) / kv_alignment) * kv_alignment;
    int start = !part ? h * rows : h * stride + keys - rows;
    device ushort* dst = part ? key : q;
    device const float* norm = part ? knorm : qnorm;
    if constexpr (vec == 1) {
        if (part == 2) {
            float sw = ws[col + tid];
            for (int i = 0; i < bm && row+i < rows; ++i)
                val[(start + row+i)*bn + tid] = attention_bf16(sums[i*bn+tid],xs[row+i],sw);
            return;
        }
        if constexpr (!shuffle) {
            float sw = ws[col + tid];
            for (int i = 0; i < bm && row+i < rows; ++i) {
                int at = i*bn + tid;
                sums[at] = int(attention_bf16(sums[at],xs[row+i],sw));
            }
            SYNC;
        }
    } else {
        // Convert adjacent channels without changing the rounding before RMSNorm.
        int c = tid * vec % bn;
        for (int i = tid * vec / bn; i < bm && row+i < rows; i += vec) {
            float scale = xs[row+i];
            #pragma unroll
            for (int j = 0; j < vec; ++j) {
                int at = i*bn + c+j;
                ushort value = attention_bf16(sums[at],scale,ws[col+c+j]);
                if (part == 2) val[(start + row+i)*bn + c+j] = value;
                else sums[at] = int(value);
            }
        }
        if (part == 2) return;
        SYNC;
    }
    uint lane = tid % 32;
    for (int i = tid/32; i < bm && row+i < rows; i += 4) {
        float vv[4], ss = 0;
        for (int j = 0; j < 4; ++j) {
            int c = lane + 32*j;
            int dot = sums[i*bn+c];
            ushort bf = shuffle ? attention_bf16(dot,xs[row+i],ws[col+c]) : ushort(dot);
            vv[j] = unpack(bf);
            ss += vv[j] * vv[j];
        }
        float inv = rsqrt(simd_sum(ss)/128 + eps);
        device ushort* out = dst + (start+row+i)*bn;
        if constexpr (shuffle) {
            for (int j = 0; j < 4; ++j) {
                int c = lane + 32*j, t = (row+i)*64 + c/2;
                float x0 = vv[j] * inv * norm[c];
                float other = simd_shuffle_xor(x0,1);
                float cs = cosine[t], sn = sine[t];
                out[c] = pack(c % 2 ? other*sn + x0*cs : x0*cs - other*sn);
            }
        } else {
            for (int j = lane; j < 64; j += 32) {
                float lo = unpack(ushort(sums[i*bn+2*j])) * inv * norm[2*j];
                float hi = unpack(ushort(sums[i*bn+2*j+1])) * inv * norm[2*j+1];
                float cs = cosine[(row+i)*64+j], sn = sine[(row+i)*64+j];
                out[2*j] = pack(lo*cs-hi*sn);
                out[2*j+1] = pack(lo*sn+hi*cs);
            }
        }
    }
}
template [[host_name("qkv_local_grouped")]] kernel void attention_qkv<true, false>(
    device int8_t*, device const float*, device int8_t*, device const float*, device ushort*,
    device ushort*, device ushort*, device const float*, device const float*, device const float*,
    device const float*, constant int&, constant int&, constant float&, uint2, uint);
#endif
