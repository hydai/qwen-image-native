// Appended to the embedded shader library only for the attention benchmark.
#ifdef QWEN_TENSOR_INT8
template <int Q, int K, bool Stripes>
kernel void tiled_sdpa(device bfloat* queries BUF(0), device bfloat* keys BUF(1),
                       device bfloat* values BUF(2), device ushort* output BUF(3),
                       constant int& rows BUF(4), constant int& kv_rows BUF(5),
                       constant int& heads BUF(6), uint2 tile GROUP, uint tid LANE) {
    constexpr int dim = 128;
    const int query_start = tile.x * Q, head = tile.y;
    using Matrix = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    auto q = Matrix(queries + head * rows * dim, dextents<int, 2>(dim, rows)).slice(0, query_start);
    auto k = Matrix(keys + head * kv_rows * dim, dextents<int, 2>(dim, kv_rows));
    auto v = Matrix(values + head * kv_rows * dim, dextents<int, 2>(dim, kv_rows));

    matmul2d<matmul2d_descriptor(Q, K, dim, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> qk;
    constexpr int width = Stripes ? (Q == 128 ? 16 : 32) : dim;
    matmul2d<matmul2d_descriptor(Q, width, K, false, false, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> pv;
    // Larger query tiles compute P*V in channel stripes to fit threadgroup memory.
    threadgroup float scratch[Q * width];
    threadgroup bfloat probabilities[Q * K];
    using ScoreShape = extents<int, K, Q>;
    auto scores = tensor<threadgroup float, ScoreShape, tensor_inline>(scratch, ScoreShape());
    auto p = tensor<threadgroup bfloat, ScoreShape, tensor_inline>(probabilities, ScoreShape());
    auto block_output = tensor<threadgroup float, extents<int, width, Q>, tensor_inline>(scratch, extents<int, width, Q>());
    threadgroup float maxima[Q], totals[Q], previous_weight[Q];
    float accum[Q] = {};
    if (tid < Q) {
        maxima[tid] = -INFINITY;
        totals[tid] = 0;
    }
    SYNC;
    for (int base = 0; base < kv_rows; base += K) {
        auto key_tile = k.slice(0, base);
        // In the striped version the BF16 score and probability share one slot.
        if constexpr (Stripes) qk.run(q, key_tile, p);
        else qk.run(q, key_tile, scores);
        SYNC;
        const int lane = tid % 32;
        for (int row = tid / 32; row < Q; row += 4) {
            float logits[K / 32];
            float largest = -INFINITY;
            for (int c = lane; c < K; c += 32) {
                float x;
                if constexpr (Stripes) x = float(probabilities[row * K + c]) * rsqrt(float(dim));
                else x = scratch[row * K + c] * rsqrt(float(dim));
                if (base + c >= kv_rows) x = -INFINITY;
                logits[c / 32] = x;
                largest = max(largest, x);
            }
            float old_max = maxima[row], old_sum = totals[row];
            float new_max = max(old_max, simd_max(largest));
            float factor = exp(old_max - new_max), sum = 0;
            for (int c = lane; c < K; c += 32) {
                float weight = exp(logits[c / 32] - new_max);
                probabilities[row * K + c] = bfloat(weight);
                sum += weight;
            }
            float new_sum = old_sum * factor + simd_sum(sum);
            if (lane == 0) {
                previous_weight[row] = factor;
                maxima[row] = new_max;
                totals[row] = new_sum;
            }
        }
        SYNC;
        for (int col = 0; col < dim; col += width) {
            auto value_tile = v.slice(col, base);
            pv.run(p, value_tile, block_output);
            SYNC;
            for (int i = tid; i < Q * width; i += 128) {
                int a = (col / width) * (Q * width / 128) + i / 128;
                accum[a] = accum[a] * previous_weight[i / width] + scratch[i];
            }
            SYNC;
        }
    }
    for (int col = 0; col < dim; col += width) {
        for (int i = tid; i < Q * width; i += 128) {
            int row = query_start + i / width;
            if (row < rows) {
                int a = (col / width) * (Q * width / 128) + i / 128;
                output[(row * heads + head) * dim + col + i % width] = pack(accum[a] / totals[i / width]);
            }
        }
    }
}

#define TILE(Q, K, STRIPED, NAME) template [[host_name(NAME)]] \
kernel void tiled_sdpa<Q,K,STRIPED>(device bfloat*, device bfloat*, device bfloat*, device ushort*, \
                             constant int&, constant int&, constant int&, uint2, uint);
TILE(16, 64, false, "tiled_sdpa_16x64")
TILE(32, 64, false, "tiled_sdpa_32x64")
TILE(32, 128, false, "tiled_sdpa_32x128")
TILE(64, 64, true, "tiled_stripe_64x64")
TILE(64, 128, true, "tiled_stripe_64x128")
TILE(128, 64, true, "tiled_stripe_128x64")
#undef TILE
#endif
