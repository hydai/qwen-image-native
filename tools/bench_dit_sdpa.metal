#ifdef QWEN_TENSOR_INT8
// Read two adjacent heads per H256 segment and emit token-major INT8.
// The lane ownership, reductions and rounding match rotate_out.
kernel void rotate_heads(device const ushort* x BUF(0), device char* q BUF(1),
                         device float* scales BUF(2), constant int& stride BUF(3),
                         uint row GROUP, uint tid LANE) {
    threadgroup float peaks[8];
    float v[16];
    uint offset = (tid / 16) * 256 + tid % 16;
    uint source = (2 * (tid / 16) * stride + row) * 128 + tid % 16;
    for (int i = 0; i < 8; ++i) {
        v[i] = unpack(x[source + i * 16]);
        v[i+8] = unpack(x[source + stride * 128 + i * 16]);
    }
    for (int i = 0; i < 16; ++i) {
        for (ushort s = 1; s <= 4; s *= 4) {
            #pragma clang fp reassociate(off)
            float a = simd_shuffle_xor(v[i], s), b = simd_shuffle_xor(v[i], 2*s);
            float c = simd_shuffle_xor(v[i], 3*s);
            v[i] = (v[i] + a) + (b - c);
        }
    }
    for (int i = 0; i < 16; i += 4) local_h4(v[i], v[i+1], v[i+2], v[i+3]);
    for (int i = 0; i < 4; ++i) final_h4(v[i], v[i+4], v[i+8], v[i+12]);
    float mx = 0;
    for (int i = 0; i < 16; ++i) {
        v[i] *= 0.0625f;
        mx = max(mx, abs(v[i]));
    }
    mx = simd_max(mx);
    if (!(tid % 32)) peaks[tid / 32] = mx;
    SYNC;
    float scale = max(simd_max(tid % 32 < 8 ? peaks[tid % 32] : 0.f) / 127.f, 1e-12f);
    if (!tid) scales[row] = scale;
    for (int i = 0; i < 16; ++i)
        q[row * 4096 + offset + i*16] = char(rint(clamp(v[i] / scale, -127.f, 127.f)));
}

// Extra queries are ignored. K/V, including the original prefix, never change.
kernel void pad_queries(device const ushort4* src BUF(0), device ushort4* dst BUF(1),
                        constant int& rows BUF(2), constant int& stride BUF(3),
                        uint2 pos GROUP, uint tid LANE) {
    uint t = pos.x * 8 + tid / 32;
    if (t >= uint(stride)) return;
    dst[(pos.y * stride + t) * 32 + tid % 32] =
        t < uint(rows) ? src[(pos.y * rows + t) * 32 + tid % 32] : ushort4(0);
}

// Compare the actual output layouts without requiring a CPU transpose.
// Each token writes its own three mismatch counts, outside the timed pass.
kernel void sdpa_compare(device const ushort4* reference BUF(0), device const ushort4* actual BUF(1),
                         device const char4* qref BUF(2), device const char4* q BUF(3),
                         device const uint* sref BUF(4), device const uint* s BUF(5),
                         device uint* differences BUF(6), constant int& stride BUF(7),
                         uint row GROUP, uint lane LANE) {
    uint bf = 0, codes = 0;
    for (uint h = 0; h < 32; ++h) {
        uint at = (row * 32 + h) * 32 + lane;
        uint b = stride ? (h * stride + row) * 32 + lane : at;
        bool4 x = reference[at] != actual[b], y = qref[at] != q[at];
        bf += uint(x.x) + uint(x.y) + uint(x.z) + uint(x.w);
        codes += uint(y.x) + uint(y.y) + uint(y.z) + uint(y.w);
    }
    bf = simd_sum(bf);
    codes = simd_sum(codes);
    if (!lane) {
        differences[3*row] = bf;
        differences[3*row+1] = codes;
        differences[3*row+2] = sref[row] != s[row];
    }
}
#endif

#ifdef QWEN_TENSOR_INT8
// Reproduce both INT8 dequantization and the intermediate BF16 rounding
// before Q/K normalization. Each 64x128 product spans a single head.
inline ushort attention_bf16(int dot, float xs, float ws) {
    #pragma clang fp reassociate(off)
    return pack((float(dot) * xs) * ws);
}

template<bool grouped, bool shuffle, int vec = 1, uint panel = 8, bool fixed = false>
kernel void attention_qkv(device int8_t* x BUF(0), device const float* xs BUF(1),
                          device int8_t* weights BUF(2), device const float* ws BUF(3),
                          device ushort* q BUF(4), device ushort* key BUF(5), device ushort* val BUF(6),
                          device const float* qnorm BUF(7), device const float* knorm BUF(8),
                          device const float* cosine BUF(9), device const float* sine BUF(10),
                          constant int& rows BUF(11), constant int& keys BUF(12), constant float& eps BUF(13),
                          uint2 tile GROUP, uint tid LANE) {
    constexpr int bm = 64, bn = 128, dim = 4096;
    if constexpr (grouped) {
        constexpr uint cols = 96;
        uint linear = tile.y * cols + tile.x;
        uint first = linear / (panel * cols) * panel;
        uint height = min(panel, (uint(rows)+bm-1)/bm - first);
        uint i = linear % (panel * cols);
        tile = uint2(i / height, first + i % height);
    }
    int row = tile.y * bm, col = tile.x * bn;
    int part = tile.x / 32, h = tile.x % 32;
    using Matrix = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto a = Matrix(x, dextents<int, 2>(dim, rows)).slice(0, row);
    auto b = Matrix(weights, dextents<int, 2>(dim, 3*dim)).slice(0, col);
    matmul2d<matmul2d_descriptor(bm,bn,fixed ? dim : dynamic_extent,false,true), execution_simdgroups<4>> op;
    threadgroup int sums[bm * bn];
    using Shape = extents<int,bn,bm>;
    auto result = tensor<threadgroup int,Shape,tensor_inline>(sums,Shape());
    op.run(a,b,result);
    SYNC;
    int start = !part ? h * rows : h * keys + keys - rows;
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
#define FUSED_QKV_IMPL(name, grouped, shuffle, vec, panel, fixed) \
    template [[host_name(name)]] kernel void attention_qkv<grouped,shuffle,vec,panel,fixed>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device ushort*, device ushort*, device const float*, device const float*, device const float*, \
        device const float*, constant int&, constant int&, constant float&, uint2, uint)
#define FUSED_QKV(name, grouped, shuffle) FUSED_QKV_IMPL(name,grouped,shuffle,1,8,false)
FUSED_QKV("qkv_local",false,false);
FUSED_QKV("qkv_local_grouped",true,false);
FUSED_QKV("qkv_shuffle",false,true);
FUSED_QKV("qkv_shuffle_grouped",true,true);
FUSED_QKV_IMPL("qkv_v2", true,false,2,8,false);
FUSED_QKV_IMPL("qkv_v4", true,false,4,8,false);
FUSED_QKV_IMPL("qkv_v8", true,false,8,8,false);
FUSED_QKV_IMPL("qkv_v4p4", true,false,4,4,false);
FUSED_QKV_IMPL("qkv_v4p16",true,false,4,16,false);
FUSED_QKV_IMPL("qkv_v4fix",true,false,4,8,true);
#undef FUSED_QKV
#undef FUSED_QKV_IMPL
#endif
