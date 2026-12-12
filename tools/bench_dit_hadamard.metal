#ifdef QWEN_TENSOR_INT8
// A half SIMD group owns a 256-channel transform. Keep the original H4
// rounding at each stage, moving work between registers and lane shuffles.
template<bool last>
inline float exchange_h4(float v, ushort stride) {
    #pragma clang fp reassociate(off)
    float a = simd_shuffle_xor(v,stride);
    float b = simd_shuffle_xor(v,2*stride);
    float c = simd_shuffle_xor(v,3*stride);
    if constexpr (last) return ((v+a)+b)-c;
    return (v+a)+(b-c);
}

template<int span>
inline void vector_rotate(thread float* v) {
    for (int i = 0; i < 16; i += 4) local_h4(v[i],v[i+1],v[i+2],v[i+3]);
    if constexpr (span == 16) {
        for (int i = 0; i < 4; ++i) local_h4(v[i],v[i+4],v[i+8],v[i+12]);
        for (int i = 0; i < 16; ++i) v[i] = exchange_h4<true>(exchange_h4<false>(v[i],1),4);
    } else {
        for (int i = 0; i < 16; ++i) v[i] = exchange_h4<false>(exchange_h4<false>(v[i],1),4);
        for (int i = 0; i < 4; ++i) final_h4(v[i],v[i+4],v[i+8],v[i+12]);
    }
}

template<int width, bool norm, int span>
kernel void vector_h256(device const ushort* x BUF(0), device const float* w BUF(1),
                        device char4* q BUF(2), device float* scales BUF(3),
                        constant float& eps BUF(4), uint row GROUP, uint tid LANE) {
    constexpr int warps = width/512;
    constexpr int stride = span == 4 ? 64 : 4;
    threadgroup float peaks[warps];
    uint base = row*width;
    uint offset = (tid/16)*256 + (tid%16)*span;
    float v[16];
    if constexpr (norm) {
        // Preserve the column ownership and summation order of rotate_ada.
        threadgroup float normalized[4096];
        float sum = 0;
        for (int i = 0; i < 16; ++i) {
            v[i] = unpack(x[base+i*256+tid]);
            sum += v[i];
        }
        float mean = group_sum(sum,tid,peaks)/width, ss = 0;
        for (int i = 0; i < 16; ++i) {
            v[i] -= mean;
            ss += v[i]*v[i];
        }
        float inv = rsqrt(group_sum(ss,tid,peaks)/width+eps);
        for (int i = 0; i < 16; ++i) {
            uint k = i*256+tid;
            normalized[k] = v[i]*(inv*(1+w[k]));
        }
        SYNC;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) v[4*i+j] = normalized[offset+i*stride+j];
    } else {
        for (int i = 0; i < 4; ++i) {
            ushort4 input = ((device const ushort4*)x)[(base+offset+i*stride)/4];
            for (int j = 0; j < 4; ++j) v[4*i+j] = unpack(input[j]);
        }
    }
    vector_rotate<span>(v);
    float mx = 0;
    for (int i = 0; i < 16; ++i) {
        v[i] *= 0.0625f;
        mx = max(mx,abs(v[i]));
    }
    mx = simd_max(mx);
    if (!(tid%32)) peaks[tid/32] = mx;
    SYNC;
    float scale = max(simd_max(tid%32 < warps ? peaks[tid%32] : 0.f)/127.f,1e-12f);
    if (!tid) scales[row] = scale;
    for (int i = 0; i < 4; ++i) {
        char4 packed;
        for (int j = 0; j < 4; ++j)
            packed[j] = char(rint(clamp(v[4*i+j]/scale,-127.f,127.f)));
        q[(base+offset+i*stride)/4] = packed;
    }
}

#define H256_VARIANT(name,width,norm,span) \
    template [[host_name(#name)]] kernel void vector_h256<width,norm,span>( \
        device const ushort*, device const float*, device char4*, device float*, constant float&, uint, uint);
H256_VARIANT(ada4,4096,true,4)
H256_VARIANT(ada16,4096,true,16)
H256_VARIANT(out4,4096,false,4)
H256_VARIANT(out16,4096,false,16)
H256_VARIANT(mlp4,12288,false,4)
H256_VARIANT(mlp16,12288,false,16)
#undef H256_VARIANT

// Collect four adjacent 64-channel paired products in one group. Keep the
// BF16 round trip in registers so an entire H256 segment is locally visible.
template<int bm, int sg>
kernel void paired_h256(device int8_t* x BUF(0), device const float* xs BUF(1),
                        device int8_t* w BUF(2), device const float* ws BUF(3),
                        device float4* rotated BUF(4), device float* peaks BUF(5),
                        device ushort4* check BUF(6), constant int& rows BUF(7),
                        constant int& capture BUF(8), uint2 tile GROUP, uint tid LANE) {
    #pragma clang fp reassociate(off)
    constexpr int k = 4096, n = 12288, segments = n/256, step = 2*sg;
    // Visit eight tiles along the row axis before advancing to the next segment.
    uint linear = tile.y*segments+tile.x;
    uint first = linear/(8*segments)*8;
    uint height = min(8u,(uint(rows)+bm-1)/bm-first);
    uint id = linear%(8*segments);
    int row = (first+id%height)*bm, segment = id/height;
    using Matrix = tensor<device int8_t, dextents<int,2>, tensor_inline>;
    auto a = Matrix(x, dextents<int,2>(k,rows)).slice(0,row);
    auto weights = Matrix(w, dextents<int,2>(k,2*n));
    matmul2d<matmul2d_descriptor(bm,128,dynamic_extent,false,true),execution_simdgroups<sg>> op;
    threadgroup int sums[bm*128];
    using Shape = extents<int,128,bm>;
    auto result = tensor<threadgroup int,Shape,tensor_inline>(sums,Shape());
    ushort4 values[4][bm/step];
    int col = (tid%16)*4;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int panel = segment*256+p*64;
        auto pair = weights.slice(0,2*panel);
        op.run(a,pair,result);
        SYNC;
        #pragma unroll
        for (int i = 0; i < bm/step; ++i) {
            int r = tid/16+i*step;
            if (row+r >= rows) continue;
            float s = xs[row+r];
            ushort4 bf;
            for (int j = 0; j < 4; ++j) {
                float g = (float(sums[r*128+col+j])*s)*ws[panel+col+j];
                float u = (float(sums[r*128+64+col+j])*s)*ws[n+panel+col+j];
                bf[j] = pack(silu(g)*u);
            }
            values[p][i] = bf;
            if (capture) check[((row+r)*n+panel+col)/4] = bf;
        }
        SYNC;
    }
    #pragma unroll
    for (int i = 0; i < bm/step; ++i) {
        int r = row+tid/16+i*step;
        if (r >= rows) continue;
        float v[16];
        for (int p = 0; p < 4; ++p) {
            ushort4 bf = values[p][i];
            for (int j = 0; j < 4; ++j) v[4*p+j] = unpack(bf[j]);
        }
        vector_rotate<4>(v);
        float mx = 0;
        for (int p = 0; p < 4; ++p) {
            float4 part;
            for (int j = 0; j < 4; ++j) {
                part[j] = v[4*p+j]*0.0625f;
                mx = max(mx,abs(part[j]));
            }
            rotated[(r*n+segment*256+p*64+col)/4] = part;
        }
        for (ushort bit = 1; bit < 16; bit *= 2) mx = max(mx,simd_shuffle_xor(mx,bit));
        if (!col) peaks[r*segments+segment] = mx;
    }
}
#define PAIRED_H256(name,bm,sg) \
    template [[host_name(#name)]] kernel void paired_h256<bm,sg>( \
        device int8_t*, device const float*, device int8_t*, device const float*, \
        device float4*, device float*, device ushort4*, constant int&, constant int&, uint2, uint);
PAIRED_H256(hgate32,32,4)
PAIRED_H256(hgate64,64,8)
#undef PAIRED_H256

// Every warp independently reduces the 48 segment maxima for this token.
kernel void hgate_finish(device const float4* rotated BUF(0), device const float* peaks BUF(1),
                         device char4* q BUF(2), device float* scales BUF(3), uint row GROUP, uint tid LANE) {
    uint lane = tid%32;
    float mx = peaks[row*48+lane];
    if (lane < 16) mx = max(mx,peaks[row*48+32+lane]);
    float scale = max(simd_max(mx)/127.f,1e-12f);
    if (!tid) scales[row] = scale;
    for (int c = tid; c < 3072; c += 256) {
        float4 v = rotated[row*3072+c];
        char4 packed;
        for (int j = 0; j < 4; ++j) packed[j] = char(rint(clamp(v[j]/scale,-127.f,127.f)));
        q[row*3072+c] = packed;
    }
}
#endif
