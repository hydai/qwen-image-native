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
#define FUSED_QKV_IMPL(name, grouped, shuffle, vec, panel, fixed) \
    template [[host_name(name)]] kernel void attention_qkv<grouped,shuffle,vec,panel,fixed>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device ushort*, device ushort*, device const float*, device const float*, device const float*, \
        device const float*, constant int&, constant int&, constant float&, uint2, uint)
#define FUSED_QKV(name, grouped, shuffle) FUSED_QKV_IMPL(name,grouped,shuffle,1,8,false)
FUSED_QKV("qkv_local",false,false);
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
