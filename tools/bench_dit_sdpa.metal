#ifdef QWEN_TENSOR_INT8
// Read two adjacent heads per H256 segment and emit token-major INT8.
// The lane ownership, reductions and rounding match rotate_out.
inline void rotate_head_pair(device const ushort* x, device char* q, device float* scales,
                             uint stride, uint row, uint tid, uint pair, threadgroup float* peaks) {
    float v[16];
    uint offset = (tid / 16) * 256 + tid % 16;
    uint source = (2 * pair * stride + row) * 128 + tid % 16;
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

kernel void rotate_heads(device const ushort* x BUF(0), device char* q BUF(1),
                         device float* scales BUF(2), constant int& stride BUF(3),
                         uint row GROUP, uint tid LANE) {
    threadgroup float peaks[8];
    rotate_head_pair(x,q,scales,stride,row,tid,tid/16,peaks);
}

// Select the group's local pair but still reduce across all 32 heads.
kernel void rotate_groups(device const ushort* a BUF(0), device const ushort* b BUF(1),
                          device const ushort* c BUF(2), device const ushort* d BUF(3),
                          device char* q BUF(4), device float* scales BUF(5),
                          constant int& stride BUF(6), constant int& heads BUF(7),
                          uint row GROUP, uint tid LANE) {
    threadgroup float peaks[8];
    uint pair = tid/16, group = pair/(heads/2);
    device const ushort* x = group == 0 ? a : group == 1 ? b : group == 2 ? c : d;
    rotate_head_pair(x,q,scales,stride,row,tid,pair%(heads/2),peaks);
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
#define GROUP_QKV(name, heads) \
    template [[host_name(name)]] kernel void attention_qkv<true,false,1,8,false,heads>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device ushort*, device ushort*, device const float*, device const float*, device const float*, \
        device const float*, constant int&, constant int&, constant float&, uint2, uint)
GROUP_QKV("qkv_heads16",16);
GROUP_QKV("qkv_heads8",8);
#undef GROUP_QKV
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

#ifdef QWEN_TENSOR_INT8
// Diagnostic only. One SIMD group computes log(sum(exp(QK / sqrt(128))))
// over one 8x8 image tile or 64 consecutive prefix keys for one query.
// A log sum per tile avoids materializing the dense attention matrix.
inline int spatial_token(uint tile, uint pos) {
    uint x = (tile % 15) * 8 + pos % 8, y = (tile / 15) * 8 + pos / 8;
    return x < 114 && y < 76 ? int(y * 114 + x) : -1;
}

kernel void sdpa_tile_mass(device const ushort4* q BUF(0), device const ushort4* k BUF(1),
                           device float* logmass BUF(2), constant int& prefix BUF(3),
                           constant int& phase BUF(4), uint3 group GROUP, uint lane LANE) {
    constexpr int rows = 114 * 76, tiles = 150;
    int keys = rows + prefix, head = group.z;
    int query = spatial_token((phase + 53*head) % tiles, group.y);
    if (query < 0) return;
    auto query_ptr = q + (head * rows + query) * 32;
    float scores[2];
    for (uint j = 0; j < 2; ++j) {
        int pos = lane + j * 32;
        int key;
        if (group.x < tiles) {
            key = spatial_token(group.x, pos);
            if (key >= 0) key += prefix;
        } else {
            key = (int(group.x) - tiles) * 64 + pos;
            if (key >= prefix) key = -1;
        }
        float score = -1e30f;
        if (key >= 0) {
            auto key_ptr = k + (head * keys + key) * 32;
            float4 sum = 0.f;
            for (int i = 0; i < 32; ++i) {
                float4 a = as_type<float4>(uint4(query_ptr[i]) << 16);
                float4 b = as_type<float4>(uint4(key_ptr[i]) << 16);
                sum += a * b;
            }
            score = (sum.x + sum.y + sum.z + sum.w) * rsqrt(128.f);
        }
        scores[j] = score;
    }
    float peak = simd_max(max(scores[0], scores[1]));
    float mass = simd_sum(exp(scores[0] - peak) + exp(scores[1] - peak));
    if (!lane)
        logmass[(head * 64 + group.y) * (tiles + (prefix+63)/64) + group.x] = peak + log(mass);
}
#endif
