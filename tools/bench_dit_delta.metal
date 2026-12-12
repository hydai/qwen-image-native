#ifdef QWEN_TENSOR_INT8
// A SIMD group counts a row of aligned channel groups. Mark a 128-channel
// group if any difference is nonzero or exceeds a signed four/eight-bit code.
// Accumulate in 32 bits, subtract in 16 bits (the range is -255..255).
kernel void delta_scan(device const char4* x BUF(0), device const char4* prev BUF(1),
                       device uint* stats BUF(2), device uchar* flags BUF(3),
                       constant int& depth BUF(4), constant int& shift BUF(5),
                       uint row GROUP, uint tid LANE) {
    if (row < uint(shift) || (shift == 1 && row % 114 == 0)) return;
    uint counts[13] = {};
    uint adjacent = 0;
    for (int g = 0; g < depth/128; ++g) {
        int i = (row * depth + 128*g) / 4 + tid;
        short4 d = short4(x[i]) - short4(prev[i - shift*depth/4]);
        bool4 eq = d == 0;
        bool4 f4 = (d >= -8) & (d <= 7), f8 = (d >= -128) & (d <= 127);
        counts[0] += uint(eq.x) + uint(eq.y) + uint(eq.z) + uint(eq.w);
        counts[1] += uint(eq.x && eq.y) + uint(eq.z && eq.w);
        counts[9] += uint(f4.x) + uint(f4.y) + uint(f4.z) + uint(f4.w);
        counts[10] += uint(f8.x) + uint(f8.y) + uint(f8.z) + uint(f8.w);
        uint mask = uint(!all(eq)) | (uint(!all(f4)) << 1) | (uint(!all(f8)) << 2);
        counts[2] += !(mask & 1);
        #pragma unroll
        for (ushort j = 0; j < 5; ++j) {
            mask |= simd_shuffle_xor(mask, ushort(1 << j));
            counts[3+j] += !(mask & 1);
        }
        if (!tid) {
            flags[row * (depth/128) + g] = uchar(mask);
            counts[11] += !(mask & 2);
            counts[12] += !(mask & 4);
            if (g & 1) counts[8] += !((mask | adjacent) & 1);
            adjacent = mask;
        }
    }
    #pragma unroll
    for (int j = 0; j < 13; ++j) {
        uint value = simd_sum(counts[j]);
        if (!tid) stats[13*row+j] = (j >= 3 && j <= 7) ? value >> (j-2) : value;
    }
}

// If one signed difference would overflow, recompute the whole token from
// its current codes. Otherwise the raw product is old_dot + delta_dot.
kernel void delta_encode(device const char4* x BUF(0), device const char4* prev BUF(1),
                         device char4* saved BUF(2), device char4* encoded BUF(3),
                         device int* first BUF(4), device const int* order BUF(5),
                         constant int& ranked BUF(6), uint row GROUP, uint tid LANE) {
    threadgroup int lows[8];
    short4 diff[4];
    char4 current[4];
    int first_group = 32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int g = j*8 + tid/32;
        uint i = row*1024 + (ranked ? order[g] : g)*32 + tid%32;
        current[j] = x[i];
        saved[i] = current[j];
        diff[j] = short4(current[j]) - short4(prev[i]);
        if (any(diff[j] != 0)) first_group = min(first_group, g);
        if (any(diff[j] < -128) || any(diff[j] > 127)) first_group = -1;
    }
    int low = simd_min(first_group);
    if (!(tid % 32)) lows[tid/32] = low;
    SYNC;
    low = simd_min(tid%32 < 8 ? lows[tid%32] : 32);
    if (!tid) first[row] = low;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        encoded[row*1024+j*256+tid] = low < 0 ? current[j] : char4(diff[j]);
}

kernel void delta_gather(device const char4* src BUF(0), device const uint* order BUF(1),
                         device char4* output BUF(2), uint row GROUP, uint tid LANE) {
    uint token = order[row];
    for (int j = 0; j < 1024; j += 256)
        output[row*1024+j+tid] = src[token*1024+j+tid];
}

// Sort by unchanged leading 128-channel groups. Each tile may omit the
// shortest shared prefix. Store raw INT32 sums before rescaling and gating.
template<bool delta, bool grouped>
kernel void delta_product(device int8_t* x BUF(0), device const float* xs BUF(1),
                          device int8_t* w BUF(2), device const float* ws BUF(3),
                          device ushort* dst BUF(4), device const float* gate BUF(5),
                          device const int* old BUF(6), device int* next BUF(7),
                          device const int* first BUF(8), device const uint* order BUF(9),
                          constant int& rows BUF(10), uint2 tile GROUP, uint tid LANE) {
    #pragma clang fp reassociate(off)
    constexpr int k = 4096, size = 64;
    int row = tile.y*size, col = tile.x*size;
    int start = grouped ? max(0, first[order[row]]) * 128 : 0;
    threadgroup int sums[size*size];
    if (start < k) {
        using Matrix = tensor<device int8_t,dextents<int,2>,tensor_inline>;
        auto a = Matrix(x,dextents<int,2>(k,rows)).slice(start,row);
        auto b = Matrix(w,dextents<int,2>(k,k)).slice(start,col);
        matmul2d<matmul2d_descriptor(size,size,dynamic_extent,false,true),execution_simdgroups<4>> op;
        using Shape = extents<int,size,size>;
        auto result = tensor<threadgroup int,Shape,tensor_inline>(sums,Shape());
        op.run(a,b,result);
    }
    SYNC;
    int n = col + tid % size;
    for (int j = tid; j < size*size; j += 128) {
        int m = row + j/size;
        if (m >= rows) continue;
        int token = grouped ? int(order[m]) : m;
        int index = token*k + n;
        int v = start < k ? sums[j] : 0;
        if (delta && first[token] >= 0) v += old[index];
        next[index] = v;
        float value = (float(v) * xs[token]) * ws[n];
        store_gated_residual(dst,gate,index,n,value);
    }
}
#define DELTA_PRODUCT(name, delta, grouped) \
    template [[host_name(name)]] kernel void delta_product<delta,grouped>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device const float*, device const int*, device int*, device const int*, device const uint*, \
        constant int&, uint2, uint)
DELTA_PRODUCT("delta_seed",false,false);
DELTA_PRODUCT("delta_dense",true,false);
DELTA_PRODUCT("delta_prefix",true,true);
#undef DELTA_PRODUCT
#endif
