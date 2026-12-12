#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace throughput::delta {
inline constexpr std::array<int,3> blocks = {0,16,31};
inline size_t replayed = 0;
inline bool sample(int block) {
    return std::find(blocks.begin(),blocks.end(),block) != blocks.end();
}
inline void replay(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                   uint16_t* dst, const float* gate, int m, int block);
constexpr int fields = 13;
constexpr int rows = 8664, width = 114;
inline std::array<int8_t*,128> previous{};
inline uint32_t* counters = nullptr;
inline uint8_t* masks = nullptr;

// Independent scalar reference for every counter and every 128-code mask
// of a sampled row. The sign of a difference matters at -128 and -8.
inline void verify(const int8_t* a, const int8_t* b, int row, int k) {
    std::array<uint32_t,fields> want{};
    for (int j = 0; j <= 8; ++j) {
        int n = 1 << j;
        for (int i = 0; i < k; i += n)
            want[j] += !memcmp(a+i,b+i,n);
    }
    for (int g = 0; g < k/128; ++g) {
        int mask = 0;
        for (int i = g*128; i < (g+1)*128; ++i) {
            int d = int(a[i]) - int(b[i]);
            bool f4 = d >= -8 && d <= 7, f8 = d >= -128 && d <= 127;
            want[9] += f4;
            want[10] += f8;
            mask |= (d != 0) | (!f4 << 1) | (!f8 << 2);
        }
        if (masks[row*(k/128)+g] != mask) throw std::runtime_error("Wrong delta mask");
        want[11] += !(mask & 2);
        want[12] += !(mask & 4);
    }
    if (!std::equal(want.begin(),want.end(),counters + row*fields))
        throw std::runtime_error("Delta counter mismatch on row " + std::to_string(row));
}

inline void scan(const int8_t* x, const int8_t* prev, int k, int shift, int step,
                 int block, const char* name) {
    metal::dispatch("delta_scan",MTLSizeMake(rows,1,1),MTLSizeMake(32,1,1),true,
                    x,prev,counters,masks,k,shift);
    hipDeviceSynchronize();
    const int groups = k/128;
    std::array<uint64_t,fields> sum{};
    int valid = 0, entire = 0, narrow = 0, reused = 0, fits4 = 0, fits8 = 0;
    // A whole 64x128 tile can skip its dot products only if the bit is
    // clear for all token rows, including the 24-row final tile.
    std::array<uint8_t,96> combined{};
    for (int row = 0; row < rows; ++row) {
        if (row < shift || (shift == 1 && row % width == 0)) continue;
        if (!valid || row == rows-1 || row == 4097)
            verify(x + row*k,prev + (row-shift)*k,row,k);
        ++valid;
        auto stats = counters + row*fields;
        for (int j = 0; j < fields; ++j) sum[j] += stats[j];
        entire += stats[0] == uint32_t(k);
        narrow += stats[10] == uint32_t(k);
        if (shift) continue;
        for (int g = 0; g < groups; ++g) combined[g] |= masks[row*groups+g];
        if (row % 64 == 63 || row == rows-1) {
            for (int g = 0; g < groups; ++g) {
                reused += !(combined[g] & 1);
                fits4 += !(combined[g] & 2);
                fits8 += !(combined[g] & 4);
            }
            combined.fill(0);
        }
    }
    printf("[delta] step=%d block=%d name=%s shift=%d rows=%d k=%d equal=",
           step+1,block,name,shift,valid,k);
    for (int i = 0; i <= 8; ++i) printf("%s%llu",i ? "," : "",(unsigned long long)sum[i]);
    printf(" fit4=%llu fit8=%llu group4=%llu group8=%llu equal_rows=%d rows8=%d",
           (unsigned long long)sum[9],(unsigned long long)sum[10],(unsigned long long)sum[11],
           (unsigned long long)sum[12],entire,narrow);
    if (!shift) printf(" equal_tiles=%d tiles4=%d tiles8=%d",reused,fits4,fits8);
    putchar('\n');
}

inline void observe(size_t index, int step, const char* name, const int8_t* x, int k) {
    auto& prev = previous.at(index);
    if (!step) {
        if (!index) {
            hipMalloc(&counters,rows*fields*sizeof(uint32_t));
            hipMalloc(&masks,rows*(12288/128));
        }
        hipMalloc(&prev,rows*k);
    } else {
        scan(x,prev,k,0,step,int(index/4),name);
    }
    scan(x,x,k,1,step,int(index/4),name);
    scan(x,x,k,width,step,int(index/4),name);
    if (step != 7) memcpy(prev,x,rows*k);
    else {
        hipFree(prev);
        prev = nullptr;
    }
}

inline void finish(int step) {
    if (step == 7) {
        hipFree(counters);
        hipFree(masks);
        counters = nullptr;
        masks = nullptr;
    }
    printf("[check] delta_step=%d projections=128\n",step+1);
    fflush(stdout);
}
} // namespace throughput::delta
