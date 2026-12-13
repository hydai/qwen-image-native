#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace dit_pipeline {
enum Mode { Base, Mask, Keys32, Keys64, Keys128, Count };
inline constexpr const char* names[] = {"base", "mask", "keys32", "keys64", "keys128"};
inline constexpr int alignment[] = {1, 1, 32, 64, 128};
inline constexpr const char* qkv_names[] = {
    "qkv_local_grouped", "qkv_local_grouped", "qkv_keys32", "qkv_keys64", "qkv_keys128"
};
inline int pitch(int keys, Mode mode) {
    int a = alignment[mode];
    return ((keys + a - 1) / a) * a;
}

// Replay checks must compare all the real elements, including the prefix,
// and catch any write into the guard at the end of each head.
inline bool equal_kv(const uint16_t* data, const uint16_t* dense, int keys, Mode mode) {
    int stride = pitch(keys, mode);
    for (int h = 0; h < 32; ++h) {
        auto head = data + h * stride * 128;
        if (memcmp(head, dense + h * keys * 128, keys * 128 * sizeof(uint16_t))) return false;
        if (!std::all_of(head + keys * 128, head + stride * 128,
                         [](uint16_t x) { return x == 0x4141; })) return false;
    }
    return true;
}
} // namespace dit_pipeline
