#pragma once
#include "metal/runtime.h"
#include <cstring>
#include <dispatch/dispatch.h>

namespace dit_pipeline {
enum Mode { Base, View, QkvPad, GatePad, BothPad, Count };
inline constexpr const char* names[] = {"base", "view", "qkvpad", "gatepad", "bothpad"};
inline bool padded(Mode m, bool gate) {
    return m == BothPad || m == (gate ? GatePad : QkvPad);
}

// Copy directly from the memory-mapped rows. Preserve the paired gate/up
// order and poison the unused bytes to expose a wrong reduction extent.
template<class Row>
inline int8_t* upload_stride(int rows, Row source) {
    constexpr int k = 4096, pitch = k + 256;
    int8_t* dst;
    hipMalloc(&dst, size_t(rows) * pitch);
    dispatch_apply(4, DISPATCH_APPLY_AUTO, ^(size_t part) {
        for (int i = int(part)*rows/4; i < (int(part)+1)*rows/4; ++i) {
            memcpy(dst + i*pitch, source(i), k);
            memset(dst + i*pitch + k, 0x35, pitch-k);
        }
    });
    return dst;
}

inline int8_t* upload_qkv(const int8_t* q, const int8_t* k, const int8_t* v) {
    const int8_t* parts[] = {q, k, v};
    return upload_stride(12288, [=](int i) { return parts[i/4096] + (i%4096)*4096; });
}

inline int8_t* upload_gate(const int8_t* gate, const int8_t* up) {
    return upload_stride(24576, [=](int i) {
        const auto* part = (i/64) % 2 ? up : gate;
        return part + ((i/128)*64 + i%64)*4096;
    });
}
} // namespace dit_pipeline
