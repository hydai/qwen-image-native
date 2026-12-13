#pragma once
#include <cstdint>
#include <cstring>

namespace dit_pipeline {
// Use the same fused QKV, prefix and weights in all five configurations.
enum Mode { Base, Heads, Down4, Combined, Full4, Count };
inline constexpr const char* names[] = {"base","heads","down4","combined","full4"};
inline bool head_major(Mode m) { return m == Heads || m == Combined || m == Full4; }
inline const char* gate_kernel(Mode m) {
    return m == Full4 ? "guvec4" : "gate_paired_grouped";
}
inline const char* down_kernel(Mode m) {
    return m == Down4 || m == Combined || m == Full4 ? "down_v4" : nullptr;
}

// The storage order differs, so compare all 128 channels of every head
// against the corresponding token-major reference outside the timer.
inline bool equal_heads(const uint16_t* actual, const uint16_t* ref, int rows) {
    for (int h = 0; h < 32; ++h)
        for (int r = 0; r < rows; ++r)
            if (memcmp(actual+(h*rows+r)*128,ref+(r*32+h)*128,128*sizeof(uint16_t))) return false;
    return true;
}

// Three warm-ups, then three cyclic orders per step. Each arm occupies
// every position once per step. Reverse the direction on alternate steps.
inline Mode triplet_mode(int step, int slot) {
    constexpr Mode order[] = {Base, Combined, Full4};
    if (slot < 0) return order[slot+3];
    return order[(step + slot/3 + (step%2 ? 2 : 1)*(slot%3))%3];
}
void record_sdpa(int rows, int keys, int heads, int batches);
} // namespace dit_pipeline
