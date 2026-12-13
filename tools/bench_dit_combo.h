#pragma once
#include <array>
#include <cstdint>
#include <cstring>

namespace dit_pipeline {
// Both studies compare a single change, down4, the two together and
// all three vector stores. Only the first study changes the SDPA layout.
enum Mode { Base, Single, Down4, Combined, Full4, Count };
inline constexpr std::array<const char*,Count> head_names = {"base","heads","down4","combined","full4"};
inline constexpr std::array<const char*,Count> token_names = {"base","out4","down4","resid4","stores4"};
inline bool token_stores = false;
inline auto names = head_names;
inline bool head_major(Mode m) {
    return !token_stores && (m == Single || m == Combined || m == Full4);
}
inline bool vector_output(Mode m) {
    return m == Full4 || (token_stores && (m == Single || m == Combined));
}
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
