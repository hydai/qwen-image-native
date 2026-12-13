#pragma once
#include <cstdint>
#include <cstring>

namespace dit_pipeline {
// All studies share the replay schedule. The last two modes and the
// control also run on identical latents in the three-way trajectory.
enum Mode { Base, Aux1, Aux2, Trial1, Trial2, Count };
enum class Output { Token, Head1, Head4 };
struct Variant {
    const char* name;
    Output output;
    bool out4, gate4, down4;
};
inline constexpr Variant head_modes[Count] = {
    {"base",     Output::Token, false, false, false},
    {"heads",    Output::Head4, false, false, false},
    {"down4",    Output::Token, false, false, true},
    {"combined", Output::Head4, false, false, true},
    {"full4",    Output::Head4, true,  true,  true}
};
inline constexpr Variant token_modes[Count] = {
    {"base",    Output::Token, false, false, false},
    {"out4",    Output::Token, true,  false, false},
    {"down4",   Output::Token, false, false, true},
    {"resid4",  Output::Token, true,  false, true},
    {"stores4", Output::Token, true,  true,  true}
};
// Keep both residual stores fixed. Head1 removes only the graph output
// transpose. Head4 additionally reshapes the 32 heads to four batches.
inline constexpr Variant layout_modes[Count] = {
    {"base",     Output::Token, true, false, true},
    {"tokenall", Output::Token, true, true,  true},
    {"headall",  Output::Head4, true, true,  true},
    {"head1",    Output::Head1, true, false, true},
    {"head4",    Output::Head4, true, false, true}
};
// The tile experiment changes only the traversal of the two MLP grids.
inline constexpr Variant tile_modes[Count] = {
    {"base",    Output::Token, true, true, true},
    {"row8",    Output::Token, true, true, true},
    {"mortonN", Output::Token, true, true, true},
    {"panel8",  Output::Token, true, true, true},
    {"mortonM", Output::Token, true, true, true}
};
inline const Variant* modes = head_modes;
inline const char* mode_name(int i) { return modes[i].name; }
inline bool head_major(Mode m) { return modes[m].output != Output::Token; }
inline int graph_batches(Mode m) { return modes[m].output == Output::Head4 ? 4 : 1; }
inline bool vector_output(Mode m) { return modes[m].out4; }
inline const char* gate_kernel(Mode m) {
    if (modes == tile_modes) {
        constexpr const char* kernels[] = {"guvec4", "gate_row8", "gate_mortonN", "gate_panel8", "gate_mortonM"};
        return kernels[m];
    }
    return modes[m].gate4 ? "guvec4" : "gate_paired_grouped";
}
inline const char* down_kernel(Mode m) {
    if (modes == tile_modes) {
        constexpr const char* kernels[] = {"down_v4", "down_row8", "down_mortonN", "down_panel8", "down_mortonM"};
        return kernels[m];
    }
    return modes[m].down4 ? "down_v4" : nullptr;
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
    constexpr Mode order[] = {Base, Trial1, Trial2};
    if (slot < 0) return order[slot+3];
    return order[(step + slot/3 + (step%2 ? 2 : 1)*(slot%3))%3];
}
void record_sdpa(int rows, int keys, int heads, int batches, bool head_output);
} // namespace dit_pipeline
