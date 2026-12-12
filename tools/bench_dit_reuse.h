#pragma once

#include <array>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace throughput {
inline std::string experiment = "replay";
inline void select(const std::string& name) {
    if (name != "replay" && name != "control" && name != "rows" && name != "tiles" && name != "tuned")
        throw std::runtime_error("Expected --dit-experiment replay, control, rows, tiles or tuned");
    experiment = name;
}

enum class Kernel { Base, WideGeneric, Square, Wide, Tall };
inline Kernel kernel = Kernel::Base;
inline int replaced = 0;

struct Shape {
    const char* name;
    int rows, cols;
};

inline Shape choose(Kernel variant, bool qkv, bool gate_up) {
    switch (variant) {
        case Kernel::WideGeneric: return {"project_int8_wide_down", 64, 128};
        case Kernel::Square: return {qkv ? "qkv_square" : gate_up ? "gate_up_square" : "resid_square", 64, 64};
        case Kernel::Wide: return {qkv ? "qkv_wide" : gate_up ? "gate_up_wide" : "resid_wide", 64, 128};
        case Kernel::Tall: return {qkv ? "qkv_tall" : gate_up ? "gate_up_tall" : "resid_tall", 128, 64};
        default: throw std::runtime_error("Expected an experimental projection");
    }
}

// Image projections appear in this order for each of the 32 W8A8 blocks.
// Compare the complete quantized row even when the scale changed: an INT32
// dot product can be reused before applying the new scale.
struct RowHistory {
    std::vector<int8_t> codes;
    std::vector<float> scales;
};
struct Hits { int codes = 0, both = 0, rows = 0; };
inline constexpr const char* names[] = {"qkv", "attention_out", "gate_up", "mlp_down"};
inline std::array<RowHistory, 32 * std::size(names)> history;
inline std::array<Hits, std::size(names)> counts;
inline size_t projection = 0;
inline int step = -1;

inline void observe(const char* name, const int8_t* codes, const float* scales, int rows, int k) {
    if (step < 0 || experiment != "rows") return;
    size_t slot = projection % counts.size();
    if (projection >= history.size() || std::strcmp(names[slot], name) ||
        rows != 8664 || k != (slot == 3 ? 12288 : 4096))
        throw std::runtime_error("Unexpected image projection order or shape");
    auto& prev = history[projection++];
    auto& hits = counts[slot];
    hipDeviceSynchronize();
    if (step) {
        for (int r = 0; r < rows; ++r) {
            size_t off = size_t(r) * k;
            if (!std::memcmp(codes + off, prev.codes.data() + off, k)) {
                ++hits.codes;
                hits.both += !std::memcmp(scales + r, prev.scales.data() + r, sizeof(float));
            }
        }
        hits.rows += rows;
    }
    if (step != 7) {
        prev.codes.assign(codes, codes + size_t(rows) * k);
        prev.scales.assign(scales, scales + rows);
    }
}

inline void end_step() {
    if (experiment == "tuned") {
        if (replaced != 32) throw std::runtime_error("Expected 32 specialized gate/up products per step");
        replaced = 0;
        if (step == 7) puts("[check] gate_up_square=256");
    }
    if (experiment != "rows") return;
    if (projection != history.size()) throw std::runtime_error("Incomplete projection sample");
    if (step) {
        for (size_t j = 0; j < counts.size(); ++j) {
            const auto& c = counts[j];
            printf("[reuse] step=%d name=%s equal_codes=%d equal_codes_and_scale=%d total=%d\n",
                   step+1, names[j], c.codes, c.both, c.rows);
        }
    }
    if (step == 7) history = {};
    projection = 0;
    counts = {};
}
} // namespace throughput
