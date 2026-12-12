#pragma once

#include <array>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_dit_cache.h"
#include "bench_dit_skip.h"
#include "bench_dit_hadamard.h"
#include "bench_dit_overlap.h"
#include "bench_dit_temporal.h"
#include "bench_dit_query.h"
#include "bench_dit_delta.h"
#include "bench_dit_tokens.h"

struct QwenDiTBlock;

namespace throughput {
inline std::string experiment = "replay";
inline bool joint_steps(const std::string& mode) {
    return mode == "joint-steps" || mode == "joint-shift";
}
inline bool vector_stores(const std::string& mode) {
    return mode == "i8-tuned" || mode == "joint-layout";
}
inline bool attention_mode(const std::string& mode) {
    return overlap::active(mode) || query::plan.mask || mode == "sdpa-mass" || mode == "sdpa-sweep" || mode == "sdpa-head" || mode == "sdpa-b4" ||
           mode == "sdpa-b32" || mode == "attn-combo" || mode == "joint-layout";
}
inline bool int8_mode(const std::string& mode) {
    return mode == "i8-sweep" || mode == "i8-gates" || mode == "i8-refine" ||
           mode == "i8-registers" || vector_stores(mode);
}
// Register pairing is GPU-layout dependent. Only replay it against a
// reference velocity, never use it to advance a standalone generation.
inline bool register_trial(const std::string& mode) {
    return mode == "greg64v4" || mode == "greg128v4";
}
inline bool step_mode(const std::string& mode) {
    return joint_steps(mode) || mode == "overlap-steps" || mode == "h256-steps" ||
           mode == "attn-steps" || mode == "i8-steps" || mode == "i8-reg-steps";
}
inline int residual_calls = 0, vector_gates = 0;
inline void int8_residual(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                          uint16_t* dst, const float* gate, int rows, int depth, int block);

inline bool policy_mode(const std::string& mode) {
    return mode == "qkv-normal" || mode == "qkv-user";
}
inline bool qkv_mode(const std::string& mode) {
    return overlap::active(mode) || hadamard::active(mode) || mode == "h256-gate" || skip::plan.width ||
           query::plan.mask || temporal::plan.active() || tokens::plan.mask ||
           cache::plan.kind != cache::Kind::Off || int8_mode(mode) || register_trial(mode) ||
           mode == "i8-qkv" || mode == "qkv-sweep" || mode == "qkv-fused" || policy_mode(mode) ||
           mode == "sdpa-mass" || mode == "attn-combo";
}
inline bool uses_packed() {
    return experiment == "packed" || step_mode(experiment) ||
           attention_mode(experiment) || qkv_mode(experiment);
}
inline int qkv_calls = 0;
inline void run_qkv(const QwenDiTBlock& b, const int8_t* x, const float* xs, const float* cs, const float* sn,
                    uint16_t* q, uint16_t* k, uint16_t* v, int rows, int keys, int block);
inline int attention_calls = 0;
inline bool run_sdpa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                     int8_t* quant, float* scales, int rows, int keys, int block);

inline void select(const std::string& name) {
    if (register_trial(name)) throw std::runtime_error("Use i8-reg-steps to replay register gates");
    cache::plan = cache::parse(name);
    skip::plan = skip::parse(name);
    temporal::plan = temporal::parse(name);
    query::plan = query::parse(name);
    tokens::plan = tokens::parse(name);
    if (name != "replay" && name != "delta" && name != "delta-replay" && name != "control" && name != "rows" &&
        name != "tiles" && name != "tuned" && name != "gates" && name != "blocks" && name != "packed" && !step_mode(name) &&
        !attention_mode(name) && !qkv_mode(name))
        throw std::runtime_error("Expected --dit-experiment replay, control, rows, delta, delta-replay, tiles, tuned, gates, blocks, packed, "
                                 "h256-sweep, h256-gate, h256-v4, h256-v16, h256-steps, "
                                 "overlap-sweep, overlap-steps, overlap-{single,barrier,early}{2,4,19}, "
                                 "sdpa-sweep, sdpa-mass, sdpa-head, sdpa-b4, sdpa-b32, qkv-sweep, qkv-fused, qkv-normal, qkv-user, attn-combo, attn-steps, "
                                 "i8-sweep, i8-gates, i8-registers, i8-refine, i8-qkv, i8-tuned, i8-steps, i8-reg-steps, "
                                 "joint-layout, joint-steps, joint-shift, cache-probe "
                                 "cache-{v,x,c,r1,r4,r8,r12}-STEPS, temporal-probe, temporal-{low,high}-COUNT-STEPS "
                                 "skip-{low,high,relative,center,inner,tail}-WIDTH-STEPS, skip-probe-WIDTH, "
                                 "query-{hold,half,delta,check}-{2,4}-STEPS or tokens-METHOD-EDGE-STEPS");
    experiment = name;
}

enum class Kernel { Base, WideGeneric, Square, Wide, Tall };
inline Kernel kernel = Kernel::Base;
inline int replaced = 0;
inline int packed_prefix = 0;
inline int panels_uploaded = 0;
inline double panel_upload_ms = 0;

// Each 64-channel gate panel immediately precedes the matching up panel.
// Copy straight from the mapped checkpoint to the final shared buffer.
inline int8_t* upload_panels(const int8_t* gate_src, const int8_t* up_src) {
    auto start = GpuTimer::Clock::now();
    auto dst = metal_upload_gate_pairs(gate_src, up_src);
    panel_upload_ms += std::chrono::duration<double, std::milli>(GpuTimer::Clock::now()-start).count();
    ++panels_uploaded;
    return dst;
}

inline void packed_gate(const int8_t* x, const float* xs, const int8_t* w, const float* ws,
                        uint16_t* dst, int m, bool prefix);

// Per-block probes select the image gate/up only. The prefix, remaining
// projections and ordinary denoising pass keep their production paths.
enum class Gate { Base, Square, Dual, DualGrouped, Paired, PairedGrouped, Repeat };
inline constexpr const char* gate_names[] = {
    "base", "square", "dual", "dual_grouped", "paired", "paired_grouped", "repeat"
};
inline Gate gate = Gate::Base;
inline int8_t* capture_codes = nullptr;
inline float* capture_scales = nullptr;
inline const int8_t* paired_panel = nullptr;
inline int gate_calls = 0;
inline bool paired(Gate g) { return g == Gate::Paired || g == Gate::PairedGrouped; }

inline bool try_gate(const void* x, const float* xs, const void* w, const float* ws, void* dst,
                     int m, int n, int k, Kernel& variant) {
    if (experiment != "blocks" && experiment != "gates") return false;
    if (k != 4096 || n != 12288) throw std::runtime_error("Unexpected image MLP shape");
    ++gate_calls;
    if (capture_codes) {
        hipDeviceSynchronize();
        std::memcpy(capture_codes, x, size_t(m)*k);
        std::memcpy(capture_scales, xs, size_t(m)*sizeof(float));
    }
    if (gate == Gate::Base || gate == Gate::Repeat) return false;
    if (gate == Gate::Square) {
        variant = Kernel::Square;
        return false;
    }
    const bool combined = paired(gate);
    if (combined && !paired_panel) throw std::runtime_error("Missing paired weights");
    auto name = combined ? (gate == Gate::Paired ? "gate_paired" : "gate_paired_grouped")
                         : (gate == Gate::Dual ? "gate_dual" : "gate_dual_grouped");
    metal::dispatch(name, MTLSizeMake(n/64, (m+63)/64, 1), MTLSizeMake(128, 1, 1), true,
                    x, xs, combined ? paired_panel : w, ws, dst, m);
    return true;
}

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
    if (step < 0 || (experiment != "rows" && experiment != "delta")) return;
    size_t slot = projection % counts.size();
    if (projection >= history.size() || std::strcmp(names[slot], name) ||
        rows != 8664 || k != (slot == 3 ? 12288 : 4096))
        throw std::runtime_error("Unexpected image projection order or shape");
    if (experiment == "delta") {
        delta::observe(projection++,step,name,codes,k);
        return;
    }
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

inline void end_step(bool timing_pass = false) {
    if (hadamard::active(experiment)) hadamard::finish(step,timing_pass);
    if (cache::plan.kind != cache::Kind::Off || skip::plan.width) {
        int expected = skip::plan.width ? skip::plan.blocks(step) : cache::plan.blocks(step);
        if (qkv_calls != expected || replaced != expected || packed_prefix != 32 || panels_uploaded != 32)
            throw std::runtime_error("Incorrect cached image or prefix coverage");
        qkv_calls = replaced = 0;
        return;
    }
    if (experiment == "delta-replay") {
        if (delta::replayed != delta::blocks.size()) throw std::runtime_error("Missing delta replay");
        delta::replayed = 0;
        if (step == 7) puts("[check] delta_samples=21");
    }
    if (step == 7 && !timing_pass && (overlap::active(experiment) || experiment == "overlap-steps"))
        overlap::scratch = {};
    if (step_mode(experiment)) return; // Each inner pass was already checked.
    if (vector_stores(experiment) || register_trial(experiment)) {
        if (vector_gates != 32) throw std::runtime_error("Incomplete INT8 gate coverage");
        vector_gates = 0;
        if (step == 7 && !timing_pass) puts("[check] vector_gates=256");
    }
    if (int8_mode(experiment)) {
        if (residual_calls != 2*32) throw std::runtime_error("Missing INT8 residual projection");
        residual_calls = 0;
        if (step == 7 && !timing_pass) puts("[check] residual_calls=512");
    }
    if (qkv_mode(experiment)) {
        const bool sweep = experiment == "qkv-sweep";
        if (qkv_calls + temporal::reused != ((!sweep || step == 1) ? 32 : 0))
            throw std::runtime_error("Incomplete QKV coverage");
        if (step == 7 && !timing_pass && !temporal::plan.active()) printf("[check] qkv_blocks=%d\n",sweep ? 32 : 256);
        qkv_calls = 0;
    }
    if (attention_mode(experiment)) {
        const bool sweep = experiment == "sdpa-sweep";
        if (attention_calls != ((!sweep || step == 1) ? 32 : 0))
            throw std::runtime_error("Incomplete SDPA coverage");
        if (step == 7 && !timing_pass) printf("[check] sdpa_blocks=%d\n", sweep ? 32 : 256);
        attention_calls = 0;
    }
    if (uses_packed()) {
        if (replaced != 32 || packed_prefix != 32 || panels_uploaded != 32)
            throw std::runtime_error("Incomplete paired gate/up path");
        replaced = 0;
        if (step == 7 && !timing_pass)
            printf("[check] paired_image=256 paired_prefix=32 paired_weights=32 upload_ms=%.3f\n", panel_upload_ms);
    }
    if (experiment == "tuned") {
        if (replaced != 32) throw std::runtime_error("Expected 32 specialized gate/up products per step");
        replaced = 0;
        if (step == 7) puts("[check] gate_up_square=256");
    }
    if (experiment == "delta") {
        if (projection != history.size()) throw std::runtime_error("Incomplete delta sample");
        delta::finish(step);
        projection = 0;
        return;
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
