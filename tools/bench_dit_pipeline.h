#pragma once
#include "metal/runtime.h"
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef QWEN_METAL_COMBO_BENCH
#include "bench_dit_combo.h"
#elif defined(QWEN_METAL_STRIDE_BENCH)
#include "bench_dit_stride.h"
#elif defined(QWEN_METAL_KEYS_BENCH)
#include "bench_dit_keys.h"
#endif

namespace dit_pipeline {
#ifdef QWEN_METAL_COMBO_BENCH
inline constexpr int replay_passes = 3 + 8*9;
#else
inline constexpr int replay_passes = 34;
#endif
#if defined(QWEN_METAL_STORE_BENCH) && !defined(QWEN_METAL_COMBO_BENCH)
// Same tile geometry and weights. Only image MLP projections can change.
enum Mode { Base, Gate4, Down4, Both4, Down1, Count };
inline constexpr const char* names[] = {"base", "gate4", "down4", "both4", "down1"};
inline const char* gate_kernel(Mode m) {
    return m == Gate4 || m == Both4 ? "guvec4" : "gate_paired_grouped";
}
inline const char* down_kernel(Mode m) {
    if (m == Down4 || m == Both4) return "down_v4";
    return m == Down1 ? "tgwide" : nullptr;
}
#elif !defined(QWEN_METAL_STRIDE_BENCH) && !defined(QWEN_METAL_KEYS_BENCH) && !defined(QWEN_METAL_COMBO_BENCH)
// All variants use the production shader source, tile geometry and buffers.
enum Mode { Base, Simd, Cap, Fixed, All, Count };
inline constexpr const char* names[] = {"base", "simd", "cap", "fixed", "all"};
#endif
#ifndef QWEN_METAL_COMBO_BENCH
inline const char* mode_name(int i) { return names[i]; }
#endif
inline std::string experiment;
inline Mode selected = Base, current = Base;
inline bool sweep = false, shifted = false, paired = false;
inline int step = 0, samples = 0, forwards = 0;
#ifdef QWEN_METAL_STRIDE_BENCH
// Diagnostic runs need both layouts. Fresh launches allocate only the
// selected layout, so their setup includes the real weight upload cost.
inline bool need_pad(bool gate) { return sweep || padded(selected,gate); }
inline bool need_dense(bool gate) { return paired || !padded(selected,gate); }
#endif
inline constexpr int rounds = 4;
inline constexpr int cases = Count + 1; // Include a duplicate default pipeline.

inline void select(std::string name) {
    if (!experiment.empty()) throw std::runtime_error("Select only one pipeline experiment");
    experiment = name;
#ifdef QWEN_METAL_COMBO_BENCH
    // Keep the complete experiment name in the manifest.
    if (name.rfind("token-",0) == 0) {
        modes = token_modes;
        name.erase(0,6);
    } else if (name.rfind("tile-",0) == 0) {
        modes = tile_modes;
        name.erase(0,5);
    } else if (name.rfind("layout-",0) == 0) {
        modes = layout_modes;
        name.erase(0,7);
    }
#endif
    shifted = name == "sweep-shift";
    sweep = name == "sweep" || shifted;
    if (sweep) return;
#ifdef QWEN_METAL_COMBO_BENCH
    if (name == "triplets" || experiment == "layout-controls") { paired = true; return; }
#endif
    for (int i = 0; i < Count; ++i) {
#ifdef QWEN_METAL_COMBO_BENCH
        if (name == mode_name(i)) {
#else
        if (name == names[i] || (i && name == std::string("steps-") + names[i])) {
#endif
            paired = name != mode_name(i);
            selected = Mode(i);
            return;
        }
    }
    std::string options;
#ifdef QWEN_METAL_COMBO_BENCH
    auto append = [&](const std::string& prefix, const Variant (&variants)[Count]) {
        for (auto& mode : variants) options += prefix + mode.name + ", ";
        options += prefix + "sweep, " + prefix + "sweep-shift, " + prefix + "triplets";
    };
    append("",head_modes);
    options += ", ";
    append("token-",token_modes);
    options += ", ";
    append("layout-",layout_modes);
    options += ", layout-controls or ";
    append("tile-",tile_modes);
#else
    for (auto mode : names) options += std::string(mode) + ", ";
    options += "sweep, sweep-shift or steps-<candidate>";
#endif
    throw std::runtime_error("Expected --pipeline-experiment " + options);
}

void prepare();
void begin_image();
void end_image();
void measure(int block, int round, int slot, int index, double wall_ms);

inline bool sample(int block) {
    return sweep && block % 8 == (step + (shifted ? 4 : 0)) % 8;
}

// Use an ordinary block to produce the reference. Each replay restores the
// residual and overwrites the full scratch output, including the K/V prefix.
template<class DiT, class Run>
void compare_block(DiT& dit, int block, Run run) {
    const size_t image = size_t(dit.M_img) * DiT::DIM, kv = image + size_t(dit.S_prefix) * DiT::DIM;
    struct Output {
        uint16_t* data;
        size_t count;
        std::vector<uint16_t> ref;
    };
    Output outputs[] = {
        {dit.d_q,image,{}}, {dit.d_k_full,kv,{}}, {dit.d_v_full,kv,{}},
        {dit.d_attn_o,image,{}}, {dit.d_swiglu,3*image,{}}, {dit.d_x,image,{}}
    };
#ifdef QWEN_METAL_KEYS_BENCH
    const int keys = dit.M_img + dit.S_prefix;
    auto is_kv = [&](const Output& out) { return out.data == dit.d_k_full || out.data == dit.d_v_full; };
#endif
    hipDeviceSynchronize();
    std::vector<uint16_t> input(dit.d_x,dit.d_x+image);
    current = Base;
    run();
    hipDeviceSynchronize();
    for (auto& out : outputs) out.ref.assign(out.data,out.data+out.count);
    for (int r = 0; r < rounds; ++r) {
        for (int slot = 0; slot < cases; ++slot) {
            const int index = (samples + (r/2)*(cases/2) + (r%2 ? cases-1-slot : slot)) % cases;
            current = index == Count ? Base : Mode(index);
            for (auto& out : outputs) {
#ifdef QWEN_METAL_KEYS_BENCH
                if (is_kv(out)) {
                    // A NaN here can contaminate attention even behind a mask.
                    memset(out.data,0x41,size_t(pitch(keys,current))*DiT::DIM*sizeof(uint16_t));
                    continue;
                }
#endif
                if (out.data != dit.d_x) memset(out.data,0xff,out.count*sizeof(uint16_t));
            }
            memcpy(dit.d_x,input.data(),image*sizeof(uint16_t));
            metal_begin_dit_profile(MetalDiTProfile::Operators);
            GpuTimer timer;
            timer.start();
            run();
            double elapsed = timer.stop_ms();
            for (auto& out : outputs) {
#ifdef QWEN_METAL_KEYS_BENCH
                if (is_kv(out)) {
                    if (!equal_kv(out.data,out.ref.data(),keys,current))
                        throw std::runtime_error("Changed K/V elements or padding");
                    continue;
                }
#endif
#ifdef QWEN_METAL_COMBO_BENCH
                if (out.data == dit.d_attn_o && head_major(current)) {
                    if (!equal_heads(out.data,out.ref.data(),dit.M_img))
                        throw std::runtime_error("Head-major attention differs from token-major output");
                    continue;
                }
#endif
                if (memcmp(out.data,out.ref.data(),out.count*sizeof(uint16_t)))
                    throw std::runtime_error("Pipeline replay changed a BF16 tensor");
            }
            measure(block,r,slot,index,elapsed);
        }
    }
    current = Base;
    ++samples;
    // The final residual is bitwise identical to the saved reference.
    fflush(stdout);
}

// Time all selected arms at every step with the cached text prefix. Only the
// reference velocity advances Euler, after every FP32 element has matched.
template<class Run>
void compare_steps(float* velocity, size_t size, Run run) {
    std::vector<float> ref(size);
#ifdef QWEN_METAL_COMBO_BENCH
    const int first = step ? 0 : -3;
    for (int slot = first; slot < 9; ++slot) {
        // For the duplicate control use the same graph and projection
        // states as Base. Keep its label separate for the noise estimate.
        const Mode arm = triplet_mode(step,slot);
        const bool repeat = arm == Trial2 && experiment == "layout-controls";
        current = repeat ? Base : arm;
        const bool trial = arm != Base;
#else
    const int first = step ? 0 : -2;
    for (int slot = first; slot < 4; ++slot) {
        constexpr bool repeat = false;
        const bool trial = slot < 0 ? slot == -1 : (slot == 1 || slot == 2) != bool(step%2);
        current = trial ? selected : Base;
#endif
        hipDeviceSynchronize();
        memset(velocity,0xff,size*sizeof(float));
        auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        run();
        hipDeviceSynchronize();
        auto end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (slot != first && memcmp(ref.data(),velocity,size*sizeof(float))) {
            throw std::runtime_error("Pipeline step changed the FP32 velocity");
        }
        // The first pass can be a candidate. Save the actual control result.
        if (slot == first || !trial) memcpy(ref.data(),velocity,size*sizeof(float));
        printf("[pipeline-step] step=%d slot=%d mode=%s start=%llu end=%llu\n",
               step+1,slot,repeat ? "repeat" : mode_name(current),start,end);
    }
    memcpy(velocity,ref.data(),size*sizeof(float));
    fflush(stdout);
}

inline void finish() {
    if (forwards != (paired ? replay_passes : 8) || samples != (sweep ? 32 : 0))
        throw std::runtime_error("Incomplete pipeline experiment");
    printf("[pipeline] mode=%s forwards=%d samples=%d projections=%d\n",
           experiment.c_str(),forwards,samples,4*(32*forwards + samples*cases*rounds));
}
} // namespace dit_pipeline
