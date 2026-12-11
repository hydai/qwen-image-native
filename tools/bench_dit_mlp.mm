#include "common.h"
#include "kernels.h"
#include "bench_dit_mlp.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
constexpr int dim = 4096, inter = 12288;
enum class Mode { Base, Row, Stripe, Compact, Fused };
struct Variant {
    Mode mode;
    const char* name;
    const char* quant_kernel = nullptr;
    int threads = 0;
};
constexpr Variant variants[] = {
    {Mode::Base, "base"}, {Mode::Row, "row", "mlp_row256", 256}, {Mode::Row, "row512", "mlp_row512", 512},
    {Mode::Row, "row1024", "mlp_row1024", 1024}, {Mode::Stripe, "stripe"},
    {Mode::Compact, "compact", "mlp_row256", 256}, {Mode::Fused, "fused"}
};
const Variant* selected = nullptr;
enum class Down { W8, Legacy, Widen, G128, G256, Channel, Replay };
struct DownVariant {
    Down mode;
    const char* name;
    const char* kernel;
    int weights;
};
constexpr DownVariant down_variants[] = {
    {Down::W8, "w8a8", nullptr, 0},
    {Down::Legacy, "w4a4-simd", nullptr, 0},
    {Down::Widen, "down-a4", "mlp_down_a4", 0},
    {Down::G128, "down-a8-g128", "mlp_down_a8_g128", 0},
    {Down::G256, "down-a8-g256", "mlp_down_a8_g256", 1},
    {Down::Channel, "down-a8-channel", "mlp_down_a8_channel", 2},
};
const DownVariant down_replay{Down::Replay, "down-replay", nullptr, 0};
const DownVariant* down_selected = nullptr;

void quantize_down(const MlpDownInputs& a, Down mode) {
    if (mode == Down::Legacy || mode == Down::Widen) {
        launch_convrot256_quant_i4_bf16(a.gated, nullptr, a.q4, a.scales4, nullptr, a.rows, inter, 128, nullptr);
        if (mode == Down::Widen)
            metal::dispatch("mlp_down_widen", MTLSizeMake(size_t(a.rows) * inter / 2, 1, 1),
                            MTLSizeMake(256, 1, 1), false, a.q4, a.q8);
    } else {
        launch_convrot256_quant_i8_bf16(a.gated, a.q8, a.scales8, a.rows, inter);
    }
}

void tensor_down(const MlpDownInputs& a, const MlpDownWeights* weights, const DownVariant& variant) {
    const auto& w = weights[variant.weights];
    metal::dispatch(variant.kernel, MTLSizeMake(dim / 64, (a.rows + 63) / 64, 1),
                    MTLSizeMake(128, 1, 1), true, a.q8,
                    variant.mode == Down::Widen ? a.scales4 : a.scales8,
                    w.codes, w.scales, a.residual, a.gate, a.rows);
}

int chunk_rows(Mode mode, int rows) {
    if (mode == Mode::Fused || mode == Mode::Stripe) return std::min(rows, 1024);
    if (mode == Mode::Compact && rows > 4096) {
        // Balance the stripes to keep the wide down projection active on the tail.
        int stripes = (rows + 4095) / 4096;
        return (rows + 64 * stripes - 1) / (64 * stripes) * 64;
    }
    return rows;
}

void dispatch(const MlpInputs& a, const Variant& v, uint16_t* check_gated = nullptr) {
    const int chunk = chunk_rows(v.mode, a.rows);
    for (int start = 0; start < a.rows; start += chunk) {
        int m = std::min(chunk, a.rows - start);
        auto act = a.residual + size_t(start) * dim;
        auto q = a.quantized + size_t(start) * inter;
        auto scales = a.scales + start;
        metal_label_projection("mlp_input_quant");
        launch_adaln_convrot256_quant_i8(act, a.adaln, q, scales, m, a.eps);
        if (v.mode == Mode::Fused) {
            auto rotated = reinterpret_cast<float*>(a.scratch);
            auto peaks = rotated + size_t(m) * inter;
            auto diagnostic = check_gated ? check_gated + size_t(start) * inter : nullptr;
            metal::dispatch("mlp_gate_rotate", MTLSizeMake(inter / 256, (m + 15) / 16, 1),
                            MTLSizeMake(256, 1, 1), true, q, scales, a.gate_up_weights, a.gate_up_scales,
                            rotated, peaks, diagnostic, m, int(check_gated != nullptr));
            metal::dispatch("mlp_finish_quant", MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1),
                            true, rotated, peaks, q, scales);
        } else {
            launch_gemm_i8_swiglu(q, scales, a.gate_up_weights, a.gate_up_scales, a.scratch, m, inter, dim);
            if (!v.quant_kernel) {
                metal_label_projection("swiglu_quant");
                launch_convrot256_quant_i8_bf16(a.scratch, q, scales, m, inter);
            } else {
                metal::dispatch(v.quant_kernel, MTLSizeMake(m, 1, 1), MTLSizeMake(v.threads, 1, 1),
                                true, a.scratch, q, scales);
            }
        }
        launch_gemm_i8_gate_resid(q, scales, a.down_weights, a.down_scales, act, a.gate, m, dim, inter);
    }
}

// Snapshot the live residual once. Restore it before each sample, outside the timer.
void replay(const MlpInputs& a, int block) {
    hipDeviceSynchronize();
    const size_t residual_count = size_t(a.rows) * dim, inter_count = size_t(a.rows) * inter;
    std::vector<uint16_t> input(a.residual, a.residual + residual_count);
    auto reset = [&] { hipMemcpy(a.residual, input.data(), residual_count * sizeof(uint16_t), hipMemcpyHostToDevice); };
    dispatch(a, variants[0]);
    hipDeviceSynchronize();
    std::vector<uint16_t> ref_out(a.residual, a.residual + residual_count);
    std::vector<uint16_t> ref_gated(a.scratch, a.scratch + inter_count);
    std::vector<int8_t> ref_q(a.quantized, a.quantized + inter_count);
    std::vector<float> ref_scales(a.scales, a.scales + a.rows);
    uint16_t* gated = nullptr;
    hipMalloc(&gated, inter_count * sizeof(uint16_t));
    for (const auto& v : variants) {
        reset();
        dispatch(a, v, v.mode == Mode::Fused ? gated : nullptr);
        hipDeviceSynchronize();
        bool same_bf16 = v.mode != Mode::Fused || !memcmp(gated, ref_gated.data(), inter_count * sizeof(uint16_t));
        bool same_q = !memcmp(a.quantized, ref_q.data(), inter_count);
        bool same_scales = !memcmp(a.scales, ref_scales.data(), a.rows * sizeof(float));
        bool same_out = !memcmp(a.residual, ref_out.data(), residual_count * sizeof(uint16_t));
        printf("[MLP check] block=%d mode=%s INT8_equal=%d scales_equal=%d residual_equal=%d", block, v.name,
               same_q, same_scales, same_out);
        if (v.mode == Mode::Fused) printf(" SwiGLU_BF16_equal=%d", same_bf16);
        puts("");
        if (!(same_bf16 && same_q && same_scales && same_out)) {
            size_t qdiff = 0, sdiff = 0, rdiff = 0, gdiff = 0;
            for (size_t j = 0; j < inter_count; ++j) {
                qdiff += a.quantized[j] != ref_q[j];
                if (v.mode == Mode::Fused) gdiff += gated[j] != ref_gated[j];
            }
            for (int j = 0; j < a.rows; ++j) sdiff += a.scales[j] != ref_scales[j];
            for (size_t j = 0; j < residual_count; ++j) rdiff += a.residual[j] != ref_out[j];
            printf("[MLP mismatch] block=%d mode=%s BF16=%zu INT8=%zu scales=%zu residual=%zu\n",
                   block, v.name, gdiff, qdiff, sdiff, rdiff);
            if (v.mode != Mode::Fused) {
                fprintf(stderr, "Expected a bit-identical MLP in %s at block %d.\n", v.name, block);
                exit(1);
            }
        }
    }
    hipFree(gated);
    for (const auto& v : variants) {
        if (v.mode != Mode::Base && v.mode != Mode::Row) continue;
        reset();
        printf("[MLP operators] block=%d mode=%s\n", block, v.name);
        metal_begin_dit_profile(MetalDiTProfile::Operators);
        dispatch(a, v);
        metal_end_dit_profile();
    }
    // Time normal batching, including waits between stripes. Rotate the order.
    constexpr int count = sizeof(variants) / sizeof(variants[0]);
    std::vector<float> times[count];
    for (int rep = 0; rep < 2 * count; ++rep) {
        for (int i = 0; i < count; ++i) {
            int which = (rep + i) % count;
            const auto& v = variants[which];
            reset();
            GpuTimer timer;
            timer.start();
            dispatch(a, v);
            float elapsed = timer.stop_ms();
            times[which].push_back(elapsed);
            printf("[MLP timing] block=%d rep=%d mode=%s ms=%.3f\n", block, rep, v.name, elapsed);
        }
    }
    for (int i = 0; i < count; ++i) {
        auto& samples = times[i];
        std::sort(samples.begin(), samples.end());
        size_t middle = samples.size() / 2;
        printf("[MLP median] block=%d mode=%s samples=%zu ms=%.3f\n", block, variants[i].name,
               samples.size(), (samples[middle - 1] + samples[middle]) * 0.5f);
    }
    reset();
}
}

bool select_mlp_experiment(const char* name) {
    down_selected = nullptr;
    if (!strcmp(name, down_replay.name)) {
        down_selected = &down_replay;
        return true;
    }
    for (const auto& v : down_variants) {
        if (v.kernel && !strcmp(name, v.name)) {
            down_selected = &v;
            return true;
        }
    }
    if (!strcmp(name, "replay")) {
        selected = nullptr;
        return true;
    }
    for (const auto& v : variants) {
        if (!strcmp(name, v.name)) {
            selected = &v;
            return true;
        }
    }
    return false;
}
const char* mlp_experiment_name() {
    if (down_selected) return down_selected->name;
    return selected ? selected->name : "replay";
}
bool mlp_replaying() { return down_selected ? mlp_down_replay() : !selected; }

size_t mlp_scratch_bytes(int image_rows, int prefix_rows) {
    if (down_selected) return size_t(std::max(image_rows, prefix_rows)) * inter * sizeof(uint16_t);
    size_t gated = size_t(chunk_rows(selected ? selected->mode : Mode::Base, image_rows)) * inter * sizeof(uint16_t);
    size_t fused = size_t(chunk_rows(Mode::Fused, image_rows)) * (inter + inter / 256) * sizeof(float);
    size_t image = selected && selected->mode == Mode::Fused ? fused : gated;
    if (!selected) image = std::max(image, fused);
    return std::max(image, size_t(prefix_rows) * inter * sizeof(uint16_t));
}
bool run_mlp_experiment(const MlpInputs& a, int step, int block) {
    if (!selected) {
        if (step == 2 && block % 8 == 0) replay(a, block);
        return false;
    }
    if (selected->mode == Mode::Base) return false;
    dispatch(a, *selected);
    return true;
}

bool mlp_down_experiment() { return down_selected != nullptr; }
bool mlp_down_replay() { return down_selected == &down_replay; }
int mlp_down_group() { return mlp_down_groups[down_selected->weights]; }

MlpDownWeights mlp_down_requantize(const int8_t* weights, const float* scales, int group) {
    MlpDownWeights result;
    int8_t* w = nullptr;
    float* ws = nullptr;
    hipMalloc(&w, size_t(dim) * inter);
    hipMalloc(&ws, dim * sizeof(float));
    hipMemcpy(w, weights, size_t(dim) * inter, hipMemcpyHostToDevice);
    hipMemcpy(ws, scales, dim * sizeof(float), hipMemcpyHostToDevice);
    hipMalloc(&result.codes, size_t(dim) * inter / 2);
    hipMalloc(&result.scales, size_t(dim) * (inter / group) * sizeof(float));
    metal::dispatch("mlp_down_quant_weights", MTLSizeMake(inter / group, dim, 1),
                    MTLSizeMake(256, 1, 1), true, w, ws, result.codes, result.scales, group);
    hipFree(w);
    hipFree(ws);
    return result;
}

void mlp_down_apply(const MlpDownInputs& a, const MlpDownWeights* weights) {
    quantize_down(a, down_selected->mode);
    tensor_down(a, weights, *down_selected);
}

void mlp_down_compare(const MlpDownInputs& a, const MlpDownWeights* weights,
                      const uint8_t* legacy_codes, const float* legacy_scales,
                      const int8_t* w8, const float* ws8, int block) {
    hipDeviceSynchronize();
    size_t count = size_t(a.rows) * dim;
    std::vector<uint16_t> input(a.residual, a.residual + count);
    auto restore = [&] { hipMemcpy(a.residual, input.data(), count * sizeof(uint16_t), hipMemcpyHostToDevice); };
    auto project = [&](const DownVariant& v) {
        if (v.mode == Down::W8)
            launch_gemm_i8_gate_resid(a.q8, a.scales8, w8, ws8, a.residual, a.gate, a.rows, dim, inter);
        else if (v.mode == Down::Legacy)
            launch_gemm_i4_gate_resid(a.q4, a.scales4, legacy_codes, legacy_scales, nullptr, nullptr,
                                      a.residual, a.gate, a.rows, dim, inter, 128);
        else
            tensor_down(a, weights, v);
    };
    std::vector<uint16_t> reference, legacy;
    for (const auto& v : down_variants) {
        restore();
        quantize_down(a, v.mode);
        project(v);
        hipDeviceSynchronize();
        if (v.mode == Down::W8) {
            reference.assign(a.residual, a.residual + count);
            continue;
        }
        if (v.mode == Down::Legacy) legacy.assign(a.residual, a.residual + count);
        size_t changed = 0, changed_legacy = 0;
        double error = 0, legacy_error = 0, update = 0, max_error = 0, legacy_max = 0;
        for (size_t j = 0; j < count; ++j) {
            changed += a.residual[j] != reference[j];
            changed_legacy += a.residual[j] != legacy[j];
            double baseline = host_bf16_to_f32(reference[j]);
            double output = host_bf16_to_f32(a.residual[j]);
            double delta = output - baseline;
            double legacy_delta = output - host_bf16_to_f32(legacy[j]);
            double ref_update = baseline - host_bf16_to_f32(input[j]);
            error += delta * delta;
            legacy_error += legacy_delta * legacy_delta;
            update += ref_update * ref_update;
            max_error = std::max(max_error, std::abs(delta));
            legacy_max = std::max(legacy_max, std::abs(legacy_delta));
        }
        double relative = std::sqrt(update ? error / update : error);
        double legacy_relative = std::sqrt(update ? legacy_error / update : legacy_error);
        printf("[Down check] block=%d mode=%s changed_w8=%zu changed_legacy=%zu elements=%zu "
               "relative_update_l2=%.8f max_abs=%.6f legacy_relative=%.8f legacy_max_abs=%.6f\n",
               block, v.name, changed, changed_legacy, count, relative, max_error, legacy_relative, legacy_max);
        // The integer group products are equivalent. The SIMD and TensorOps paths
        // can round the scaled sums differently at a BF16 rounding boundary.
        if (!std::isfinite(relative) || (v.mode == Down::Widen && !(legacy_relative < 0.001)))
            throw std::runtime_error("Unexpected numerical error in the down projection replay");
    }
    constexpr int variants_count = sizeof(down_variants) / sizeof(down_variants[0]);
    for (int rep = 0; rep < variants_count; ++rep) {
        for (int j = 0; j < variants_count; ++j) {
            const auto& v = down_variants[(j + rep) % variants_count];
            restore();
            GpuTimer timer;
            timer.start();
            quantize_down(a, v.mode);
            project(v);
            printf("[Down timing] block=%d rep=%d mode=%s combined_ms=%.3f\n", block, rep, v.name, timer.stop_ms());
        }
    }
    for (const auto& v : down_variants) {
        restore();
        printf("[Down operators] block=%d mode=%s\n", block, v.name);
        metal_begin_dit_profile(MetalDiTProfile::Operators);
        quantize_down(a, v.mode);
        project(v);
        metal_end_dit_profile();
    }
    restore();
}
