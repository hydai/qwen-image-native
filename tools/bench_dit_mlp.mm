#include "common.h"
#include "kernels.h"
#include "bench_dit_mlp.h"
#include <algorithm>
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
const char* mlp_experiment_name() { return selected ? selected->name : "replay"; }
bool mlp_replaying() { return selected == nullptr; }

size_t mlp_scratch_bytes(int image_rows, int prefix_rows) {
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
