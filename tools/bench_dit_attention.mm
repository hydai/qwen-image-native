#include "common.h"
#include "kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
struct Variant {
    const char* name;
    int query_rows;
    bool head_major;
};
constexpr Variant variants[] = {
    {"mps_token", 0, false}, {"mps_head", 0, true}, {"tiled_sdpa_16x64", 16, false},
    {"tiled_sdpa_32x64", 32, false}, {"tiled_sdpa_32x128", 32, false}, {"tiled_stripe_64x64", 64, false},
    {"tiled_stripe_64x128", 64, false}, {"tiled_stripe_128x64", 128, false}
};
constexpr int count = sizeof(variants) / sizeof(variants[0]);

void dispatch(const Variant& variant, const uint16_t* q, const uint16_t* k, const uint16_t* v,
              uint16_t* out, int8_t* quant, float* scales, int rows, int keys, int heads) {
    if (variant.query_rows) {
        const int tiles = (rows + variant.query_rows - 1) / variant.query_rows;
        metal::dispatch(variant.name, MTLSizeMake(tiles, heads, 1), MTLSizeMake(128, 1, 1),
                        true, q, k, v, out, rows, keys, heads);
    } else if (!metal_try_sdpa(q, k, v, out, rows, keys, heads, variant.head_major)) {
        fprintf(stderr, "The benchmark requires MPSGraph BF16 SDPA.\n");
        exit(1);
    }
    if (variant.head_major)
        metal_quantize_head_major(out, quant, scales, rows, heads * 128);
    else
        launch_convrot256_quant_i8_bf16(out, quant, scales, rows, heads * 128, nullptr);
}
}

static void benchmark_dit_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                    int rows, int keys, int heads, int block) {
    if (!metal_has_int8_matmul()) {
        fprintf(stderr, "The tiled attention benchmark requires the Metal 4 tensor pipeline.\n");
        exit(1);
    }
    const size_t channels = heads * 128, elements = size_t(rows) * channels;
    uint16_t* out = nullptr;
    int8_t* quant = nullptr;
    float* scales = nullptr;
    hipMalloc(&out, elements * sizeof(*out));
    hipMalloc(&quant, elements);
    hipMalloc(&scales, rows * sizeof(*scales));
    std::vector<uint16_t> ref(elements);
    std::vector<int8_t> ref_quant(elements);
    std::vector<float> ref_scales(rows);

    for (const Variant& variant : variants) {
        dispatch(variant, q, k, v, out, quant, scales, rows, keys, heads);
        hipDeviceSynchronize();
        if (&variant == &variants[0]) {
            std::copy_n(out, elements, ref.data());
            std::copy_n(quant, elements, ref_quant.data());
            std::copy_n(scales, rows, ref_scales.data());
            continue;
        }
        double err2 = 0., ref2 = 0.;
        float max_abs = 0;
        size_t different = 0, changed_quant = 0;
        for (int row = 0; row < rows; ++row) {
            for (size_t c = 0; c < channels; ++c) {
                size_t i = row * channels + c;
                size_t at = variant.head_major ? ((c / 128) * rows + row) * 128 + c % 128 : i;
                float r = host_bf16_to_f32(ref[i]);
                float error = host_bf16_to_f32(out[at]) - r;
                if (!std::isfinite(error)) {
                    fprintf(stderr, "Non-finite attention output in %s.\n", variant.name);
                    exit(1);
                }
                err2 += double(error) * error;
                ref2 += double(r) * r;
                max_abs = std::max(max_abs, std::abs(error));
                different += ref[i] != out[at];
                changed_quant += ref_quant[i] != quant[i];
            }
        }
        bool same_scales = !memcmp(scales, ref_scales.data(), rows * sizeof(*scales));
        printf("[attention check] block=%d %s BF16_differences=%zu/%zu relative_L2=%.8f max_abs=%.7f "
               "INT8_differences=%zu scales_equal=%d\n", block, variant.name, different, elements,
               std::sqrt(err2 / std::max(ref2, 1e-30)), max_abs, changed_quant, same_scales);
    }
    // Rotate the starting variant. Each timed sample contains SDPA and ConvRot in one GPU batch.
    for (int rep = 0; rep < count; ++rep) {
        for (int j = 0; j < count; ++j) {
            auto& variant = variants[(j + rep) % count];
            printf("[attention timing] block=%d rep=%d %s\n", block, rep, variant.name);
            metal_begin_dit_profile(MetalDiTProfile::Batches);
            dispatch(variant, q, k, v, out, quant, scales, rows, keys, heads);
            metal_end_dit_profile();
        }
    }
    hipFree(scales);
    hipFree(quant);
    hipFree(out);
}

// The generation driver calls this hook only in the dedicated benchmark build.
namespace {
const Variant* selected = nullptr; // Replay the candidates by default.
}
bool select_attention_experiment(const char* name) {
    if (!strcmp(name, "replay")) {
        selected = nullptr;
        return true;
    }
    for (const Variant& v : variants) {
        if (!strcmp(name, v.name)) {
            selected = &v;
            return true;
        }
    }
    return false;
}
const char* attention_experiment_name() { return selected ? selected->name : "replay"; }
bool run_attention_experiment(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                              int8_t* quant, float* scales, int rows, int keys, int heads, int block, int step) {
    if (!selected) {
        if (step == 2 && (block == 0 || block == 16)) benchmark_dit_attention(q, k, v, rows, keys, heads, block);
        return false;
    }
    if (selected->query_rows && !metal_has_int8_matmul()) {
        fprintf(stderr, "The tiled benchmark requires the Metal 4 tensor pipeline.\n");
        exit(1);
    }
    dispatch(*selected, q, k, v, out, quant, scales, rows, keys, heads);
    return true;
}
