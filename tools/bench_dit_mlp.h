#pragma once
#include <cstddef>
#include <cstdint>

// The image MLP uses a 4096-channel residual and 12288 intermediate channels.
struct MlpInputs {
    uint16_t* residual;
    const float *adaln, *gate;
    const int8_t* gate_up_weights;
    const float* gate_up_scales;
    const int8_t* down_weights;
    const float* down_scales;
    int8_t* quantized;
    float* scales;
    uint16_t* scratch;
    int rows;
    float eps;
};
bool select_mlp_experiment(const char* name);
const char* mlp_experiment_name();
bool mlp_replaying();
size_t mlp_scratch_bytes(int image_rows, int prefix_rows);
bool run_mlp_experiment(const MlpInputs& inputs, int step, int block);

struct MlpDownWeights {
    uint8_t* codes = nullptr;
    float* scales = nullptr;
};
inline constexpr int mlp_down_groups[] = {128, 256, 12288};
struct MlpDownInputs {
    const uint16_t* gated;
    uint16_t* residual;
    const float* gate;
    int8_t* q8;
    float* scales8;
    uint8_t* q4;
    float* scales4;
    int rows;
};
bool mlp_down_experiment();
bool mlp_down_replay();
int mlp_down_group();
MlpDownWeights mlp_down_requantize(const int8_t* weights, const float* scales, int group);
void mlp_down_apply(const MlpDownInputs& inputs, const MlpDownWeights* weights);
void mlp_down_compare(const MlpDownInputs& inputs, const MlpDownWeights* weights,
                      const uint8_t* legacy_codes, const float* legacy_scales,
                      const int8_t* w8, const float* scales8, int block);
