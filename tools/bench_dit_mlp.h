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
