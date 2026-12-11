#ifndef QWEN_METAL_PARAMETERS_H
#define QWEN_METAL_PARAMETERS_H

// Shared by the Objective-C++ dispatchers and the embedded Metal library.
enum QuantInput { BF16, AdaLN, FP32, RMSNorm, SwiGLU, HeadMajorBF16 };

enum Epilogue { StoreF32, ResidualF32, GatedResidual, SplitQKV, GateUp, StoreBF16 };

struct Projection {
    int m, n, k, group_size, tile_n, epilogue, kv_stride, kv_offset, has_low_rank;
};

struct Dense {
    int m, n, k, width, height, up, tile_n, tile_k, transpose_b, row_start;
    float alpha;
};

#endif
