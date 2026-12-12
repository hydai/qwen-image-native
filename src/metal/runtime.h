#pragma once
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string_view>

// The shared model drivers only use the default stream. A device pointer is
// the CPU mapping of a shared MTLBuffer, including views into an allocation.
using hipStream_t = std::nullptr_t;
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
void* metal_alloc(size_t bytes);
void hipFree(void* ptr);
void hipMemset(void* ptr, int value, size_t bytes);
void hipDeviceSynchronize();
void hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind direction);
inline void hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind direction, hipStream_t) {
    hipMemcpy(dst, src, bytes, direction);
}
template <class T> void hipMalloc(T** out, size_t bytes) { *out = static_cast<T*>(metal_alloc(bytes)); }
// Metal calls either succeed or report the failed operation and terminate.
#define HIP_CHECK(expr) (expr)

enum class MetalDiTProfile { Off, Operators, Batches };
void metal_begin_dit_profile(MetalDiTProfile mode);
void metal_end_dit_profile();
void metal_label_projection(const char* name);
const char* metal_device_name();
bool metal_has_int8_matmul();
bool metal_enable_wide_down();
bool metal_enable_latency_trial();
bool metal_latency_trial();
bool metal_has_vae_head32();
bool metal_has_dit_fused();
int8_t* metal_upload_gate_pairs(const int8_t* gate_src, const int8_t* up_src);
void metal_paired_gate(const int8_t* x, const float* xs, const int8_t* weights, const float* ws,
                       uint16_t* dst, int rows);
void metal_fused_qkv(const int8_t* x, const float* xs, const int8_t* weights, const float* ws,
                     uint16_t* q, uint16_t* key, uint16_t* value, const float* qnorm, const float* knorm,
                     const float* cosine, const float* sine, int rows, int keys, float eps);
bool metal_has_mlp_row_quant();
void metal_quantize_mlp_row(const uint16_t* gated, int8_t* q, float* scales, int rows);
bool metal_uses_wide_down();
bool metal_has_bf16_graph();
enum class MetalVAEAttention { Native, SDPA, Tiled };
bool metal_select_vae_attention(std::string_view name, MetalVAEAttention& mode);
constexpr int metal_vae_attention_rows = 256;
void metal_vae_tiled_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                               uint16_t* scores, uint16_t* out, int tokens, int channels);
class MetalVAEConvolutions {
public:
    MetalVAEConvolutions();
    ~MetalVAEConvolutions();
    void run(const uint16_t* x, const uint16_t* weights, const float* bias, const uint16_t* residual,
             uint16_t* out, int h, int w, int ci, int co, bool up);
private:
    struct Cache;
    std::unique_ptr<Cache> cache;
};

bool metal_try_sdpa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                    int sq, int sk, int heads, bool head_major_output = false, int head_dim = 128);
#ifdef QWEN_METAL_THROUGHPUT_BENCH
#include <functional>
void metal_bench_pipeline(int groups, bool early, const std::function<void(int)>& project,
                          const std::function<void(int)>& attend);
bool metal_bench_sdpa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                      int sq, int sk, int heads, bool head_major_output, int head_dim, int batches);
#endif
#ifdef QWEN_METAL_ATTENTION_BENCH
void metal_quantize_head_major(const uint16_t* x, int8_t* q, float* scales, int rows, int channels);
bool select_attention_experiment(const char* name);
const char* attention_experiment_name();
bool run_attention_experiment(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                              int8_t* quant, float* scales, int rows, int keys, int heads, int block, int step);
#endif
size_t metal_allocated_bytes();

struct GpuTimer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point begin;
    void start(hipStream_t = nullptr) {
        hipDeviceSynchronize();
        begin = Clock::now();
    }
    float stop_ms(hipStream_t = nullptr) {
        hipDeviceSynchronize();
        return std::chrono::duration<float, std::milli>(Clock::now() - begin).count();
    }
};

#ifdef __OBJC__
#import <Metal/Metal.h>
#include <type_traits>

namespace metal {
id<MTLComputeCommandEncoder> encoder(const char* name);
void bind(id<MTLComputeCommandEncoder> enc, unsigned index, const void* ptr);
void end_encoding(id<MTLComputeCommandEncoder> enc, const char* name);
template <class T> void argument(id<MTLComputeCommandEncoder> enc, unsigned index, T value) {
    if constexpr (std::is_pointer_v<T> || std::is_null_pointer_v<T>) {
        bind(enc, index, value);
    } else {
        [enc setBytes:&value length:sizeof(value) atIndex:index];
    }
}

// Group kernels explicitly select their SIMD layout. Elementwise kernels
// use a non-uniform final group so the shader never indexes padding.
template <class... Args>
void dispatch(const char* name, MTLSize grid, MTLSize group, bool whole_groups, Args... args) {
    @autoreleasepool {
        auto enc = encoder(name);
        unsigned index = 0;
        (argument(enc, index++, args), ...);
        if (whole_groups)
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
        else
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
        end_encoding(enc, name);
    }
}
} // namespace metal
#endif
