// Replay one FP32 NCHW latent through the same VAE driver as generation.
#include "common.h"
#include "safetensors.h"
#include "png_writer.h"
#include "qwen_vae.hip"
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

static int positive(const char* text) {
    int value = 0;
    const char* end = text + strlen(text);
    auto result = std::from_chars(text, end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0 ? value : 0;
}

int main(int argc, char** argv) {
    if (argc != 10) {
        fprintf(stderr, "Usage: %s W H MODEL LATENT normalized|unscaled native|sdpa|tiled profile|time|memory REPEATS OUTPUT_PREFIX\n", argv[0]);
        return 1;
    }
    const int width = positive(argv[1]), height = positive(argv[2]), repeats = positive(argv[8]);
    const std::string latent_space = argv[5], mode = argv[6], measure = argv[7];
    if (!width || !height || width % 16 || height % 16 || int64_t(width) * height > INT32_MAX / 288 ||
        !repeats || (latent_space != "normalized" && latent_space != "unscaled") ||
        (measure != "profile" && measure != "time" && measure != "memory")) {
        fprintf(stderr, "Invalid replay dimensions, latent space, measurement or repeat count.\n");
        return 1;
    }
    if (!metal_has_bf16_graph()) {
        fprintf(stderr, "Replay uses MPSGraph in all five VAE upsampling stages.\n");
        return 1;
    }
    MetalVAEAttention attention;
    if (!metal_select_vae_attention(mode, attention)) return 1;
    size_t pixels = size_t(width) * height, latent_bytes = pixels / 256 * 64 * sizeof(float);
    std::ifstream input(argv[4], std::ios::binary);
    float* latent = nullptr;
    HIP_CHECK(hipMalloc(&latent, latent_bytes));
    if (!input.read(reinterpret_cast<char*>(latent), latent_bytes) || input.peek() != EOF) {
        fprintf(stderr, "Unexpected latent size for %dx%d.\n", width, height);
        return 1;
    }
    QwenImage21VAE vae(attention);
    vae.load(argv[3], 0x1f);
    vae.prepare_buffers(height, width);
    printf("[replay] %s ready_bytes=%zu\n", metal_device_name(), metal_allocated_bytes());
    const bool memory = measure == "memory";
    std::atomic<bool> sampling{memory};
    size_t peak = metal_allocated_bytes();
    std::thread sampler;
    if (memory) {
        sampler = std::thread([&] {
            while (sampling.load(std::memory_order_relaxed)) {
                peak = std::max(peak, metal_allocated_bytes());
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    }
    for (int i = 0; i < repeats; ++i) {
        GpuTimer timer;
        timer.start();
        vae.decode(latent, height, width, latent_space == "normalized", nullptr, measure == "profile");
        float elapsed = timer.stop_ms();
        printf("[replay] decode=%d ms=%.3f after_bytes=%zu\n", i + 1, elapsed, metal_allocated_bytes());
    }
    if (memory) {
        sampling.store(false, std::memory_order_relaxed);
        sampler.join();
        printf("[replay] sampled_peak_bytes=%zu\n", std::max(peak, metal_allocated_bytes()));
    }
    hipFree(latent);
    std::string prefix(argv[9]);
    std::ofstream floats(prefix + ".f32", std::ios::binary);
    floats.write(reinterpret_cast<const char*>(vae.d_out_rgba_f32), pixels * 4 * sizeof(float));
    floats.close();
    if (!floats || !write_png_rgba(prefix + ".png", vae.d_out_rgba_u8, width, height)) return 1;
}
