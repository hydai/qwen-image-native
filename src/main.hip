#include "common.h"
#include "safetensors.h"
#include "kernels.h"
#include "png_writer.h"
#include "qwen_te.hip"
#include "qwen_dit.hip"
#include "qwen_vae.hip"
#ifdef QWEN_METAL_THROUGHPUT_BENCH
#include "bench_dit_reuse.h"
#include "bench_dit_throughput.h"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <unistd.h>
#include <algorithm>
#include <filesystem>
#include <optional>
#ifdef QWEN_METAL
#include <sys/resource.h>
#include <mach/mach.h>
#include <set>
#endif

#ifdef QWEN_METAL
static const std::string DEFAULT_TE_PATH = "models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
static const std::string DEFAULT_DIT_PATH = "models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors";
static const std::string DEFAULT_VAE_PATH = "models/vae/qwen_image_2.1_vae_bf16.safetensors";
#else
static const std::string DEFAULT_TE_PATH  = "/home/chihmin/src/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
static const std::string DEFAULT_DIT_PATH = "/home/chihmin/src/ComfyUI/models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors";
static const std::string DEFAULT_VAE_PATH = "/home/chihmin/src/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors";

#endif

template<typename T>
static std::vector<T> read_bin(const std::string& path, size_t expected = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    if (sz % sizeof(T) || (expected && sz / sizeof(T) != expected)) { fprintf(stderr, "Invalid byte count in %s\n", path.c_str()); exit(1); }
    std::vector<T> v(sz / sizeof(T));
    if (!f.read((char*)v.data(), sz)) { fprintf(stderr, "Cannot read %s\n", path.c_str()); exit(1); }
    return v;
}

template<typename T>
static void write_bin(const std::string& path, const T* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); exit(1); }
    f.write((const char*)data, count * sizeof(T));
}

#ifndef QWEN_METAL
static uint64_t read_sysfs_u64(const char* path) {
    std::ifstream f(path);
    uint64_t v = 0;
    if (f) f >> v;
    return v;
}

static void read_proc_rss_hwm_kb(uint64_t& rss_kb, uint64_t& hwm_kb) {
    rss_kb = hwm_kb = 0;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) rss_kb = std::strtoull(line.c_str() + 6, nullptr, 10);
        else if (line.rfind("VmHWM:", 0) == 0) hwm_kb = std::strtoull(line.c_str() + 6, nullptr, 10);
    }
}

#endif

struct MemTracker {
    double peak_gtt_gb = 0.0;
    double peak_vram_gb = 0.0;
    double peak_rss_gb = 0.0;

    void log(const char* tag) {
#ifdef QWEN_METAL
        struct rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        double gpu = metal_allocated_bytes() / (1024.0 * 1024.0 * 1024.0);
        peak_vram_gb = std::max(peak_vram_gb, gpu);
        peak_rss_gb = std::max(peak_rss_gb, usage.ru_maxrss / (1024.0 * 1024.0 * 1024.0));
        printf("[MEM] %-18s | Metal=%5.2f GiB | peak RSS=%5.2f GiB\n", tag, gpu, peak_rss_gb);
#else
        double gtt_gb  = (double)read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_used") / (1024.0 * 1024.0 * 1024.0);
        double vram_gb = (double)read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_used") / (1024.0 * 1024.0 * 1024.0);
        uint64_t rss_kb = 0, hwm_kb = 0;
        read_proc_rss_hwm_kb(rss_kb, hwm_kb);
        double rss_gb = (double)rss_kb / (1024.0 * 1024.0);
        double hwm_gb = (double)hwm_kb / (1024.0 * 1024.0);
        peak_gtt_gb  = std::max(peak_gtt_gb, gtt_gb);
        peak_vram_gb = std::max(peak_vram_gb, vram_gb);
        peak_rss_gb  = std::max(peak_rss_gb, hwm_gb);
        printf("[MEM] %-18s | GTT=%5.2f GiB (peak %5.2f) | VRAM=%4.2f GiB | RSS=%5.2f GiB (VmHWM=%5.2f GiB)\n",
               tag, gtt_gb, peak_gtt_gb, vram_gb, rss_gb, hwm_gb);
#endif
    }
};

struct Models {
    std::optional<Qwen3VLTextEncoder> te;
    std::optional<QwenImage21DiT> dit;
    std::optional<QwenImage21VAE> vae;
};

struct RunOptions {
    std::string mode = "verify";
#ifdef QWEN_METAL
    std::string ref_dir = "ref_dump";
    std::string out_dir = "native_out";
#else
    std::string ref_dir = "/home/chihmin/src/qwen-image-native/ref_dump_1824x1216";
    std::string out_dir = "/home/chihmin/src/qwen-image-native/native_out_1824x1216";
#endif
    std::string dit_path = DEFAULT_DIT_PATH;
    std::string te_path  = DEFAULT_TE_PATH;
    std::string vae_path = DEFAULT_VAE_PATH;
    std::string i4_path = "";
    int i4_mask = 0;
    std::string i4_skip_csv = "";
    std::string sigmas_csv = "";
#ifdef QWEN_METAL_TE_BENCH
    std::string te_only_out;
#endif
    std::string out_png = "";
    std::string json_out = "";
    int width = 1824;
    int height = 1216;
    int max_steps = 25;
    int fa_variant = 0;
    int fa_i4_mode = 0;
    bool profile_vae = false;
    unsigned mps_up_mask = 0;
#ifdef QWEN_METAL
    MetalVAEAttention mid_attention = MetalVAEAttention::Native;
    std::string mid_name = "native";
    bool mlp_row_quant = false;
    bool dit_fused = false;
#ifdef QWEN_METAL_ANE_BENCH
    bool ane_apply = false;
#endif
    bool warmup_requested = false;
    MetalDiTProfile dit_profile = MetalDiTProfile::Off;
#endif

    std::vector<int> i4_skip_blocks;
    int run(int argc, char** argv);
    int run_image(Models& models, bool retain, bool warmup) const;
};

int RunOptions::run(int argc, char** argv) {
#ifdef QWEN_METAL
    auto image_start = std::chrono::steady_clock::now();
    std::vector<std::pair<std::string, std::string>> next_images;
    bool unload = false;
    bool latency_trial = false;
    bool vae_stages_requested = false;
    std::optional<bool> wide_down;
#endif
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
#ifdef QWEN_METAL_ZERO_BENCH
        if (a == "--self-test" && argc == 2) return zero_bench::self_test();
        if (a == "--zero-experiment") {
            zero_bench::select(++i < argc ? argv[i] : "");
            continue;
        }
#endif
#ifdef QWEN_METAL_STRASSEN_BENCH
        if (a == "--self-test" && argc == 2) return strassen::self_test();
        if (a == "--strassen-experiment") {
            strassen::select(++i < argc ? argv[i] : "");
            continue;
        }
#endif
#ifdef QWEN_METAL_PIPELINE_BENCH
        if (a == "--pipeline-experiment") {
            dit_pipeline::select(++i < argc ? argv[i] : "");
            continue;
        }
#endif
#ifdef QWEN_METAL_TE_BENCH
        if (a == "--te-experiment") {
            te_load::plan.select(++i < argc ? argv[i] : "");
            continue;
        }
        if (a == "--te-only-out") {
            if (++i >= argc || !*argv[i]) throw std::runtime_error("Expected --te-only-out PATH");
            te_only_out = argv[i];
            continue;
        }
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        if (a == "--dit-experiment") {
            throughput::select(++i < argc ? argv[i] : "");
            continue;
        }
#endif
#ifdef QWEN_METAL_ANE_BENCH
        if (a == "--ane-experiment") {
            std::string value = ++i < argc ? argv[i] : "";
            if (value != "replay" && value != "apply")
                throw std::runtime_error("Expected --ane-experiment replay or apply");
            ane_apply = value == "apply";
            continue;
        }
#else
        if (a == "--ane-experiment") throw std::runtime_error("--ane-experiment requires bench_ane_block");
#endif
        if (a == "--mlp-experiment") {
#ifdef QWEN_METAL_MLP_BENCH
            if (++i < argc && select_mlp_experiment(argv[i])) continue;
            fprintf(stderr, "Expected --mlp-experiment replay, base, row, row512, row1024, stripe, compact, fused, "
                            "down-replay, down-a4, down-a8-g128, down-a8-g256 or down-a8-channel.\n");
#else
            fprintf(stderr, "--mlp-experiment requires the Metal bench_dit_mlp target.\n");
#endif
            return 1;
        }
#ifdef QWEN_METAL_ATTENTION_BENCH
        if (a == "--attention-experiment") {
            if (++i == argc || !select_attention_experiment(argv[i])) {
                fprintf(stderr, "Unknown or missing attention experiment.\n");
                return 1;
            }
            continue;
        }
#else
        if (a == "--attention-experiment") {
            fprintf(stderr, "Build the bench_dit_attention target for --attention-experiment.\n");
            return 1;
        }
#endif
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
#ifdef QWEN_METAL
        else if (a == "--next-image") {
            if (i + 2 >= argc) {
                fprintf(stderr, "--next-image requires an input directory and output PNG.\n");
                return 1;
            }
            next_images.emplace_back(argv[i + 1], argv[i + 2]);
            i += 2;
        } else if (a == "--dit-fused") {
#if defined(QWEN_METAL_THROUGHPUT_BENCH) || defined(QWEN_METAL_MLP_BENCH) || \
    defined(QWEN_METAL_ATTENTION_BENCH) || defined(QWEN_METAL_ANE_BENCH)
            throw std::runtime_error("--dit-fused requires the generation executable");
#else
            dit_fused = true;
#endif
        } else if (a == "--metal-latency-trial") {
            latency_trial = true;
        } else if (a == "--unload-between-images") {
            unload = true;
        } else if (a == "--vae-mid-attention") {
            mid_name = i + 1 < argc ? argv[++i] : "";
            if (!metal_select_vae_attention(mid_name, mid_attention)) return 1;
        } else if (a == "--dit-mlp-row-quant") {
            if (!metal_has_mlp_row_quant()) {
                fprintf(stderr, "--dit-mlp-row-quant requires the 512-thread Metal quantization pipeline.\n");
                return 1;
            }
            mlp_row_quant = true;
        } else if (a == "--dit-wide-down" || a == "--no-dit-wide-down") {
            wide_down = a == "--dit-wide-down";
        } else if (a == "--profile-dit") {
            std::string kind = i + 1 < argc ? argv[++i] : "";
            if (kind == "ops") dit_profile = MetalDiTProfile::Operators;
            else if (kind == "batches") dit_profile = MetalDiTProfile::Batches;
            else {
                fprintf(stderr, "Expected --profile-dit ops or batches.\n");
                return 1;
            }
        } else if (a == "--warmup") warmup_requested = true;
        else if (a == "--vae-mps-stage") {
            std::string stage = i + 1 < argc ? argv[++i] : "";
            vae_stages_requested = true;
            if (stage == "none") mps_up_mask = 0;
            else if (stage == "all") mps_up_mask = 0x1f;
            else if (stage.size() == 3 && stage.substr(0, 2) == "up" && stage[2] >= '0' && stage[2] <= '4')
                mps_up_mask = 1u << (stage[2] - '0');
            else {
                fprintf(stderr, "Expected --vae-mps-stage none, up0..up4 or all.\n");
                return 1;
            }
            if (mps_up_mask && !metal_has_bf16_graph()) {
                fprintf(stderr, "MPSGraph BF16 VAE requires Apple GPU family 9 or later and macOS 15 or later.\n");
                return 1;
            }
        }
#else
        else if (a == "--vae-mid-attention" || a == "--vae-mps-stage" || a == "--profile-dit" ||
                 a == "--dit-wide-down" || a == "--no-dit-wide-down" || a == "--dit-mlp-row-quant" || a == "--next-image" ||
                 a == "--metal-latency-trial" || a == "--dit-fused" || a == "--unload-between-images") {
            fprintf(stderr, "%s requires the Metal backend.\n", a.c_str());
            return 1;
        }
#endif
        else if (a == "--profile-vae") profile_vae = true;
        else if (a == "--ref-dir" && i + 1 < argc) ref_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--dit-path" && i + 1 < argc) dit_path = argv[++i];
        else if (a == "--te-path" && i + 1 < argc) te_path = argv[++i];
        else if (a == "--vae-path" && i + 1 < argc) vae_path = argv[++i];
        else if (a == "--i4-path" && i + 1 < argc) i4_path = argv[++i];
        else if (a == "--i4-mask" && i + 1 < argc) i4_mask = atoi(argv[++i]);
        else if (a == "--i4-skip-blocks" && i + 1 < argc) i4_skip_csv = argv[++i];
        else if (a == "--sigmas" && i + 1 < argc) sigmas_csv = argv[++i];
        else if (a == "--out-png" && i + 1 < argc) out_png = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--width" && i + 1 < argc) width = atoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) height = atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) max_steps = atoi(argv[++i]);
        else if (a == "--fa-variant" && i + 1 < argc) fa_variant = atoi(argv[++i]);
        else if (a == "--fa-i4" && i + 1 < argc) fa_i4_mode = atoi(argv[++i]);
    }
    if (!i4_skip_csv.empty()) {
        size_t pos = 0;
        while (pos < i4_skip_csv.size()) {
            size_t comma = i4_skip_csv.find(',', pos);
            std::string tok = (comma == std::string::npos) ? i4_skip_csv.substr(pos) : i4_skip_csv.substr(pos, comma - pos);
            if (!tok.empty()) i4_skip_blocks.push_back(std::stoi(tok));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }

#ifdef QWEN_METAL_ATTENTION_BENCH
    if (mode != "generate" || i4_mask || fa_i4_mode || warmup_requested ||
        dit_profile != MetalDiTProfile::Off || int64_t(width) * height < 32 * 256) {
        fprintf(stderr, "The attention benchmark requires unprofiled, unwarmed W8A8 generation with at least 32 image tokens.\n");
        return 1;
    }
#endif
#ifdef QWEN_METAL_MLP_BENCH
    if (mlp_row_quant) {
        fprintf(stderr, "Select --mlp-experiment row512 in bench_dit_mlp.\n");
        return 1;
    }
    if (mode != "generate" || i4_mask != (mlp_down_experiment() ? 2 : 0) || fa_i4_mode || warmup_requested ||
        (mlp_down_experiment() && (i4_path.empty() || !i4_skip_csv.empty())) ||
        dit_profile != MetalDiTProfile::Off || (mlp_replaying() && max_steps < 2) || !metal_has_int8_matmul()) {
        fprintf(stderr, "The MLP experiment requires unwarmed BF16-attention generation on the Metal 4 tensor pipeline. "
                        "Down modes require --i4-mask 2 and --i4-path; replay needs two steps.\n");
        return 1;
    }
#endif
    if (width <= 0 || height <= 0 || width % 16 || height % 16) {
        fprintf(stderr, "Expected positive image dimensions divisible by 16 within the supported index range.\n");
        return 1;
    }
#ifdef QWEN_METAL
    if (dit_profile != MetalDiTProfile::Off && mode != "generate") {
        fprintf(stderr, "--profile-dit requires --mode generate.\n");
        return 1;
    }
    const bool warmup = mode != "generate" || warmup_requested;
    if (int64_t(width) * height > INT32_MAX / 288) {
        fprintf(stderr, "Image dimensions exceed the Metal VAE index range.\n");
        return 1;
    }
    if (fa_i4_mode < 0 || fa_i4_mode > 2 || i4_mask < 0 || i4_mask > 15 ||
        (i4_mask != 0 && i4_path.empty())) {
        fprintf(stderr, "Expected --fa-i4 0..2 and --i4-mask 0..15 with --i4-path for INT4 projections.\n");
        return 1;
    }
    if (mode == "pmc" || fa_variant != 0) {
        fprintf(stderr, "PMC profiling and --fa-variant are specific to the RDNA backend.\n");
        return 1;
    }
#ifdef QWEN_METAL_THROUGHPUT_BENCH
    throughput::start_policy_probe();
#endif
    const char* device = metal_device_name();
    const bool m5_max_generation = mode == "generate" && std::strcmp(device, "Apple M5 Max") == 0;
    if (latency_trial) {
        if (!m5_max_generation || i4_mask || fa_i4_mode || mlp_row_quant || !metal_enable_latency_trial()) {
            fprintf(stderr, "--metal-latency-trial requires M5 Max W8A8 generation with BF16 attention, "
                            "the default quantizer and compatible Metal pipelines.\n");
            return 1;
        }
        puts("[Metal] Latency trial enabled (weight copies, modulation, H256, VAE).");
    }
    if (dit_fused) {
        if (!latency_trial || !metal_has_dit_fused()) {
            fprintf(stderr, "--dit-fused requires --metal-latency-trial and compatible Metal 4 pipelines.\n");
            return 1;
        }
        puts("[Metal] Fused DiT enabled (paired gate/up, QKV with RMSNorm and RoPE).");
    }
    if (m5_max_generation && !vae_stages_requested && metal_has_bf16_graph())
        mps_up_mask = 0x1f;
    if (wide_down.value_or(m5_max_generation)) {
        const bool enabled = metal_enable_wide_down();
        if (!enabled && wide_down.has_value()) {
            fprintf(stderr, "--dit-wide-down requires the Metal 4 INT8 tensor pipeline and 32 KiB threadgroup memory.\n");
            return 1;
        }
    }
    printf("[NATIVE] Metal device: %s | %dx%d mode=%s | W8A8=%s | wide down=%s | VAE MPS stage mask=0x%02x\n",
           device, width, height, mode.c_str(), metal_has_int8_matmul() ? "INT8 tensor matmul" : "SIMD-group matmul",
           metal_uses_wide_down() ? "on" : "off", mps_up_mask);
#else
    constexpr bool warmup = true;
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("[NATIVE] Device: %s | arch=%s | WGP(nsm)=%d | width=%d height=%d mode=%s fa_var=%d fa_i4=%d\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, width, height, mode.c_str(), fa_variant, fa_i4_mode);
#endif
#ifdef QWEN_METAL_TE_BENCH
    if (te_load::plan.mode.empty() || !dit_fused || warmup || !next_images.empty() || max_steps != 8 ||
        width != 1824 || height != 1216 || !metal_uses_wide_down() || mps_up_mask != 31 ||
        mid_attention != MetalVAEAttention::Native || profile_vae || dit_profile != MetalDiTProfile::Off ||
        (!te_only_out.empty() && (!out_png.empty() || !json_out.empty())))
        throw std::runtime_error("TE load benchmark requires a single unwarmed 1824x1216 eight-step "
                                 "fused trial and a TE experiment. Use --te-only-out without image outputs.");
#endif
#ifdef QWEN_METAL_ZERO_BENCH
    if (zero_bench::experiment.empty() || !dit_fused || warmup || !next_images.empty() ||
        max_steps != 8 || width != 1824 || height != 1216 || !metal_uses_wide_down() ||
        mps_up_mask != 31 || mid_attention != MetalVAEAttention::Native ||
        profile_vae || dit_profile != MetalDiTProfile::Off || fa_variant != 0)
        throw std::runtime_error("Expected --zero-experiment with one unprofiled "
                                 "1824x1216 eight-step fused trial without warmup.");
#endif
#ifdef QWEN_METAL_STRASSEN_BENCH
    if (strassen::experiment.empty() || !dit_fused || warmup || !next_images.empty() ||
        max_steps != 8 || width != 1824 || height != 1216 || !metal_uses_wide_down() ||
        mps_up_mask != 31 || mid_attention != MetalVAEAttention::Native ||
        profile_vae || dit_profile != MetalDiTProfile::Off || fa_variant != 0)
        throw std::runtime_error("Expected --strassen-experiment with one unprofiled "
                                 "1824x1216 eight-step fused trial without warmup.");
#endif
#ifdef QWEN_METAL_PIPELINE_BENCH
    if (dit_pipeline::experiment.empty() || !dit_fused || warmup || !next_images.empty() ||
        max_steps != 8 || width != 1824 || height != 1216 || !metal_uses_wide_down() ||
        mps_up_mask != 31 || mid_attention != MetalVAEAttention::Native ||
        profile_vae || dit_profile != MetalDiTProfile::Off)
        throw std::runtime_error("Pipeline benchmark requires --pipeline-experiment with one unprofiled "
                                 "1824x1216 eight-step fused trial without warmup.");
#endif
    Models models;
#ifdef QWEN_METAL
#ifdef QWEN_METAL_THROUGHPUT_BENCH
    if (!metal_latency_trial() || !metal_uses_wide_down() || !metal_has_bf16_graph() ||
        warmup || profile_vae || dit_profile != MetalDiTProfile::Off || !next_images.empty() ||
        width != 1824 || height != 1216 || mps_up_mask != 31 || mid_attention != MetalVAEAttention::Native)
        throw std::runtime_error("Throughput replay requires one 1824x1216 --metal-latency-trial "
                                 "generation without warmup or profiling.");
#endif
    if (unload && next_images.empty()) {
        fprintf(stderr, "--unload-between-images requires --next-image.\n");
        return 1;
    }
    if (!next_images.empty()) {
        if (mode != "generate") {
            fprintf(stderr, "--next-image requires --mode generate.\n");
            return 1;
        }
        next_images.insert(next_images.begin(), {ref_dir, out_png});
        std::set<std::filesystem::path> outputs;
        auto output_path = [](const std::string& p) {
            return std::filesystem::weakly_canonical(std::filesystem::absolute(p));
        };
        if (!json_out.empty()) outputs.insert(output_path(json_out));
        for (const auto& job : next_images) {
            if (!job.second.empty() && !outputs.insert(output_path(job.second)).second) {
                fprintf(stderr, "Duplicate image output: %s\n", job.second.c_str());
                return 1;
            }
        }
        for (size_t i = 0; i < next_images.size(); ++i) {
            ref_dir = next_images[i].first;
            out_png = next_images[i].second;
            if (i) json_out.clear();
            @autoreleasepool {
                if (int status = run_image(models, !unload, warmup)) return status;
            }
            mach_task_basic_info_data_t info{};
            mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
            auto end = std::chrono::steady_clock::now();
            printf("[IMAGE] %zu/%zu wall=%.3f s | Metal=%.3f GiB",
                   i + 1, next_images.size(), std::chrono::duration<double>(end - image_start).count(),
                   metal_allocated_bytes() / 1073741824.0);
            if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
                printf(" | current RSS=%.3f GiB", info.resident_size / 1073741824.0);
            putchar('\n');
            image_start = end;
        }
        return 0;
    }
#endif
    return run_image(models, false, warmup);
}

int RunOptions::run_image(Models& models, bool retain, bool warmup) const {
    using Clock = std::chrono::steady_clock;
    Clock::duration setup{};
    int steps = max_steps;
    MemTracker mem;
    mem.log("startup");

    const int lh = height / 16, lw = width / 16;
    const int M_img = lh * lw;
    const size_t lat_elems = (size_t)64 * M_img;

    // Load exported inputs from ref_dir
    auto tok_ids = read_bin<int32_t>(ref_dir + "/tok_ids.bin");
    auto sigmas  = read_bin<float>(ref_dir + "/sigmas.bin");
    if (!sigmas_csv.empty()) {
        sigmas.clear();
        size_t pos = 0;
        while (pos < sigmas_csv.size()) {
            size_t comma = sigmas_csv.find(',', pos);
            std::string tok = (comma == std::string::npos) ? sigmas_csv.substr(pos) : sigmas_csv.substr(pos, comma - pos);
            if (!tok.empty()) sigmas.push_back(std::stof(tok));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        steps = (int)sigmas.size() - 1;
    } else if (!sigmas.empty() && steps > (int)sigmas.size() - 1) {
        steps = (int)sigmas.size() - 1;
    }
    auto noise_h = read_bin<float>(ref_dir + "/noise.bin");
#if defined(QWEN_METAL_STRASSEN_BENCH) || defined(QWEN_METAL_ZERO_BENCH)
    if (steps != 8 || sigmas.size() != 9) throw std::runtime_error("Expected an eight-step schedule");
#endif
#ifdef QWEN_METAL_MLP_BENCH
    if (mlp_replaying() && steps < 2)
        throw std::runtime_error("MLP replay samples the second denoising step. Use at least two steps.");
#endif
#ifdef QWEN_METAL_ATTENTION_BENCH
    if (!strcmp(attention_experiment_name(), "replay") && steps < 2) {
        fprintf(stderr, "Attention replay samples the second denoising step. Use at least two steps.\n");
        return 1;
    }
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
    const bool policy_probe = throughput::policy_mode(throughput::experiment);
    if (steps != 8) throw std::runtime_error("The throughput benchmark requires eight steps.");
    if (throughput::cache::plan.kind != throughput::cache::Kind::Off ||
        throughput::temporal::plan.active() || throughput::skip::plan.width) {
        if (sigmas.size() != 9) throw std::runtime_error("Expected nine cache schedule values");
        for (int i = 0; i < 9; ++i)
            if (!std::isfinite(sigmas[i]) || (i && sigmas[i] >= sigmas[i-1]))
                throw std::runtime_error("Expected strictly decreasing finite sigmas");
    }
    printf("[throughput] experiment=%s (replay, cache-probe, skip-probe, overlap-sweep, overlap-steps, h256-sweep, h256-gate, h256-steps, temporal-probe, query-check, tiles, rows, delta, delta-replay, gates, blocks, sdpa-sweep, sdpa-mass, qkv-sweep, "
           "attn-steps, i8-sweep, i8-gates, i8-registers, i8-refine, i8-qkv, i8-steps, i8-reg-steps, joint-steps and joint-shift include probe costs)\n",
           throughput::experiment.c_str());
#endif
    printf("[NATIVE] Loaded tok_ids=%zu sigmas=%zu (steps=%d) noise=%zu\n", tok_ids.size(), sigmas.size(), steps, noise_h.size());

#ifdef QWEN_METAL_ANE_BENCH
    const int required_mask = ane_emulates_w4a4_down() ? 2 : 0;
    if (mode != "generate" || (!ane_apply && steps < 2) || warmup || i4_mask != required_mask || fa_i4_mode ||
        (required_mask && !i4_skip_blocks.empty()) ||
        dit_profile != MetalDiTProfile::Off || !metal_has_int8_matmul() || !getenv("QWEN_ANE_MODELS"))
        throw std::runtime_error("Set QWEN_ANE_MODELS and use unwarmed Metal tensor generation with BF16 attention. "
                                 "W4A4 down emulation requires --i4-mask 2 and a group-128 checkpoint. Replay requires two steps.");
#endif
    if (tok_ids.empty() || tok_ids.size() > 512 || sigmas.size() < 2 || steps < 1 ||
        noise_h.size() != lat_elems || (mode == "trace" && sigmas.size() < 4)) {
        fprintf(stderr, "Invalid prompt length, sigma schedule, or latent size for %dx%d.\n", width, height);
        return 1;
    }
    if (mode == "verify") std::filesystem::create_directories(out_dir);

    hipStream_t st = 0;
    GpuTimer timer;

    // =========================================================================
    // 1. Text Encoder (Qwen3-VL-8B INT8 ConvRot)
    // =========================================================================
    float te_ms = 0.0f;
    std::vector<float> te_out_h;
    int S_keep = 62;
    if (mode != "pmc") {
#ifdef QWEN_METAL_TE_BENCH
        if (steps != 8 || sigmas.size() != 9) throw std::runtime_error("Expected the eight-step TE fixture");
        te_load::plan.begin();
#endif
        auto start = Clock::now();
        if (!models.te) models.te.emplace().load(te_path, 512);
        setup += Clock::now() - start;
#ifdef QWEN_METAL_TE_BENCH
        te_load::plan.report(std::chrono::duration<double>(setup).count());
#endif
        auto& te = *models.te;
        mem.log("after_te_load");
        if (warmup) {
            (void)te.encode(tok_ids, st);
            HIP_CHECK(hipDeviceSynchronize());
        }
        if (mode == "trace") usleep(1000000);

        timer.start(st);
        auto res = te.encode(tok_ids, st);
        te_ms = timer.stop_ms(st);
        S_keep = res.second;
        te_out_h.resize((size_t)S_keep * 4096);
        HIP_CHECK(hipMemcpy(te_out_h.data(), res.first, te_out_h.size() * sizeof(float), hipMemcpyDeviceToHost));
        printf("[TIME] Native TE encode: %.2f ms (S_in=%zu -> S_keep=%d)\n", te_ms, tok_ids.size(), S_keep);

#ifdef QWEN_METAL_TE_BENCH
        if (!te_only_out.empty()) {
            write_bin(te_only_out, te_out_h.data(), te_out_h.size());
            return 0;
        }
#endif
        if (mode == "verify") {
            write_bin(out_dir + "/native_te_out.bin", te_out_h.data(), te_out_h.size());
        }
        if (!retain) {
            models.te.reset();
            mem.log("after_te_free");
        }
        if (mode == "te") return 0;
    }

    // =========================================================================
    // 2. DiT (Qwen-Image-2.1 32-block INT8 ConvRot)
    // =========================================================================
    float dit_step0_ms = 0.0f;
    std::vector<float> dit_step_ms;
    float dit_total_ms = 0.0f;
    std::vector<float> final_lat_h(lat_elems);
    {
        auto start = Clock::now();
        if (!models.dit) {
            auto& dit = models.dit.emplace();
#ifdef QWEN_METAL
            dit.mlp_row_quant = mlp_row_quant;
            dit.fused = dit_fused;
#ifdef QWEN_METAL_ANE_BENCH
            dit.ane_apply = ane_apply;
#endif
#endif
            dit.fa_variant = fa_variant;
            dit.fa_i4_mode = fa_i4_mode;
            dit.load(dit_path, i4_path, i4_mask, i4_skip_blocks);
        }
        auto& dit = *models.dit;
        dit.prepare_geometry(height, width, S_keep, retain);
#ifdef QWEN_METAL_PIPELINE_BENCH
        if (steps != 8 || sigmas.size() != 9) throw std::runtime_error("Expected an eight-step schedule");
        dit_pipeline::prepare();
#endif
        setup += Clock::now() - start;
        mem.log("after_dit_load");

        float *d_te_out = nullptr, *d_lat = nullptr, *d_v = nullptr;
        HIP_CHECK(hipMalloc(&d_te_out, (size_t)S_keep * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_lat,    lat_elems * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_v,      lat_elems * sizeof(float)));

#ifndef QWEN_METAL
        if (mode == "pmc") {
            auto ref_te = read_bin<float>(ref_dir + "/te_out.bin", (size_t)S_keep * 4096);
            auto ref_x0 = read_bin<float>(ref_dir + "/dit_step0_x.bin", lat_elems);
            HIP_CHECK(hipMemcpy(d_te_out, ref_te.data(), ref_te.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_lat, ref_x0.data(), lat_elems * sizeof(float), hipMemcpyHostToDevice));
            dit.compute_modulation(1.0f, dit.d_mod_target, true, st);
            launch_dit_img_in(d_lat, dit.d_img_in_w, dit.d_x, M_img, st);
            const float* s1 = dit.d_mod_target + 0 * 4096;
            const float* g1 = dit.d_mod_target + 1 * 4096;
            const float* s2 = dit.d_mod_target + 2 * 4096;
            const float* g2 = dit.d_mod_target + 3 * 4096;
            dit.run_block(0, dit.d_x, M_img, s1, g1, s2, g2, false, st);
            HIP_CHECK(hipDeviceSynchronize());
            hipFree(d_te_out); hipFree(d_lat); hipFree(d_v);
            dit.free_all();
            mem.log("pmc_after_dit_free");
            QwenImage21VAE vae;
            vae.load(vae_path);
            vae.prepare_buffers(height, width);
            mem.log("pmc_after_vae_load");
            launch_vae_conv3x3_wino2x2_144(vae.d_buf_a, vae.up[2].res[1].d_w0, vae.up[2].res[1].d_b0, nullptr, vae.d_buf_b, vae.d_wino_v, vae.d_wino_m, 304, 456, 576, 576, false, st);
            launch_vae_conv_up2x_2x2_144(vae.d_buf_a, vae.up[3].d_w_up2x, vae.up[3].d_b_up, vae.d_buf_b, 608, 912, 288, 288, st);
            launch_vae_conv3x3_144(vae.d_buf_a, vae.up[4].res[1].d_w1, vae.up[4].res[1].d_b1, vae.d_buf_c, vae.d_buf_b, 1216, 1824, 144, 144, false, true, st);
            HIP_CHECK(hipDeviceSynchronize());
            printf("[PMC] Representative DiT block-0 (i4_mask=%d, g=%d, svd=%d, fa_i4=%d) + VAE stage convs done.\n",
                   dit.i4_mask, dit.i4_group_size, (int)dit.has_svdquant, dit.fa_i4_mode);
            vae.free_all();
            mem.log("pmc_after_vae_free");
            return 0;
        }
#endif
        if (mode == "verify") {
            // Exact parity check on ComfyUI's exact step0 & step1 inputs!
            auto ref_te = read_bin<float>(ref_dir + "/te_out.bin", (size_t)S_keep * 4096);
            auto ref_x0 = read_bin<float>(ref_dir + "/dit_step0_x.bin", lat_elems);
            auto ref_t0 = read_bin<float>(ref_dir + "/dit_step0_t.bin", 1);
            auto ref_x1 = read_bin<float>(ref_dir + "/dit_step1_x.bin", lat_elems);
            auto ref_t1 = read_bin<float>(ref_dir + "/dit_step1_t.bin", 1);

            HIP_CHECK(hipMemcpy(d_te_out, ref_te.data(), ref_te.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_lat, ref_x0.data(), lat_elems * sizeof(float), hipMemcpyHostToDevice));

            timer.start(st);
            dit.forward_step(d_lat, ref_t0[0], d_te_out, d_v, st);
            dit_step0_ms = timer.stop_ms(st);
            std::vector<float> out0(lat_elems);
            HIP_CHECK(hipMemcpy(out0.data(), d_v, lat_elems * sizeof(float), hipMemcpyDeviceToHost));
            write_bin(out_dir + "/native_dit_step0_out.bin", out0.data(), out0.size());
            printf("[TIME] Native DiT step0 (with prefix fill): %.2f ms\n", dit_step0_ms);

            HIP_CHECK(hipMemcpy(d_lat, ref_x1.data(), lat_elems * sizeof(float), hipMemcpyHostToDevice));
            timer.start(st);
            dit.forward_step(d_lat, ref_t1[0], d_te_out, d_v, st);
            float step1_ms = timer.stop_ms(st);
            dit_step_ms.push_back(step1_ms);
            std::vector<float> out1(lat_elems);
            HIP_CHECK(hipMemcpy(out1.data(), d_v, lat_elems * sizeof(float), hipMemcpyDeviceToHost));
            write_bin(out_dir + "/native_dit_step1_out.bin", out1.data(), out1.size());
            printf("[TIME] Native DiT step1 (prefix cached):    %.2f ms\n", step1_ms);
        } else {
            // Trace or full generate mode
            HIP_CHECK(hipMemcpy(d_te_out, te_out_h.data(), te_out_h.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_lat, noise_h.data(), lat_elems * sizeof(float), hipMemcpyHostToDevice));

            if (warmup) {
                dit.forward_step(d_lat, sigmas[0], d_te_out, d_v, st);
                HIP_CHECK(hipDeviceSynchronize());
                dit.prefix_cached = false;
                HIP_CHECK(hipMemcpy(d_lat, noise_h.data(), lat_elems * sizeof(float), hipMemcpyHostToDevice));
            }
            if (mode == "trace") usleep(1000000);

            int run_steps = (mode == "trace") ? 3 : steps;
            GpuTimer tot_timer;
            tot_timer.start(st);
            for (int s = 0; s < run_steps; ++s) {
                float sigma = sigmas[s];
                float sigma_next = (s + 1 < (int)sigmas.size()) ? sigmas[s + 1] : 0.0f;
                timer.start(st);
#ifdef QWEN_METAL
                bool profile_step = dit_profile != MetalDiTProfile::Off && s == std::min(1, run_steps - 1);
                if (profile_step) metal_begin_dit_profile(dit_profile);
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
                double step_start = policy_probe ? throughput::uptime_seconds() : 0.;
                // Replay uses scratch buffers only. The ordinary step below overwrites
                // them, leaving the sampler and output PNG available for comparison.
                throughput::step = s;
                if (s == 1 && (throughput::experiment == "replay" || throughput::experiment == "tiles"))
                    throughput::replay(dit, d_lat, sigma);
                if (s == 1 && (throughput::experiment == "gates" || throughput::experiment == "blocks"))
                    throughput::block_study(dit, d_lat, sigma);
                if (throughput::step_mode(throughput::experiment))
                    throughput::compare_steps(dit, d_lat, sigma, d_te_out, d_v, lat_elems);
                else if (!throughput::cache::state.predict(s,sigma,d_v,lat_elems))
#elif defined(QWEN_METAL_PIPELINE_BENCH)
                dit_pipeline::step = s;
                if (dit_pipeline::paired)
                    dit_pipeline::compare_steps(d_v, lat_elems, [&] {
                        dit.forward_step(d_lat, sigma, d_te_out, d_v, st);
                    });
                else
#endif
                    dit.forward_step(d_lat, sigma, d_te_out, d_v, st);
#ifdef QWEN_METAL_THROUGHPUT_BENCH
                throughput::cache::state.correct(s,sigma,d_lat,d_v,lat_elems);
#endif
                launch_euler_step(d_lat, d_v, sigma_next - sigma, (int)lat_elems, st);
                float ms = timer.stop_ms(st);
#ifdef QWEN_METAL
                if (profile_step) metal_end_dit_profile();
#endif
#ifdef QWEN_METAL_THROUGHPUT_BENCH
                if (policy_probe) throughput::record_policy_step(s, step_start);
                throughput::end_step();
                if (throughput::cache::plan.kind != throughput::cache::Kind::Off)
                    throughput::cache::state.finish(s,sigma,sigma_next-sigma,d_v,lat_elems,ms);
                if (throughput::skip::plan.width)
                    throughput::skip::state.finish(s,d_v,lat_elems);
                if (throughput::temporal::plan.active())
                    throughput::temporal::finish(s,d_v,lat_elems);
                if (throughput::query::plan.mask)
                    throughput::query::finish(s,d_v,lat_elems);
                if (throughput::tokens::plan.mask)
                    throughput::tokens::finish(s,d_v,lat_elems,ms);
#endif
                dit_step_ms.push_back(ms);
                if (s == 0) dit_step0_ms = ms;
            }
            dit_total_ms = tot_timer.stop_ms(st);
#ifdef QWEN_METAL_ZERO_BENCH
            zero_bench::finish();
#endif
#ifdef QWEN_METAL_STRASSEN_BENCH
            strassen::finish();
#endif
#ifdef QWEN_METAL_PIPELINE_BENCH
            dit_pipeline::finish();
#endif
            HIP_CHECK(hipMemcpy(final_lat_h.data(), d_lat, lat_elems * sizeof(float), hipMemcpyDeviceToHost));

            std::vector<float> rest(dit_step_ms.begin() + 1, dit_step_ms.end());
            std::sort(rest.begin(), rest.end());
            float med_ms = rest.empty() ? dit_step0_ms : rest[rest.size() / 2];
            printf("[TIME] Native DiT %d steps total: %.3fs | step0=%.2f ms | rest_median=%.2f ms\n",
                   run_steps, dit_total_ms / 1000.0f, dit_step0_ms, med_ms);
        }

        mem.log("after_dit_run");
        hipFree(d_te_out); hipFree(d_lat); hipFree(d_v);
        if (!retain) {
            models.dit.reset();
            mem.log("after_dit_free");
        }
    }

    // =========================================================================
    // 3. VAE Decoder (WanVAE 64-ch RGBA BF16 NHWC)
    // =========================================================================
    float vae_ms = 0.0f;
    {
        auto start = Clock::now();
        if (!models.vae) {
#ifdef QWEN_METAL
            models.vae.emplace(mid_attention);
#else
            models.vae.emplace();
#endif
            models.vae->load(vae_path, mps_up_mask);
            models.vae->prepare_buffers(height, width);
        }
        setup += Clock::now() - start;
        auto& vae = *models.vae;
        mem.log("after_vae_load");

        float* d_lat = nullptr;
        HIP_CHECK(hipMalloc(&d_lat, lat_elems * sizeof(float)));
        bool need_unscale = (mode == "generate");
        if (mode == "verify" || mode == "trace") {
            auto ref_lat = read_bin<float>(ref_dir + "/final_latent.bin", lat_elems);
            HIP_CHECK(hipMemcpy(d_lat, ref_lat.data(), lat_elems * sizeof(float), hipMemcpyHostToDevice));
            need_unscale = false; // ComfyUI's final_latent is already process_out()ed!
        } else {
            HIP_CHECK(hipMemcpy(d_lat, final_lat_h.data(), lat_elems * sizeof(float), hipMemcpyHostToDevice));
            need_unscale = true;
        }

        if (warmup) {
            vae.decode(d_lat, height, width, need_unscale, st);
            HIP_CHECK(hipDeviceSynchronize());
        }
        if (mode == "trace") usleep(1000000);

        timer.start(st);
        vae.decode(d_lat, height, width, need_unscale, st, profile_vae);
        vae_ms = timer.stop_ms(st);
        printf("[TIME] Native VAE decode (%dx%d): %.2f ms\n", width, height, vae_ms);

        if (mode == "verify") {
            std::vector<float> out_f((size_t)height * width * 4);
            HIP_CHECK(hipMemcpy(out_f.data(), vae.d_out_rgba_f32, out_f.size() * sizeof(float), hipMemcpyDeviceToHost));
            write_bin(out_dir + "/native_vae_out.bin", out_f.data(), out_f.size());
        }
        if (!out_png.empty()) {
            std::vector<uint8_t> rgba((size_t)height * width * 4);
            HIP_CHECK(hipMemcpy(rgba.data(), vae.d_out_rgba_u8, rgba.size(), hipMemcpyDeviceToHost));
            if (write_png_rgba(out_png, rgba.data(), width, height)) {
                printf("[INFO] Saved native PNG to %s (%dx%d RGBA)\n", out_png.c_str(), width, height);
            } else {
                fprintf(stderr, "[ERROR] Failed writing PNG %s\n", out_png.c_str());
                return 1;
            }
        }
        mem.log("after_vae_run");
        hipFree(d_lat);
        if (!retain) {
            models.vae.reset();
            mem.log("after_vae_free");
        }
    }

    printf("[TIME] Model load and buffer preparation: %.4f s\n", std::chrono::duration<double>(setup).count());

    if (!json_out.empty()) {
        std::vector<float> rest;
        if (dit_step_ms.size() > 1) rest.assign(dit_step_ms.begin() + 1, dit_step_ms.end());
        std::sort(rest.begin(), rest.end());
        float med_ms = rest.empty() ? dit_step0_ms : rest[rest.size() / 2];
        FILE* jf = fopen(json_out.c_str(), "w");
        if (jf) {
            fprintf(jf, "{\n");
#ifdef QWEN_METAL
            fprintf(jf, "  \"dit_fused\": %s,\n", dit_fused ? "true" : "false");
#ifdef QWEN_METAL_ZERO_BENCH
            fprintf(jf, "  \"zero_experiment\": \"%s\",\n", zero_bench::experiment.c_str());
#endif
#ifdef QWEN_METAL_STRASSEN_BENCH
            fprintf(jf, "  \"strassen_experiment\": \"%s\",\n", strassen::experiment.c_str());
#endif
#ifdef QWEN_METAL_PIPELINE_BENCH
            fprintf(jf, "  \"pipeline_experiment\": \"%s\",\n", dit_pipeline::experiment.c_str());
#endif
            if (mode == "generate") {
                fprintf(jf, "  \"dit_step_ms\": [");
                for (size_t i = 0; i < dit_step_ms.size(); ++i)
                    fprintf(jf, "%s%.3f", i ? ", " : "", dit_step_ms[i]);
                fprintf(jf, "],\n");
            }
#endif
            fprintf(jf, "  \"width\": %d,\n"
                        "  \"height\": %d,\n"
                        "  \"fa_variant\": %d,\n"
                        "  \"fa_i4_mode\": %d,\n"
                        "  \"i4_mask\": %d,\n"
                        "  \"te_run_ms\": %.3f,\n"
                        "  \"dit_step0_ms\": %.3f,\n"
                        "  \"dit_step_rest_median_ms\": %.3f,\n"
                        "  \"dit_total_s\": %.4f,\n"
                        "  \"vae_run_ms\": %.3f,\n"
                        "  \"e2e_compute_s\": %.4f,\n"
#ifdef QWEN_METAL
                        "  \"backend\": \"metal\",\n"
                        "  \"warmup\": %s,\n"
#ifdef QWEN_METAL_THROUGHPUT_BENCH
                        "  \"dit_experiment\": \"%s\",\n"
#endif
#ifdef QWEN_METAL_ATTENTION_BENCH
                        "  \"attention_experiment\": \"%s\",\n"
#endif
#ifdef QWEN_METAL_MLP_BENCH
                        "  \"mlp_experiment\": \"%s\",\n"
#endif
                        "  \"metal_latency_trial\": %s,\n"
                        "  \"setup_s\": %.4f,\n"
                        "  \"dit_mlp_row_quant\": %s,\n"
                        "  \"dit_wide_down\": %s,\n"
                        "  \"dit_profile\": \"%s\",\n"
                        "  \"vae_mid_attention\": \"%s\",\n"
                        "  \"vae_mps_up_mask\": %u,\n"
                        "  \"peak_metal_gb\": %.3f,\n"
#else
                        "  \"peak_gtt_gb\": %.3f,\n"
                        "  \"peak_vram_gb\": %.3f,\n"
#endif
                        "  \"peak_rss_gb\": %.3f\n"
                        "}\n",
                    width, height, fa_variant, fa_i4_mode, i4_mask, te_ms, dit_step0_ms, med_ms,
                    dit_total_ms / 1000.0f, vae_ms,
                    (te_ms + dit_total_ms + vae_ms) / 1000.0f,
#ifdef QWEN_METAL
                    warmup ? "true" : "false",
#ifdef QWEN_METAL_THROUGHPUT_BENCH
                    throughput::experiment.c_str(),
#endif
#ifdef QWEN_METAL_ATTENTION_BENCH
                    attention_experiment_name(),
#endif
#ifdef QWEN_METAL_MLP_BENCH
                    mlp_experiment_name(),
#endif
                    metal_latency_trial() ? "true" : "false", std::chrono::duration<double>(setup).count(),
                    mlp_row_quant ? "true" : "false",
                    metal_uses_wide_down() ? "true" : "false",
                    dit_profile == MetalDiTProfile::Operators ? "ops" :
                    dit_profile == MetalDiTProfile::Batches ? "batches" : "off", mid_name.c_str(), mps_up_mask,
#else
                    mem.peak_gtt_gb,
#endif
                    mem.peak_vram_gb, mem.peak_rss_gb);
            fclose(jf);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        return RunOptions{}.run(argc, argv);
    } catch (const std::exception& error) {
        fprintf(stderr, "[ERROR] %s\n", error.what());
        return 1;
    }
}
