#pragma once

// This header is compiled into the dedicated macOS replay target only.
#import <Foundation/Foundation.h>
#include <pthread/qos.h>
#include <time.h>
#include <array>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace throughput {
using DiT = QwenImage21DiT;
constexpr int dim = DiT::DIM;
constexpr int repeats = 6;

// Each arm runs in a fresh CLI process. Only the launching thread opts into
// user-initiated QoS. Record the effective class even if the OS overrides it.
inline void start_policy_probe() {
    if (!policy_mode(experiment)) return;
    unsigned before = qos_class_self();
    if (experiment == "qkv-user" && pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0))
        throw std::runtime_error("Could not set user-initiated QoS");
    auto info = NSProcessInfo.processInfo;
    printf("[policy] before=%u qos=%u thermal=%ld low=%d\n", before, unsigned(qos_class_self()),
           long(info.thermalState), int(info.lowPowerModeEnabled));
}

inline double uptime_seconds() {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

inline void record_policy_step(int index, double start) {
    double end = uptime_seconds();
    auto info = NSProcessInfo.processInfo;
    printf("[policy-step] step=%d start=%.9f end=%.9f qos=%u thermal=%ld low=%d\n",
           index + 1, start, end, unsigned(qos_class_self()), long(info.thermalState),
           int(info.lowPowerModeEnabled));
}

template<class T> struct Buffer {
    T* data;
    explicit Buffer(size_t elements) { hipMalloc(&data, sizeof(T) * elements); }
    ~Buffer() { hipFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Case {
    std::string name;
    double operations;
    std::function<void()> run;
    std::function<void()> check;
    std::function<void()> restore = [] {};
    std::array<double, repeats> ms{};
};

// Each timed interval runs from a synchronized queue to completion, including
// encoding. Keep CPU validation and input restoration outside the interval.
inline void measure(int block, std::vector<Case>& cases) {
    const int count = int(cases.size());
    for (int r = -1; r < repeats; ++r) {
        for (int j = 0; j < count; ++j) {
            auto& c = cases[(j + std::max(r, 0) * count / repeats) % count];
            c.restore();
            GpuTimer timer;
            timer.start();
            c.run();
            double ms = timer.stop_ms();
            try {
                c.check();
            } catch (const std::runtime_error& error) {
                throw std::runtime_error("Block " + std::to_string(block) + " " + c.name + " " + error.what());
            }
            if (r >= 0) c.ms[r] = ms;
        }
    }
    for (const auto& c : cases) {
        auto sorted = c.ms;
        std::sort(sorted.begin(), sorted.end());
        double median = (sorted[repeats/2-1] + sorted[repeats/2]) * 0.5;
        printf("[replay] block=%d name=%s ms=%.4f tops=%.3f samples=", block, c.name.c_str(),
               median, c.operations / (median * 1e9));
        for (int r = 0; r < repeats; ++r) printf("%s%.4f", r ? "," : "", c.ms[r]);
        putchar('\n');
    }
}

struct Tile {
    const char* name;
    int rows, cols, groups;
    void run(const void* x, const void* w, uint32_t* dst, int m, int n, int k) const {
        metal::dispatch(name, MTLSizeMake((n + cols - 1)/cols, (m + rows - 1)/rows, 1),
                        MTLSizeMake(groups * 32, 1, 1), true, x, w, dst, m, n, k);
    }
    uint32_t sum(const uint32_t* dst, int index) const {
        return std::accumulate(dst + index * groups, dst + (index + 1) * groups, uint32_t(0));
    }
};

// Sum the products modulo 2^32 using column sums. Calibration uses small
// integers exactly representable in BF16 with exact FP32 dot products.
inline uint32_t reference(const int8_t* x, const int8_t* w, int m, int n, int k) {
    std::vector<int> a(k), b(k);
    for (int i = 0; i < m; ++i)
        for (int t = 0; t < k; ++t) a[t] += x[i*k + t];
    for (int j = 0; j < n; ++j)
        for (int t = 0; t < k; ++t) b[t] += w[j*k + t];
    uint32_t result = 0;
    for (int t = 0; t < k; ++t) result += uint32_t(a[t]) * uint32_t(b[t]);
    return result;
}

inline void calibrate(int block) {
    constexpr int side = 8192, k = 4096, elements = 128 * k;
    constexpr Tile tiles[] = {
        {"64x64",64,64,4}, {"64x128",64,128,4}, {"128x64",128,64,4},
        {"reg64x64",64,64,4}, {"reg128x64",128,64,4}, {"reg128x128",128,128,8}
    };
    Buffer<int8_t> x(elements), w(elements);
    Buffer<uint16_t> bx(elements), bw(elements);
    Buffer<uint32_t> sums(side/64 * (side/64) * 8);
    uint32_t state = 17;
    auto next = [&] { state = 1664525u * state + 1013904223u; return int((state >> 26) % 7) - 3; };
    for (int i = 0; i < elements; ++i) {
        x.data[i] = next(); w.data[i] = next();
        bx.data[i] = host_f32_to_bf16(x.data[i]);
        bw.data[i] = host_f32_to_bf16(w.data[i]);
    }
    std::vector<Case> cases;
    std::vector<std::string> names;
    names.reserve(2 * std::size(tiles));
    for (Tile spec : tiles) {
        const auto expected = reference(x.data, w.data, spec.rows, spec.cols, k);
        for (bool bf : {false, true}) {
            names.emplace_back(std::string(bf ? "bf_" : "i8_") + spec.name);
            Tile tile{names.back().c_str(), spec.rows, spec.cols, spec.groups};
            cases.push_back({tile.name, 2.0 * side * side * k,
                [&,tile,bf] {
                    if (bf) tile.run(bx.data, bw.data, sums.data, side, side, k);
                    else tile.run(x.data, w.data, sums.data, side, side, k);
                },
                [&,tile,expected] {
                    for (int i = 0; i < side/tile.rows * (side/tile.cols); ++i)
                        if (tile.sum(sums.data,i) != expected)
                            throw std::runtime_error(std::string("Synthetic checksum mismatch in ") + tile.name);
                }});
        }
    }
    measure(block, cases);
}

struct Input {
    Buffer<int8_t> codes;
    Buffer<float> scales;
    const int8_t* weights;
    int m, n, k;
    Input(const int8_t* w, int rows, int cols, int depth)
        : codes(size_t(rows) * depth), scales(rows), weights(w), m(rows), n(cols), k(depth) {}
    double ops() const { return 2.0 * m * n * k; }
    // Check the first and last tile of every live product, including tails.
    void check(Tile t, const uint32_t* sums) const {
        int nx = (n + t.cols - 1) / t.cols, ny = (m + t.rows - 1) / t.rows;
        for (int i : {0, nx * ny - 1}) {
            int r = i / nx * t.rows, c = i % nx * t.cols;
            uint32_t sum = reference(codes.data + r*k, weights + c*k,
                                     std::min(t.rows, m-r), std::min(t.cols, n-c), k);
            if (sum != t.sum(sums, i)) throw std::runtime_error("Live projection checksum mismatch");
        }
    }
};

inline void same(const void* actual, const void* expected, size_t bytes, const char* label) {
    if (!memcmp(actual, expected, bytes)) return;
    auto a = static_cast<const uint16_t*>(actual);
    auto b = static_cast<const uint16_t*>(expected);
    size_t first = 0, count = 0;
    for (size_t j = 0; j < bytes / 2; ++j) {
        if (a[j] == b[j]) continue;
        if (!count) first = j;
        ++count;
    }
    char message[192];
    snprintf(message, sizeof(message), "Mismatch in %s count=%zu/%zu first=%zu actual=%04x expected=%04x",
             label, count, bytes / 2, first, a[first], b[first]);
    throw std::runtime_error(message);
}

inline void run_block(DiT& d, int i, uint16_t* x) {
    auto s = d.d_mod_target;
    d.run_block(i, x, d.M_img, s, s+dim, s+2*dim, s+3*dim, false, nullptr);
}

// Keep the live tensors and reference output fixed across tile sizes.
// The duplicate control quantifies the spread in one replay.
inline void tile_sweep(int block, Case stage) {
    std::vector<Case> cases;
    auto add = [&](Kernel k, const char* name) {
        cases.push_back({stage.name + "_" + name, stage.operations, stage.run, stage.check, [&,k] {
            kernel = k;
            stage.restore();
        }});
    };
    add(Kernel::Base, "base");
    add(Kernel::WideGeneric, "generic128");
    add(Kernel::Square, "square");
    add(Kernel::Wide, "wide");
    add(Kernel::Tall, "tall");
    add(Kernel::Base, "repeat");
    measure(block, cases);
    kernel = Kernel::Base;
}

inline void live(DiT& d, int i) {
    auto& b = d.blocks[i];
    const int m = d.M_img, sk = m + d.S_prefix;
    const size_t elements = size_t(m) * dim, bytes = elements * sizeof(uint16_t);
    const size_t kv = size_t(sk) * dim;
    auto s = d.d_mod_target;
    Buffer<uint16_t> expected(elements), residual(elements), q(elements), key(kv), val(kv);
    Buffer<uint16_t> attention(elements), swiglu(3 * elements);
    hipDeviceSynchronize();
    memcpy(expected.data, d.d_x, bytes);
    run_block(d, i, expected.data);
    hipDeviceSynchronize();
    memcpy(key.data, d.d_k_full, kv * 2);
    memcpy(val.data, d.d_v_full, kv * 2);

    // Rebuild the four inputs from the reference residuals, attention and
    // SwiGLU. Timed isolated projections use frozen codes and scales.
    Input qkv(b.d_w_qkv,m,3*dim,dim), out(b.d_w_out,m,dim,dim);
    Input gu(b.d_w_gu,m,6*dim,dim), down(b.d_w_mlp_out,m,dim,3*dim);
    auto restore = [&] { memcpy(residual.data, d.d_x, bytes); };
    auto project_out = [&] {
        launch_gemm_i8_gate_resid(out.codes.data, out.scales.data, b.d_w_out, b.d_s_out,
                                  residual.data, s+dim, m, dim, dim);
    };
    restore();
    launch_adaln_convrot256_quant_i8(d.d_x, s, qkv.codes.data, qkv.scales.data, m, DiT::EPS);
    launch_convrot256_quant_i8_bf16(d.d_attn_o, out.codes.data, out.scales.data, m, dim);
    project_out();
    launch_adaln_convrot256_quant_i8(residual.data, s+2*dim, gu.codes.data, gu.scales.data, m, DiT::EPS);
    launch_convrot256_quant_i8_bf16(d.d_swiglu, down.codes.data, down.scales.data, m, 3*dim);
    hipDeviceSynchronize();

    auto project_qkv = [&] {
        launch_gemm_i8_split_qkv(qkv.codes.data, qkv.scales.data, b.d_w_qkv, b.d_s_qkv,
                                 q.data, key.data, val.data, m, dim, dim, sk, d.S_prefix);
    };
    auto project_gu = [&] {
        launch_gemm_i8_swiglu(gu.codes.data, gu.scales.data, b.d_w_gu, b.d_s_gu, swiglu.data, m, 3*dim, dim);
    };
    auto project_down = [&] {
        launch_gemm_i8_gate_resid(down.codes.data, down.scales.data, b.d_w_mlp_out, b.d_s_mlp_out,
                                  residual.data, s+3*dim, m, dim, 3*dim);
    };
    auto project_all = [&] {
        project_qkv();
        project_out();
        project_gu();
        project_down();
    };
    auto check_out = [&] { same(residual.data, expected.data, bytes, "block residual"); };
    auto check_all = [&] {
        launch_rms_rope_qk_dit(q.data, key.data, b.d_norm_q, b.d_norm_k, d.d_rope_cos_img,
                               d.d_rope_sin_img, m, DiT::HEADS, DiT::EPS, sk, d.S_prefix);
        hipDeviceSynchronize();
        same(q.data, d.d_q, bytes, "Q");
        same(key.data, d.d_k_full, kv*2, "K");
        same(val.data, d.d_v_full, kv*2, "V");
        same(swiglu.data, d.d_swiglu, 3*bytes, "SwiGLU");
        check_out();
    };
    if (experiment == "tiles") {
        // residual still contains the intermediate result of project_out().
        Buffer<uint16_t> mid(elements), rq(elements), rk(kv), rv(kv);
        memcpy(mid.data, residual.data, bytes);
        project_qkv();
        hipDeviceSynchronize();
        memcpy(rq.data, q.data, bytes);
        memcpy(rk.data, key.data, kv*2);
        memcpy(rv.data, val.data, kv*2);
        restore();
        project_all();
        check_all();
        tile_sweep(i, {"qkv", qkv.ops(), project_qkv, [&] {
            same(q.data, rq.data, bytes, "raw Q");
            same(key.data, rk.data, kv*2, "raw K");
            same(val.data, rv.data, kv*2, "raw V");
        }, [&] {
            memset(q.data, 0xff, bytes);
            for (int h = 0; h < DiT::HEADS; ++h) {
                size_t offset = size_t(h * sk + d.S_prefix) * DiT::HEAD_DIM;
                memset(key.data + offset, 0xff, bytes / DiT::HEADS);
                memset(val.data + offset, 0xff, bytes / DiT::HEADS);
            }
        }});
        tile_sweep(i, {"attention_out", out.ops(), project_out, [&] {
            same(residual.data, mid.data, bytes, "attention residual");
        }, restore});
        tile_sweep(i, {"gate_up", gu.ops(), project_gu, [&] {
            same(swiglu.data, d.d_swiglu, 3*bytes, "SwiGLU");
        }, [&] { memset(swiglu.data, 0xff, 3*bytes); }});
        tile_sweep(i, {"mlp_down", down.ops(), project_down, check_out,
                       [&] { memcpy(residual.data, mid.data, bytes); }});
        printf("[check] block=%d projections=exact variants=6\n", i);
        return;
    }
    auto sdpa = [&] {
        if (!metal_try_sdpa(d.d_q, d.d_k_full, d.d_v_full, attention.data, m, sk, DiT::HEADS))
            throw std::runtime_error("MPSGraph attention unavailable");
    };
    double i8 = qkv.ops() + out.ops() + gu.ops() + down.ops();
    double bf = 4.0 * m * sk * dim;
    std::vector<Case> cases = {
        {"block",i8+bf,[&] { run_block(d, i, residual.data); },check_out,restore},
        {"projections",i8,project_all,check_all,restore},
        {"sdpa",bf,sdpa,[&] { same(attention.data, d.d_attn_o, bytes, "SDPA"); }}
    };
    // The raw products remove scaling, gates, activation functions, layout
    // conversions and output stores. They do not produce a usable residual.
    const std::array<Input*,4> inputs{&qkv, &out, &gu, &down};
    const int stride = ((m+63)/64) * (gu.n/64) * 4;
    Buffer<uint32_t> sums(size_t(stride) * inputs.size());
    for (int width : {64, 128}) {
        const Tile tile{width == 64 ? "live64" : "live128", 64, width, 4};
        cases.push_back({tile.name, i8, [&,tile] {
            for (size_t j = 0; j < inputs.size(); ++j) {
                auto& a = *inputs[j];
                tile.run(a.codes.data, a.weights, sums.data + stride*j, a.m, a.n, a.k);
            }
        }, [&,tile] {
            for (size_t j = 0; j < inputs.size(); ++j)
                inputs[j]->check(tile, sums.data + stride*j);
        }});
    }
    // Use six positions so all timing groups rotate through every position.
    cases.push_back({"block_repeat",i8+bf,[&] { run_block(d, i, residual.data); },check_out,restore});
    measure(i, cases);
    printf("[check] block=%d codes=live checksums=pass attention=exact projections=exact block=exact\n", i);
}

inline void replay(DiT& d, const float* latent, float sigma) {
    if (!d.prefix_cached) throw std::runtime_error("Missing prefix KV cache");
    printf("[throughput] device=%s rows=%d prefix=%d step=2 repeats=%d\n",
           metal_device_name(), d.M_img, d.S_prefix, repeats);
    d.compute_modulation(sigma, d.d_mod_target, true, nullptr);
    launch_dit_img_in(latent, d.d_img_in_w, d.d_x, d.M_img);
    for (int i = 0; i <= 16; ++i) {
        if (i == 0 || i == 16) {
            hipDeviceSynchronize();
            if (experiment == "replay") calibrate(i);
            live(d, i);
        }
        if (i < 16) run_block(d, i, d.d_x);
    }
    hipDeviceSynchronize();
    puts("[throughput] Replay complete. Total generation timers include the probes.");
}
} // namespace throughput

#include "bench_dit_blocks.h"
#include "bench_dit_sdpa.h"
#include "bench_dit_int8.h"
#include "bench_dit_delta_replay.h"
