#include "bench_dit_zero.h"
#include "kernels.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace zero_bench {
namespace {
constexpr int rows = 8664, width = 4096, depth = 12288, strips = 24;
constexpr int mt = (rows + 63) / 64, nt = width / 128;
constexpr uint32_t full = (1u << strips) - 1;
constexpr int groups[] = {1, 16, 128, 512};
constexpr int outputs[] = {12288, 4096, 24576, 4096};
constexpr const char* names[] = {"qkv", "attention_out", "gate_up", "mlp_down"};

template<class T> struct Buffer {
    T* const data;
    explicit Buffer(size_t count) : data(static_cast<T*>(metal_alloc(count * sizeof(T)))) {}
    ~Buffer() { hipFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

int calls = 0, replays = 0;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Each entry counts contributing rows, so a 24-row tail contributes 24,
// even when the rest of the physical tile is padding.
struct Coverage {
    std::vector<int> scalar;
    std::array<std::vector<int>, 4> active;
    const int8_t* source = nullptr;
};

struct Scan {
    Buffer<uint8_t> counts{192 * depth};
    Buffer<uint32_t> flags{192 * strips};
    std::array<Coverage, 128> weights;

    Coverage inspect(const int8_t* src, int height, int k, int tile) {
        int tiles = (height + tile - 1) / tile;
        metal::dispatch("zero_counts", MTLSizeMake(k / 512, tiles, 1), MTLSizeMake(128, 1, 1),
                        true, src, flags.data, counts.data, height, k, tile);
        hipDeviceSynchronize();
        Coverage result;
        result.source = src;
        result.scalar.resize(k);
        for (int j = 0; j < 4; ++j) result.active[j].resize(k / groups[j]);
        for (int t = 0; t < tiles; ++t) {
            int r = t * tile, length = std::min(tile, height - r);
            auto* count = counts.data + t * k;
            for (int c = 0; c < k; ++c) {
                result.scalar[c] += count[c];
                result.active[0][c] += count[c] ? length : 0;
            }
            // Independently check three channels of every tile, rotating the
            // interior position. Verify every reported empty strip in full.
            for (int c : {0, (calls * 131 + t * 37) % k, k - 1}) {
                int expected = 0;
                for (int i = r; i < r + length; ++i) expected += src[i * k + c] != 0;
                require(count[c] == expected, "Wrong zero channel count");
            }
            for (int j = 1; j < 4; ++j) {
                int g = groups[j];
                for (int c = 0; c < k; c += g) {
                    bool used = std::any_of(count + c, count + c + g, [](uint8_t v) { return v != 0; });
                    if (used) result.active[j][c / g] += length;
                    if (g == 512) {
                        require(flags.data[(t * k + c) / g] == unsigned(used), "Wrong strip flag");
                        if (!used) {
                            for (int i = r; i < r + length; ++i) {
                                auto* begin = src + i * k + c;
                                require(std::all_of(begin, begin + g, [](int8_t v) { return !v; }),
                                        "False empty strip");
                            }
                        }
                    }
                }
            }
        }
        return result;
    }

    void record(int step, int block, int slot, const int8_t* x, const int8_t* w) {
        int k = slot == 3 ? depth : width, n = outputs[slot];
        auto& b = weights[4 * block + slot];
        if (!step) b = inspect(w, n, k, slot == 1 ? 64 : 128);
        require(w == b.source, "Projection weights changed between steps");
        auto a = inspect(x, rows, k, 64);
        // For each channel the contributing scalar products form the
        // Cartesian product of the nonzero activation and weight rows.
        auto pairs = [](const auto& left, const auto& right) {
            return std::inner_product(left.begin(), left.end(), right.begin(), 0ull);
        };
        auto macs = 1ull * rows * k * n;
        printf("[zero-scan] step=%d block=%d name=%s x=%d w=%d scalar=%llu",
               step + 1, block, names[slot],
               rows * k - std::accumulate(a.scalar.begin(), a.scalar.end(), 0),
               n * k - std::accumulate(b.scalar.begin(), b.scalar.end(), 0),
               macs - pairs(a.scalar, b.scalar));
        for (int j = 0; j < 4; ++j)
            printf(" k%d=%llu", groups[j], macs - groups[j] * pairs(a.active[j], b.active[j]));
        putchar('\n');
    }
};

struct Masks {
    Buffer<uint32_t> flags{mt * strips}, x{256 * mt}, w{32 * nt};
    std::array<const int8_t*, 32> weight_ptr{};

    void encode(const int8_t* src, int height, int tile, uint32_t* dst) {
        int tiles = (height + tile - 1) / tile;
        metal::dispatch("zero_flags", MTLSizeMake(strips, tiles, 1), MTLSizeMake(128, 1, 1),
                        true, src, flags.data, nullptr, height, depth, tile);
        metal::dispatch("zero_pack", MTLSizeMake(tiles, 1, 1), MTLSizeMake(32, 1, 1),
                        true, flags.data, dst);
    }
    void project(int index, const int8_t* a, const float* xs, const int8_t* b, const float* ws,
                 uint16_t* out, const float* gate, int m = rows, int n = width, int32_t* raw = nullptr) {
        auto* xm = x.data + index * mt;
        auto* wm = w.data + (index % 32) * nt;
        if (index < 32 && b != weight_ptr[index]) {
            encode(b, n, 128, wm);
            weight_ptr[index] = b;
        }
        require(b == weight_ptr[index % 32], "Wrong weight mask");
        encode(a, m, 64, xm);
        metal::dispatch("zero_down", MTLSizeMake(n / 128, (m + 63) / 64, 1),
                        MTLSizeMake(128, 1, 1), true, a, xs, b, ws, out, gate,
                        xm, wm, m, n, raw, int(raw != nullptr));
    }
    unsigned long long skipped(int index) const {
        unsigned long long skipped = 0;
        for (int i = 0; i < mt; ++i) {
            int height = std::min(64, rows - 64 * i);
            for (int j = 0; j < nt; ++j) {
                uint32_t live = x.data[index * mt + i] & w.data[(index % 32) * nt + j];
                skipped += 1ull * (strips - __builtin_popcount(live)) * height * 128 * 512;
            }
        }
        return skipped;
    }
};

template<class T> std::unique_ptr<T>& workspace() {
    static std::unique_ptr<T> instance;
    return instance;
}

void replay(int block, const int8_t* x, const float* xs, const int8_t* w, const float* ws,
            uint16_t* dst, const float* gate) {
    Masks masks;
    Buffer<int8_t> test(rows * depth);
    Buffer<uint16_t> ref(rows * width), trial(rows * width);
    constexpr size_t bytes = rows * width * sizeof(uint16_t);
    // Use the real scales and residual, changing only the specified codes.
    // Weight masks are static and are paid for on the first live step.
    hipDeviceSynchronize();
    for (uint32_t clear : {0u, 1u, 7u, 63u, 4095u, 0x3ffffu, 0x1fffffu,
                           0x555555u, 0x777777u, 0x7f7f7fu, full}) {
        metal::dispatch("zero_pattern", MTLSizeMake(rows * depth / 16, 1, 1), MTLSizeMake(128, 1, 1),
                        false, x, test.data, clear);
        hipDeviceSynchronize();
        for (int r : {0, 4097, rows - 1})
            for (int c = 0; c < depth; ++c)
                require(test.data[r * depth + c] == ((clear >> (c / 512)) & 1 ? 0 : x[r * depth + c]),
                        "Incorrect controlled input");
        auto run = [&](bool skip) {
            auto* out = skip ? trial.data : ref.data;
            memcpy(out, dst, bytes);
            GpuTimer timer;
            timer.start();
            if (skip) masks.project(block, test.data, xs, w, ws, out, gate);
            else launch_gemm_i8_gate_resid(test.data, xs, w, ws, out, gate, rows, width, depth);
            return timer.stop_ms();
        };
        run(false);
        run(true);
        if (memcmp(ref.data, trial.data, bytes)) {
            auto bad = std::mismatch(ref.data, ref.data + rows * width, trial.data);
            fprintf(stderr, "block=%d clear=%06x index=%td dense=%04x skip=%04x\n",
                    block, clear, bad.first - ref.data, *bad.first, *bad.second);
            throw std::runtime_error("Incorrect zero warm-up");
        }
        for (int i = 0; i < 4; ++i) {
            bool reverse = (i == 1 || i == 2) != bool(block == 16);
            float a = run(reverse), b = run(!reverse);
            require(!memcmp(ref.data, trial.data, bytes), "Incorrect zero residual");
            printf("[zero-pair] block=%d clear=%06x order=%s dense=%.4f skip=%.4f macs=%llu bf16=%d\n",
                   block, clear, reverse ? "BA" : "AB", reverse ? b : a, reverse ? a : b,
                   masks.skipped(block), rows * width);
        }
    }
    ++replays;
}
} // namespace

void select(const char* mode) {
    if (!experiment.empty() || (strcmp(mode, "base") && strcmp(mode, "scan") &&
                                strcmp(mode, "skip") && strcmp(mode, "replay")))
        throw std::runtime_error("Expected one --zero-experiment base|scan|skip|replay");
    experiment = mode;
}

void observe(int block, int slot, const int8_t* x, const int8_t* w, int m) {
    require(m == rows && block * 4 + slot == calls % 128, "Wrong zero projection order");
    if (experiment == "scan") {
        auto& scan = workspace<Scan>();
        if (!scan) scan = std::make_unique<Scan>();
        scan->record(calls / 128, block, slot, x, w);
    }
    ++calls;
}

void down(int block, const int8_t* x, const float* xs, const int8_t* w, const float* ws,
          uint16_t* dst, const float* gate, int m) {
    int index = calls / 4;
    observe(block, 3, x, w, m);
    if (experiment == "skip") {
        auto& masks = workspace<Masks>();
        if (!masks) masks = std::make_unique<Masks>();
        masks->project(index, x, xs, w, ws, dst, gate);
    } else {
        if (experiment == "replay" && index / 32 == 1 && (block == 0 || block == 16 || block == 31))
            replay(block, x, xs, w, ws, dst, gate);
        launch_gemm_i8_gate_resid(x, xs, w, ws, dst, gate, rows, width, depth);
    }
}

void finish() {
    require(calls == 1024 && replays == (experiment == "replay" ? 3 : 0), "Incomplete zero experiment");
    auto& masks = workspace<Masks>();
    unsigned long long macs = 0;
    if (masks) {
        for (int i = 0; i < 256; ++i) macs += masks->skipped(i);
    }
    printf("[zero] mode=%s visits=%d down=%d macs=%llu\n", experiment.c_str(), calls,
           masks ? 256 : 0, macs);
    masks.reset();
    workspace<Scan>().reset();
}

int self_test() {
    require(metal_has_int8_matmul() && metal_enable_wide_down(), "Requires wide INT8 Metal tensor operations");
    constexpr int m = 207, n = 384;
    // Include an empty tile, a partial final tile, an empty prefix and
    // noncontiguous strips on both sides. The two alternating masks are disjoint.
    constexpr uint32_t am[] = {0, full, 0x555555, 0xfffff0};
    constexpr uint32_t bm[] = {full, 0xaaaaaa, 0x555555};
    Buffer<int8_t> x(m * depth), w(n * depth);
    Buffer<float> xs(m), ws(n), gate(n);
    Buffer<uint16_t> ref(m * n), dst(m * n);
    Buffer<int32_t> dots(m * n);
    auto fill = [](int8_t* data, int count, int tile, const uint32_t* mask, int factor) {
        for (int r = 0; r < count; ++r)
            for (int c = 0; c < depth; ++c)
                data[r * depth + c] = (mask[r / tile] >> (c / 512)) & 1 ?
                    ((r * 113 + c * factor) & 255) - 128 : 0;
    };
    fill(x.data, m, 64, am, 19);
    fill(w.data, n, 128, bm, 37);
    for (int i = 0; i < m; ++i) xs.data[i] = .0003f * (i + 1);
    for (int j = 0; j < n; ++j) {
        ws.data[j] = .0007f * (j + 1);
        gate.data[j] = (j % 17 - 8) * .125f;
    }
    for (int i = 0; i < m * n; ++i) ref.data[i] = dst.data[i] = 0x3e00 + (i % 256);
    Scan scan;
    auto a = scan.inspect(x.data, m, depth, 64);
    auto b = scan.inspect(w.data, n, depth, 128);
    Masks masks;
    masks.project(0, x.data, xs.data, w.data, ws.data, dst.data, gate.data, m, n, dots.data);
    launch_gemm_i8_gate_resid(x.data, xs.data, w.data, ws.data, ref.data, gate.data, m, n, depth);
    hipDeviceSynchronize();
    require(std::equal(am, am + 4, masks.x.data) && std::equal(bm, bm + 3, masks.w.data),
            "Wrong operand masks");
    for (int c = 0; c < depth; ++c) {
        int left = 0, right = 0;
        for (int i = 0; i < m; ++i) left += x.data[i * depth + c] != 0;
        for (int j = 0; j < n; ++j) right += w.data[j * depth + c] != 0;
        require(a.scalar[c] == left && b.scalar[c] == right, "Wrong scalar coverage");
        int xrows = 0, wrows = 0;
        for (int i = 0; i < 4; ++i) xrows += (am[i] >> (c / 512) & 1) * std::min(64, m - i * 64);
        for (auto mask : bm) wrows += (mask >> (c / 512) & 1) * 128;
        for (int i = 0; i < 4; ++i)
            require(a.active[i][c / groups[i]] == xrows && b.active[i][c / groups[i]] == wrows,
                    "Wrong tiled coverage");
    }
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            require(std::inner_product(x.data + i * depth, x.data + (i + 1) * depth,
                                       w.data + j * depth, 0) == dots.data[i * n + j],
                    "Wrong INT32 dot");
    require(!memcmp(ref.data, dst.data, m * n * sizeof(uint16_t)), "Wrong BF16 gate residual");
    // The production wide epilogue only runs at 4096 columns and >512
    // rows. Exercise its rounding on a larger set of nontrivial scales.
    constexpr int height = 536;
    Buffer<int8_t> wide_x(height * depth), wide_w(width * depth);
    Buffer<float> sx(height), sw(width), gates(width);
    Buffer<uint16_t> control(height * width), candidate(height * width);
    for (int i = 0; i < height * depth; ++i) wide_x.data[i] = (i * 31 + i / depth) % 127 - 63;
    for (int i = 0; i < width * depth; ++i) wide_w.data[i] = (i * 37 + i / depth) % 127 - 63;
    for (int i = 0; i < height; ++i) sx.data[i] = .000013f * (i + 1);
    for (int j = 0; j < width; ++j) {
        sw.data[j] = .0000053f * (j + 1);
        gates.data[j] = (j % 31 - 15) * .039f;
    }
    for (int i = 0; i < height * width; ++i) control.data[i] = candidate.data[i] = 0x3c00 + i % 2048;
    launch_gemm_i8_gate_resid(wide_x.data, sx.data, wide_w.data, sw.data, control.data, gates.data,
                              height, width, depth);
    masks.project(1, wide_x.data, sx.data, wide_w.data, sw.data, candidate.data, gates.data, height);
    hipDeviceSynchronize();
    require(!memcmp(control.data, candidate.data, height * width * sizeof(uint16_t)),
            "Incorrect wide BF16 residual");
    puts("PASS zero coverage, masks, CPU INT32 and BF16 residuals with 15- and 24-row tails");
    return 0;
}
} // namespace zero_bench
