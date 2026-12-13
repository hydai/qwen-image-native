#include "bench_dit_strassen.h"
#include "metal/runtime.h"
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace strassen {
namespace {
constexpr int rows = 8664, channels = 12288, k = 4096;

template<class T> struct Buffer {
    T* const data;
    explicit Buffer(size_t elements) : data(elements ? static_cast<T*>(metal_alloc(elements * sizeof(T))) : nullptr) {}
    ~Buffer() { hipFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Side {
    int height;
    Buffer<int8_t> low;
    Buffer<int16_t> transpose, list;
    Buffer<uint32_t> counts;

    explicit Side(int h) : height(h), low(7 * h * (k / 2)), transpose(7 * h * (k / 2)),
                           list(7 * h * (k / 2)), counts(7 * h) {}
    void prepare(const int8_t* src, int rhs) {
        metal::dispatch("sk_prepare", MTLSizeMake(height, 7, 1), MTLSizeMake(256, 1, 1), true,
                        src, low.data, transpose.data, list.data, counts.data, height, rhs);
    }
    void stats(int block, char side) const {
        auto end = counts.data + 7 * height;
        printf("[carry] block=%d side=%c count=%u codes=%d max=%u\n", block, side,
               std::accumulate(counts.data, end, 0u), 5 * height * (k / 2),
               *std::max_element(counts.data, end));
    }
};

void dots(const int8_t* x, const int8_t* w, int32_t* out, int m, int n, int depth, int planes) {
    metal::dispatch("sk_dots", MTLSizeMake(n / 128, (m + 63) / 64, planes), MTLSizeMake(128, 1, 1),
                    true, x, w, out, m, n, depth);
}

struct Scratch {
    // Half dimensions in physical panel order. The largest index into P is
    // below 373M and even four unreduced 9-bit products fit in signed int32.
    int m, n;
    Side a, b;
    Buffer<int32_t> products;

    Scratch(int m, int n, bool materialize = true)
        : m(m), n(n), a(m), b(n), products(materialize ? 7 * m * n : 0) {
        if (m % 4 || n % 128) throw std::runtime_error("Unaligned Strassen planes");
    }
    void prepare(const int8_t* x, const int8_t* w) {
        a.prepare(x, 0);
        b.prepare(w, 1);
    }
    void multiply() {
        dots(a.low.data, b.low.data, products.data, m, n, k / 2, 7);
    }
    void repair_x() {
        metal::dispatch("sk_fix_x", MTLSizeMake(n / 4, m, 7), MTLSizeMake(32, 4, 1), false,
                        products.data, a.list.data, a.counts.data, b.transpose.data, m, n);
    }
    void repair_w() {
        metal::dispatch("sk_fix_w", MTLSizeMake((m + 127) / 128, n / 8, 7), MTLSizeMake(256, 1, 1),
                        true, products.data, b.list.data, b.counts.data, a.transpose.data, m, n);
    }
    void gate(const float* xs, const float* ws, uint16_t* dst) {
        metal::dispatch("sk_gate", MTLSizeMake(n, 2 * m, 1), MTLSizeMake(128, 1, 1), false,
                        products.data, xs, ws, dst, m, n);
    }
    void run(const int8_t* x, const float* xs, const int8_t* w, const float* ws, uint16_t* dst) {
        prepare(x, w);
        multiply();
        repair_x();
        repair_w();
        gate(xs, ws, dst);
    }
    // The local kernels consume prepared operands and write directly to BF16.
    // Only the untimed check binds a full dense reference and two counters.
    void local(int bm, bool repair, const float* xs, const float* ws, uint16_t* dst,
               const int32_t* dense = nullptr, uint32_t* counters = nullptr) const {
        const char* name = bm == 32 ? (repair ? "sk_local32" : "sk_partial32")
                                    : (repair ? "sk_local64" : "sk_partial64");
        metal::dispatch(name, MTLSizeMake(n / 128, (m + bm - 1) / bm, 1),
                        MTLSizeMake(bm * 4, 1, 1), true, a.low.data, b.low.data,
                        a.transpose.data, b.transpose.data, a.list.data, b.list.data,
                        a.counts.data, b.counts.data, xs, ws, dst, m, n,
                        int(dense != nullptr), dense, counters);
    }
    void check_local(int bm, const int32_t* dense, const float* xs, const float* ws,
                     const uint16_t* ref, uint16_t* dst) const {
        Buffer<uint32_t> counts(2);
        hipMemset(dst, 0xff, 2 * m * n * sizeof(uint16_t));
        counts.data[0] = counts.data[1] = 0;
        local(bm, true, xs, ws, dst, dense, counts.data);
        hipDeviceSynchronize();
        if (counts.data[0] != uint32_t(4 * m * n) || counts.data[1])
            throw std::runtime_error("Incorrect local INT32 coverage or values for tile " + std::to_string(bm));
        if (memcmp(dst, ref, 2 * m * n * sizeof(uint16_t)))
            throw std::runtime_error("Mismatched local BF16 gate for tile " + std::to_string(bm));
    }
    void check(const int32_t* dense) const {
        Buffer<uint32_t> errors(1);
        *errors.data = 0;
        metal::dispatch("sk_check", MTLSizeMake(2 * n, 2 * m, 1), MTLSizeMake(128, 1, 1), false,
                        products.data, dense, errors.data, m, n);
        hipDeviceSynchronize();
        if (*errors.data) throw std::runtime_error("Mismatched INT32 dots " + std::to_string(*errors.data));
    }
};

template<class F> float measure(F run) {
    GpuTimer t;
    t.start();
    run();
    return t.stop_ms();
}

// Time paired launches without extra fences inside a gate. Then break down
// the same work with per-stage waits. Only the first timings are comparable
// with the fused gate. The dense INT32 reference has a separate store.
void replay(Scratch& s, int block, const int8_t* x, const float* xs,
            const int8_t* w, const float* ws, uint16_t* dst) {
    Buffer<uint16_t> ref(rows * channels), discard(rows * channels);
    Buffer<int32_t> dense(rows * channels * 2);
    auto base = [&] { metal_paired_gate(x, xs, w, ws, ref.data, rows); };
    auto trial = [&] { s.run(x, xs, w, ws, dst); };
    auto raw = [&] { dots(x, w, dense.data, rows, channels * 2, k, 1); };
    auto verify = [&] {
        s.check(dense.data);
        if (memcmp(ref.data, dst, rows * channels * sizeof(uint16_t)))
            throw std::runtime_error("Mismatched BF16 gate");
    };
    // Cost of the seven products and recombination alone, with no internal
    // fence. The uncorrected output is never read or fed to the sampler.
    auto partial = [&] {
        s.multiply();
        s.gate(xs, ws, discard.data);
    };
    base();
    raw();
    s.prepare(x, w);
    partial();
    trial();
    verify();
    s.a.stats(block, 'x');
    s.b.stats(block, 'w');
    for (int i = 0; i < 4; ++i) {
        bool reverse = i == 1 || i == 2;
        float a, b;
        if (reverse) {
            b = measure(trial);
            a = measure(base);
        } else {
            a = measure(base);
            b = measure(trial);
        }
        verify();
        printf("[pair] block=%d order=%s fused_ms=%.4f strassen_ms=%.4f int32=%d bf16=%d\n",
               block, reverse ? "BA" : "AB", a, b, 2 * rows * channels, rows * channels);
        float d = 0, subtotal = 0;
        if (!reverse) {
            d = measure(raw);
            subtotal = measure(partial);
        }
        float prep = measure([&] { s.prepare(x, w); });
        float seven = measure([&] { s.multiply(); });
        float fx = measure([&] { s.repair_x(); });
        float fw = measure([&] { s.repair_w(); });
        float gate = measure([&] { s.gate(xs, ws, dst); });
        if (reverse) d = measure(raw);
        verify();
        if (reverse) subtotal = measure(partial);
        printf("[stage] block=%d dense_ms=%.4f prepare_ms=%.4f seven_ms=%.4f fix_x_ms=%.4f "
               "fix_w_ms=%.4f gate_ms=%.4f partial_ms=%.4f\n", block, d, prep, seven, fx, fw, gate, subtotal);
    }
}

// All four exact paths see the same image input and take each position
// once. Timed partials use prepared bytes without carries and never escape.
void replay_local(Scratch& s, int block, const int8_t* x, const float* xs,
                  const int8_t* w, const float* ws, uint16_t* dst) {
    constexpr size_t bytes = rows * channels * sizeof(uint16_t);
    Buffer<int32_t> dense(rows * channels * 2);
    Buffer<uint16_t> ref(rows * channels), low_ref(rows * channels);
    metal_paired_gate(x, xs, w, ws, ref.data, rows);
    dots(x, w, dense.data, rows, channels * 2, k, 1);
    s.prepare(x, w);
    s.multiply();
    s.gate(xs, ws, low_ref.data);
    for (int bm : {32, 64})
        s.check_local(bm, dense.data, xs, ws, ref.data, dst);
    printf("[local-check] block=%d tiles=32,64 int32=%d bf16=%d\n",
           block, 2 * rows * channels, rows * channels);

    auto run = [&](int arm, bool partial) {
        hipMemset(dst, 0xff, bytes);
        float ms = measure([&] {
            if (arm == 0) {
                metal_paired_gate(x, xs, w, ws, dst, rows);
            } else if (arm == 1) {
                if (partial) {
                    s.multiply();
                    s.gate(xs, ws, dst);
                } else {
                    s.run(x, xs, w, ws, dst);
                }
            } else {
                if (!partial) s.prepare(x, w);
                s.local(arm == 2 ? 32 : 64, !partial, xs, ws, dst);
            }
        });
        if (memcmp(dst, partial ? low_ref.data : ref.data, bytes))
            throw std::runtime_error("Local replay mismatch for arm " + std::to_string(arm));
        if (!partial && arm == 1) s.check(dense.data);
        return ms;
    };
    for (int i = 1; i <= 3; ++i) run(i, true);
    for (int i = 0; i <= 3; ++i) run(i, false);
    for (int i = 0; i < 3; ++i) {
        float ms[4];
        for (int j = 0; j < 3; ++j) {
            int arm = 1 + (i + j) % 3;
            ms[arm] = run(arm, true);
        }
        printf("[local-low] block=%d round=%d planes=%.4f local32=%.4f local64=%.4f\n",
               block, i, ms[1], ms[2], ms[3]);
    }
    for (const char* order : {"0132", "1203", "2310", "3021"}) {
        float ms[4];
        for (int j = 0; j < 4; ++j) {
            int arm = order[j] - '0';
            ms[arm] = run(arm, false);
        }
        printf("[local-gate] block=%d order=%s fused=%.4f planes=%.4f local32=%.4f local64=%.4f\n",
               block, order, ms[0], ms[1], ms[2], ms[3]);
    }
    // Advance the sampler with a checked local output.
    run(3, false);
}

int calls = 0, replaced = 0;
std::unique_ptr<Scratch>& scratch() {
    static std::unique_ptr<Scratch> state;
    return state;
}
} // namespace

void select(const char* mode) {
    if (!experiment.empty() || (strcmp(mode, "base") && strcmp(mode, "full") && strcmp(mode, "replay") &&
        strcmp(mode, "local32") && strcmp(mode, "local64") && strcmp(mode, "local-replay")))
        throw std::runtime_error("Expected a single --strassen-experiment base|full|replay|local32|local64|local-replay");
    experiment = mode;
}

void project(int block, const int8_t* x, const float* xs, const int8_t* w, const float* ws,
             uint16_t* dst, int count) {
    if (count != rows || block != calls % 32) throw std::runtime_error("Unexpected image gate");
    int step = calls++ / 32;
    bool sample = step == 1 && (block == 0 || block == 16 || block == 31);
    bool local = experiment == "local32" || experiment == "local64";
    if (local || experiment == "full" || ((experiment == "replay" || experiment == "local-replay") && sample)) {
        auto& s = scratch();
        if (!s) s = std::make_unique<Scratch>(rows / 2, channels, !local);
        if (local) {
            s->prepare(x, w);
            s->local(experiment == "local32" ? 32 : 64, true, xs, ws, dst);
        } else if (experiment == "local-replay") {
            replay_local(*s, block, x, xs, w, ws, dst);
        } else if (experiment == "replay") {
            replay(*s, block, x, xs, w, ws, dst);
        } else {
            s->run(x, xs, w, ws, dst);
        }
        ++replaced;
    } else {
        metal_paired_gate(x, xs, w, ws, dst, rows);
    }
}

void finish() {
    scratch().reset();
    bool sampled = experiment == "replay" || experiment == "local-replay";
    if (calls != 256 || replaced != (experiment == "base" ? 0 : sampled ? 3 : 256))
        throw std::runtime_error("Incomplete Strassen run");
    printf("[strassen] mode=%s image_gates=%d replaced=%d\n", experiment.c_str(), calls, replaced);
}

int self_test() {
    if (!metal_has_dit_fused()) throw std::runtime_error("Metal INT8 tensor kernels required");
    // Half-plane tails in both matmul and repair. Force simultaneous +/- carries,
    // including completely full lists, then mix in arbitrary INT8 codes.
    constexpr int m = 136, n = 256;
    Scratch s(m / 2, n / 2);
    Buffer<int8_t> x(m * k), w(n * k);
    Buffer<int32_t> dense(m * n);
    uint32_t state = 1;
    auto fill = [&](int8_t* ptr, int count) {
        for (int i = 0; i < count * k; ++i) {
            state = state * 1664525u + 1013904223u;
            int r = (i / k) % (count / 2);
            ptr[i] = r == 0 ? -128 : r == 1 ? 127 : r == 2 ? 0 : int(state >> 24) - 128;
        }
    };
    fill(x.data, m);
    fill(w.data, n);
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < n; ++c)
            dense.data[r * n + c] = std::inner_product(x.data + r * k, x.data + (r + 1) * k,
                                                     w.data + c * k, 0);
    s.prepare(x.data, w.data);
    s.multiply();
    s.repair_x();
    s.repair_w();
    s.check(dense.data);
    Buffer<float> xs(m), ws(n);
    Buffer<uint16_t> ref(m * n / 2), test(m * n / 2);
    for (int i = 0; i < m; ++i) xs.data[i] = (i + 1) * 1.e-5f;
    for (int i = 0; i < n; ++i) ws.data[i] = (i + 1) * 2.e-6f;
    s.gate(xs.data, ws.data, ref.data);
    for (int bm : {32, 64})
        s.check_local(bm, dense.data, xs.data, ws.data, ref.data, test.data);
    puts("PASS Strassen INT32 CPU reference (136 x 256 x 4096)");
    puts("PASS local32 and local64 INT32 coverage and BF16 paired gates");
    return 0;
}
} // namespace strassen
