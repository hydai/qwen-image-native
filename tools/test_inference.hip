#include "../src/kernels.h"
#include "../src/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Exercise the default W8A8 path and NHWC convolution on non-tile-aligned
// shapes with CPU references. All GPU calls use the production launchers.
template <class T> static T* upload(const std::vector<T>& v) {
    T* p;
    HIP_CHECK(hipMalloc(&p, v.size() * sizeof(T)));
    HIP_CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

static void check(float actual, float expected, float tolerance) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        fprintf(stderr, "Expected %.8f, got %.8f (tolerance %.8f)\n", expected, actual, tolerance);
        exit(1);
    }
}

static void test_text_projection() {
    constexpr int M = 65, N = 256, K = 4096;
    std::vector<int8_t> weights(N * K);
    std::vector<float> activations(M * K), scales(N), initial(M * N, 0.25f);
    for (int i = 0; i < M * K; ++i)
        activations[i] = float(int((i * 13u + i / 5) % 251) - 125) / 128;
    for (int i = 0; i < N * K; ++i)
        weights[i] = int((i * 3u + i / 11) % 29) - 14;
    for (int n = 0; n < N; ++n)
        scales[n] = (1 + n % 8) / 64.f;
    auto x = upload(activations);
    auto w = pack_and_upload_i8_tiles(weights.data(), N, K);
    auto ws = upload(scales);
    auto out = upload(initial);
    int8_t* q;
    float* xs;
    HIP_CHECK(hipMalloc(&q, M * K));
    HIP_CHECK(hipMalloc(&xs, M * sizeof(float)));
    launch_te_convrot_q8_f32(x, q, xs, M, K, false);
    launch_gemm_i8_f32(q, xs, w, ws, out, M, N, K, true);
    std::vector<float> received(M * N);
    HIP_CHECK(hipMemcpy(received.data(), out, received.size() * sizeof(float), hipMemcpyDeviceToHost));

    // Gate and up occupy consecutive halves of the weight matrix. Exercise
    // both halves across tile boundaries and the single-row final tile.
    uint16_t* gate_up;
    HIP_CHECK(hipMalloc(&gate_up, M * (N / 2) * sizeof(uint16_t)));
    launch_gemm_i8_swiglu(q, xs, w, ws, gate_up, M, N / 2, K);
    std::vector<uint16_t> gated(M * (N / 2));
    HIP_CHECK(hipMemcpy(gated.data(), gate_up, gated.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    std::vector<int8_t> quantized(M * K);
    std::vector<float> row_scales(M);
    HIP_CHECK(hipMemcpy(quantized.data(), q, quantized.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(row_scales.data(), xs, M * sizeof(float), hipMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        auto row = activations.data() + m * K;
        for (int stride = 1; stride <= 64; stride *= 4) {
            for (int base = 0; base < K; base += 4 * stride) {
                for (int i = 0; i < stride; ++i) {
                    float* a = row + base + i;
                    float v[4] = {a[0], a[stride], a[2 * stride], a[3 * stride]};
                    float sum = v[0] + v[1] + v[2] + v[3];
                    for (int j = 0; j < 4; ++j)
                        a[j * stride] = (sum - 2 * v[3 - j]) * 0.5f;
                }
            }
        }
        float scale = 0;
        for (int k = 0; k < K; ++k)
            scale = std::max(scale, std::abs(row[k]));
        scale /= 127;
        check(row_scales[m], scale, 1e-7f);
        // Division near a half-integer can round to either adjacent INT8
        // value. Check the quantizer and the integer dot product separately.
        for (int k = 0; k < K; ++k)
            check(quantized[m * K + k], row[k] / scale, 0.50003f);
        float gates[N / 2];
        for (int n = 0; n < N; ++n) {
            int sum = 0;
            for (int k = 0; k < K; ++k)
                sum += int(quantized[m * K + k]) * weights[n * K + k];
            float v = sum * (row_scales[m] * scales[n]);
            check(received[m * N + n], initial[m * N + n] + v, 5e-4f);
            if (n < N / 2) {
                gates[n] = v / (1.f + std::exp(-v));
            } else {
                int i = n - N / 2;
                float expected = gates[i] * v;
                check(host_bf16_to_f32(gated[m * (N / 2) + i]), expected, std::abs(expected) / 256.f + 1e-6f);
            }
        }
    }
    hipFree(x);
    hipFree(w);
    hipFree(ws);
    hipFree(out);
    hipFree(gate_up);
    hipFree(q);
    hipFree(xs);
    puts("PASS W8A8 projections with ConvRot, residual and SwiGLU");
}

static void test_upsampling_conv() {
    constexpr int H = 3, W = 5, C = 144, OH = 2 * H, OW = 2 * W;
    std::vector<uint16_t> pixels(H * W * C), weights(9 * C * C);
    std::vector<float> bias(C);
    // One nonzero channel and tap per output. Each tap sees all image
    // borders, and each input-channel tile participates in the comparison.
    for (int i = 0; i < H * W * C; ++i)
        pixels[i] = host_f32_to_bf16((int(i % 71) - 35) / 16.f);
    for (int n = 0; n < C; ++n) {
        int c = (n * 17) % C, tap = n % 9;
        weights[((c / 48 * 9 + tap) * 144 + n) * 48 + c % 48] = host_f32_to_bf16(-0.5f);
        bias[n] = float(n % 5) / 8;
    }
    auto x = upload(pixels);
    auto w = upload(weights);
    auto b = upload(bias);
    uint16_t* out;
    HIP_CHECK(hipMalloc(&out, OH * OW * C * sizeof(uint16_t)));
    launch_vae_conv3x3_144(x, w, b, nullptr, out, H, W, C, C, true, false);
    std::vector<uint16_t> actual(OH * OW * C);
    HIP_CHECK(hipMemcpy(actual.data(), out, actual.size() * 2, hipMemcpyDeviceToHost));
    for (int y = 0; y < OH; ++y)
        for (int col = 0; col < OW; ++col)
            for (int n = 0; n < C; ++n) {
                int tap = n % 9, sy = y + tap / 3 - 1, sx = col + tap % 3 - 1;
                float expected = bias[n];
                if (sy >= 0 && sy < OH && sx >= 0 && sx < OW)
                    expected -= 0.5f * host_bf16_to_f32(pixels[(sy / 2 * W + sx / 2) * C + (n * 17) % C]);
                check(host_bf16_to_f32(actual[(y * OW + col) * C + n]), expected, 0);
            }
    hipFree(x);
    hipFree(w);
    hipFree(b);
    hipFree(out);
    puts("PASS VAE upsampling convolution at odd dimensions and image borders");
}

#ifdef QWEN_METAL
// The MLP uses one scale across 48 H256 segments. Cover the scale floor,
// a maximum in the last segment and values on both sides of zero.
static void test_mlp_row_quant() {
    if (!metal_has_mlp_row_quant()) return;
    constexpr int rows = 5, width = 12288;
    std::vector<uint16_t> input(rows * width);
    for (int c = 0; c < width; ++c) {
        input[width + c] = host_f32_to_bf16(c == width - 1 ? -1000.f : 0.f);
        input[2 * width + c] = host_f32_to_bf16(c % 2 ? 1e-18f : -1e-18f);
        input[3 * width + c] = host_f32_to_bf16((c * 13 % 81 - 40) / 32.f);
        input[4 * width + c] = host_f32_to_bf16(c % 256 == 255 ? float(c / 256 - 24) : 0.f);
    }
    auto x = upload(input);
    int8_t *expected, *actual;
    float *expected_scales, *actual_scales;
    hipMalloc(&expected, input.size());
    hipMalloc(&actual, input.size());
    hipMalloc(&expected_scales, rows * sizeof(float));
    hipMalloc(&actual_scales, rows * sizeof(float));
    launch_convrot256_quant_i8_bf16(x, expected, expected_scales, rows, width);
    metal_quantize_mlp_row(x, actual, actual_scales, rows);
    hipDeviceSynchronize();
    if (memcmp(expected, actual, input.size()) || memcmp(expected_scales, actual_scales, rows * sizeof(float))) {
        fprintf(stderr, "MLP row quantization differs from the generic BF16 quantizer.\n");
        exit(1);
    }
    check(actual_scales[0], 1e-12f, 0.f);
    check(actual_scales[2], 1e-12f, 0.f);
    hipFree(x); hipFree(expected); hipFree(actual); hipFree(expected_scales); hipFree(actual_scales);
    puts("PASS image MLP row quantization including scale floor and outliers");
}

// Ten token tiles exercise a full group of eight, a shorter group, and a one-row tail.
static void test_wide_down() {
    if (!metal_enable_wide_down()) return;
    constexpr int M = 577, N = 4096, K = 12288;
    std::vector<int8_t> x(M * K), w(N * K);
    for (int m = 0; m < M; ++m)
        x[m * K + m % 64] = 1 + m % 7;
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < 64; ++k)
            w[n * K + k] = (n * 3 + k * 5) % 29 - 14;
    auto dx = upload(x);
    auto dw = pack_and_upload_i8_tiles(w.data(), N, K);
    auto xs = upload(std::vector<float>(M, 0.125f));
    auto ws = upload(std::vector<float>(N, 0.25f));
    auto gate = upload(std::vector<float>(N, 0.5f));
    std::vector<uint16_t> output(M * N, host_f32_to_bf16(0.25f));
    auto dst = upload(output);
    launch_gemm_i8_gate_resid(dx, xs, dw, ws, dst, gate, M, N, K);
    HIP_CHECK(hipMemcpy(output.data(), dst, output.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int dot = (1 + m % 7) * w[n * K + m % 64];
            float expected = host_bf16_to_f32(host_f32_to_bf16(0.25f + dot / 64.f));
            check(host_bf16_to_f32(output[m * N + n]), expected, 0);
        }
    }
    hipFree(dx); hipFree(dw); hipFree(xs); hipFree(ws); hipFree(gate); hipFree(dst);
    puts("PASS wide MLP down projection including the final partial tile group");
}

// A single VAE head spans 1152 channels. The final three queries exercise
// both a partial matrix tile and a second query stripe.
static void test_vae_attention(MetalVAEAttention mode, int tokens) {
    constexpr int channels = 1152;
    std::vector<uint16_t> q(tokens * channels), k(q.size()), v(q.size());
    for (int i = 0; i < tokens; ++i) {
        q[i * channels] = host_f32_to_bf16(float(i % 9 - 4));
        q[(i + 1) * channels - 1] = host_f32_to_bf16(float(i % 5 - 2));
        k[i * channels] = host_f32_to_bf16(float(i % 13 - 6));
        k[(i + 1) * channels - 1] = host_f32_to_bf16(float(i % 7 - 3));
        for (int c = 0; c < channels; ++c)
            v[i * channels + c] = host_f32_to_bf16((i % 13 - 6) / 8.f + ((i + c) % 11 - 5) / 16.f);
    }
    auto dq = upload(q), dk = upload(k), dv = upload(v), out = upload(q);
    if (mode == MetalVAEAttention::Tiled) {
        uint16_t* scratch;
        HIP_CHECK(hipMalloc(&scratch, std::min(tokens, metal_vae_attention_rows) * tokens * sizeof(uint16_t)));
        metal_vae_tiled_attention(dq, dk, dv, scratch, out, tokens, channels);
        HIP_CHECK(hipDeviceSynchronize());
        hipFree(scratch);
    } else if (!metal_try_sdpa(dq, dk, dv, out, tokens, tokens, 1, true, channels)) {
        fprintf(stderr, "Failed to encode VAE graph attention.\n");
        exit(1);
    }
    std::vector<uint16_t> actual(q.size());
    HIP_CHECK(hipMemcpy(actual.data(), out, actual.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    std::vector<float> weights(tokens);
    for (int i = 0; i < tokens; ++i) {
        float sum = 0;
        for (int j = 0; j < tokens; ++j) {
            int dot = (i % 9 - 4) * (j % 13 - 6) + (i % 5 - 2) * (j % 7 - 3);
            weights[j] = std::exp(dot / std::sqrt(float(channels)));
            sum += weights[j];
        }
        for (int c : {0, 31, 63, 64, 127, 511, channels - 1}) {
            float expected = 0;
            for (int j = 0; j < tokens; ++j)
                expected += weights[j] * host_bf16_to_f32(v[j * channels + c]);
            check(host_bf16_to_f32(actual[i * channels + c]), expected / sum, 0.002f);
        }
    }
    hipFree(dq); hipFree(dk); hipFree(dv); hipFree(out);
    printf("PASS %s VAE attention with %d tokens\n", mode == MetalVAEAttention::Tiled ? "tiled" : "graph", tokens);
}

// Compare raw OIHW weights, NHWC image layout, zero padding, nearest 2x,
// bias and residual against an FP32 cross-correlation on a non-square image.
static void test_graph_conv(bool up) {
    if (!metal_has_bf16_graph()) return;
    constexpr int H = 3, W = 5, CI = 32, CO = 16;
    const int scale = up ? 2 : 1, oh = H * scale, ow = W * scale;
    std::vector<uint16_t> x(H * W * CI), w(CO * CI * 9), resid(oh * ow * CO);
    std::vector<float> bias(CO);
    for (size_t i = 0; i < x.size(); ++i) x[i] = host_f32_to_bf16((int(i % 89) - 42) / 32.f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = host_f32_to_bf16((int((i / 7 + i % 11) % 19) - 9) / 32.f);
    for (size_t i = 0; i < resid.size(); ++i) resid[i] = host_f32_to_bf16(int(i % 13) / 16.f);
    for (int n = 0; n < CO; ++n) bias[n] = (n - 3) / 16.f;
    auto dx = upload(x), dw = upload(w), dr = upload(resid), out = upload(resid);
    auto db = upload(bias);
    MetalVAEConvolutions conv;
    conv.run(dx, dw, db, up ? nullptr : dr, out, H, W, CI, CO, up);
    std::vector<uint16_t> actual(resid.size());
    hipMemcpy(actual.data(), out, 2 * actual.size(), hipMemcpyDeviceToHost);
    for (int i = 0; i < oh * ow * CO; ++i) {
        const int y = i / (ow * CO), col = (i / CO) % ow, n = i % CO;
        float sum = bias[n] + (up ? 0.f : host_bf16_to_f32(resid[i]));
        for (int tap = 0; tap < 9; ++tap) {
            int sy = y + tap / 3 - 1, sx = col + tap % 3 - 1;
            if (sy < 0 || sy >= oh || sx < 0 || sx >= ow) continue;
            for (int c = 0; c < CI; ++c)
                sum += host_bf16_to_f32(x[((sy / scale) * W + sx / scale) * CI + c]) *
                       host_bf16_to_f32(w[(n * CI + c) * 9 + tap]);
        }
        check(host_bf16_to_f32(actual[i]), host_bf16_to_f32(host_f32_to_bf16(sum)), 0.f);
    }
    hipFree(dx); hipFree(dw); hipFree(dr); hipFree(out); hipFree(db);
    puts(up ? "PASS graph upsampling convolution" : "PASS graph residual convolution");
}
#endif

#ifdef QWEN_METAL
// Snapshot both paths on identical synthetic inputs. M=520 leaves a tail
// on a 32-row tile, and M=4104 crosses the dense dispatch stripe.
static std::vector<unsigned char> trial_snapshot() {
    std::vector<unsigned char> bytes;
    auto capture = [&](void* src, size_t count) {
        size_t start = bytes.size();
        bytes.resize(start + count);
        hipMemcpy(bytes.data() + start, src, count, hipMemcpyDeviceToHost);
    };
    auto bf = [](size_t n, unsigned seed) {
        std::vector<uint16_t> result(n);
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            float v = std::ldexp(float(int(seed >> 24) - 128), -int((seed >> 15) & 15));
            result[i] = host_f32_to_bf16(v);
        }
        return upload(result);
    };
    constexpr int m = 520;
    for (int k : {4096, 12288}) {
        auto x = bf(m * k, 516);
        // Check the scale floor and the final element of the last segment.
        hipMemset(x, 0, k * 2);
        x[m * k - 1] = host_f32_to_bf16(-20000.f);
        int8_t* q;
        float* scales;
        hipMalloc(&q, m * k);
        hipMalloc(&scales, m * sizeof(float));
        launch_convrot256_quant_i8_bf16(x, q, scales, m, k);
        capture(q, m * k);
        capture(scales, m * sizeof(float));
        if (k == 4096) {
            std::vector<float> w(k);
            for (int i = 0; i < k; ++i) w[i] = (i % 127 - 63) / 80.f;
            auto mod = upload(w);
            launch_adaln_convrot256_quant_i8(x, mod, q, scales, m, 1e-6f);
            capture(q, m * k);
            capture(scales, m * sizeof(float));
            hipFree(mod);
        }
        hipFree(q); hipFree(scales); hipFree(x);
    }
    // Bias, residual, packed convolution weights and zero padding.
    constexpr int c = 144;
    auto pixels = bf(m * c, 1), kernels = bf(9 * c * c, 2);
    auto bias = upload(std::vector<float>(c, 0.125f));
    auto residual = bf(m * c, 3);
    uint16_t* output;
    hipMalloc(&output, m * c * 2);
    launch_vae_conv3x3_144(pixels, kernels, bias, residual, output, 13, 40, c, c, false, true);
    capture(output, m * c * 2);
    hipFree(pixels); hipFree(kernels); hipFree(bias); hipFree(residual); hipFree(output);
    for (bool transpose : {false, true}) {
        constexpr int rows = 4104, k = 88, n = 72;
        auto x = bf(rows * k, 100), w = bf(n * k, 101);
        hipMalloc(&output, rows * n * 2);
        launch_gemm_bf16(x, w, nullptr, nullptr, output, rows, n, k, 0.125f, transpose, false, false);
        capture(output, rows * n * 2);
        hipFree(x); hipFree(w); hipFree(output);
    }
    // Cover both horizontal borders in one tile, an interior tile, a
    // single-row image, and the unaligned-width and missing-bias fallbacks.
    auto head_w = bf(9 * 4 * 144, 5);
    auto head_b = upload(std::vector<float>{0.f, -0.125f, 1.25f, -2.f});
    for (int width : {32, 48, 96, 1824}) {
        int h = width == 32 ? 1 : 5;
        auto input = bf(h * width * 144, width);
        hipMalloc(&output, h * width * 4 * 2);
        for (int with_bias : {0, 1}) {
            launch_vae_head_conv3x3_144to4(input, head_w, with_bias ? head_b : nullptr, output, h, width);
            capture(output, h * width * 4 * 2);
        }
        hipFree(input);
        hipFree(output);
    }
    hipFree(head_w);
    hipFree(head_b);
    // Exercise direct concatenation and the large-copy path.
    constexpr int bytes_per_part = 4096 * 4096;
    std::vector<int8_t> qkv(bytes_per_part * 2);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = int(i % 251) - 125;
    auto weights = pack_and_upload_i8_cat_n({{qkv.data() + bytes_per_part, 4096}, {qkv.data(), 4096}}, 4096);
    capture(weights, qkv.size());
    hipFree(weights);
    return bytes;
}

// Compare all projected channels after BF16 rounding, including K/V cache
// offsets and the final partial group of 64-row tiles.
static void test_dit_fused() {
    if (std::strcmp(metal_device_name(), "Apple M5 Max") || !metal_has_int8_matmul()) return;
    if (!metal_has_dit_fused()) {
        fprintf(stderr, "Fused DiT pipelines unavailable on M5 Max.\n");
        exit(1);
    }
    constexpr int dim = 4096, n = 12288, m = 577;
    constexpr float eps = 1e-6f;
    unsigned seed = 42;
    auto codes = [&](size_t count) {
        std::vector<int8_t> v(count);
        for (auto& x : v) {
            seed = seed * 1664525u + 1013904223u;
            x = int(seed >> 24) - 128;
        }
        return v;
    };
    auto scales = [](int count, float factor) {
        std::vector<float> v(count);
        for (int i = 0; i < count; ++i) v[i] = factor * (1 + i % 73);
        return upload(v);
    };
    auto x = upload(codes(m * dim));
    auto xs = scales(m, 0.000073f), ws = scales(2 * n, 0.000031f);
    auto qn = scales(128, 0.015f), kn = scales(128, 0.019f);
    auto cs = scales(m * 64, 0.012f), sn = scales(m * 64, -0.009f);
    // Treat the first half of the ordinary gate/up matrix as a QKV matrix too.
    auto gate = codes(n * dim), up = codes(n * dim);
    auto plain = pack_and_upload_i8_cat_n({{gate.data(), n}, {up.data(), n}}, dim);
    auto pairs = metal_upload_gate_pairs(gate.data(), up.data());
    for (int rows : {1, 62, 157, 512, m}) {
        int prefix = rows == m ? 157 : 0, keys = rows + prefix;
        auto snapshot = [&](bool fused) {
            auto buffer = [](int count) { return upload(std::vector<uint16_t>(count, 0x5a5a)); };
            auto q = buffer(rows * dim), k = buffer(keys * dim), v = buffer(keys * dim);
            auto out = buffer(rows * n);
            if (fused) {
                metal_fused_qkv(x, xs, plain, ws, q, k, v, qn, kn, cs, sn, rows, keys, eps);
                metal_paired_gate(x, xs, pairs, ws, out, rows);
            } else {
                launch_gemm_i8_split_qkv(x, xs, plain, ws, q, k, v, rows, dim, dim, keys, prefix);
                launch_rms_rope_qk_dit(q, k, qn, kn, cs, sn, rows, 32, eps, keys, prefix);
                launch_gemm_i8_swiglu(x, xs, plain, ws, out, rows, n, dim);
            }
            hipDeviceSynchronize();
            std::vector<uint16_t> result(q, q + rows * dim);
            for (auto kv : {k, v}) {
                for (int h = 0; h < 32; ++h)
                    for (int i = 0; i < prefix * 128; ++i)
                        if (kv[h * keys * 128 + i] != 0x5a5a) {
                            fprintf(stderr, "DiT projection overwrote prefix cache.\n");
                            exit(1);
                        }
                result.insert(result.end(), kv, kv + keys * dim);
            }
            result.insert(result.end(), out, out + rows * n);
            hipFree(q); hipFree(k); hipFree(v); hipFree(out);
            return result;
        };
        auto ref = snapshot(false), actual = snapshot(true);
        if (ref != actual) {
            auto pos = std::mismatch(ref.begin(), ref.end(), actual.begin());
            fprintf(stderr, "Fused DiT differs at BF16 element %td for %d rows.\n", pos.first - ref.begin(), rows);
            exit(1);
        }
    }
    hipFree(x); hipFree(xs); hipFree(ws); hipFree(qn); hipFree(kn);
    hipFree(cs); hipFree(sn); hipFree(plain); hipFree(pairs);
    puts("PASS fused DiT QKV, prefix cache and paired gate/up against original kernels");
}

static void test_latency_trial() {
    if (std::strcmp(metal_device_name(), "Apple M5 Max") || !metal_has_int8_matmul()) return;
    auto baseline = trial_snapshot();
    if (!metal_enable_latency_trial()) {
        fprintf(stderr, "Latency trial kernels unavailable on M5 Max.\n");
        exit(1);
    }
    if (!metal_has_vae_head32()) {
        fprintf(stderr, "Latency trial decoder head unavailable on M5 Max.\n");
        exit(1);
    }
    auto trial = trial_snapshot();
    if (baseline != trial) {
        auto pos = std::mismatch(baseline.begin(), baseline.end(), trial.begin(), trial.end());
        fprintf(stderr, "Latency trial differs at byte %td.\n", pos.first - baseline.begin());
        exit(1);
    }
    puts("PASS latency trial H256, VAE and weight uploads against original Metal kernels");
}
#endif

static void test_text_gelu() {
    std::vector<float> values{-80, -16, -10, -1, 0, 1, 10, 16, 65.5f};
    std::vector<uint16_t> bits;
    for (float v : values)
        bits.push_back(host_f32_to_bf16(v));
    auto buffer = upload(bits);
    launch_dit_gelu(buffer, bits.size());
    HIP_CHECK(hipMemcpy(bits.data(), buffer, bits.size() * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < values.size(); ++i) {
        float v = values[i];
        float ref = 0.5f * v * (1 + std::tanh(0.79788456f * (v + 0.044715f * v * v * v)));
        check(host_bf16_to_f32(bits[i]), host_bf16_to_f32(host_f32_to_bf16(ref)), 1e-6f);
    }
    hipFree(buffer);
    puts("PASS text GELU including checkpoint activation outliers");
}

int main() {
#ifdef QWEN_METAL
    for (int tokens : {1, 259}) {
        if (metal_has_bf16_graph()) test_vae_attention(MetalVAEAttention::SDPA, tokens);
        if (metal_has_int8_matmul()) test_vae_attention(MetalVAEAttention::Tiled, tokens);
    }
    test_graph_conv(false);
    test_graph_conv(true);
#endif
    test_text_gelu();
    test_text_projection();
    test_upsampling_conv();
#ifdef QWEN_METAL
    test_mlp_row_quant();
    test_wide_down();
    test_latency_trial();
    test_dit_fused();
#endif
}
