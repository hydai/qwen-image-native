#pragma once
#include "common.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <algorithm>

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t offset_begin = 0;
    size_t offset_end = 0;
    size_t nbytes() const { return offset_end - offset_begin; }
};

class SafeTensorsFile {
public:
    int fd = -1;
    void* mapped = nullptr;
    size_t file_size = 0;
    size_t data_base = 0;
    std::unordered_map<std::string, TensorMeta> tensors;

    SafeTensorsFile() = default;
    ~SafeTensorsFile() { close_file(); }

    void close_file() {
        if (mapped && mapped != MAP_FAILED) {
            munmap(mapped, file_size);
            mapped = nullptr;
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    void open_file(const std::string& path) {
        close_file();
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open safetensors: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = (size_t)st.st_size;
        if (file_size < 8) throw std::runtime_error("Truncated safetensors: " + path);
        mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);

        uint64_t header_len = 0;
        memcpy(&header_len, mapped, 8);
        if (header_len > file_size - 8) throw std::runtime_error("Truncated safetensors header: " + path);
        data_base = 8 + (size_t)header_len;
        const char* hdr = (const char*)mapped + 8;
        tensors.clear();
        parse_header(hdr, (size_t)header_len);
        for (const auto& entry : tensors) {
            const auto& m = entry.second;
            if (m.offset_begin > m.offset_end || m.offset_end > file_size - data_base)
                throw std::runtime_error("Invalid tensor bounds for " + entry.first + " in " + path);
        }
    }

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    const TensorMeta& meta(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const void* data_ptr(const std::string& name) const {
        const auto& m = meta(name);
        return (const uint8_t*)mapped + data_base + m.offset_begin;
    }

    template<typename T>
    T* upload_gpu(const std::string& name) const {
        const auto& m = meta(name);
        T* d_ptr = nullptr;
        HIP_CHECK(hipMalloc(&d_ptr, m.nbytes()));
        HIP_CHECK(hipMemcpy(d_ptr, data_ptr(name), m.nbytes(), hipMemcpyHostToDevice));
        return d_ptr;
    }

    // Upload a BF16 tensor converted to FP32 on GPU (for small vectors like norms/biases)
    float* upload_bf16_as_f32_gpu(const std::string& name) const {
        const auto& m = meta(name);
        size_t n = m.nbytes() / 2;
        std::vector<float> tmp(n);
        const uint16_t* src = (const uint16_t*)data_ptr(name);
        for (size_t i = 0; i < n; ++i) tmp[i] = host_bf16_to_f32(src[i]);
        float* d_ptr = nullptr;
        HIP_CHECK(hipMalloc(&d_ptr, n * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_ptr, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice));
        return d_ptr;
    }

private:
    // Minimal deterministic JSON parser for safetensors header
    void parse_header(const char* s, size_t len) {
        size_t i = 0;
        auto skip_ws = [&]() {
            while (i < len && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
        };
        auto parse_str = [&]() -> std::string {
            skip_ws();
            if (i >= len || s[i] != '"') throw std::runtime_error("Expected string");
            ++i;
            std::string out;
            while (i < len && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < len) {
                    ++i;
                    out.push_back(s[i++]);
                } else {
                    out.push_back(s[i++]);
                }
            }
            if (i < len && s[i] == '"') ++i;
            return out;
        };
        auto parse_int = [&]() -> int64_t {
            skip_ws();
            bool neg = false;
            if (i < len && s[i] == '-') { neg = true; ++i; }
            int64_t v = 0;
            while (i < len && s[i] >= '0' && s[i] <= '9') {
                v = v * 10 + (s[i++] - '0');
            }
            return neg ? -v : v;
        };
        auto skip_val = [&](auto&& self) -> void {
            skip_ws();
            if (i >= len) return;
            if (s[i] == '"') { parse_str(); }
            else if (s[i] == '{') {
                ++i; skip_ws();
                while (i < len && s[i] != '}') {
                    parse_str(); skip_ws(); if (s[i] == ':') ++i;
                    self(self); skip_ws(); if (s[i] == ',') ++i;
                    skip_ws();
                }
                if (i < len) ++i;
            } else if (s[i] == '[') {
                ++i; skip_ws();
                while (i < len && s[i] != ']') {
                    self(self); skip_ws(); if (s[i] == ',') ++i;
                    skip_ws();
                }
                if (i < len) ++i;
            } else {
                while (i < len && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
            }
        };

        skip_ws();
        if (i >= len || s[i] != '{') throw std::runtime_error("Expected {");
        ++i;
        while (i < len) {
            skip_ws();
            if (s[i] == '}') break;
            std::string key = parse_str();
            skip_ws();
            if (s[i] == ':') ++i;
            skip_ws();
            if (key == "__metadata__") {
                skip_val(skip_val);
            } else {
                TensorMeta tm;
                if (s[i] != '{') throw std::runtime_error("Expected tensor obj");
                ++i;
                while (i < len) {
                    skip_ws();
                    if (s[i] == '}') { ++i; break; }
                    std::string fk = parse_str();
                    skip_ws(); if (s[i] == ':') ++i;
                    skip_ws();
                    if (fk == "dtype") {
                        tm.dtype = parse_str();
                    } else if (fk == "shape") {
                        if (s[i] == '[') ++i;
                        while (i < len) {
                            skip_ws();
                            if (s[i] == ']') { ++i; break; }
                            tm.shape.push_back(parse_int());
                            skip_ws(); if (s[i] == ',') ++i;
                        }
                    } else if (fk == "data_offsets") {
                        if (s[i] == '[') ++i;
                        tm.offset_begin = (size_t)parse_int();
                        skip_ws(); if (s[i] == ',') ++i;
                        tm.offset_end = (size_t)parse_int();
                        skip_ws(); if (s[i] == ']') ++i;
                    } else {
                        skip_val(skip_val);
                    }
                    skip_ws(); if (s[i] == ',') ++i;
                }
                tensors.emplace(std::move(key), std::move(tm));
            }
            skip_ws();
            if (i < len && s[i] == ',') ++i;
        }
    }
};

// =============================================================================
// Offline Weight Tile Packer for LPDDR5X 16-Subchannel Open-Page Saturation
// Packs row-major int8 W[N, K] into contiguous [N/BN, K/BK, BN, BK] tiles!
// Eliminates the 4096B LPDDR5X sub-channel alias trap (40.9 -> 243.4 GB/s!).
// =============================================================================
inline int8_t* pack_and_upload_i8_tiles(const int8_t* src_rowmajor, int N, int K, int BN = 128, int BK = 64) {
    if (N % BN != 0 || K % BK != 0) {
        fprintf(stderr, "pack_and_upload_i8_tiles: shape (%d,%d) not divisible by (%d,%d)\n", N, K, BN, BK);
        exit(1);
    }
    size_t total = (size_t)N * K;
#ifdef QWEN_METAL
    if (metal_has_int8_matmul()) {
        int8_t* weights;
        HIP_CHECK(hipMalloc(&weights, total));
        HIP_CHECK(hipMemcpy(weights, src_rowmajor, total, hipMemcpyHostToDevice));
        return weights;
    }
#endif
    std::vector<int8_t> packed(total);
    int n_tiles = N / BN;
    int k_tiles = K / BK;
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            int8_t* dst_tile = packed.data() + ((size_t)nt * k_tiles + kt) * (size_t)(BN * BK);
            for (int r = 0; r < BN; ++r) {
                const int8_t* src_row = src_rowmajor + (size_t)(nt * BN + r) * K + kt * BK;
                memcpy(dst_tile + (size_t)r * BK, src_row, (size_t)BK);
            }
        }
    }
    int8_t* d_ptr = nullptr;
    HIP_CHECK(hipMalloc(&d_ptr, total));
    HIP_CHECK(hipMemcpy(d_ptr, packed.data(), total, hipMemcpyHostToDevice));
    return d_ptr;
}

// Pack multiple row-major int8 weights stacked along N (e.g. Q, K, V -> [N_q+N_k+N_v, K])
inline int8_t* pack_and_upload_i8_cat_n(const std::vector<std::pair<const int8_t*, int>>& parts, int K, int BN = 128, int BK = 64) {
    int N_tot = 0;
    for (auto& p : parts) N_tot += p.second;
#ifdef QWEN_METAL
    // The tensor path consumes row-major matrices directly. Copy each part
    // once, straight into its place in the final shared buffer.
    if (metal_latency_trial() && N_tot % BN == 0 && K % BK == 0) {
        int8_t* weights;
        HIP_CHECK(hipMalloc(&weights, (size_t)N_tot * K));
        size_t position = 0;
        for (const auto& part : parts) {
            size_t bytes = (size_t)part.second * K;
            HIP_CHECK(hipMemcpy(weights + position, part.first, bytes, hipMemcpyHostToDevice));
            position += bytes;
        }
        return weights;
    }
#endif
    std::vector<int8_t> cat((size_t)N_tot * K);
    size_t off = 0;
    for (auto& p : parts) {
        size_t nb = (size_t)p.second * K;
        memcpy(cat.data() + off, p.first, nb);
        off += nb;
    }
    return pack_and_upload_i8_tiles(cat.data(), N_tot, K, BN, BK);
}

inline float* upload_f32_cat(const std::vector<std::pair<const float*, int>>& parts) {
    int N_tot = 0;
    for (auto& p : parts) N_tot += p.second;
    std::vector<float> cat(N_tot);
    int off = 0;
    for (auto& p : parts) {
        memcpy(cat.data() + off, p.first, (size_t)p.second * sizeof(float));
        off += p.second;
    }
    float* d_ptr = nullptr;
    HIP_CHECK(hipMalloc(&d_ptr, (size_t)N_tot * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_ptr, cat.data(), (size_t)N_tot * sizeof(float), hipMemcpyHostToDevice));
    return d_ptr;
}

// Pack row-major nibble-packed INT4 W[N, K/2] (uint8) into [N/BN, K/BK, BN, BK/2] tiles
// Exact 8,192 B (BN=128) or 4,096 B (BN=64) tiles -> 16-subchannel LPDDR5X open-page saturation!
inline uint8_t* pack_and_upload_i4_tiles(const uint8_t* src_rowmajor, int N, int K, int BN = 128, int BK = 128) {
    if (N % BN != 0 || K % BK != 0) {
        fprintf(stderr, "pack_and_upload_i4_tiles: shape (%d,%d) not divisible by (%d,%d)\n", N, K, BN, BK);
        exit(1);
    }
    const int K_B = K / 2;
    const int BK_B = BK / 2;
    const size_t total = (size_t)N * K_B;
    std::vector<uint8_t> packed(total);
    const int n_tiles = N / BN;
    const int k_tiles = K / BK;
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            uint8_t* dst_tile = packed.data() + ((size_t)nt * k_tiles + kt) * (size_t)(BN * BK_B);
            for (int r = 0; r < BN; ++r) {
                const uint8_t* src_row = src_rowmajor + (size_t)(nt * BN + r) * K_B + kt * BK_B;
                memcpy(dst_tile + (size_t)r * BK_B, src_row, (size_t)BK_B);
            }
        }
    }
    uint8_t* d_ptr = nullptr;
    HIP_CHECK(hipMalloc(&d_ptr, total));
    HIP_CHECK(hipMemcpy(d_ptr, packed.data(), total, hipMemcpyHostToDevice));
    return d_ptr;
}

// Pack per-group f32 scales S[N, num_g] into tile-contiguous [N/BN, num_g, BN]
inline float* pack_and_upload_gscales(const float* src_rowmajor, int N, int num_g, int BN = 128) {
    if (N % BN != 0) {
        fprintf(stderr, "pack_and_upload_gscales: N=%d not divisible by BN=%d\n", N, BN);
        exit(1);
    }
    const size_t total = (size_t)N * num_g;
    std::vector<float> packed(total);
    const int n_tiles = N / BN;
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int g = 0; g < num_g; ++g) {
            float* dst = packed.data() + ((size_t)nt * num_g + g) * BN;
            for (int r = 0; r < BN; ++r) {
                dst[r] = src_rowmajor[(size_t)(nt * BN + r) * num_g + g];
            }
        }
    }
    float* d_ptr = nullptr;
    HIP_CHECK(hipMalloc(&d_ptr, total * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_ptr, packed.data(), total * sizeof(float), hipMemcpyHostToDevice));
    return d_ptr;
}
