#pragma once

// Only compiled into the macOS text-encoder load benchmark.
#include "safetensors.h"
#include <sys/resource.h>
#include <cerrno>
#include <chrono>

namespace te_load {
using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1024 * 1024;
constexpr size_t chunk = 8 * MiB;

struct Range {
    size_t offset, size;
};
struct Layer {
    int index;
    std::vector<Range> ranges;
};

// Keep the ends of disjoint ranges separate. Vision tensors, the LM head
// and holes in a different safetensors layout must not be read ahead.
inline Layer describe(const SafeTensorsFile& file, int index) {
    Layer layer{index, {}};
    auto prefix = "model.layers." + std::to_string(index) + ".";
    for (const char* key : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
        const auto& m = file.meta(prefix + key + ".weight");
        layer.ranges.push_back({file.data_base + m.offset_begin, m.nbytes()});
    }
    auto& ranges = layer.ranges;
    std::sort(ranges.begin(), ranges.end(), [](Range a, Range b) { return a.offset < b.offset; });
    std::vector<Range> merged;
    for (auto r : ranges) {
        if (!merged.empty() && merged.back().offset + merged.back().size == r.offset)
            merged.back().size += r.size;
        else
            merged.push_back(r);
    }
    layer.ranges = std::move(merged);
    return layer;
}

struct Plan {
    std::string mode;
    bool ahead = false, ordered = false, adaptive = false;
    std::vector<Layer> layers;
    size_t samples = 0, resident = 0, calls = 0, bytes = 0;
    double sample_ms = 0, advise_ms = 0;
    rusage before{};

    void select(const std::string& name) {
        if (name != "normal" && name != "ahead" && name != "ordered" &&
            name != "ordered-ahead" && name != "adaptive")
            throw std::runtime_error("Expected --te-experiment normal, ahead, ordered, ordered-ahead or adaptive");
        mode = name;
        adaptive = name == "adaptive";
        ahead = name == "ahead" || name == "ordered-ahead" || adaptive;
        ordered = name == "ordered" || name == "ordered-ahead";
    }

    // Sample the page containing the midpoint of each 4 MiB interval.
    // A full mincore scan of this checkpoint costs hundreds of milliseconds.
    void sample(const SafeTensorsFile& file, Range r) {
        const size_t page = getpagesize();
        for (size_t pos = 0; pos < r.size; pos += 4 * MiB) {
            size_t mid = r.offset + pos + std::min(r.size - pos, 4 * MiB) / 2;
            char flags = 0;
            if (mincore(static_cast<char*>(file.mapped) + mid / page * page, 1, &flags) != 0)
                throw std::runtime_error("TE residency sampling failed");
            resident += bool(flags & MINCORE_INCORE);
            ++samples;
        }
    }

    void advise(const SafeTensorsFile& file, size_t position) {
        if (!ahead || position >= layers.size() || layers[position].ranges.empty()) return;
        auto start = Clock::now();
        for (auto r : layers[position].ranges) {
            struct radvisory hint{off_t(r.offset), int(r.size)};
            if (fcntl(file.fd, F_RDADVISE, &hint) == -1)
                throw std::runtime_error(std::string("F_RDADVISE: ") + strerror(errno));
            ++calls;
            bytes += r.size;
        }
        advise_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    void prepare(const SafeTensorsFile& file, int count) {
        if (!layers.empty()) throw std::runtime_error("Expected one fresh TE load");
        for (int i = 0; i < count; ++i) layers.push_back(describe(file, i));
        if (ordered)
            std::sort(layers.begin(), layers.end(), [](const Layer& a, const Layer& b) {
                return a.ranges.front().offset < b.ranges.front().offset;
            });
        auto start = Clock::now();
        const auto& emb = file.meta("model.embed_tokens.weight");
        sample(file, {file.data_base + emb.offset_begin, emb.nbytes()});
        // Build the same bounded chunks for every mode. For the adaptive
        // arm keep a chunk only when at least one sampled page was absent.
        for (auto& layer : layers) {
            std::vector<Range> requests;
            for (auto range : layer.ranges) {
                for (size_t pos = 0; pos < range.size; pos += chunk) {
                    Range part{range.offset + pos, std::min(chunk, range.size - pos)};
                    size_t missing = samples - resident;
                    sample(file, part);
                    if (!adaptive || samples - resident > missing) requests.push_back(part);
                }
            }
            layer.ranges = std::move(requests);
        }
        sample_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        advise(file, 0);  // Overlap the first layer with the embedding copy.
    }

    int next(const SafeTensorsFile& file, int position) {
        advise(file, position + 1);
        return layers.at(position).index;
    }

    void begin() {
        if (getrusage(RUSAGE_SELF, &before) != 0) throw std::runtime_error("TE getrusage failed");
    }

    void report(double seconds) const {
        rusage after{};
        if (getrusage(RUSAGE_SELF, &after) != 0) throw std::runtime_error("TE getrusage failed");
        printf("[te-load] mode=%s seconds=%.6f resident=%zu samples=%zu sample_ms=%.3f "
               "calls=%zu bytes=%zu advise_ms=%.3f minflt=%ld majflt=%ld order=",
               mode.c_str(), seconds, resident, samples, sample_ms, calls, bytes, advise_ms,
               after.ru_minflt - before.ru_minflt, after.ru_majflt - before.ru_majflt);
        for (size_t j = 0; j < layers.size(); ++j) printf("%s%d", j ? "," : "", layers[j].index);
        puts("");
    }
};
inline Plan plan;
} // namespace te_load
