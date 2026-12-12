#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace throughput::temporal {
constexpr int rows = 8664, dim = 4096, blocks = 32;
struct Plan {
    bool probe = false, high = false;
    int count = 0;
    unsigned mask = 0;
    bool active() const { return probe || count; }
    bool target(int s) const { return s >= 0 && s < 8 && (mask & (1u << s)); }
    bool save(int s) const { return probe || target(s+1) || target(s+2); }
    bool score(int s) const { return probe ? s > 0 : target(s+1); }
};
inline Plan plan;

// A target needs two consecutive fresh steps directly before it. No scores
// from the target or future trajectory participate in the decision.
inline Plan parse(const std::string& name) {
    if (name.rfind("temporal-",0)) return {};
    if (name == "temporal-probe") return {true};
    auto a = name.find('-',9);
    auto b = a == name.npos ? name.npos : name.find('-',a+1);
    if (b == name.npos || b+1 == name.size())
        throw std::runtime_error("Expected temporal-{low,high}-COUNT-STEPS");
    auto order = name.substr(9,a-9), count = name.substr(a+1,b-a-1);
    if ((order != "low" && order != "high") ||
        (count != "4" && count != "8" && count != "16" && count != "32"))
        throw std::runtime_error("Expected low or high drift and 4, 8, 16 or 32 blocks");
    Plan p{false, order == "high", std::stoi(count)};
    int prior = 0;
    for (char c : name.substr(b+1)) {
        if (c-'0' < prior+3 || c > '8')
            throw std::runtime_error("Temporal attention requires two fresh steps before every target");
        prior = c-'0';
        p.mask |= 1u << (prior-1);
    }
    return p;
}

template<class T> using Ptr = std::unique_ptr<T,decltype(&hipFree)>;
struct Snapshot {
    Ptr<int8_t> codes{static_cast<int8_t*>(metal_alloc(rows*dim)),hipFree};
    Ptr<float> scales{static_cast<float*>(metal_alloc(rows*sizeof(float))),hipFree};
    Ptr<float> errors{static_cast<float*>(metal_alloc(2*rows*sizeof(float))),hipFree};
    int step = -1;
};

inline std::array<std::unique_ptr<Snapshot>,blocks> history;
inline int reused = 0, total = 0, saved = 0, done = 0;
inline unsigned selected = 0, applied = 0;

inline const Snapshot* lookup(int s, int b) {
    if (!plan.target(s) || !(selected & (1u << b))) return nullptr;
    if (!history[b] || history[b]->step != s-1 || (applied & (1u << b)))
        throw std::runtime_error("Missing or stale attention snapshot");
    applied |= 1u << b;
    ++reused;
    return history[b].get();
}

inline void capture(int s, int b, const int8_t* x, const float* scale) {
    if (!plan.save(s)) return;
    if (b != saved++) throw std::runtime_error("Unexpected attention snapshot order");
    if (!history[b]) history[b] = std::make_unique<Snapshot>();
    auto& h = *history[b];
    int compare = plan.score(s);
    if (compare && h.step != s-1) throw std::runtime_error("Nonadjacent drift comparison");

    // The diagnostic independently checks one row of every block on the CPU.
    const int r = (s*977 + b*271) % rows;
    double diff = 0, norm = 0;
    if (plan.probe && compare) {
        hipDeviceSynchronize();
        for (int j = r*dim; j < (r+1)*dim; ++j) {
            double y = double(x[j])*scale[r], d = y - double(h.codes.get()[j])*h.scales.get()[r];
            diff += d*d;
            norm += y*y;
        }
    }
    metal::dispatch("temporal_save",MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),true,
                    x,scale,h.codes.get(),h.scales.get(),h.errors.get(),compare);
    if (plan.probe) {
        hipDeviceSynchronize();
        if (std::memcmp(x+r*dim,h.codes.get()+r*dim,dim) || scale[r] != h.scales.get()[r])
            throw std::runtime_error("Attention snapshot mismatch");
        if (compare) {
            const auto* pair = h.errors.get()+2*r;
            double error = std::max(std::abs(diff-pair[0]),std::abs(norm-pair[1]))/norm;
            if (!(error < 1e-5)) throw std::runtime_error("Incorrect attention drift");
            printf("[drift-check] step=%d block=%d row=%d error=%.9g\n",s+1,b,r,error);
        }
    }
    h.step = s;
}

// The step timer has already synchronized Metal. Read only the reductions,
// leaving the full INT8 codes and FP32 scales in their original GPU buffers.
inline void finish(int s, const float* v, size_t n) {
    if (s != done++ || n != 554496 || applied != selected ||
        reused != (plan.target(s) ? plan.count : 0) || saved != (plan.save(s) ? blocks : 0))
        throw std::runtime_error("Incomplete temporal attention pass");
    for (size_t j = 0; j < n; ++j)
        if (!std::isfinite(v[j])) throw std::runtime_error("Nonfinite temporal velocity");
    printf("[temporal] step=%d saved=%d reused=%d mask=%08x\n",s+1,saved,reused,applied);
    total += reused;
    selected = applied = 0;
    reused = saved = 0;
    if (plan.score(s)) {
        std::array<std::pair<double,int>,blocks> rank;
        for (int b = 0; b < blocks; ++b) {
            const float* data = history[b]->errors.get();
            double diff = 0, norm = 0;
            for (int r = 0; r < rows; ++r) {
                diff += data[2*r];
                norm += data[2*r+1];
            }
            double rel = std::sqrt(diff/norm);
            if (!(norm > 0 && std::isfinite(norm) && std::isfinite(rel)))
                throw std::runtime_error("Invalid attention drift");
            printf("[drift] step=%d block=%d rel=%.17g\n",s+1,b,rel);
            rank[b] = {plan.high ? -rel : rel,b};
        }
        std::sort(rank.begin(),rank.end());
        for (int j = 0; j < plan.count; ++j) selected |= 1u << rank[j].second;
    }
    if (s == 7) {
        printf("[check] euler=8 qkv_sdpa=%d reused=%d output_mlp=256\n",256-total,total);
        for (auto& h : history) h.reset();
    }
    fflush(stdout);
}
} // namespace throughput::temporal
