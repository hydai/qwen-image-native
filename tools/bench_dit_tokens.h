#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace throughput::tokens {
constexpr int full = 114*76, cells = full/4, dim = 4096;
struct Plan {
    int groups = 4, edge = 0;
    unsigned mask = 0;
    bool adaptive = false, mlp = false;
    bool compensated = false;
    float detail = 1, update = 1;
    bool capture(int s) const { return compensated && !selected(s) && selected(s+1); }
    int source(int s) const {
        if (!compensated || !selected(s)) return -1;
        while (selected(s)) --s;
        return s;
    }
    bool selected(int s) const { return s >= 0 && s < 8 && (mask & (1u << s)); }
    bool active(int s, int b) const { return selected(s) && b >= edge && b < 32-edge; }
    int rows(int s, int b, bool gate) const {
        return active(s,b) && (gate || !mlp) ? groups*cells : full;
    }
};
inline Plan plan;

// Example: tokens-pair-4-56 keeps four blocks at each end at full size,
// and uses two representatives per 2x2 cell in steps five and six.
inline Plan parse(const std::string& name) {
    if (name.rfind("tokens-",0) != 0) return {};
    auto a = name.find('-',7);
    auto b = a == name.npos ? name.npos : name.find('-',a+1);
    if (b == name.npos || b+1 == name.size())
        throw std::runtime_error("Expected tokens-METHOD-EDGE-STEPS");
    auto kind = name.substr(7,a-7), edge = name.substr(a+1,b-a-1);
    Plan p;
    // Optional correction before the grouping method, e.g. tokens-detail-quad-4-456.
    if (kind == "detail" || kind == "half" || kind == "blend" || kind == "hold") {
        auto c = name.find('-',b+1);
        if (c == name.npos) throw std::runtime_error("Missing token correction schedule");
        p.compensated = true;
        p.detail = kind == "half" ? 0.5f : 1.f;
        p.update = kind == "blend" ? 0.5f : kind == "hold" ? 0.f : 1.f;
        kind = edge;
        edge = name.substr(b+1,c-b-1);
        b = c;
    }
    if (kind == "quad") p.groups = 1;
    else if (kind == "near" || kind == "mlpnear") p.groups = 3;
    else if (kind == "grid" || kind == "pair" || kind == "mlp") p.groups = 2;
    else if (kind != "id") throw std::runtime_error("Unknown token merge method");
    p.mlp = kind == "mlp" || kind == "mlpnear";
    if (p.compensated && (p.mlp || (p.update == 0 && p.groups != 1)))
        throw std::runtime_error("Expected spatial token groups, with quad only for hold");
    p.adaptive = p.mlp || kind == "near" || kind == "pair";
    if (edge != "0" && edge != "1" && edge != "4" && edge != "8" && edge != "12")
        throw std::runtime_error("Expected 0, 1, 4, 8 or 12 full blocks at each edge");
    p.edge = std::stoi(edge);
    char prev = '0';
    for (char digit : name.substr(b+1)) {
        if (digit <= prev || digit > '8') throw std::runtime_error("Expected increasing token steps 1-8");
        p.mask |= 1u << (digit-'1');
        prev = digit;
    }
    if (p.compensated && (p.selected(0) || p.selected(7)))
        throw std::runtime_error("Token correction requires full first and last steps");
    return p;
}

template<class T> struct Buffer {
    T* data;
    explicit Buffer(size_t count) { hipMalloc(&data,count*sizeof(T)); }
    ~Buffer() { hipFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Save the full-grid change only on the last full step before a compressed
// run. Never feed a compressed estimate back into this history.
struct History {
    Buffer<uint16_t> input{size_t(full)*dim};
    Buffer<float> delta{size_t(full)*dim};
    int started = -1, saved = -1, applied = -1;
};
inline std::unique_ptr<History> history;

inline void start_capture(int s, const uint16_t* x) {
    if (!history) history = std::make_unique<History>();
    if (!plan.capture(s) || history->started != history->saved || history->saved >= s)
        throw std::runtime_error("Invalid token capture start");
    metal::dispatch("cache_start",MTLSizeMake(full*dim,1,1),MTLSizeMake(256,1,1),false,
                    x,history->input.data);
    history->started = s;
}

inline void finish_capture(int s, const uint16_t* x) {
    if (!history || history->started != s || history->saved == s)
        throw std::runtime_error("Unmatched token capture");
    metal::dispatch("cache_save",MTLSizeMake(full*dim,1,1),MTLSizeMake(256,1,1),false,
                    x,history->input.data,history->delta.data);
    history->saved = s;
}

struct Scratch {
    using Members = std::array<uint32_t,4>;
    int n = plan.groups*cells;
    static_assert(sizeof(Members) == 4*sizeof(uint32_t));
    Buffer<Members> members{size_t(n)};
    // A raw address avoids picking std::bind via ADL on the std::array pointer.
    void* indices() { return members.data; }
    Buffer<uint32_t> owner{full};
    Buffer<uint16_t> initial{size_t(n)*dim}, compact{size_t(n)*dim};
    Buffer<float> cosine{size_t(n)*64}, sine{size_t(n)*64};

    // Inspect the last mapping of a selected step after the Euler barrier.
    // Repeating a member within its own group is valid for pairs/singletons.
    int check() const {
        std::array<int,full> seen{};
        int vertical = 0;
        for (int r = 0; r < n; ++r) {
            auto m = members.data[r];
            for (auto i : m) {
                if (i >= full || owner.data[i] != unsigned(r) ||
                    i/228 != m[0]/228 || (i%114)/2 != (m[0]%114)/2)
                    throw std::runtime_error("Invalid token partition");
                ++seen[i];
            }
            if (m[3]-m[0] == 114) ++vertical;
        }
        const int singles = plan.groups == 4 ? full : plan.groups == 3 ? 2*cells : 0;
        if (std::count(seen.begin(),seen.end(),4) != singles ||
            std::count(seen.begin(),seen.end(),2) != (plan.groups == 2 ? full : plan.groups == 3 ? 2*cells : 0) ||
            std::count(seen.begin(),seen.end(),1) != (plan.groups == 1 ? full : 0))
            throw std::runtime_error("Wrong token multiplicities");
        return vertical;
    }
};

inline std::unique_ptr<Scratch> buf;
inline int packs = 0, restores = 0, attention_rows = 0, gate_rows = 0;
inline int total_attention = 0, total_gate = 0;

inline void compress(const uint16_t* x, const float* cs, const float* sn) {
    if (!buf) buf = std::make_unique<Scratch>();
    auto& b = *buf;
    if (packs != restores) throw std::runtime_error("Nested token spans");
    ++packs;
    metal::dispatch("token_groups",MTLSizeMake(cells,1,1),MTLSizeMake(256,1,1),true,
                    x,b.indices(),plan.groups,int(plan.adaptive));
    metal::dispatch("token_pack",MTLSizeMake(b.n,1,1),MTLSizeMake(256,1,1),true,
                    x,b.indices(),b.owner.data,b.initial.data,b.compact.data,
                    cs,sn,b.cosine.data,b.sine.data,int(!plan.mlp));
}

inline void restore(uint16_t* x, int s = -1) {
    if (packs != restores+1) throw std::runtime_error("Unmatched token restore");
    ++restores;
    auto& b = *buf;
    if (plan.compensated) {
        if (!history || plan.source(s) < 0 || history->saved != plan.source(s) || history->applied >= s)
            throw std::runtime_error("Missing or stale full-grid token residual");
        metal::dispatch("token_compensate",MTLSizeMake(b.n*dim,1,1),MTLSizeMake(256,1,1),false,
                        x,b.indices(),b.initial.data,b.compact.data,history->delta.data,
                        plan.detail,plan.update);
        history->applied = s;
        return;
    }
    metal::dispatch("token_restore",MTLSizeMake(full*dim,1,1),MTLSizeMake(256,1,1),false,
                    x,b.indices(),b.owner.data,b.initial.data,b.compact.data);
}

inline void finish(int s, const float* velocity, size_t count, double ms) {
    const int span = plan.selected(s) ? 32-2*plan.edge : 0;
    const int expected = span ? (plan.mlp ? span : 1) : 0;
    const int saved = span*(full-plan.groups*cells);
    if (packs != expected || restores != expected || count != full*64 ||
        attention_rows != 32*full-(plan.mlp ? 0 : saved) || gate_rows != 32*full-saved)
        throw std::runtime_error("Incomplete token projection coverage");
    for (size_t j = 0; j < count; ++j)
        if (!std::isfinite(velocity[j])) throw std::runtime_error("Nonfinite token velocity");
    int vertical = span ? buf->check() : 0;
    printf("[tokens] step=%d span=%d packs=%d rows=%d qkv=%d mlp=%d vertical=%d ms=%.4f\n",
           s+1,span,packs,span ? buf->n : full,attention_rows,gate_rows,vertical,ms);
    if (plan.compensated) {
        const bool captured = history && history->saved == s;
        const bool applied = history && history->applied == s;
        if (captured != plan.capture(s) || applied != plan.selected(s))
            throw std::runtime_error("Incomplete token correction schedule");
        printf("[compensation] step=%d captured=%d source=%d detail=%.1f update=%.1f\n",
               s+1,int(captured),applied ? history->saved+1 : 0,plan.detail,plan.update);
    }
    total_attention += attention_rows;
    total_gate += gate_rows;
    packs = restores = attention_rows = gate_rows = 0;
    if (s == 7) {
        printf("[check] euler=8 image_blocks=256 qkv_rows=%d mlp_rows=%d\n",total_attention,total_gate);
        history.reset();
        buf.reset();
    }
    fflush(stdout);
}
} // namespace throughput::tokens
