#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace throughput::skip {
constexpr int rows = 8664, dim = 4096, samples = rows*8, depth = 32;
enum class Policy { Off, Probe, Low, High, Relative, Center, Inner, Tail };
struct Plan {
    Policy policy = Policy::Off;
    int width = 0;
    unsigned mask = 0;
    bool hit(int s) const { return s >= 0 && s < 8 && (mask & (1u << s)); }
    bool probe() const { return policy == Policy::Probe; }
    bool tail() const { return policy == Policy::Tail; }
    bool measure(int s) const { return probe() || (!tail() && (hit(s+1) || hit(s+2))); }
    bool store(int s, int i) const {
        if (!hit(s+1)) return false;
        return tail() ? (i == depth-width || i == depth) : (i <= depth-width || i >= width);
    }
    int stores(int s) const {
        return hit(s+1) ? (tail() ? 2 : std::min(depth+1,2*(depth-width+1))) : 0;
    }
    int blocks(int s) const { return hit(s) ? depth-width : depth; }
};
inline Plan plan;

// The ranking at the end of step s describes two fresh steps s-1 and s.
// Only the following step can use it. Step names in the CLI are one-based.
inline Plan parse(const std::string& name) {
    if (name.rfind("skip-",0)) return {};
    auto a = name.find('-',5);
    if (a == name.npos) throw std::runtime_error("Expected skip-POLICY-WIDTH[-STEPS]");
    auto b = name.find('-',a+1);
    auto kind = name.substr(5,a-5), width = name.substr(a+1,b-a-1);
    if (width != "4" && width != "8" && width != "16" && width != "24")
        throw std::runtime_error("Expected skip width 4, 8, 16 or 24");
    Plan p{Policy::Off,std::stoi(width)};
    if (kind == "probe" && b == name.npos) return {Policy::Probe,p.width};
    if (kind == "low") p.policy = Policy::Low;
    else if (kind == "high") p.policy = Policy::High;
    else if (kind == "relative") p.policy = Policy::Relative;
    else if (kind == "center") p.policy = Policy::Center;
    else if (kind == "inner") p.policy = Policy::Inner;
    else if (kind == "tail") p.policy = Policy::Tail;
    else throw std::runtime_error("Expected skip policy low, high, relative, center, inner, tail or probe");
    if (b == name.npos || b+1 == name.size()) throw std::runtime_error("Missing skip steps");
    int prior = 0;
    for (char c : name.substr(b+1)) {
        if (c-'0' < prior+(p.tail() ? 2 : 3) || c > '8')
            throw std::runtime_error("Expected fresh steps before each skipped span");
        prior = c-'0';
        p.mask |= 1u << (prior-1);
    }
    return p;
}

struct Buffer {
    uint16_t* data;
    explicit Buffer(int n) { hipMalloc(&data,size_t(n)*sizeof(uint16_t)); }
    ~Buffer() { hipFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct State {
    std::array<std::unique_ptr<Buffer>,2> trace;
    std::array<std::unique_ptr<Buffer>,depth+1> full;
    int selected = -1, source = -1, previous = -1, done = 0;
    int captured = 0, stored = 0, skipped = 0, total = 0;

    bool boundary(int s, int i, uint16_t* x) {
        if (plan.hit(s)) {
            if (source != s-1 || selected < 0 || selected+plan.width > depth)
                throw std::runtime_error("Missing previous-step block span");
            if (i < selected || i >= selected+plan.width) return false;
            if (i != selected+skipped || !full[selected] || !full[selected+plan.width])
                throw std::runtime_error("Incorrect block skip order or missing endpoints");
            ++skipped;
            if (i == selected)
                metal::dispatch("skip_apply",MTLSizeMake(rows*dim,1,1),MTLSizeMake(256,1,1),false,
                                x,full[i]->data,full[i+plan.width]->data);
            return true;
        }
        // The fixed suffix needs only two endpoints. Keep the same full
        // capture budget for the center and ranked selection controls.
        if (plan.store(s,i)) {
            if (!full[i]) full[i] = std::make_unique<Buffer>(rows*dim);
            metal::dispatch("cache_start",MTLSizeMake(rows*dim,1,1),MTLSizeMake(256,1,1),false,
                            x,full[i]->data);
            ++stored;
        }
        if (!plan.measure(s)) return false;
        if (i != captured++) throw std::runtime_error("Misordered DiT boundary");
        auto& t = trace[s%2];
        if (!t) t = std::make_unique<Buffer>((depth+1)*samples);
        auto* dst = t->data + i*samples;
        metal::dispatch("skip_sample",MTLSizeMake(samples,1,1),MTLSizeMake(256,1,1),false,x,dst);
        if (plan.probe()) {
            hipDeviceSynchronize();
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < 8; ++j)
                    if (dst[r*8+j] != x[r*dim+j*512+(73*r+37*j)%512])
                        throw std::runtime_error("Invalid DiT boundary sample");
        }
        return false;
    }

    // After GPU completion, evaluate every contiguous window of the given
    // length. Normalize by the output state or by the residual itself.
    int rank(int s) const {
        if (previous != s-1) throw std::runtime_error("Missing adjacent DiT samples");
        int best = -1;
        double score = 0;
        for (int i = 0; i <= depth-plan.width; ++i) {
            const auto* now = trace[s%2]->data+i*samples;
            const auto* old = trace[1-s%2]->data+i*samples;
            double diff = 0, norm = 0, change = 0;
            for (int j = 0; j < samples; ++j) {
                int end = plan.width*samples+j;
                double y = host_bf16_to_f32(now[end]);
                double r = y - host_bf16_to_f32(now[j]);
                double d = r - (double(host_bf16_to_f32(old[end])) - host_bf16_to_f32(old[j]));
                diff += d*d;
                norm += y*y;
                change += r*r;
            }
            if (!(norm > 0 && change > 0 && std::isfinite(diff+norm+change)))
                throw std::runtime_error("Invalid DiT span energy");
            double state = std::sqrt(diff/norm), residual = std::sqrt(diff/change);
            printf("[span] step=%d start=%d state=%.17g residual=%.17g\n",s+1,i,state,residual);
            if (plan.policy == Policy::Inner && (!i || i+plan.width == depth)) continue;
            double value = plan.policy == Policy::Relative ? residual : state;
            if (plan.policy == Policy::High) value = -value;
            if (best < 0 || value < score) {
                best = i;
                score = value;
            }
        }
        return plan.policy == Policy::Center ? (depth-plan.width)/2 : best;
    }

    void finish(int s, const float* v, size_t n) {
        if (done++ != s || n != 554496 || captured != (plan.measure(s) ? depth+1 : 0) ||
            stored != plan.stores(s) || skipped != depth-plan.blocks(s))
            throw std::runtime_error("Incomplete block skip coverage");
        for (size_t j = 0; j < n; ++j)
            if (!std::isfinite(v[j])) throw std::runtime_error("Nonfinite skip velocity");
        printf("[skip] step=%d boundaries=%d blocks=%d start=%d source=%d\n",
               s+1,captured,depth-skipped,selected,source+1);
        total += depth-skipped;
        selected = source = -1;
        if ((plan.probe() && s > 0) || plan.hit(s+1)) {
            int winner = plan.tail() ? depth-plan.width : rank(s);
            if (plan.hit(s+1)) {
                selected = winner;
                source = s;
            }
        }
        if (captured) previous = s;
        captured = stored = skipped = 0;
        if (s == 7) {
            printf("[check] euler=8 image_blocks=%d reused_blocks=%d\n",total,256-total);
            for (auto& h : full) h.reset();
            for (auto& t : trace) t.reset();
        }
        fflush(stdout);
    }
};
inline State state;
} // namespace throughput::skip
