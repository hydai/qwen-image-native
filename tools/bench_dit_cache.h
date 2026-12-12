#pragma once

#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace throughput::cache {
// One generation per benchmark process. Step numbers in names and logs are
// one-based. Every schedule still executes all eight Euler updates.
enum class Kind { Off, Probe, Hold, Linear, Corrected, Residual };
struct Plan {
    Kind kind = Kind::Off;
    int edges = 0;
    unsigned mask = 0;
    bool hit(int s) const { return s >= 0 && s < 8 && (mask & (1u << s)); }
    int blocks(int s) const { return hit(s) ? 2*edges : 32; }
    int index(int s, int ordinal) const {
        return hit(s) && ordinal >= edges ? 32 - 2*edges + ordinal : ordinal;
    }
};

inline Plan parse(const std::string& name) {
    if (name.rfind("cache-",0)) return {};
    if (name == "cache-probe") return {Kind::Probe};
    Plan p;
    auto dash = name.find('-',6);
    auto mode = name.substr(6,dash-6);
    if (mode == "v") p.kind = Kind::Hold;
    else if (mode == "x") p.kind = Kind::Linear;
    else if (mode == "c") p.kind = Kind::Corrected;
    else if (mode == "r1" || mode == "r4" || mode == "r8" || mode == "r12") {
        p.kind = Kind::Residual;
        p.edges = std::stoi(mode.substr(1));
    } else throw std::runtime_error("Expected cache-probe or cache-{v,x,c,r1,r4,r8,r12}-STEPS");
    if (dash == std::string::npos || dash+1 == name.size())
        throw std::runtime_error("Specify one or more cache steps");
    char prior = p.kind == Kind::Linear ? '2' : '1';
    for (char c : name.substr(dash+1)) {
        if (c <= prior || c > '8')
            throw std::runtime_error("Cache steps must increase from 2 to 8 (3 to 8 for extrapolation)");
        p.mask |= 1u << (c-'1');
        prior = c;
    }
    if (p.kind == Kind::Corrected && p.hit(7))
        throw std::runtime_error("A corrected cache span requires a later refresh");
    return p;
}
inline Plan plan;

struct State {
    int last = -1, done = 0, computed = 0;
    float latest_sigma = 0, earlier_sigma = 0;
    double moment = 0;
    std::vector<float> latest, earlier;
    std::unique_ptr<uint16_t,decltype(&hipFree)> start{nullptr,hipFree};
    std::unique_ptr<float,decltype(&hipFree)> residual{nullptr,hipFree};
    int saved = -1, applied = -1;

    // Cache the change across the middle span in FP32. Preserve the current
    // input to the span and run the front and back blocks at current sigma.
    bool boundary(int s, int block, uint16_t* x) {
        const int edge = plan.edges;
        if (!edge) return false;
        constexpr int n = 8664*4096;
        auto launch = [&](const char* name, auto... args) {
            metal::dispatch(name,MTLSizeMake(n,1,1),MTLSizeMake(256,1,1),false,x,args...);
        };
        if (plan.hit(s)) {
            if (block == edge) {
                if (saved < 0 || saved != last || applied == s)
                    throw std::runtime_error("Missing or stale DiT residual");
                launch("cache_apply",residual.get());
                applied = s;
            }
            return block >= edge && block < 32-edge;
        }
        if (plan.hit(s+1)) {
            if (block == edge) {
                if (!start) {
                    start.reset(static_cast<uint16_t*>(metal_alloc(n*sizeof(uint16_t))));
                    residual.reset(static_cast<float*>(metal_alloc(n*sizeof(float))));
                }
                launch("cache_start",start.get());
            }
            if (block == 32-edge) {
                launch("cache_save",start.get(),residual.get());
                saved = s;
            }
        }
        return false;
    }

    // The previous timer synchronized the shared velocity before this call.
    // Hold reuses it in place. Linear uses only the last two fresh predictions.
    bool predict(int s, float sigma, float* v, size_t n) {
        if (!plan.hit(s) || plan.edges) return false;
        if (last < 0 || done != s) throw std::runtime_error("Missing DiT velocity");
        if (plan.kind == Kind::Linear) {
            if (earlier.size() != n || latest.size() != n || latest_sigma == earlier_sigma)
                throw std::runtime_error("Expected two distinct DiT refresh steps");
            float ratio = (sigma-latest_sigma)/(latest_sigma-earlier_sigma);
            for (size_t i = 0; i < n; ++i)
                v[i] = latest[i] + ratio*(latest[i]-earlier[i]);
        }
        return true;
    }

    // On the first fresh evaluation after holding v_a, use the newly
    // computed v_b to approximate the missing velocities by interpolation
    // in sigma. Adjust the latent before the normal Euler update at b.
    void correct(int s, float sigma, float* x, const float* v, size_t n) {
        if (plan.kind != Kind::Corrected || plan.hit(s) || !plan.hit(s-1)) return;
        if (latest.size() != n || last < 0 || sigma >= latest_sigma || moment <= 0)
            throw std::runtime_error("Missing DiT correction interval");
        hipDeviceSynchronize();
        float scale = moment/(sigma-latest_sigma);
        for (size_t i = 0; i < n; ++i) x[i] += scale*(v[i]-latest[i]);
        printf("[cache-correction] from=%d to=%d scale=%.9f\n",last+1,s+1,scale);
        moment = 0;
    }

    // Probe on the unmodified trajectory. The ratio uses actual sigma
    // distances. Report the latent RMS error of a single Euler update too.
    void probe(int s, float sigma, float dt, const float* v, size_t n) const {
        double norm = 0, hold = 0, linear = 0, dot = 0, length = 0;
        double ratio = s > 1 ? (sigma-latest_sigma)/(latest_sigma-earlier_sigma) : 0;
        for (size_t i = 0; i < n; ++i) {
            double diff = double(v[i])-latest[i];
            double slope = s > 1 ? ratio*(double(latest[i])-earlier[i]) : 0;
            norm += double(v[i])*v[i];
            hold += diff*diff;
            linear += (diff-slope)*(diff-slope);
            dot += diff*slope;
            length += slope*slope;
        }
        printf("[cache-probe] step=%d hold_rel=%.7f hold_rms=%.7f",s+1,sqrt(hold/norm),fabs(dt)*sqrt(hold/n));
        if (s > 1)
            printf(" linear_rel=%.7f linear_rms=%.7f fitted_gain=%.7f",
                   sqrt(linear/norm),fabs(dt)*sqrt(linear/n),length ? dot/length : 0.);
        putchar('\n');
    }

    // Called after Euler and GPU completion, within the total DiT timer.
    void finish(int s, float sigma, float dt, const float* v, size_t n, double ms) {
        if (s != done || n != 554496 || (plan.edges && plan.hit(s) && applied != s))
            throw std::runtime_error("Unexpected DiT cache sequence");
        if (!plan.hit(s)) {
            if (plan.kind == Kind::Probe && s) probe(s,sigma,dt,v,n);
            if (plan.kind == Kind::Probe || plan.kind == Kind::Linear ||
                (plan.kind == Kind::Corrected && plan.hit(s+1))) {
                earlier.swap(latest);
                latest.assign(v,v+n);
                earlier_sigma = latest_sigma;
                latest_sigma = sigma;
            }
            last = s;
        } else if (plan.kind == Kind::Corrected) {
            moment += double(dt)*(sigma-latest_sigma);
        }
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(v[i])) throw std::runtime_error("Nonfinite DiT velocity");
        ++done;
        computed += plan.blocks(s);
        printf("[cache] step=%d sigma=%.8f dt=%.8f source=%d blocks=%d ms=%.4f\n",
               s+1,sigma,dt,last+1,plan.blocks(s),ms);
        if (done == 8) {
            printf("[check] euler=8 image_blocks=%d reused_blocks=%d\n",computed,256-computed);
            start.reset();
            residual.reset();
        }
        fflush(stdout);
    }
};
inline State state;
} // namespace throughput::cache
