#pragma once

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace throughput::query {
constexpr int rows = 114*76, dim = 4096, heads = 32;
struct Plan {
    int divisor = 0;
    float gain = 0;
    bool check = false;
    unsigned mask = 0;
    bool target(int s) const { return s >= 0 && s < 8 && (mask & (1u << s)); }
};
inline Plan plan;

inline Plan parse(const std::string& name) {
    if (name.rfind("query-",0)) return {};
    auto a = name.find('-',6);
    auto b = a == name.npos ? name.npos : name.find('-',a+1);
    if (b == name.npos || b+1 == name.size())
        throw std::runtime_error("Expected query-{hold,half,delta,check}-{2,4}-STEPS");
    auto mode = name.substr(6,a-6), divisor = name.substr(a+1,b-a-1);
    if ((divisor != "2" && divisor != "4") ||
        (mode != "hold" && mode != "half" && mode != "delta" && mode != "check"))
        throw std::runtime_error("Expected query hold, half, delta or check and divisor 2 or 4");
    Plan p{std::stoi(divisor), mode == "hold" ? 0.f : mode == "half" ? .5f : 1.f, mode == "check"};
    int prior = 0;
    for (char c : name.substr(b+1)) {
        if (c-'0' < prior+2 || c > '8')
            throw std::runtime_error("Each sampled step needs a preceding dense step");
        prior = c-'0';
        p.mask |= 1u << (prior-1);
    }
    return p;
}

struct Buffers {
    struct Image {
        uint16_t* data;
        explicit Image(int count = rows) { hipMalloc(&data,size_t(count)*dim*sizeof(uint16_t)); }
        ~Image() { hipFree(data); }
        Image(const Image&) = delete;
        Image& operator=(const Image&) = delete;
    };
    std::array<Image,32> prior;
    Image gathered{rows/plan.divisor}, fresh{rows/plan.divisor};
    std::unique_ptr<Image> reference;
    std::array<int,32> saved;
    Buffers() {
        saved.fill(-1);
        if (plan.check) reference = std::make_unique<Image>();
    }
};
inline std::unique_ptr<Buffers> buf;
inline int captured = 0, sampled = 0, done = 0, total = 0;

// Check every packed Q vector and refreshed output against dense attention.
// Reconstruct one channel per row and head independently, including edges.
inline void verify(int s, int b, const uint16_t* q, const uint16_t* out) {
    hipDeviceSynchronize();
    const int divisor = plan.divisor, count = rows/divisor;
    const auto *prev = buf->prior[b].data, *ref = buf->reference->data;
    int missing = 0, mismatch = 0, changed = 0;
    double fresh_error = 0, fresh_norm = 0;
    double hold = 0, delta = 0, energy = 0, dot = 0, norm = 0;
    for (int h = 0; h < heads; ++h) {
        const int phase = (h+b)%4;
        int index = 0;
        for (int i = 0; i < rows; ++i) {
            const int x = i%114, y = i/114;
            const bool anchor = divisor == 2 ? (x+y)%2 == phase%2 : x%2 + 2*(y%2) == phase;
            const int base = i*dim+h*128;
            if (anchor) {
                auto* packed = buf->gathered.data + (h*count+index)*128;
                auto* fresh = buf->fresh.data + index*dim + h*128;
                if (std::memcmp(packed,q+(h*rows+i)*128,256) || std::memcmp(fresh,out+base,256))
                    throw std::runtime_error("Query gather or scatter mismatch");
                if (std::memcmp(fresh,ref+base,256)) ++mismatch;
                for (int j = 0; j < 128; ++j) {
                    double y = host_bf16_to_f32(ref[base+j]);
                    double err = host_bf16_to_f32(fresh[j])-y;
                    fresh_error += err*err;
                    fresh_norm += y*y;
                    changed += fresh[j] != ref[base+j];
                }
                ++index;
                continue;
            }
            ++missing;
            const int c = h*128+(i*17+h*31+b*7)%128;
            auto change = [&](int dx, int dy) {
                int xx = x+dx, yy = y+dy;
                if (xx < 0 || xx >= 114) xx = x-dx;
                if (yy < 0 || yy >= 76) yy = y-dy;
                int j = yy*114+xx;
                int k = (divisor == 2 ? yy : yy/2)*57+xx/2;
                return host_bf16_to_f32(buf->fresh.data[k*dim+c]) - host_bf16_to_f32(prev[j*dim+c]);
            };
            int dx = int(x%2 != phase%2), dy = int(y%2 != phase/2);
            float avg = .25f * (divisor == 2 ?
                change(-1,0)+change(1,0)+change(0,-1)+change(0,1) :
                change(-dx,-dy)+change(dx,-dy)+change(-dx,dy)+change(dx,dy));
            int j = i*dim+c;
            float old = host_bf16_to_f32(prev[j]), actual = host_bf16_to_f32(ref[j]);
            float got = host_bf16_to_f32(out[j]);
            if (host_f32_to_bf16(old+avg) != out[j])
                throw std::runtime_error("Interpolated attention mismatch");
            double diff = double(actual)-old, error = double(actual)-got;
            hold += diff*diff;
            delta += error*error;
            energy += double(avg)*avg;
            dot += diff*avg;
            norm += double(actual)*actual;
        }
        if (index != count) throw std::runtime_error("Unexpected sampled row count");
    }
    if (missing != heads*(rows-count) || !(norm > 0 && hold > 0 && energy > 0 && fresh_norm > 0 &&
        std::isfinite(hold+delta+energy+dot+norm+fresh_error+fresh_norm)))
        throw std::runtime_error("Invalid sampled attention comparison");
    printf("[query-check] step=%d block=%d missing=%d changed_vectors=%d changed=%d "
           "fresh_error=%.12g fresh_norm=%.12g hold=%.12g delta=%.12g energy=%.12g dot=%.12g norm=%.12g\n",
           s+1,b,missing,mismatch,changed,fresh_error,fresh_norm,hold,delta,energy,dot,norm);
}

inline bool run(int s, int b, const uint16_t* q, const uint16_t* k, const uint16_t* v, int keys,
                uint16_t* out, int8_t* codes, float* scales) {
    if (!plan.target(s) && !plan.target(s+1)) return false;
    auto attend = [&](const uint16_t* queries, uint16_t* result, int count) {
        if (!metal_try_sdpa(queries,k,v,result,count,keys,heads))
            throw std::runtime_error("Missing sampled BF16 SDPA path");
    };
    if (plan.target(s+1)) {
        if (!buf) buf = std::make_unique<Buffers>();
        if (b != captured++) throw std::runtime_error("Unexpected query capture order");
        // Write the dense answer straight to the cache before normal quantization.
        out = buf->prior[b].data;
        attend(q,out,rows);
        buf->saved[b] = s;
    } else {
        if (!buf || buf->saved[b] != s-1 || b != sampled++)
            throw std::runtime_error("Missing adjacent dense attention");
        const int count = rows/plan.divisor;
        metal::dispatch("query_gather",MTLSizeMake(count,heads,1),MTLSizeMake(32,1,1),true,
                        q,buf->gathered.data,plan.divisor,b);
        attend(buf->gathered.data,buf->fresh.data,count);
        metal::dispatch("query_restore",MTLSizeMake(rows,heads,1),MTLSizeMake(32,1,1),true,
                        buf->prior[b].data,buf->fresh.data,out,plan.divisor,b,plan.gain);
        if (plan.check) {
            attend(q,buf->reference->data,rows);
            verify(s,b,q,out);
            out = buf->reference->data; // Keep the sampler on the dense trajectory.
        }
    }
    launch_convrot256_quant_i8_bf16(out,codes,scales,rows,dim);
    return true;
}

inline void finish(int s, const float* v, size_t n) {
    if (s != done++ || n != 554496 || captured != (plan.target(s+1) ? 32 : 0) ||
        sampled != (plan.target(s) ? 32 : 0))
        throw std::runtime_error("Incomplete query coverage");
    for (size_t j = 0; j < n; ++j)
        if (!std::isfinite(v[j])) throw std::runtime_error("Nonfinite sampled velocity");
    int count = sampled ? rows/plan.divisor : rows;
    total += 32*count;
    printf("[query] step=%d capture=%d sampled=%d rows=%d dense_checks=%d\n",
           s+1,captured,sampled,count,plan.check ? sampled : 0);
    captured = sampled = 0;
    if (s == 7) {
        printf("[check] euler=8 image_blocks=256 query_rows=%d kv_rows=%d\n",total,256*rows);
        buf.reset();
    }
    fflush(stdout);
}
} // namespace throughput::query
