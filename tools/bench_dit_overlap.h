#pragma once

#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace throughput::overlap {
constexpr int width = 4096;
enum class Queue { Single, Barrier, Early };
struct Plan {
    const char* name;
    int count;
    Queue queue;
    int padding = 0;
};
constexpr Plan plans[] = {
    {"base",1,Queue::Single},
    {"single2",2,Queue::Single}, {"barrier2",2,Queue::Barrier}, {"early2",2,Queue::Early},
    {"single4",4,Queue::Single}, {"barrier4",4,Queue::Barrier}, {"early4",4,Queue::Early},
    {"single19",2,Queue::Single,3}, {"barrier19",2,Queue::Barrier,3}, {"early19",2,Queue::Early,3},
    {"head",1,Queue::Single}, {"repeat",1,Queue::Single}
};
inline const Plan* find(std::string_view mode) {
    if (mode.substr(0,8) != "overlap-") return nullptr;
    mode.remove_prefix(8);
    for (const auto& p : plans)
        if (p.count > 1 && mode == p.name) return &p;
    return nullptr;
}
inline bool active(std::string_view mode) {
    return mode == "overlap-sweep" || find(mode);
}

template<class T> struct Buffer {
    T* ptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n*sizeof(T)) { hipMalloc(&ptr,bytes); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { hipFree(ptr); }
    void fill(int byte) { std::memset(ptr,byte,bytes); }
};

struct Heads {
    uint16_t *q, *k, *v, *out;
};
struct Storage {
    Buffer<uint16_t> q,k,v,out;
    Storage(int rows, int keys, int channels)
        : q(rows*channels), k(keys*channels), v(keys*channels), out(rows*channels) {}
    Heads view() const { return {q.ptr,k.ptr,v.ptr,out.ptr}; }
};
struct Split {
    int rows, keys, count, padding;
    std::array<std::unique_ptr<Storage>,4> parts;
    Split(int r, int k, int n, int pad = 0) : rows(r), keys(k), count(n), padding(pad) {
        if (r <= 0 || k <= r || (n != 1 && n != 2 && n != 4) || (pad && (n != 2 || pad != 3)))
            throw std::runtime_error("Invalid attention split");
        for (int i = 0; i < count; ++i) {
            parts[i] = std::make_unique<Storage>(r,k,width/n+128*pad);
            // Only MPSGraph sees the extra heads. Zero their inputs once.
            if (pad) {
                auto x = parts[i]->view();
                std::memset(x.q+r*(width/n),0,2*r*128*pad);
                std::memset(x.k+k*(width/n),0,2*k*128*pad);
                std::memset(x.v+k*(width/n),0,2*k*128*pad);
            }
        }
    }
    void poison() {
        for (int i = 0; i < count; ++i) {
            auto x = parts[i]->view();
            std::memset(x.q,255,2*rows*(width/count));
            std::memset(x.k,255,2*keys*(width/count));
            std::memset(x.v,255,2*keys*(width/count));
            std::memset(x.out,255,2*rows*(width/count));
        }
    }
};

struct Input {
    int rows, keys;
    const int8_t* x;
    const float* xs;
    const int8_t* weights;
    const float *ws, *qn, *kn, *cosine, *sine;
    const uint16_t *pk, *pv;
    float eps;

    void project(Heads dst, int n, int i) const {
        const int channels = width/n, first = i*channels, heads = 32/n;
        const int prefix = keys-rows;
        metal::dispatch("prefix_kv",MTLSizeMake(prefix*channels,1,1),MTLSizeMake(256,1,1),false,
                        pk+prefix*first,pv+prefix*first,dst.k,dst.v,prefix,keys);
        const char* kernel = n == 1 ? "qkv_local_grouped" : n == 2 ? "qkv_heads16" : "qkv_heads8";
        metal::dispatch(kernel,MTLSizeMake(3*heads,(rows+63)/64,1),MTLSizeMake(128,1,1),true,
                        x,xs,weights+first*width,ws+first,dst.q,dst.k,dst.v,qn,kn,cosine,sine,rows,keys,eps);
    }
    void attend(Heads src, int heads, bool major) const {
        if (!metal_bench_sdpa(src.q,src.k,src.v,src.out,rows,keys,heads,major,128,1))
            throw std::runtime_error("Missing split BF16 SDPA");
    }
    void reference(Heads dst, int8_t* codes, float* scales) const {
        project(dst,1,0);
        attend(dst,32,false);
        metal::dispatch("rotate_out",MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),true,
                        dst.out,nullptr,codes,scales,0.f);
    }
    void run(Plan p, const Split& buf, int8_t* codes, float* scales) const {
        const int n = p.count;
        if (buf.rows != rows || buf.keys != keys || buf.count != n || buf.padding != p.padding)
            throw std::runtime_error("Unexpected head group buffers");
        if (n == 1) {
            auto dst = buf.parts[0]->view();
            if (std::strcmp(p.name,"head")) return reference(dst,codes,scales);
            project(dst,1,0);
            attend(dst,32,true);
            metal::dispatch("rotate_heads",MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),true,
                            dst.out,codes,scales,rows);
            return;
        }
        auto produce = [&](int i) { project(buf.parts[i]->view(),n,i); };
        auto consume = [&](int i) { attend(buf.parts[i]->view(),32/n+p.padding,true); };
        if (p.queue == Queue::Single) {
            for (int i = 0; i < n; ++i) {
                produce(i);
                consume(i);
            }
        } else {
            metal_bench_pipeline(n,p.queue == Queue::Early,produce,consume);
        }
        auto output = [&](int i) { return i < n ? buf.parts[i]->out.ptr : nullptr; };
        metal::dispatch("rotate_groups",MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),true,
                        output(0),output(1),output(2),output(3),codes,scales,rows,32/n);
    }
};

// Build the comparison in head order once per block, outside the timed region.
inline std::vector<uint16_t> transpose(const uint16_t* tokens, int rows) {
    std::vector<uint16_t> out(rows*width);
    for (int h = 0; h < 32; ++h)
        for (int r = 0; r < rows; ++r)
            std::memcpy(out.data()+(h*rows+r)*128,tokens+(r*32+h)*128,256);
    return out;
}
inline void check(const Split& buf, Heads ref, const uint16_t* output) {
    const int nq = buf.rows*(width/buf.count), nk = buf.keys*(width/buf.count);
    for (int i = 0; i < buf.count; ++i) {
        Heads x = buf.parts[i]->view();
        if (std::memcmp(x.q,ref.q+i*nq,2*nq) || std::memcmp(x.k,ref.k+i*nk,2*nk) ||
            std::memcmp(x.v,ref.v+i*nk,2*nk))
            throw std::runtime_error("QKV or prefix mismatch in group "+std::to_string(i));
        if (std::memcmp(x.out,output+i*nq,2*nq))
            throw std::runtime_error("BF16 attention mismatch in group "+std::to_string(i));
    }
}

// Smaller SDPA graphs can round differently even for identical Q/K/V.
// Compare each schedule to its own serial result, and quantify that result's
// change from the unsplit reference. No schedule may change a QKV bit.
template<class T> inline int changed(const T* a, const T* b, int n) {
    int diff = 0;
    for (int i = 0; i < n; ++i) diff += a[i] != b[i];
    return diff;
}
struct Answer {
    std::vector<uint16_t> output;
    Buffer<int8_t> codes;
    Buffer<float> scales;
    Answer(const Input& in, Split& buf, Plan p, Heads ref, const uint16_t* exact,
           const int8_t* q, const float* s, int block)
        : output(in.rows*width), codes(in.rows*width), scales(in.rows) {
        buf.poison();
        in.run(p,buf,codes.ptr,scales.ptr);
        hipDeviceSynchronize();
        const int n = in.rows*(width/p.count);
        for (int i = 0; i < p.count; ++i)
            std::memcpy(output.data()+i*n,buf.parts[i]->out.ptr,2*n);
        check(buf,ref,output.data());
        int bf = changed(output.data(),exact,in.rows*width);
        int qi = changed(codes.ptr,q,in.rows*width);
        int si = changed(scales.ptr,s,in.rows);
        printf("[overlap-diff] step=2 block=%d groups=%d bf16=%d codes=%d scales=%d\n",
               block,p.count,bf,qi,si);
    }
};

inline void sweep(Input in, Heads ref, int8_t* codes, float* scales, int block) {
    // The model reuses the QKV input for SDPA output. Preserve it for each replay.
    hipDeviceSynchronize();
    Buffer<int8_t> x(in.rows*width), trial(in.rows*width);
    Buffer<float> xs(in.rows), scale(in.rows);
    std::memcpy(x.ptr,in.x,x.bytes);
    std::memcpy(xs.ptr,in.xs,xs.bytes);
    in.reference(ref,codes,scales);
    hipDeviceSynchronize();
    in.x = x.ptr;
    in.xs = xs.ptr;
    auto expected = transpose(ref.out,in.rows);
    Split full(in.rows,in.keys,1), half(in.rows,in.keys,2), quarter(in.rows,in.keys,4), padded(in.rows,in.keys,2,3);
    Answer two(in,half,*find("overlap-single2"),ref,expected.data(),codes,scales,block);
    Answer four(in,quarter,*find("overlap-single4"),ref,expected.data(),codes,scales,block);
    constexpr int count = std::size(plans), rounds = 4;
    std::array<std::array<double,rounds>,count> ms{};
    auto measure = [&](int j, int r) {
        auto p = plans[j];
        auto& buf = p.padding ? padded : p.count == 1 ? full : p.count == 2 ? half : quarter;
        buf.poison();
        trial.fill(128);
        scale.fill(255);
        GpuTimer timer;
        timer.start();
        in.run(p,buf,trial.ptr,scale.ptr);
        double elapsed = timer.stop_ms();
        Answer* a = p.padding || p.count == 1 ? nullptr : p.count == 2 ? &two : &four;
        bool tokens = p.count == 1 && std::strcmp(p.name,"head");
        check(buf,ref,a ? a->output.data() : tokens ? ref.out : expected.data());
        if (std::memcmp(a ? a->codes.ptr : codes,trial.ptr,trial.bytes) ||
            std::memcmp(a ? a->scales.ptr : scales,scale.ptr,scale.bytes))
            throw std::runtime_error(std::string(p.name)+" changed INT8 codes or FP32 scales");
        if (r >= 0) ms[j][r] = elapsed;
    };
    if (!block) for (int j = 0; j < count; ++j) measure(j,-1);
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < count; ++j)
            measure((block+(r/2)*(count/2)+(r%2 ? count-1-j : j))%count,r);
    printf("[overlap-ms] step=2 block=%d rows=%d keys=%d schedule_exact=1 padded_exact=1",block,in.rows,in.keys);
    for (int j = 0; j < count; ++j) {
        auto& t = ms[j];
        printf(" %s=%.6f,%.6f,%.6f,%.6f",plans[j].name,t[0],t[1],t[2],t[3]);
    }
    putchar('\n');
    fflush(stdout);
}

inline std::array<std::unique_ptr<Split>,3> scratch;
inline void run(const std::string& mode, int step, int block, Input in, Heads ref, int8_t* codes, float* scales) {
    if (in.rows != 8664 || in.keys <= in.rows)
        throw std::runtime_error("Expected 8664 image queries and a text prefix");
    if (mode == "overlap-sweep") {
        if (step == 1) sweep(in,ref,codes,scales,block);
        else in.reference(ref,codes,scales);
        return;
    }
    auto p = find(mode);
    if (!p) throw std::runtime_error("Unknown split QKV experiment");
    auto& current = scratch[p->padding ? 2 : p->count == 2 ? 0 : 1];
    if (!current) current = std::make_unique<Split>(in.rows,in.keys,p->count,p->padding);
    in.run(*p,*current,codes,scales);
}
} // namespace throughput::overlap
