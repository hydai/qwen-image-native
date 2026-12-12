// Compare every head, including tail tiles and a unique prefix per head.
// Keep the input fixed across schedules and change it between test shapes.
#include "common.h"
#include "bench_dit_overlap.h"

namespace {
using namespace throughput::overlap;
uint32_t state = 42;
int sample() {
    state = state * 1664525u + 1013904223u;
    return int((state>>16)%255)-127;
}
template<class T> void fill(Buffer<T>& b) {
    for (size_t i = 0; i < b.bytes/sizeof(T); ++i) b.ptr[i] = T(sample());
}
void require_rejection(const Split& buf, Heads ref, const uint16_t* expected, uint16_t& last) {
    last ^= 1;
    try {
        check(buf,ref,expected);
    } catch (const std::runtime_error&) {
        last ^= 1;
        return;
    }
    throw std::runtime_error("Missed a changed tail element");
}
void test(int rows, int prefix) {
    int keys = rows+prefix, n = rows*width;
    Buffer<int8_t> x(n), w(3*width*width), codes(n), trial(n);
    Buffer<float> xs(rows), ws(3*width), qn(128), kn(128), cs(rows*64), sn(rows*64), scales(rows), s(rows);
    Buffer<uint16_t> pk(prefix*width), pv(prefix*width);
    fill(x);
    fill(w);
    for (int i = 0; i < rows; ++i) xs.ptr[i] = (sample()+150)*.00001f;
    for (int i = 0; i < 3*width; ++i) ws.ptr[i] = (sample()+150)*.00001f;
    for (int i = 0; i < 128; ++i) {
        qn.ptr[i] = 1+sample()*.002f;
        kn.ptr[i] = 1+sample()*.002f;
    }
    for (int i = 0; i < rows*64; ++i) {
        cs.ptr[i] = std::cos(i*.01f);
        sn.ptr[i] = std::sin(i*.01f);
    }
    for (int i = 0; i < prefix*width; ++i) {
        pk.ptr[i] = host_f32_to_bf16(sample()/128.f);
        pv.ptr[i] = host_f32_to_bf16(sample()/128.f);
    }
    Input in{rows,keys,x.ptr,xs.ptr,w.ptr,ws.ptr,qn.ptr,kn.ptr,cs.ptr,sn.ptr,pk.ptr,pv.ptr,1e-6f};
    Storage full(rows,keys,width);
    Heads ref = full.view();
    in.reference(ref,codes.ptr,scales.ptr);
    hipDeviceSynchronize();
    auto expected = transpose(ref.out,rows);

    if (rows == 8664) {
        for (int h : {8,16,17,18,19,20,32}) {
            if (!metal_bench_sdpa(ref.q,ref.k,ref.v,full.out.ptr,rows,keys,h,true,128,1))
                throw std::runtime_error("Missing shape comparison");
            hipDeviceSynchronize();
            printf("heads=%d keys=%d first_head_changes=%d\n",h,keys,
                   changed(full.out.ptr,expected.data(),rows*128));
        }
    }

    for (auto name : {"overlap-single2","overlap-single4","overlap-single19"}) {
        Plan p = *find(name);
        Split buf(rows,keys,p.count,p.padding);
        Answer serial(in,buf,p,ref,expected.data(),codes.ptr,scales.ptr,0);
        if (p.padding && rows == 8664 &&
            (serial.output != expected || std::memcmp(serial.codes.ptr,codes.ptr,codes.bytes) ||
             std::memcmp(serial.scales.ptr,scales.ptr,scales.bytes)))
            throw std::runtime_error("Padded full-resolution SDPA changed");
        for (auto queue : {Queue::Barrier, Queue::Early, Queue::Early, Queue::Single}) {
            p.queue = queue;
            buf.poison();
            trial.fill(128);
            s.fill(255);
            in.run(p,buf,trial.ptr,s.ptr);
            hipDeviceSynchronize();
            check(buf,ref,serial.output.data());
            if (std::memcmp(serial.codes.ptr,trial.ptr,trial.bytes) || std::memcmp(serial.scales.ptr,s.ptr,s.bytes))
                throw std::runtime_error("Queue changed attention quantization");
        }
        auto tail = buf.parts[p.count-1]->view();
        require_rejection(buf,ref,serial.output.data(),tail.k[0]);
        require_rejection(buf,ref,serial.output.data(),tail.v[keys*(width/p.count)-1]);
        require_rejection(buf,ref,serial.output.data(),tail.q[n/p.count-1]);
        require_rejection(buf,ref,serial.output.data(),tail.out[n/p.count-1]);
        printf("PASS overlap rows=%d prefix=%d groups=%d pad=%d\n",rows,prefix,p.count,p.padding);
    }
}
} // namespace

int main() {
    @autoreleasepool {
        if (!metal_enable_latency_trial() || !metal_has_bf16_graph())
            throw std::runtime_error("Overlap tests require Metal 4 and BF16 SDPA");
        test(65,3);
        test(513,61);
        test(8664,62);
        test(8664,157);
    }
}
