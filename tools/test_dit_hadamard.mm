// Exercise all three H256 input layouts, including the last segment of a row.
#include "common.h"
#include "bench_dit_hadamard.h"

namespace {
using namespace throughput::hadamard;

void test(int rows, int width, bool normalize) {
    uint16_t* input;
    float* w;
    hipMalloc(&input,size_t(rows)*width*sizeof(uint16_t));
    hipMalloc(&w,width*sizeof(float));
    for (int j = 0; j < width; ++j) w[j] = float((j*17)%1023-512)/1024.f;
    uint32_t seed = 42;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < width; ++j) {
            seed = seed*1664525u+1013904223u;
            float v = std::ldexp(float(int(seed%257)-128),int((seed>>16)%23)-16);
            if (r == 0) v = 0;
            if (r == 1) v = j == width-1 ? -1024.f : 0.f;
            if (r == 2) v = j%2 ? 1e-18f : -1e-18f;
            if (r == 3) v = 1.f;
            if (r == 4) v = (j%256 == 255) ? float(j/256-8) : 0.f;
            input[r*width+j] = host_f32_to_bf16(v);
        }
    }
    Input in{input,normalize ? w : nullptr,rows,width,normalize ? 1e-6f : 0.f};
    Output ref(in), trial(in);
    in.run(0,ref.codes,ref.scales);
    hipDeviceSynchronize();
    if (ref.scales[0] != 1e-12f) throw std::runtime_error("Expected scale floor");
    for (int variant : {1,2}) {
        trial.poison(in);
        in.run(variant,trial.codes,trial.scales);
        hipDeviceSynchronize();
        trial.check(in,ref.codes,ref.scales,variant == 1 ? "v4" : "v16");
    }
    printf("PASS h256 rows=%d width=%d adaln=%d codes=%zu scales=%d\n",
           rows,width,int(normalize),in.count(),rows);
    hipFree(input);
    hipFree(w);
}
} // namespace

int main() {
    @autoreleasepool {
        if (!metal_enable_latency_trial()) throw std::runtime_error("H256 needs Metal 4 tensor support");
        for (int rows : {5,513,2304,8664}) {
            test(rows,4096,true);
            test(rows,4096,false);
            test(rows,12288,false);
        }
    }
}
