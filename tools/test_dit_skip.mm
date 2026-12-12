// Full grid, synthetic BF16 states, no model weights.
#include "common.h"
#include "bench_dit_skip.h"
#include <vector>

namespace {
using namespace throughput::skip;

void check_trace() {
    State probe;
    plan = parse("skip-low-24-36");
    Buffer image(rows*dim);
    for (int i = 0; i < rows*dim; ++i) image.data[i] = uint16_t(i ^ (i >> 16));
    for (int i = 0; i <= depth; ++i)
        if (probe.boundary(0,i,image.data)) throw std::runtime_error("Skipped a probe block");
    hipDeviceSynchronize();
    for (int i = 0; i <= depth; ++i) {
        if (plan.store(1,i) != (i <= 8 || i >= 24)) throw std::runtime_error("Incorrect endpoint set");
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < 8; ++j) {
                int c = j*512 + (73*r+37*j)%512;
                if (probe.trace[0]->data[i*samples+r*8+j] != image.data[r*dim+c])
                    throw std::runtime_error("Incorrect sampled channel");
            }
        }
    }
    if (plan.stores(1) != 18 || probe.stored || probe.captured != 33)
        throw std::runtime_error("Incorrect trace size");
    printf("PASS skip trace boundaries=33 samples=%d\n",samples);
}

// Give the five policies distinct winners. Starts 1 and 3 tie for the
// interior minimum. Width 24 lets us set all nine endpoint pairs independently.
void check_ranking() {
    State trial;
    trial.previous = 0;
    for (auto& trace : trial.trace) trace = std::make_unique<Buffer>((depth+1)*samples);
    for (int i = 0; i <= 8; ++i) {
        float y = i == 8 ? 64 : 16;
        float residual = i == 2 ? 12 : 4;
        float diff = i == 5 ? 5 : (i == 1 || i == 3) ? 1 : 2;
        for (int s : {0,1}) {
            auto* start = trial.trace[s]->data + i*samples;
            std::fill_n(start,samples,host_f32_to_bf16(y-residual));
            std::fill_n(start+24*samples,samples,host_f32_to_bf16(s ? y : y-diff));
        }
    }
    auto check = [&](const char* name, int expected) {
        plan = parse(name);
        if (trial.rank(1) != expected) throw std::runtime_error("Incorrect block ranking");
    };
    check("skip-low-24-3",8);
    check("skip-high-24-3",5);
    check("skip-relative-24-3",2);
    check("skip-inner-24-3",1);
    check("skip-center-24-3",4);
    printf("PASS skip ranking policies=5\n");
}

void check_tail() {
    State trial;
    plan = parse("skip-tail-16-26");
    Buffer before(rows*dim), after(rows*dim), current(rows*dim);
    for (int i = 0; i < rows*dim; ++i) {
        before.data[i] = host_f32_to_bf16(float(i%29-14)/4);
        after.data[i] = host_f32_to_bf16(float(i%37-18)/256);
        current.data[i] = host_f32_to_bf16(float(i%41-20)/2);
    }
    std::vector<float> velocity(554496);
    for (int i = 0; i <= depth; ++i)
        if (trial.boundary(0,i,i == 16 ? before.data : after.data))
            throw std::runtime_error("Skipped a capture block");
    hipDeviceSynchronize();
    if (trial.stored != 2 || trial.trace[0]) throw std::runtime_error("Unexpected tail storage");
    trial.finish(0,velocity.data(),velocity.size());
    for (int i = 0; i <= depth; ++i)
        if (trial.boundary(1,i,current.data) != (i >= 16 && i < depth))
            throw std::runtime_error("Unexpected skipped block");
    hipDeviceSynchronize();
    trial.finish(1,velocity.data(),velocity.size());
    for (int i = 0; i < rows*dim; ++i) {
        float x = float(i%41-20)/2 + float(i%37-18)/256 - float(i%29-14)/4;
        if (current.data[i] != host_f32_to_bf16(x)) throw std::runtime_error("Incorrect skipped residual");
    }
    bool stale = false;
    try { trial.boundary(5,16,current.data); }
    catch (const std::runtime_error&) { stale = true; }
    if (!stale || trial.total != 48) throw std::runtime_error("Invalid tail history");
    printf("PASS skip tail elements=%d\n",rows*dim);
}
} // namespace

int main() {
    @autoreleasepool {
        check_trace();
        check_ranking();
        check_tail();
    }
}
