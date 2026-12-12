// Deterministic, checkpoint-free coverage of the benchmark's 114 x 76 grid.
#include "metal/runtime.h"
#include "bench_dit_tokens.h"
#include <cstring>

namespace {
using namespace throughput::tokens;

// All test values and their means are exactly representable in BF16.
uint16_t bits(float x) {
    uint32_t u;
    std::memcpy(&u,&x,sizeof(u));
    return uint16_t(u >> 16);
}

int cell(int row) { return row/228*57+(row%114)/2; }
int corner(int row) { return row/114%2*2+row%2; }

// The two vertices on one designated edge have parallel features. Every
// other pair is orthogonal. Exercise all four possible best edges.
bool on_edge(int row) {
    int e = cell(row)%4;
    return (e < 2 ? corner(row)/2 : corner(row)%2) == e%2;
}
float feature(int row, int j) {
    int slot = on_edge(row) ? 0 : corner(row)+1;
    return j%8 == slot ? float(corner(row)+1) : 0.f;
}

// A row-dependent signed change with zero and nonzero group means.
float previous(int row, int j) { return float(2*corner(row)+(j%3)-3); }

void run(const char* mode) {
    plan = parse(mode);
    Buffer<uint16_t> x(full*dim);
    Buffer<float> cs(full*64), sn(full*64);
    for (int i = 0; i < full; ++i) {
        for (int j = 0; j < dim; ++j) x.data[i*dim+j] = bits(feature(i,j));
        for (int j = 0; j < 64; ++j) {
            sn.data[i*64+j] = (corner(i) >> (j%3)) & 1;
            cs.data[i*64+j] = 1-sn.data[i*64+j];
        }
    }
    constexpr int step = 4; // Step 5 in the one-based schedule.
    if (plan.compensated) {
        start_capture(step-1,x.data);
        hipDeviceSynchronize();
        for (int i = 0; i < full; ++i)
            for (int j = 0; j < dim; ++j)
                x.data[i*dim+j] = bits(feature(i,j)+previous(i,j));
        finish_capture(step-1,x.data);
        hipDeviceSynchronize();
        for (int i = 0; i < full; ++i)
            for (int j = 0; j < dim; ++j)
                x.data[i*dim+j] = bits(feature(i,j));
    }
    compress(x.data,cs.data,sn.data);
    hipDeviceSynchronize();
    auto& b = *buf;
    b.check();
    for (int i = 0; i < full; ++i) {
        int r = b.owner.data[i];
        int pos = corner(i), base = cell(i)*plan.groups;
        // For a single merge, the two unpaired corners are stored in order.
        bool vertical = plan.adaptive && cell(i)%4 >= 2;
        int expected = base;
        if (plan.groups == 4) expected = i;
        if (plan.groups == 3 && !on_edge(i)) expected += 1+(vertical ? pos/2 : pos%2);
        if (plan.groups == 2) expected += vertical ? pos%2 : pos/2;
        if (r != expected) throw std::runtime_error("Wrong token grouping");
    }
    for (int r = 0; r < b.n; ++r) {
        auto m = b.members.data[r];
        if (!plan.mlp) for (int j = 0; j < 64; ++j) {
            float c = 0, s = 0;
            for (auto i : m) {
                c += cs.data[i*64+j];
                s += sn.data[i*64+j];
            }
            float norm = std::hypot(c,s);
            if (!(std::abs(c/norm-b.cosine.data[r*64+j]) < 1e-5f &&
                  std::abs(s/norm-b.sine.data[r*64+j]) < 1e-5f))
                throw std::runtime_error("Wrong token phase");
        }
        for (int j = 0; j < dim; ++j) {
            float mean = 0;
            for (auto i : m) mean += feature(i,j)*0.25f;
            if (bits(mean) != b.initial.data[r*dim+j] || bits(mean) != b.compact.data[r*dim+j])
                throw std::runtime_error("Wrong token mean");
            b.compact.data[r*dim+j] = bits(mean+1+r%4);
        }
    }
    restore(x.data,step);
    hipDeviceSynchronize();
    for (int i = 0; i < full; ++i) {
        int r = b.owner.data[i];
        auto m = b.members.data[r];
        for (int j = 0; j < dim; ++j) {
            float change = 1+r%4;
            if (plan.compensated && m[0] != m[3]) {
                float mean = 0;
                for (auto k : m) mean += previous(k,j)*0.25f;
                change = plan.update*change+(1-plan.update)*mean+plan.detail*(previous(i,j)-mean);
            }
            if (x.data[i*dim+j] != bits(feature(i,j)+change))
                throw std::runtime_error("Wrong token residual");
        }
    }
    history.reset();
    buf.reset();
    printf("PASS %s\n",mode);
}
} // namespace

int main() {
    @autoreleasepool {
        auto schedule = parse("tokens-detail-quad-0-3467");
        for (int s = 0; s < 8; ++s) {
            constexpr int source[] = {-1,-1,1,1,-1,4,4,-1};
            if (schedule.source(s) != source[s] || schedule.capture(s) != (s == 1 || s == 4))
                throw std::runtime_error("Wrong full-step history");
        }
        for (auto mode : {"tokens-id-4-5", "tokens-grid-4-5", "tokens-pair-4-5",
                          "tokens-near-4-5", "tokens-quad-4-5", "tokens-mlp-4-5", "tokens-mlpnear-4-5",
                          "tokens-detail-id-4-5", "tokens-detail-quad-4-5", "tokens-detail-pair-4-5",
                          "tokens-detail-near-4-5", "tokens-half-grid-4-5", "tokens-blend-quad-4-5",
                          "tokens-hold-quad-4-5"})
            run(mode);
    }
}
