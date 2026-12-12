#pragma once
// Included only in the dedicated benchmark's runtime translation unit.
#include "bench_dit_pipeline.h"

namespace dit_pipeline {
using Pipeline = id<MTLComputePipelineState>;
static constexpr const char* functions[] = {
    "qkv_local_grouped", "project_int8", "gate_paired_grouped", "project_int8_wide_down"
};
static Pipeline states[Count][4];
static bool active;
static int calls;

void prepare() {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        auto& c = ctx();
        for (int m = 0; m < Count; ++m) {
            if (!sweep && m != Base && m != selected) continue;
            for (int i = 0; i < 4; ++i) {
                NSString* name = @(functions[i]);
                Pipeline p = c.pipelines[name];
                if (!p) fail(@"Expected the original projection pipeline");
                if (m != Base) {
                    MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
                    d.computeFunction = [c.library newFunctionWithName:name];
                    if (m == Simd || m == All) d.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                    if (m == Cap || m == All) d.maxTotalThreadsPerThreadgroup = 128;
                    if (m == Fixed || m == All) d.requiredThreadsPerThreadgroup = MTLSizeMake(128,1,1);
                    NSError* error = nil;
                    p = [c.device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone
                                                             reflection:nil error:&error];
                    if (!p) fail(error.localizedDescription);
                }
                const auto req = p.requiredThreadsPerThreadgroup;
                const bool fixed = m == Fixed || m == All;
                if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128 ||
                    (fixed && (req.width != 128 || req.height != 1 || req.depth != 1)))
                    fail(@"Incompatible projection threadgroup");
                states[m][i] = p;
                printf("[pipeline-state] mode=%s kernel=%s simd=%zu max=%zu required=%zux%zux%zu bytes=%zu\n",
                       names[m],functions[i],size_t(p.threadExecutionWidth),size_t(p.maxTotalThreadsPerThreadgroup),
                       size_t(req.width),size_t(req.height),size_t(req.depth),size_t(p.staticThreadgroupMemoryLength));
            }
        }
        current = selected;
        return;
    }
#endif
    fail(@"The pipeline benchmark requires macOS 26 and its SDK.");
}

void begin_image() {
    if (active) fail(@"Nested pipeline benchmark");
    active = true;
    calls = 0;
}

static Pipeline choose(const char* name, Pipeline original) {
    if (!active) return original;
    for (int i = 0; i < 4; ++i) {
        if (strcmp(name,functions[i])) continue;
        if (calls % 4 != i || original != states[Base][i] || !states[current][i])
            fail(@"Unexpected pipeline dispatch");
        ++calls;
        return states[current][i];
    }
    return original;
}

void end_image() {
    if (!active || calls != 4*(32 + (sweep ? 4*rounds*cases : 0)))
        fail(@"Incomplete projection coverage");
    active = false;
    ++forwards;
}

void measure(int block, int round, int slot, int index, double wall_ms) {
    auto& c = ctx();
    if (c.pending || c.profile != MetalDiTProfile::Operators)
        fail(@"Incomplete block profile");
    c.profile = MetalDiTProfile::Off;
    auto ms = [&](const char* key) {
        const auto& v = c.op_ms.at(key);
        if (v.size() != 1 || !(v[0] > 0)) fail(@"Missing projection time");
        return v[0];
    };
    printf("[pipeline-block] step=%d block=%d round=%d slot=%d mode=%s "
           "qkv=%.6f out=%.6f gate=%.6f down=%.6f sdpa=%.6f wall=%.6f\n",
           step+1,block,round,slot,index == Count ? "repeat" : names[index],
           ms("qkv_local_grouped"),ms("attention_out"),ms("gate_paired_grouped"),
           ms("mlp_down"),ms("attention_sdpa"),wall_ms);
}
} // namespace dit_pipeline
