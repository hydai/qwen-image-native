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
#ifdef QWEN_METAL_KEYS_BENCH
#include "bench_dit_keys_runtime.h"
#endif

#ifdef QWEN_METAL_STRIDE_BENCH
static int prefix_qkv, prefix_gate, padded_qkv, padded_gate;
static const char* stride_name(Mode m, int i) {
    if (i == 0 && padded(m,false)) return "qkv_pad";
    if (i == 2 && padded(m,true)) return "gate_pad";
    if (m == View && i == 0) return "qkv_view";
    if (m == View && i == 2) return "gate_view";
    return functions[i];
}
#endif

#ifdef QWEN_METAL_STORE_BENCH
static int prefix_qkv, prefix_gate, vector_gate, vector_down, scalar_down;
#ifdef QWEN_METAL_COMBO_BENCH
static int token_sdpa, head_sdpa, token_rotate, head_rotate, vector_out;
static int head_one, head_four, tile_pairs[Count];
void record_sdpa(int rows, int keys, int heads, int batches, bool head_output) {
    if (!active || calls%4 != 1 || rows != 8664 || keys <= rows || heads != 32 ||
        head_output != head_major(current) || batches != graph_batches(current) ||
        token_sdpa+head_sdpa != token_rotate+head_rotate)
        fail(@"Unexpected fused attention dispatch");
    ++(head_output ? head_sdpa : token_sdpa);
    if (head_output) ++(batches == 1 ? head_one : head_four);
}
#endif
static const char* store_name(Mode m, int i) {
#ifdef QWEN_METAL_COMBO_BENCH
    if (i == 1 && vector_output(m)) return "out_v4";
#endif
    if (i == 2) return gate_kernel(m);
    if (i == 3 && down_kernel(m)) return down_kernel(m);
    return functions[i];
}
#endif

void prepare() {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        auto& c = ctx();
#ifdef QWEN_METAL_COMBO_BENCH
        if (modes != token_modes && !supports_threadgroup(@"rotate_heads",256)) fail(@"Missing head-major quantizer");
#endif
        for (int m = 0; m < Count; ++m) {
#if !defined(QWEN_METAL_STORE_BENCH) && !defined(QWEN_METAL_STRIDE_BENCH) && !defined(QWEN_METAL_KEYS_BENCH)
            if (!sweep && m != Base && m != selected) continue;
#endif
            for (int i = 0; i < 4; ++i) {
#if defined(QWEN_METAL_STORE_BENCH) || defined(QWEN_METAL_STRIDE_BENCH) || defined(QWEN_METAL_KEYS_BENCH)
                // Prepare the same set in every process, including the control.
#ifdef QWEN_METAL_STRIDE_BENCH
                NSString* name = @(stride_name(Mode(m),i));
#elif defined(QWEN_METAL_KEYS_BENCH)
                NSString* name = @(i == 0 ? qkv_names[m] : functions[i]);
#else
                NSString* name = @(store_name(Mode(m),i));
#endif
                if (!supports_threadgroup(name,128)) fail(@"Missing projection pipeline");
                Pipeline p = c.pipelines[name];
                const bool fixed = false;
#else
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
                const bool fixed = m == Fixed || m == All;
#endif
                const auto req = p.requiredThreadsPerThreadgroup;
                if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128 ||
                    (fixed && (req.width != 128 || req.height != 1 || req.depth != 1)))
                    fail(@"Incompatible projection threadgroup");
                states[m][i] = p;
                printf("[pipeline-state] mode=%s kernel=%s simd=%zu max=%zu required=%zux%zux%zu bytes=%zu\n",
                       mode_name(m),name.UTF8String,size_t(p.threadExecutionWidth),size_t(p.maxTotalThreadsPerThreadgroup),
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
#ifdef QWEN_METAL_STORE_BENCH
    const bool gate = !strcmp(name,"guvec4"), down = !strcmp(name,"down_v4"), scalar = !strcmp(name,"tgwide");
#ifdef QWEN_METAL_COMBO_BENCH
    const bool out4 = !strcmp(name,"out_v4");
    const bool tile_mlp = modes == tile_modes &&
        (!strcmp(name,gate_kernel(current)) || !strcmp(name,down_kernel(current)));
    if (tile_mlp && !active) fail(@"Tile experiment outside image blocks");
    if (out4 && !active) fail(@"Vector output store outside image blocks");
    if (active && (!strcmp(name,"rotate_heads") || !strcmp(name,"rotate_out"))) {
        const bool head = !strcmp(name,"rotate_heads");
        if (head != head_major(current) || calls%4 != 1 ||
            token_sdpa+head_sdpa != token_rotate+head_rotate+1)
            fail(@"Wrong attention quantizer");
        ++(head ? head_rotate : token_rotate);
    }
    vector_out += out4;
#else
    constexpr bool out4 = false, tile_mlp = false;
#endif
    if (!active) {
        if (gate || down || scalar) fail(@"Store experiment outside image blocks");
        prefix_qkv += !strcmp(name,functions[0]);
        prefix_gate += !strcmp(name,functions[2]);
        return original;
    }
    // Observe the actual encoder, including projection order and pipeline identity.
    if (out4 || gate || down || scalar || tile_mlp || !strcmp(name,functions[0]) || !strcmp(name,functions[1]) ||
        !strcmp(name,functions[2]) || !strcmp(name,functions[3])) {
        int i = calls++ % 4;
        if (strcmp(name,store_name(current,i)) || original != states[current][i])
            fail(@"Unexpected projection store dispatch");
#ifdef QWEN_METAL_COMBO_BENCH
        // Count a completed gate/down pair after validating both pipeline identities.
        if (tile_mlp && i == 3) ++tile_pairs[current];
#endif
        vector_gate += gate;
        vector_down += down;
        scalar_down += scalar;
    }
    return original;
#else
    for (int i = 0; i < 4; ++i) {
        if (strcmp(name,functions[i])) continue;
#ifdef QWEN_METAL_KEYS_BENCH
        if (!active) {
            prefix_qkv += i == 0;
            prefix_gate += i == 2;
        }
#endif
#ifdef QWEN_METAL_STRIDE_BENCH
        if (i == 0 || i == 2) {
            // The prefix runs once before begin_image. Paired diagnostics
            // always start with the base warm-up and share its prefix.
            if (!active) {
                if (current != (paired || sweep ? Base : selected)) fail(@"Unexpected prefix mode");
                (i == 0 ? prefix_qkv : prefix_gate)++;
            }
            if (original != states[Base][i] || !states[current][i])
                fail(@"Unexpected fused stride pipeline");
            if (padded(current,i == 2)) (i == 0 ? padded_qkv : padded_gate)++;
            if (!active) return states[current][i];
        }
#endif
        if (!active) return original;
        if (calls % 4 != i || original != states[Base][i] || !states[current][i])
            fail(@"Unexpected pipeline dispatch");
        ++calls;
        return states[current][i];
    }
    return original;
#endif
}

void end_image() {
    if (!active || calls != 4*(32 + (sweep ? 4*rounds*cases : 0)))
        fail(@"Incomplete projection coverage");
    active = false;
    ++forwards;
#ifdef QWEN_METAL_KEYS_BENCH
    check_keys();
#endif
#ifdef QWEN_METAL_STRIDE_BENCH
    if (prefix_qkv != 32 || prefix_gate != 31) fail(@"Unexpected fused prefix coverage");
    if (step == 7 && forwards == (paired ? 34 : 8))
        printf("[stride] prefix_qkv=%d prefix_gate=%d qkv_pad=%d gate_pad=%d\n",
               prefix_qkv,prefix_gate,padded_qkv,padded_gate);
#endif
#ifdef QWEN_METAL_STORE_BENCH
    if (prefix_qkv != 32 || prefix_gate != 31) fail(@"Unexpected fused prefix coverage");
#ifdef QWEN_METAL_COMBO_BENCH
    if (head_sdpa != head_rotate || token_sdpa != token_rotate ||
        head_sdpa+token_sdpa != forwards*calls/4 || scalar_down ||
        head_one+head_four != head_sdpa || vector_gate > vector_out ||
        (modes == head_modes && vector_out != vector_gate) ||
        (modes == token_modes && head_sdpa != 0) ||
        (modes == layout_modes && (vector_out != forwards*calls/4 || vector_down != vector_out)))
        fail(@"Incomplete fused layout coverage");
    if (modes == tile_modes) {
        int pairs = 0;
        for (int n : tile_pairs) pairs += n;
        if (head_sdpa || pairs != token_sdpa || pairs != vector_out ||
            vector_gate != tile_pairs[Base] || vector_down != tile_pairs[Base])
            fail(@"Incomplete MLP tile coverage");
        if (step == 7 && forwards == (paired ? replay_passes : 8)) {
            printf("[tiles]");
            for (int i = 0; i < Count; ++i) printf(" %s=%d",mode_name(i),tile_pairs[i]);
            putchar('\n');
        }
    }
    if (modes == layout_modes && step == 7 && forwards == (paired ? replay_passes : 8))
        printf("[layout] token1=%d head1=%d head4=%d\n",token_sdpa,head_one,head_four);
    if (step == 7 && forwards == (paired ? replay_passes : 8))
        printf("[combo] prefix_qkv=%d prefix_gate=%d token=%d heads=%d rotate_out=%d rotate_heads=%d "
               "out_v4=%d guvec4=%d down_v4=%d\n",prefix_qkv,prefix_gate,token_sdpa,head_sdpa,
               token_rotate,head_rotate,vector_out,vector_gate,vector_down);
#else
    if (step == 7 && forwards == (paired ? 34 : 8))
        printf("[stores] prefix_qkv=%d prefix_gate=%d guvec4=%d down_v4=%d tgwide=%d\n",
               prefix_qkv,prefix_gate,vector_gate,vector_down,scalar_down);
#endif
#endif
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
#ifdef QWEN_METAL_STORE_BENCH
    const char* gate = gate_kernel(current);
#else
    const char* gate = functions[2];
#endif
    const char* sdpa = "attention_sdpa";
#ifdef QWEN_METAL_COMBO_BENCH
    if (head_major(current)) sdpa = "attention_sdpa_head_major";
#endif
    printf("[pipeline-block] step=%d block=%d round=%d slot=%d mode=%s "
           "qkv=%.6f out=%.6f gate=%.6f down=%.6f sdpa=%.6f wall=%.6f",
           step+1,block,round,slot,index == Count ? "repeat" : mode_name(index),
           ms("qkv_local_grouped"),ms("attention_out"),ms(gate),
           ms("mlp_down"),ms(sdpa),wall_ms);
#ifdef QWEN_METAL_COMBO_BENCH
    printf(" rotate=%.6f",ms(head_major(current) ? "rotate_heads" : "rotate_out"));
#endif
    putchar('\n');
}
} // namespace dit_pipeline
