#import <Foundation/Foundation.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <mach-o/getsect.h>
#import <mach-o/ldsyms.h>
#include "runtime.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {
[[noreturn]] void fail(NSString* message) {
    fprintf(stderr, "[Metal] %s\n", message.UTF8String);
    exit(EXIT_FAILURE);
}
struct Context {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    MPSCommandBuffer* pending;
#ifdef QWEN_METAL_THROUGHPUT_BENCH
    id<MTLCommandQueue> attention_queue;
    id<MTLEvent> heads_ready, attention_done;
    uint64_t sequence = 0;
    std::vector<id<MTLCommandBuffer>> submitted;
#endif
    id<MTLBuffer> unused_argument;
    unsigned count = 0;
    bool wide_down = false;
    bool latency_trial = false;
    MetalDiTProfile profile = MetalDiTProfile::Off;
    id<MTLCommandBuffer> profile_first;
    const char* profile_label = nullptr;
    std::map<std::string, std::vector<double>> op_ms;
    unsigned batches = 0;
    double previous_end = 0, gap_ms = 0, span_ms = 0;
    std::map<uintptr_t, id<MTLBuffer>> buffers;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines = [NSMutableDictionary new];

    Context() {
        if (!device)
            fail(@"No Metal GPU is visible to this process.");
        if (![device supportsFamily:MTLGPUFamilyApple7])
            fail(@"An Apple silicon GPU with Metal support is required.");
        queue = [device newCommandQueue];
        // Metal requires every declared buffer slot to be bound. Dispatch
        // flags tell kernels which optional arguments they may access.
        unused_argument = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        unsigned long size = 0;
        auto start = std::chrono::steady_clock::now();
        bool precompiled = false;
        auto section = getsectiondata(&_mh_execute_header, "__TEXT", "__qwen_kernels", &size);
        NSString* source = [[NSString alloc] initWithBytes:section length:size encoding:NSUTF8StringEncoding];
        NSError* error = nil;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.4, *)) {
            if ([device supportsFamily:MTLGPUFamilyMetal4]) {
#ifdef QWEN_PRECOMPILED_METAL
                unsigned long bytes = 0;
                auto binary = getsectiondata(&_mh_execute_header, "__TEXT", "__qwen_metallib", &bytes);
                if (binary && bytes) {
                    auto data = dispatch_data_create(binary, bytes, nullptr, ^{});
                    library = [device newLibraryWithData:data error:&error];
                    precompiled = library != nil;
                }
#endif
                if (!library) {
                    MTLCompileOptions* options = [MTLCompileOptions new];
                    options.languageVersion = MTLLanguageVersion4_0;
                    options.preprocessorMacros = @{@"QWEN_TENSOR_INT8": @1};
                    library = [device newLibraryWithSource:source options:options error:&error];
                }
                id<MTLFunction> fn = [library newFunctionWithName:@"project_int8"];
                id<MTLComputePipelineState> pipeline =
                    fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
                if (pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 128)
                    pipelines[@"project_int8"] = pipeline;
                if (!pipelines[@"project_int8"]) {
                    NSString* reason = error.localizedDescription ?: @"unsupported pipeline";
                    fprintf(stderr, "[Metal] INT8 tensor kernel unavailable: %s\n", reason.UTF8String);
                    library = nil;
                    precompiled = false;
                }
            }
        }
#endif
        if (!library)
            library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library)
            fail(error.localizedDescription);
        if (!queue || !unused_argument)
            fail(@"Could not initialize Metal command resources.");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        printf("[Metal] Kernel library=%s, library and initial pipeline %.3f ms\n",
               precompiled ? "metallib" : "source", ms);
    }
    MPSCommandBuffer* command_buffer() {
        if (!pending) {
            pending = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
            // MPSGraph can commit internal buffers. Keep the first buffer of the batch.
            if (profile != MetalDiTProfile::Off) profile_first = pending.rootCommandBuffer;
        }
        return pending;
    }
    void finish_dispatch(const char* name) {
        if (profile == MetalDiTProfile::Operators && !profile_label) profile_label = name;
        if (++count >= 16 || profile == MetalDiTProfile::Operators)
            sync();
    }
    void sync() {
        if (!pending)
            return;
        id<MTLCommandBuffer> last = profile_first ? pending.rootCommandBuffer : nil;
        [pending commit];
        [pending waitUntilCompleted];
        if (pending.status == MTLCommandBufferStatusError)
            fail(pending.error.localizedDescription);
#ifdef QWEN_METAL_THROUGHPUT_BENCH
        for (auto buffer : submitted) {
            [buffer waitUntilCompleted];
            if (buffer.status == MTLCommandBufferStatusError) fail(buffer.error.localizedDescription);
        }
        submitted.clear();
#endif
        if (profile_first) {
            double start = profile_first.GPUStartTime, end = last.GPUEndTime;
            if (start <= 0 || end < start) fail(@"Missing Metal GPU timestamps.");
            if (previous_end) gap_ms += std::max(0., start - previous_end) * 1000.;
            double elapsed = (end - start) * 1000.;
            span_ms += elapsed;
            previous_end = end;
            ++batches;
            if (profile_label) op_ms[profile_label].push_back(elapsed);
            profile_first = nil;
            profile_label = nullptr;
        }
        pending = nil;
        count = 0;
    }
    auto allocation(const void* ptr, size_t bytes) {
        auto addr = reinterpret_cast<uintptr_t>(ptr);
        auto it = buffers.upper_bound(addr);
        if (it == buffers.begin())
            fail(@"Unknown buffer address.");
        --it;
        auto offset = addr - it->first;
        if (offset >= it->second.length || bytes > it->second.length - offset)
            fail(@"Buffer view exceeds its allocation.");
        return it;
    }
};
Context& ctx() {
    static Context value;
    return value;
}
} // namespace

void metal_begin_dit_profile(MetalDiTProfile mode) {
    auto& c = ctx();
    c.sync();
    c.profile = mode;
    c.batches = 0;
    c.previous_end = c.gap_ms = c.span_ms = 0;
    c.op_ms.clear();
}
void metal_end_dit_profile() {
    auto& c = ctx();
    c.sync();
    if (c.profile == MetalDiTProfile::Batches) {
        printf("[DiT profile] %u batches, %.3f ms in batch spans, %.3f ms between batches\n",
               c.batches, c.span_ms, c.gap_ms);
    } else {
        for (auto& [name, times] : c.op_ms) {
            std::sort(times.begin(), times.end());
            const size_t n = times.size();
            printf("[DiT profile] %s: %zu dispatches, median %.3f ms\n", name.c_str(), n,
                   (times[(n - 1) / 2] + times[n / 2]) * 0.5);
        }
    }
    c.profile = MetalDiTProfile::Off;
}
void metal_label_projection(const char* name) {
    auto& c = ctx();
    if (c.profile == MetalDiTProfile::Operators) c.profile_label = name;
}
const char* metal_device_name() { return ctx().device.name.UTF8String; }
bool metal_has_int8_matmul() { return ctx().pipelines[@"project_int8"] != nil; }
static bool supports_threadgroup(NSString* name, NSUInteger threads) {
    auto& c = ctx();
    id<MTLComputePipelineState> p = c.pipelines[name];
    if (!p) {
        id<MTLFunction> fn = [c.library newFunctionWithName:name];
        p = fn ? [c.device newComputePipelineStateWithFunction:fn error:nullptr] : nil;
    }
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < threads) return false;
    c.pipelines[name] = p;
    return true;
}
bool metal_enable_latency_trial() {
    if (!metal_has_int8_matmul() ||
        !supports_threadgroup(@"rotate_ada", 256) ||
        !supports_threadgroup(@"rotate_out", 256) ||
        !supports_threadgroup(@"rotate_mlp", 768) ||
        !supports_threadgroup(@"dense_block_mm", 32) ||
        !supports_threadgroup(@"dense_block_conv", 32)) return false;
    ctx().latency_trial = true;
    return true;
}
bool metal_latency_trial() { return ctx().latency_trial; }
bool metal_has_dit_fused() {
    return metal_has_int8_matmul() && ctx().device.maxThreadgroupMemoryLength >= 64 * 128 * sizeof(int) &&
           supports_threadgroup(@"gate_paired_grouped", 128) && supports_threadgroup(@"qkv_local_grouped", 128);
}
bool metal_has_vae_head32() { return supports_threadgroup(@"vae_head32", 32); }
bool metal_has_mlp_row_quant() { return supports_threadgroup(@"mlp_row512", 512); }
bool metal_enable_wide_down() {
    auto& c = ctx();
    if (!metal_has_int8_matmul() || c.device.maxThreadgroupMemoryLength < 64 * 128 * sizeof(int) ||
        !supports_threadgroup(@"project_int8_wide_down", 128)) return false;
    c.wide_down = true;
    return true;
}
bool metal_uses_wide_down() { return ctx().wide_down; }
size_t metal_allocated_bytes() { return ctx().device.currentAllocatedSize; }
void hipDeviceSynchronize() {
    @autoreleasepool {
        ctx().sync();
    }
}

void* metal_alloc(size_t bytes) {
    @autoreleasepool {
        auto& c = ctx();
        id<MTLBuffer> buf = [c.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf)
            fail([NSString stringWithFormat:@"Could not allocate %zu bytes (device buffer limit %zu).", bytes,
                                            size_t(c.device.maxBufferLength)]);
        c.buffers.emplace(reinterpret_cast<uintptr_t>(buf.contents), buf);
        return buf.contents;
    }
}
void hipFree(void* ptr) {
    if (!ptr)
        return;
    hipDeviceSynchronize();
    if (!ctx().buffers.erase(reinterpret_cast<uintptr_t>(ptr)))
        fail(@"Unknown allocation in free.");
}
void hipMemset(void* ptr, int value, size_t bytes) {
    hipDeviceSynchronize();
    ctx().allocation(ptr, bytes);
    memset(ptr, value, bytes);
}
void hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind direction) {
    hipDeviceSynchronize();
    ctx().allocation(direction == hipMemcpyHostToDevice ? dst : src, bytes);
    if (metal_latency_trial() && direction == hipMemcpyHostToDevice && bytes >= 16 * 1024 * 1024) {
        // Touch disjoint pages on multiple cores when uploading large weights.
        size_t chunk = (bytes + 3) / 4;
        dispatch_apply(4, DISPATCH_APPLY_AUTO, ^(size_t i) {
            size_t offset = i * chunk;
            memcpy((char*)dst + offset, (const char*)src + offset, std::min(chunk, bytes - offset));
        });
    } else {
        memcpy(dst, src, bytes);
    }
}
// Copy each matching pair of 64-channel weight panels from the mapped
// checkpoint directly into the final shared buffer. Scales stay in file order.
int8_t* metal_upload_gate_pairs(const int8_t* gate_src, const int8_t* up_src) {
    constexpr size_t panel = 64 * 4096;
    constexpr size_t pairs = 12288 / 64;
    int8_t* dst;
    hipMalloc(&dst, 2*pairs*panel);
    dispatch_apply(4, DISPATCH_APPLY_AUTO, ^(size_t part) {
        for (size_t j = part*(pairs/4); j < (part+1)*(pairs/4); ++j) {
            memcpy(dst + 2*j*panel, gate_src + j*panel, panel);
            memcpy(dst + (2*j+1)*panel, up_src + j*panel, panel);
        }
    });
    return dst;
}

#ifdef QWEN_METAL_PIPELINE_BENCH
#include "bench_dit_pipeline_runtime.h"
#endif

namespace metal {
id<MTLComputeCommandEncoder> encoder(const char* name) {
    auto& c = ctx();
    NSString* key = @(name);
    id<MTLComputePipelineState> pipeline = c.pipelines[key];
    if (!pipeline) {
        id<MTLFunction> fn = [c.library newFunctionWithName:key];
        if (!fn)
            fail([@"Missing kernel " stringByAppendingString:key]);
        NSError* error = nil;
        pipeline = [c.device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline)
            fail(error.localizedDescription);
        if (pipeline.threadExecutionWidth != 32)
            fail([@"Expected a 32-lane SIMD group for " stringByAppendingString:key]);
        c.pipelines[key] = pipeline;
    }
    id<MTLComputeCommandEncoder> enc = [c.command_buffer() computeCommandEncoder];
    if (!enc)
        fail([@"Could not encode " stringByAppendingString:key]);
    enc.label = key;
#ifdef QWEN_METAL_PIPELINE_BENCH
    pipeline = dit_pipeline::choose(name,pipeline);
#endif
    [enc setComputePipelineState:pipeline];
    return enc;
}
void bind(id<MTLComputeCommandEncoder> enc, unsigned index, const void* ptr) {
    if (!ptr) {
        [enc setBuffer:ctx().unused_argument offset:0 atIndex:index];
        return;
    }
    auto it = ctx().allocation(ptr, 1);
    [enc setBuffer:it->second offset:reinterpret_cast<uintptr_t>(ptr) - it->first atIndex:index];
}
void end_encoding(id<MTLComputeCommandEncoder> enc, const char* name) {
    [enc endEncoding];
    ctx().finish_dispatch(name);
}
} // namespace metal

#ifdef QWEN_METAL_THROUGHPUT_BENCH
// One event per direction. Each producer signal covers the prefix and
// projection for a disjoint group. A final wait protects reuse of the inputs,
// all group buffers and the in-place quantizer on the original queue.
void metal_bench_pipeline(int groups, bool early, const std::function<void(int)>& project,
                          const std::function<void(int)>& attend) {
    @autoreleasepool {
        auto& c = ctx();
        if ((groups != 2 && groups != 4) || c.profile != MetalDiTProfile::Off)
            fail(@"Expected two or four unprofiled head groups.");
        if (!c.attention_queue) {
            c.attention_queue = [c.device newCommandQueue];
            c.heads_ready = [c.device newEvent];
            c.attention_done = [c.device newEvent];
            if (!c.attention_queue || !c.heads_ready || !c.attention_done)
                fail(@"Missing Metal queue or events for attention.");
        }
        // Keep the existing batch budget, but never flush inside either
        // command buffer. At most eight producer and four consumer encodes.
        unsigned before = c.count;
        c.count = 0;
        uint64_t first = c.sequence + 1;
        c.sequence += groups;
        for (int i = 0; i < groups; ++i) {
            project(i);
            [c.command_buffer().rootCommandBuffer encodeSignalEvent:c.heads_ready value:first+i];
        }
        c.submitted.push_back(c.pending.rootCommandBuffer);
        [c.pending commit];
        c.pending = [MPSCommandBuffer commandBufferFromCommandQueue:c.attention_queue];
        if (!c.pending) fail(@"Missing attention command buffer.");
        for (int i = 0; i < groups; ++i) {
            [c.pending.rootCommandBuffer encodeWaitForEvent:c.heads_ready value:early ? first+i : c.sequence];
            attend(i);
        }
        // MPSGraph may have advanced the wrapper to another command buffer.
        [c.pending.rootCommandBuffer encodeSignalEvent:c.attention_done value:c.sequence];
        c.submitted.push_back(c.pending.rootCommandBuffer);
        [c.pending commit];
        c.pending = nil;
        [c.command_buffer().rootCommandBuffer encodeWaitForEvent:c.attention_done value:c.sequence];
        c.count += before;
    }
}
#endif

bool metal_try_sdpa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                    int sq, int sk, int heads, bool head_major_output, int head_dim) {
#ifdef QWEN_METAL_THROUGHPUT_BENCH
    return metal_bench_sdpa(q,k,v,out,sq,sk,heads,head_major_output,head_dim,1);
}

bool metal_bench_sdpa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                      int sq, int sk, int heads, bool head_major_output, int head_dim, int batches) {
    if (batches <= 0 || heads % batches || (batches != 1 && !head_major_output)) return false;
#endif
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            auto& c = ctx();
            if (!metal_has_bf16_graph())
                return false;
            struct Graph {
                MPSGraph* graph;
                MPSGraphTensor *qt, *kt, *vt, *ot;
            };
#ifdef QWEN_METAL_COMBO_BENCH
            // Head-major 1x32 and 4x8 use different graph shapes even though
            // the shader reads the same contiguous order from both.
            const int batches = dit_pipeline::graph_batches(dit_pipeline::current);
            dit_pipeline::record_sdpa(sq,sk,heads,batches,head_major_output);
            static Graph cache[3]{};
            auto& [graph, qt, kt, vt, ot] = cache[!head_major_output ? 0 : batches == 1 ? 1 : 2];
            MPSShape* qs = @[@(batches), @(heads/batches), @(sq), @(head_dim)];
            MPSShape* ks = @[@(batches), @(heads/batches), @(sk), @(head_dim)];
#elif defined(QWEN_METAL_THROUGHPUT_BENCH)
            // A single graph call always processes all heads. Retain a graph
            // per layout so rotation cannot trigger recompilation every pass.
            using Key = std::tuple<int,int,int,int,int,bool>;
            static std::map<Key,Graph> graphs;
            auto& [graph, qt, kt, vt, ot] = graphs[{sq,sk,heads,head_dim,batches,head_major_output}];
            MPSShape* qs = @[@(batches), @(heads/batches), @(sq), @(head_dim)];
            MPSShape* ks = @[@(batches), @(heads/batches), @(sk), @(head_dim)];
#else
#ifdef QWEN_METAL_KEYS_BENCH
            if (head_major_output || heads != 32 || head_dim != 128) fail(@"Unexpected SDPA shape");
            const int logical = sk;
            const auto mode = dit_pipeline::current;
            sk = dit_pipeline::pitch(logical,mode);
            static Graph cache[dit_pipeline::Count]{};
            static dit_pipeline::KeyMask masks[dit_pipeline::Count]{};
            auto& [graph, qt, kt, vt, ot] = cache[mode];
            auto& mask = masks[mode];
#else
            static Graph cache[2]{};
            auto& [graph, qt, kt, vt, ot] = cache[head_major_output];
#endif
            MPSShape* qs = @[@1, @(heads), @(sq), @(head_dim)];
            MPSShape* ks = @[@1, @(heads), @(sk), @(head_dim)];
#endif
            auto data = [&](const uint16_t* ptr, MPSShape* shape) -> MPSGraphTensorData* {
                // TensorData starts at the buffer base. Use the shader for offset views.
                auto it = c.buffers.find(reinterpret_cast<uintptr_t>(ptr));
                if (it == c.buffers.end())
                    return nil;
                return [[MPSGraphTensorData alloc] initWithMTLBuffer:it->second shape:shape dataType:MPSDataTypeBFloat16];
            };
            auto q_data = data(q, qs), k_data = data(k, ks), v_data = data(v, ks);
            auto out_data = data(out, head_major_output ? qs : @[@1, @(sq), @(heads), @(head_dim)]);
            if (!q_data || !k_data || !v_data || !out_data)
                return false;
            if (![qt.shape isEqual:qs] || ![kt.shape isEqual:ks]) {
                graph = [MPSGraph new];
                graph.options = MPSGraphOptionsNone;
                qt = [graph placeholderWithShape:qs dataType:MPSDataTypeBFloat16 name:nil];
                kt = [graph placeholderWithShape:ks dataType:MPSDataTypeBFloat16 name:nil];
                vt = [graph placeholderWithShape:ks dataType:MPSDataTypeBFloat16 name:nil];
                const float scale = 1.f / std::sqrt(float(head_dim));
                MPSGraphTensor* attn;
#ifdef QWEN_METAL_KEYS_BENCH
                if (mode != dit_pipeline::Base) {
                    mask.create(graph,logical,sk);
                    attn = [graph scaledDotProductAttentionWithQueryTensor:qt keyTensor:kt valueTensor:vt
                                                               maskTensor:mask.tensor scale:scale name:nil];
                } else
#endif
                    attn = [graph scaledDotProductAttentionWithQueryTensor:qt keyTensor:kt valueTensor:vt
                                                                    scale:scale name:nil];
                ot = head_major_output ? attn : [graph transposeTensor:attn dimension:1 withDimension:2 name:nil];
            }
            // MPSGraph can commit and continue encoding. Keep the wrapper in
            // the context so subsequent shaders and waits use its current buffer.
#ifdef QWEN_METAL_KEYS_BENCH
            NSDictionary* feeds = mode == dit_pipeline::Base ? @{qt: q_data, kt: k_data, vt: v_data}
                : @{qt: q_data, kt: k_data, vt: v_data, mask.tensor: mask.data};
            dit_pipeline::record_attention(sq,logical,sk);
#else
            auto feeds = @{qt: q_data, kt: k_data, vt: v_data};
#endif
            [graph encodeToCommandBuffer:c.command_buffer()
                                   feeds:feeds
                        targetOperations:nil
                       resultsDictionary:@{ot: out_data}
                     executionDescriptor:nil];
            c.finish_dispatch(head_major_output ? "attention_sdpa_head_major" : "attention_sdpa");
            return true;
        }
    }
#endif
    return false;
}

bool metal_has_bf16_graph() {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *))
        return [ctx().device supportsFamily:MTLGPUFamilyApple9];
#endif
    return false;
}

bool metal_select_vae_attention(std::string_view name, MetalVAEAttention& mode) {
    if (name == "native") mode = MetalVAEAttention::Native;
    else if (name == "sdpa" && metal_has_bf16_graph()) mode = MetalVAEAttention::SDPA;
    else if (name == "tiled" && metal_has_int8_matmul()) mode = MetalVAEAttention::Tiled;
    else {
        fprintf(stderr, "Expected native, sdpa (Apple GPU family 9+, macOS 15+), or tiled (Metal 4 tensor pipeline).\n");
        return false;
    }
    return true;
}

struct MetalVAEConvolutions::Cache {
    struct Conv {
        MPSGraph* graph;
        MPSGraphTensor *x, *weight, *bias, *residual, *out;
    };
    std::map<std::array<int, 6>, Conv> graphs;
};

MetalVAEConvolutions::MetalVAEConvolutions() = default;
MetalVAEConvolutions::~MetalVAEConvolutions() = default;

void MetalVAEConvolutions::run(const uint16_t* x, const uint16_t* weights, const float* bias,
                               const uint16_t* residual, uint16_t* out, int h, int w, int ci, int co, bool up) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            auto& c = ctx();
            MPSShape* xs = @[@1, @(h), @(w), @(ci)];
            MPSShape* ws = @[@(co), @(ci), @3, @3];
            MPSShape* os = @[@1, @(up ? 2 * h : h), @(up ? 2 * w : w), @(co)];
            MPSShape* bs = @[@(co)];
            // Weights are model inputs so blocks of the same shape share one graph.
            if (!cache) cache = std::make_unique<Cache>();
            auto& cv = cache->graphs[{h, w, ci, co, up, residual != nullptr}];
            if (!cv.graph) {
                MPSGraph* g = [MPSGraph new];
                cv.graph = g;
                g.options = MPSGraphOptionsNone;
                cv.x = [g placeholderWithShape:xs dataType:MPSDataTypeBFloat16 name:nil];
                cv.weight = [g placeholderWithShape:ws dataType:MPSDataTypeBFloat16 name:nil];
                cv.bias = [g placeholderWithShape:bs dataType:MPSDataTypeFloat32 name:nil];
                auto input = cv.x;
                if (up) {
                    // Repeat pixels on integer coordinates before zero-padded convolution.
                    input = [g reshapeTensor:input withShape:@[@1, @(h), @1, @(w), @1, @(ci)] name:nil];
                    input = [g broadcastTensor:input toShape:@[@1, @(h), @2, @(w), @2, @(ci)] name:nil];
                    input = [g reshapeTensor:input withShape:@[@1, @(2 * h), @(2 * w), @(ci)] name:nil];
                }
                auto desc = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1
                    dilationRateInX:1 dilationRateInY:1 groups:1 paddingLeft:1 paddingRight:1
                    paddingTop:1 paddingBottom:1 paddingStyle:MPSGraphPaddingStyleExplicit
                    dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
                auto toFloat = [&](MPSGraphTensor* t) { return [g castTensor:t toType:MPSDataTypeFloat32 name:nil]; };
                auto y = [g convolution2DWithSourceTensor:toFloat(input) weightsTensor:toFloat(cv.weight)
                                               descriptor:desc name:nil];
                y = [g additionWithPrimaryTensor:y secondaryTensor:cv.bias name:nil];
                if (residual) {
                    cv.residual = [g placeholderWithShape:os dataType:MPSDataTypeBFloat16 name:nil];
                    y = [g additionWithPrimaryTensor:y secondaryTensor:toFloat(cv.residual) name:nil];
                }
                cv.out = [g castTensor:y toType:MPSDataTypeBFloat16 name:nil];
            }
            auto data = [&](const void* ptr, MPSGraphTensor* tensor) {
                auto buf = c.buffers.at(reinterpret_cast<uintptr_t>(ptr));
                return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:tensor.shape dataType:tensor.dataType];
            };
            NSMutableDictionary* feeds = [@{cv.x: data(x, cv.x), cv.weight: data(weights, cv.weight),
                                            cv.bias: data(bias, cv.bias)} mutableCopy];
            if (residual)
                feeds[cv.residual] = data(residual, cv.residual);
            [cv.graph encodeToCommandBuffer:c.command_buffer() feeds:feeds targetOperations:nil
                          resultsDictionary:@{cv.out: data(out, cv.out)} executionDescriptor:nil];
            c.finish_dispatch("vae_conv");
            return;
        }
    }
#endif
    fail(@"MPSGraph VAE convolution is unavailable on this device.");
}
