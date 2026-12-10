#import <Foundation/Foundation.h>
#import <mach-o/getsect.h>
#import <mach-o/ldsyms.h>
#include "runtime.h"
#include <map>
#include <cstring>

namespace {
[[noreturn]] void fail(NSString* message) {
    fprintf(stderr, "[Metal] %s\n", message.UTF8String);
    exit(EXIT_FAILURE);
}
struct Context {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLCommandBuffer> pending;
    id<MTLBuffer> unused_argument;
    unsigned count = 0;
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
        auto section = getsectiondata(&_mh_execute_header, "__TEXT", "__qwen_kernels", &size);
        NSString* source = [[NSString alloc] initWithBytes:section length:size encoding:NSUTF8StringEncoding];
        NSError* error = nil;
        library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library)
            fail(error.localizedDescription);
        if (!queue || !unused_argument)
            fail(@"Could not initialize Metal command resources.");
    }
    void sync() {
        if (!pending)
            return;
        [pending commit];
        [pending waitUntilCompleted];
        if (pending.status == MTLCommandBufferStatusError)
            fail(pending.error.localizedDescription);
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

const char* metal_device_name() { return ctx().device.name.UTF8String; }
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
    memcpy(dst, src, bytes);
}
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
    if (!c.pending)
        c.pending = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [c.pending computeCommandEncoder];
    if (!enc)
        fail([@"Could not encode " stringByAppendingString:key]);
    enc.label = key;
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
void end_encoding(id<MTLComputeCommandEncoder> enc) {
    [enc endEncoding];
    if (++ctx().count >= 16)
        ctx().sync();
}
} // namespace metal
