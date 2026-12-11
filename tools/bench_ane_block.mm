#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#include "bench_ane_block.h"
#include "metal/runtime.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
std::runtime_error failure(NSString* stage, NSError* error) {
    return std::runtime_error([[NSString stringWithFormat:@"%@: %@", stage, error] UTF8String]);
}

struct Surface {
    MLMultiArray* array;
    id<MTLTexture> texture;

    Surface(NSArray<NSNumber*>* shape, id<MTLDevice> device) {
        if (shape.count != 4 || shape[0].intValue != 1 || shape[2].intValue != 1)
            throw std::runtime_error("Expected [1,C,1,T] FP16 Core ML tensor");
        int width = shape[3].intValue, height = shape[1].intValue;
        CVPixelBufferRef pixel = nullptr;
        NSDictionary* attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey: @{},
                                (id)kCVPixelBufferMetalCompatibilityKey: @YES};
        CVReturn err = CVPixelBufferCreate(nullptr, width, height, kCVPixelFormatType_OneComponent16Half,
                                           (__bridge CFDictionaryRef)attrs, &pixel);
        if (err != kCVReturnSuccess) throw std::runtime_error("Cannot create IOSurface-backed pixel buffer");
        array = [[MLMultiArray alloc] initWithPixelBuffer:pixel shape:shape];
        auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                    width:width height:height mipmapped:NO];
        descriptor.storageMode = MTLStorageModeShared;
        descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        texture = [device newTextureWithDescriptor:descriptor iosurface:CVPixelBufferGetIOSurface(pixel) plane:0];
        CVPixelBufferRelease(pixel);
        if (!texture || !array) throw std::runtime_error("Cannot share projection surface with Metal");
    }
};

int check_plan(NSURL* url, MLModelConfiguration* config, int parts, bool w4a4_down) {
    auto ready = dispatch_semaphore_create(0);
    __block MLComputePlan* plan = nil;
    __block NSError* error = nil;
    [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:^(MLComputePlan* p, NSError* e) {
        plan = p;
        error = e;
        dispatch_semaphore_signal(ready);
    }];
    dispatch_semaphore_wait(ready, DISPATCH_TIME_FOREVER);
    if (!plan) throw failure(@"compute plan", error);
    int convolutions = 0, splits = 0, additions = 0;
    for (MLModelStructureProgramOperation* op in plan.modelStructure.program.functions[@"main"].block.operations) {
        NSString* name = [op.operatorName componentsSeparatedByString:@"."].lastObject;
        const bool conv = [name isEqual:@"conv"];
        const bool split = w4a4_down && [name isEqual:@"split"];
        const bool add = w4a4_down && [name isEqual:@"add"];
        if (!conv && !split && !add && ![name isEqual:@"quantize"] && ![name isEqual:@"dequantize"]) continue;
        auto usage = [plan computeDeviceUsageForMLProgramOperation:op];
        if (![usage.preferredComputeDevice isKindOfClass:MLNeuralEngineComputeDevice.class]) {
            auto supported = [NSMutableArray<NSString*> array];
            for (id<MLComputeDeviceProtocol> device in usage.supportedComputeDevices)
                [supported addObject:NSStringFromClass(object_getClass(device))];
            auto message = [NSString stringWithFormat:@"Plan did not select ANE for %@ %@ (preferred=%@, supported=%@)",
                            url.lastPathComponent, name, NSStringFromClass(usage.preferredComputeDevice.class) ?: @"none",
                            [supported componentsJoinedByString:@","]];
            throw std::runtime_error(message.UTF8String);
        }
        convolutions += conv;
        splits += split;
        additions += add;
    }
    const bool ordinary = convolutions == parts && splits == 0 && additions == 0;
    const bool split_down = w4a4_down && convolutions == 96 && splits == 1 && additions == 95;
    if (!ordinary && !split_down) throw std::runtime_error("Unexpected projection structure in compute plan");
    return convolutions;
}

struct Linear {
    MLModel* model;
    std::unique_ptr<Surface> input;
    std::vector<Surface> outputs;
    NSArray<NSString*>* output_keys;
    MLDictionaryFeatureProvider* features;
    MLPredictionOptions* options;
    int tile;

    Linear(NSURL* url, id<MTLDevice> device, int k, int n, int parts, bool w4a4_down) {
        auto config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError* error = nil;
        auto start = Clock::now();
        model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!model) throw failure(url.path, error);
        double load_ms = elapsed(start);
        start = Clock::now();
        int convolutions = check_plan(url, config, parts, w4a4_down);
        double plan_ms = elapsed(start);
        start = Clock::now();
        auto x = model.modelDescription.inputDescriptionsByName[@"x"].multiArrayConstraint;
        if (x.shape.count != 4 || x.shape[1].intValue != k || x.dataType != MLMultiArrayDataTypeFloat16)
            throw std::runtime_error("Unexpected projection input");
        tile = x.shape[3].intValue;
        input = std::make_unique<Surface>(x.shape, device);
        features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": input->array} error:&error];
        if (!features) throw failure(@"input features", error);
        options = [MLPredictionOptions new];
        NSMutableDictionary* backings = [NSMutableDictionary dictionary];
        auto descriptions = model.modelDescription.outputDescriptionsByName;
        if (descriptions.count != size_t(parts)) throw std::runtime_error("Unexpected projection output count");
        auto keys = [NSMutableArray<NSString*> arrayWithCapacity:parts];
        for (int i = 0; i < parts; ++i) {
            NSString* key = w4a4_down ? descriptions.allKeys.firstObject : [NSString stringWithFormat:@"y%d", i];
            [keys addObject:key];
            auto y = descriptions[key].multiArrayConstraint;
            if (y.shape.count != 4 || y.shape[1].intValue != n || y.shape[3].intValue != tile ||
                y.dataType != MLMultiArrayDataTypeFloat16)
                throw std::runtime_error("Unexpected projection output");
            outputs.emplace_back(y.shape, device);
            backings[key] = outputs.back().array;
        }
        output_keys = keys;
        options.outputBackings = backings;
        printf("[ANE load] %s tile=%d load=%.3f plan=%.3f surfaces=%.3f ms planned_ane_convs=%d\n",
               url.lastPathComponent.UTF8String, tile, load_ms, plan_ms, elapsed(start), convolutions);
    }

    void predict() {
        NSError* error = nil;
        auto result = [model predictionFromFeatures:features options:options error:&error];
        if (!result) throw failure(@"prediction", error);
        for (size_t i = 0; i < outputs.size(); ++i) {
            auto array = [result featureValueForName:output_keys[i]].multiArrayValue;
            if (array != outputs[i].array && (!array.pixelBuffer ||
                CVPixelBufferGetIOSurface(array.pixelBuffer) != CVPixelBufferGetIOSurface(outputs[i].array.pixelBuffer)))
                throw std::runtime_error("Core ML did not return the requested IOSurface output");
        }
    }
};

const char* labels[] = {"qkv", "attention_out", "gate_up", "mlp_down"};
std::array<std::unique_ptr<Linear>, 4> models;
int mask = 0, seen = 0;
struct Times { double pack = 0, predict = 0, unpack = 0; int calls = 0; } times;

float bf16(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}
void compare(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, int mode) {
    double a2 = 0, b2 = 0, ab = 0, e2 = 0, maximum = 0;
    size_t different = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = bf16(ref[i]), b = bf16(got[i]), e = b-a;
        if (!std::isfinite(e)) throw std::runtime_error("Non-finite block output");
        a2 += a*a; b2 += b*b; ab += a*b; e2 += e*e;
        maximum = std::max(maximum, std::abs(e));
        different += got[i] != ref[i];
    }
    printf("[ANE output] mask=%d changed=%zu/%zu rmse=%.8g relative_rms=%.8g max_abs=%.8g cosine=%.9f\n",
           mode, different, ref.size(), sqrt(e2/ref.size()), sqrt(e2/a2), maximum, ab/sqrt(a2*b2));
}
}

bool ane_emulates_w4a4_down() {
    static const bool enabled = [] {
        const char* value = getenv("QWEN_ANE_W4A4_DOWN");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool ane_projection(const char* label, const void* x, const float* xs, const float* ws,
                    void* out, const void* second, uint16_t* third, const Projection& p) {
    if (!mask) return false;
    int index = 0;
    while (index < 4 && strcmp(label, labels[index])) ++index;
    if (index == 4 || !(mask & (1 << index))) return false;
    const bool a4 = ane_emulates_w4a4_down();
    if ((a4 ? (index != 3 || p.group_size != 128 || p.has_low_rank) : p.group_size != 0) ||
        (seen & (1 << index)))
        throw std::runtime_error("Unexpected projection in replay");
    seen |= 1 << index;
    auto& layer = *models[index];
    if (layer.input->texture.height != size_t(p.k) || layer.outputs.front().texture.height != size_t(p.n))
        throw std::runtime_error("Live projection shape differs from the Core ML model");
    hipDeviceSynchronize(); // Charge prior GPU work to the block, outside the transfer breakdown.
    for (int offset = 0; offset < p.m; offset += layer.tile) {
        @autoreleasepool {
            auto start = Clock::now();
            const char* pack = a4 ? "ane_pack_a4" : "ane_pack";
            auto enc = metal::encoder(pack);
            metal::bind(enc, 0, x);
            metal::argument(enc, 1, p.m);
            metal::argument(enc, 2, p.k);
            metal::argument(enc, 3, offset);
            if (a4) metal::bind(enc, 4, xs);
            [enc setTexture:layer.input->texture atIndex:0];
            auto group = MTLSizeMake(32, 8, 1);
            [enc dispatchThreads:MTLSizeMake(p.k, layer.tile, 1) threadsPerThreadgroup:group];
            metal::end_encoding(enc, pack);
            hipDeviceSynchronize();
            times.pack += elapsed(start);
            start = Clock::now();
            layer.predict();
            times.predict += elapsed(start);
            ++times.calls;

            start = Clock::now();
            enc = metal::encoder("ane_unpack");
            metal::bind(enc, 0, out);
            metal::bind(enc, 1, second);
            metal::bind(enc, 2, third);
            metal::bind(enc, 3, xs);
            metal::bind(enc, 4, ws);
            metal::argument(enc, 5, p);
            metal::argument(enc, 6, offset);
            [enc setTexture:layer.outputs.front().texture atIndex:0];
            [enc setTexture:layer.outputs.back().texture atIndex:1];
            [enc dispatchThreads:MTLSizeMake(p.n, std::min(layer.tile, p.m-offset), 1) threadsPerThreadgroup:group];
            metal::end_encoding(enc, "ane_unpack");
            hipDeviceSynchronize();
            times.unpack += elapsed(start);
        }
    }
    return true;
}

void run_ane_block(uint16_t* x, int rows, int step, bool apply, const std::function<void()>& run) {
    if (!apply && step != 2) { run(); return; }
    if (@available(macOS 14.4, *)) {
        const int first = ane_emulates_w4a4_down() ? 3 : 0;
        const int all = ane_emulates_w4a4_down() ? 8 : 15;
        if (!models[first]) {
            auto root = [NSURL fileURLWithPath:@(getenv("QWEN_ANE_MODELS")) isDirectory:YES];
            auto device = MTLCreateSystemDefaultDevice();
            hipDeviceSynchronize();
            for (int i = first; i < 4; ++i) {
                auto file = [NSString stringWithFormat:@"%s.mlmodelc", labels[i]];
                models[i] = std::make_unique<Linear>([root URLByAppendingPathComponent:file], device,
                    i == 3 ? 12288 : 4096, i == 0 || i == 2 ? 12288 : 4096, i == 2 ? 2 : 1, first == 3);
            }
        }
        if (apply) {
            times = {}; seen = 0; mask = all;
            run();
            mask = 0;
            if (seen != all) throw std::runtime_error("Incomplete hybrid block");
            printf("[ANE apply] step=%d calls=%d rows=%d\n", step, times.calls, rows);
            return;
        }
        std::vector<uint16_t> original(size_t(rows)*4096);
        const size_t bytes = original.size()*sizeof(uint16_t);
        hipMemcpy(original.data(), x, bytes, hipMemcpyDeviceToHost);
        const std::vector<int> modes = ane_emulates_w4a4_down() ? std::vector<int>{0, 8}
                                                               : std::vector<int>{0, 1, 2, 4, 8, 15};
        std::vector<std::vector<uint16_t>> results(modes.size());
        for (int round=-1; round<6; ++round) {
            for (size_t slot=0; slot<modes.size(); ++slot) {
                size_t i = (slot+std::max(round,0))%modes.size();
                hipMemcpy(x, original.data(), bytes, hipMemcpyHostToDevice);
                times = {}; seen = 0; mask = modes[i];
                auto start = Clock::now();
                run();
                hipDeviceSynchronize();
                double wall = elapsed(start);
                mask = 0;
                if (seen != modes[i]) throw std::runtime_error("Missing ANE projection");
                printf("[ANE block] round=%d mask=%d rows=%d wall=%.3f pack=%.3f predict=%.3f unpack=%.3f calls=%d\n",
                       round, modes[i], rows, wall, times.pack, times.predict, times.unpack, times.calls);
                if (round < 0) {
                    results[i].assign(x, x + original.size());
                    compare(results[0], results[i], modes[i]);
                } else if (memcmp(x, results[i].data(), bytes)) {
                    throw std::runtime_error("Block replay changed between identical inputs");
                }
                fflush(stdout);
            }
        }
        hipMemcpy(x, results[0].data(), bytes, hipMemcpyHostToDevice);
        for (auto& model : models) model.reset();
    } else {
        throw std::runtime_error("ANE compute plan inspection requires macOS 14.4 or later");
    }
}
