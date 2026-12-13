#pragma once
// Included inside dit_pipeline in the Metal runtime translation unit.
static int prefix_qkv, prefix_gate, keys, attention_calls[Count];

// Check the real graph path. A fallback to the scalar attention shader must
// fail the run even if its output happens to match.
static void record_attention(int rows, int logical, int physical) {
    if (!active || calls % 4 != 1 || rows != 8664 || logical <= rows ||
        (keys && keys != logical) || physical != pitch(logical,current))
        fail(@"Unexpected image attention layout");
    keys = logical;
    ++attention_calls[current];
}

static void check_keys() {
    if (prefix_qkv != 32 || prefix_gate != 31)
        fail(@"Unexpected fused prefix coverage");
    if (forwards != (paired ? 34 : 8)) return;
    int total = 0;
    for (int m = 0; m < Count; ++m) total += attention_calls[m];
    if (total != 32 * forwards + samples * cases * rounds)
        fail(@"Incomplete image SDPA coverage");
    printf("[keys] prefix_qkv=%d prefix_gate=%d logical=%d",prefix_qkv,prefix_gate,keys);
    for (int m = 0; m < Count; ++m)
        printf(" %s=%d/%d",names[m],pitch(keys,Mode(m)),attention_calls[m]);
    printf("\n");
}

// One reusable additive BF16 mask per graph, broadcast across heads and queries.
// Values are +0 for every real position, -infinity for every guard position.
struct KeyMask {
    MPSGraphTensor* tensor;
    MPSGraphTensorData* data;

    void create(MPSGraph* graph, int logical, int physical) {
        MPSShape* shape = @[@1,@1,@1,@(physical)];
        std::vector<uint16_t> values(physical,0);
        std::fill(values.begin()+logical,values.end(),uint16_t(0xff80));
        auto buffer = [ctx().device newBufferWithBytes:values.data() length:values.size()*sizeof(uint16_t)
                                               options:MTLResourceStorageModeShared];
        if (!buffer) fail(@"Could not create attention mask");
        tensor = [graph placeholderWithShape:shape dataType:MPSDataTypeBFloat16 name:nil];
        data = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:shape dataType:MPSDataTypeBFloat16];
    }
};
