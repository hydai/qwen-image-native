// Each group owns one quantized SDPA output row. Save the projection input
// exactly and optionally measure drift against the preceding fresh step.
kernel void temporal_save(device const char* x BUF(0), device const float* scale BUF(1),
                          device char* last BUF(2), device float* last_scale BUF(3),
                          device float2* errors BUF(4), constant int& compare BUF(5),
                          uint row GROUP, uint tid LANE) {
    threadgroup float sums[8];
    float now = scale[row], before = compare ? last_scale[row] : 0.f;
    float norm = 0, diff = 0;
    for (uint j = row*4096 + tid; j < (row+1)*4096; j += 256) {
        char code = x[j];
        if (compare) {
            float y = float(code) * now;
            float d = y - float(last[j]) * before;
            diff += d*d;
            norm += y*y;
        }
        last[j] = code;
    }
    if (compare) {
        diff = group_sum(diff,tid,sums);
        norm = group_sum(norm,tid,sums);
        // Every lane must read the old scale before lane zero replaces it.
        threadgroup_barrier(mem_flags::mem_device);
        if (!tid) errors[row] = float2(diff,norm);
    }
    if (!tid) last_scale[row] = now;
}
