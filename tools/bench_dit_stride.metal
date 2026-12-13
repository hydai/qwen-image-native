#ifdef QWEN_TENSOR_INT8
// Keep K=4096 for both the tight view and the 256-byte guard.
#define STRIDE_KERNELS(qkv, gate, gap) \
    template [[host_name(qkv)]] kernel void attention_qkv<true, false, 1, 8, false, 32, 1, gap, 4096, dynamic_extent>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device ushort*, device ushort*, device const float*, device const float*, device const float*, \
        device const float*, constant int&, constant int&, constant float&, uint2, uint); \
    template [[host_name(gate)]] kernel void combined_gate<true, true, gap, 4096, dynamic_extent>( \
        device int8_t*, device const float*, device int8_t*, device const float*, \
        device ushort*, constant int&, uint2, uint)
STRIDE_KERNELS("qkv_view", "gate_view", 0);
STRIDE_KERNELS("qkv_pad", "gate_pad", 256);
#undef STRIDE_KERNELS
#endif
