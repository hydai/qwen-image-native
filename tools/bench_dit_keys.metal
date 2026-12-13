#ifdef QWEN_TENSOR_INT8
#define ALIGNED_KEYS(name, alignment) \
    template [[host_name(name)]] kernel void attention_qkv<true, false, 1, 8, false, 32, alignment>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device ushort*, device ushort*, device const float*, device const float*, device const float*, \
        device const float*, constant int&, constant int&, constant float&, uint2, uint)
ALIGNED_KEYS("qkv_keys32", 32);
ALIGNED_KEYS("qkv_keys64", 64);
ALIGNED_KEYS("qkv_keys128", 128);
#undef ALIGNED_KEYS
#endif
