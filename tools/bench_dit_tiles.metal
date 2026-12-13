// The combo benchmark dispatches 136 token tiles and 192 (gate/up) or
// 32 (down) channel tiles. Only the last token tile is partially filled.
// Map the same groups of 64 IDs to the same 8x8 regions in four orders.
enum class I8Order { Panel, Row, MortonM, MortonN };

template<I8Order order>
struct I8Region {
    static uint alternate_bits(uint i) {
        return (i & 1u) | ((i >> 1) & 2u) | ((i >> 2) & 4u);
    }
    static uint2 map(uint2 tile, uint cols, uint) {
        const uint i = (tile.y & 7u) * cols + tile.x;
        const uint x = (i >> 3) & ~7u, y = tile.y & ~7u;
        if constexpr (order == I8Order::Panel)
            return uint2(i >> 3, y + (i & 7u));
        if constexpr (order == I8Order::Row)
            return uint2(x + (i & 7u), y + ((i >> 3) & 7u));
        constexpr uint m = order == I8Order::MortonM ? 0 : 1;
        return uint2(x + alternate_bits(i >> (1-m)), y + alternate_bits(i >> m));
    }
};

#ifdef QWEN_TENSOR_INT8
#define I8_REGION(tag, order) \
    template [[host_name("gate_" tag)]] kernel void i8_gate<4,8,false,4,I8Region<I8Order::order>>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        constant int&, uint2, uint); \
    template [[host_name("down_" tag)]] kernel void i8_residual<64,128,4,8,false,4,I8Region<I8Order::order>>( \
        device int8_t*, device const float*, device int8_t*, device const float*, device ushort*, \
        device const float*, constant int&, constant int&, uint2, uint)
I8_REGION("panel8", Panel);
I8_REGION("row8", Row);
I8_REGION("mortonM", MortonM);
I8_REGION("mortonN", MortonN);
#undef I8_REGION
#endif
