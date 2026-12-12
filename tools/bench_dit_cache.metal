// Benchmark only. Preserve the current step's input to the cached span.
kernel void cache_start(device const ushort* x BUF(0), device ushort* start BUF(1), uint i INDEX) {
    start[i] = x[i];
}
kernel void cache_save(device const ushort* x BUF(0), device const ushort* start BUF(1),
                       device float* delta BUF(2), uint i INDEX) {
    delta[i] = unpack(x[i]) - unpack(start[i]);
}
kernel void cache_apply(device ushort* x BUF(0), device const float* delta BUF(1), uint i INDEX) {
    x[i] = pack(unpack(x[i]) + delta[i]);
}
