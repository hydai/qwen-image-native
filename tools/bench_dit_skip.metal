// One BF16 value per 512 channels for every image position. Rotate the
// channel within each bin by row, keeping the same samples at every depth.
kernel void skip_sample(device const ushort* x BUF(0), device ushort* sample BUF(1), uint i INDEX) {
    sample[i] = x[i*512 + ((i/8)*73 + (i%8)*37)%512];
}

// Add one previous-step residual, rounding only once even for a long span.
kernel void skip_apply(device ushort* x BUF(0), device const ushort* before BUF(1),
                       device const ushort* after BUF(2), uint i INDEX) {
    float residual = unpack(after[i])-unpack(before[i]);
    x[i] = pack(unpack(x[i])+residual);
}
