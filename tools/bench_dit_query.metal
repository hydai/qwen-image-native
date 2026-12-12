// Keep the full post-RoPE K/V sequence. Stagger the sampled queries across
// heads and blocks so every spatial location contributes fresh results.
kernel void query_gather(device const ushort4* q BUF(0), device ushort4* packed_q BUF(1),
                         constant int& divisor BUF(2), constant int& block BUF(3),
                         uint2 group GROUP, uint lane LANE) {
    int h = group.y, phase = h + block, j = group.x;
    int y = divisor == 2 ? j / 57 : 2*(j / 57) + ((phase >> 1) & 1);
    int x = 2*(j % 57) + ((phase + (divisor == 2 ? y : 0)) & 1);
    packed_q[(h*(8664/divisor) + j)*32 + lane] = q[(h*8664 + y*114 + x)*32 + lane];
}

inline float4 query_delta(device const ushort4* prior, device const ushort4* fresh,
                          int x, int y, int channel, int divisor) {
    int index = (y/(divisor/2))*57 + x/2;
    float4 now = as_type<float4>(uint4(fresh[index*1024 + channel]) << 16);
    float4 old = as_type<float4>(uint4(prior[(y*114+x)*1024 + channel]) << 16);
    return now - old;
}

// For missing queries, interpolate changes only within the same head. At
// an edge mirror the missing neighbor onto the opposite one, never wrap.
kernel void query_restore(device const ushort4* prior BUF(0), device const ushort4* fresh BUF(1),
                          device ushort4* out BUF(2), constant int& divisor BUF(3),
                          constant int& block BUF(4), constant float& gain BUF(5),
                          uint2 group GROUP, uint lane LANE) {
    int row = group.x, x = row%114, y = row/114, phase = group.y + block;
    int channel = int(group.y)*32 + lane, full = row*1024 + channel;
    bool half_grid = divisor == 2;
    bool on_x = !((x + phase + (half_grid ? y : 0)) & 1);
    bool on_y = half_grid || !((y + (phase >> 1)) & 1);
    if (on_x && on_y) {
        out[full] = fresh[((y/(divisor/2))*57 + x/2)*1024 + channel];
        return;
    }
    if (gain == 0.f) {
        out[full] = prior[full];
        return;
    }
    int l = x == 0 ? 1 : x-1, r = x == 113 ? 112 : x+1;
    int u = y == 0 ? 1 : y-1, d = y == 75 ? 74 : y+1;
    float4 sum;
    if (half_grid) {
        sum = query_delta(prior,fresh,l,y,channel,2) + query_delta(prior,fresh,r,y,channel,2)
            + query_delta(prior,fresh,x,u,channel,2) + query_delta(prior,fresh,x,d,channel,2);
    } else {
        if (on_x) l = r = x;
        if (on_y) u = d = y;
        sum = query_delta(prior,fresh,l,u,channel,4) + query_delta(prior,fresh,r,u,channel,4)
            + query_delta(prior,fresh,l,d,channel,4) + query_delta(prior,fresh,r,d,channel,4);
    }
    float4 v = as_type<float4>(uint4(prior[full]) << 16) + sum*(0.25f*gain);
    out[full] = ushort4(pack(v.x), pack(v.y), pack(v.z), pack(v.w));
}
