// The 114 x 76 image grid consists of 57 x 38 disjoint 2x2 cells.
// Each uint4 describes one representative with equal weights. A singleton
// repeats four times and each member of a pair repeats twice.
kernel void token_groups(device const ushort* x BUF(0), device uint4* members BUF(1),
                         constant int& groups BUF(2), constant int& adaptive BUF(3),
                         uint cell GROUP, uint tid LANE) {
    uint a = (cell/57)*228 + (cell%57)*2;
    uint4 m = a + uint4(0,1,114,115);
    if (groups == 4 || groups == 1) {
        if (!tid) {
            if (groups == 1) members[cell] = m;
            else for (int j = 0; j < 4; ++j) members[m[j]] = uint4(m[j]);
        }
        return;
    }
    uint base = cell*groups;
    threadgroup float sums[8];
    if (adaptive) {
        // Compare the four horizontal / vertical edges by cosine similarity.
        float4 squares = 0, edges = 0;
        for (uint j = tid; j < 4096; j += 256) {
            float4 v;
            for (int i = 0; i < 4; ++i) v[i] = unpack(x[m[i]*4096+j]);
            squares += v*v;
            edges += v.xzxy*v.ywzw;
        }
        for (int i = 0; i < 4; ++i) {
            squares[i] = group_sum(squares[i],tid,sums);
            edges[i] = group_sum(edges[i],tid,sums);
        }
        float4 inv = rsqrt(max(squares,float4(1e-20f)));
        float4 sim = edges * inv.xzxy * inv.ywzw;
        if (groups == 3) {
            int best = 0;
            for (int i = 1; i < 4; ++i)
                if (sim[i] > sim[best]) best = i;
            if (best >= 2) m = m.xzyw;
            if (best & 1) m = m.zwxy;
        } else if (sim.z + sim.w > sim.x + sim.y) {
            m = m.xzyw;
        }
    }
    if (!tid) {
        members[base] = m.xxyy;
        if (groups == 3) {
            members[base+1] = uint4(m.z);
            members[base+2] = uint4(m.w);
        } else members[base+1] = m.zzww;
    }
}

kernel void token_pack(device const ushort* x BUF(0), device const uint4* members BUF(1),
                       device uint* owner BUF(2), device ushort* initial BUF(3),
                       device ushort* compact BUF(4), device const float* cs BUF(5),
                       device const float* sn BUF(6), device float* out_cs BUF(7),
                       device float* out_sn BUF(8), constant int& with_rope BUF(9),
                       uint row GROUP, uint tid LANE) {
    uint4 m = members[row];
    if (!tid) for (int j = 0; j < 4; ++j) owner[m[j]] = row;
    if (with_rope && tid < 64) {
        // Midpoint of phases on adjacent sites. Copy identical phases exactly.
        float2 p = 0;
        for (int j = 0; j < 4; ++j) {
            uint i = m[j]*64+tid;
            p += float2(cs[i],sn[i]);
        }
        uint first = m.x*64+tid, last = m.w*64+tid;
        p = cs[first] == cs[last] && sn[first] == sn[last] ?
            float2(cs[first],sn[first]) : normalize(p);
        out_cs[row*64+tid] = p.x;
        out_sn[row*64+tid] = p.y;
    }
    for (uint j = tid; j < 4096; j += 256) {
        ushort v = x[m.x*4096+j];
        if (m.x != m.w) {
            float sum = unpack(v) + unpack(x[m.y*4096+j]) +
                        unpack(x[m.z*4096+j]) + unpack(x[m.w*4096+j]);
            v = pack(0.25f*sum);
        }
        initial[row*4096+j] = v;
        compact[row*4096+j] = v;
    }
}

// Keep the original token's detail by broadcasting only the change
// across the compact span. Preserve singletons bit for bit.
kernel void token_restore(device ushort* x BUF(0), device const uint4* members BUF(1),
                          device const uint* owner BUF(2), device const ushort* initial BUF(3),
                          device const ushort* compact BUF(4), uint i INDEX) {
    uint r = owner[i/4096], k = r*4096 + i%4096;
    uint4 m = members[r];
    x[i] = m.x == m.w ? compact[k] :
        pack(unpack(x[i]) + (unpack(compact[k]) - unpack(initial[k])));
}

// A thread owns one channel of an entire group. With full correction,
// the group follows the current compact change while preserving the last
// full step's differences between members. Groups never overlap.
kernel void token_compensate(device ushort* x BUF(0), device const uint4* members BUF(1),
                             device const ushort* initial BUF(2), device const ushort* compact BUF(3),
                             device const float* previous BUF(4), constant float& detail BUF(5),
                             constant float& update BUF(6), uint k INDEX) {
    uint4 m = members[k/4096];
    uint4 offsets = m*4096+k%4096;
    if (m.x == m.w) {
        x[offsets.x] = compact[k];
        return;
    }
    float4 old;
    for (int j = 0; j < 4; ++j) old[j] = previous[offsets[j]];
    float mean = (old.x+old.y+old.z+old.w)*0.25f;
    float change = unpack(compact[k])-unpack(initial[k]);
    float base = update == 1.f ? change : (mean+change)*0.5f;
    // Repeated offsets encode a pair as [a,a,b,b].
    for (int j = 0; j < 4; j += m.x == m.y ? 2 : 1) {
        uint i = offsets[j];
        float delta = update == 0.f ? old[j] : base+detail*(old[j]-mean);
        x[i] = pack(unpack(x[i])+delta);
    }
}
