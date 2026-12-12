#pragma once

#include <cmath>

// 114x76 image-token grid. Keep every prefix token, including partial tiles.
namespace throughput::mass {
constexpr int width = 114, height = 76, rows = width*height;
constexpr int cols = (width+7)/8, tiles = cols*((height+7)/8);

inline int token(int tile, int pos) {
    int x = tile%cols * 8 + pos%8, y = tile/cols * 8 + pos/8;
    return x < width && y < height ? y*width + x : -1;
}

// Independently check one whole query per block with double-precision dot
// products. Assign keys from their absolute positions, including the prefix.
inline double check(const uint16_t* q, const uint16_t* k, const float* logmass, int prefix) {
    std::vector<double> sums(tiles+(prefix+63)/64);
    for (int j = 0; j < rows+prefix; ++j) {
        double dot = 0;
        for (int i = 0; i < 128; ++i)
            dot += double(host_bf16_to_f32(q[i])) * host_bf16_to_f32(k[j*128+i]);
        int image = j - prefix;
        int tile = image < 0 ? tiles+j/64 : image/width/8*cols + (image%width)/8;
        sums[tile] += std::exp(dot / std::sqrt(128.));
    }
    double worst = 0;
    for (size_t i = 0; i < sums.size(); ++i) {
        double diff = std::abs(std::log(sums[i]) - logmass[i]);
        if (!(diff < 0.001)) throw std::runtime_error("Invalid attention tile log mass");
        worst = std::max(worst,diff);
    }
    return worst;
}

inline void sample(const uint16_t* q, const uint16_t* k, int prefix, int block) {
    if (prefix < 1 || prefix > 512) throw std::runtime_error("Invalid prefix for attention probe");
    const int count = tiles+(prefix+63)/64, phase = (step*32 + block)*37 % tiles;
    Buffer<float> logits(32*64*count);
    metal::dispatch("sdpa_tile_mass", MTLSizeMake(count,64,32), MTLSizeMake(32,1,1), true,
                    q, k, logits.data, prefix, phase);
    hipDeviceSynchronize();
    for (int head = 0; head < 32; ++head) {
        // Coprime strides cover every tile over the 256 step/block pairs for
        // each head. Sample all valid query positions of the selected tile.
        int tile = (phase + head*53) % tiles;
        auto base = logits.data + head*64*count;
        if (head == (step+block)%32) {
            double diff = check(q+(head*rows+token(tile,0))*128, k+head*(rows+prefix)*128, base, prefix);
            printf("[mass-check] step=%d block=%d head=%d prefix=%d error=%.9g\n",step+1,block,head,prefix,diff);
        }
        std::array<double,tiles> weights{};
        double text = 0;
        int valid = 0;
        for (int pos = 0; pos < 64; ++pos) {
            if (token(tile,pos) < 0) continue;
            ++valid;
            const float* row = base + pos*count;
            double peak = *std::max_element(row,row+count);
            double sum = 0;
            std::array<double,tiles+8> unscaled;
            for (int i = 0; i < count; ++i) {
                if (!std::isfinite(row[i])) throw std::runtime_error("Nonfinite attention log mass");
                unscaled[i] = std::exp(row[i]-peak);
                sum += unscaled[i];
            }
            for (int i = 0; i < tiles; ++i) weights[i] += unscaled[i]/sum;
            for (int i = tiles; i < count; ++i) text += unscaled[i]/sum;
        }
        // Rank by average normalized weight. This gives an optimistic minimum
        // tile count for a shared mask with a mean retained-mass target.
        double nearby = text;
        for (int i = 0; i < tiles; ++i)
            if (std::abs(i/cols-tile/cols) <= 1 && std::abs(i%cols-tile%cols) <= 1)
                nearby += weights[i];
        std::sort(weights.begin(),weights.end(),std::greater<double>());
        std::partial_sum(weights.begin(),weights.end(),weights.begin());
        if (std::abs(weights.back()+text-valid) > 1e-6)
            throw std::runtime_error("Attention mass does not sum to one");
        auto need = [&](double target) {
            if (text >= target*valid) return 0;
            return 1 + int(std::lower_bound(weights.begin(),weights.end(),target*valid-text) - weights.begin());
        };
        printf("[mass] step=%d block=%d head=%d tile=%d rows=%d text=%.9g local=%.9g half=%.9g "
               "k99=%d k999=%d k9999=%d k999999=%d\n",
               step+1,block,head,tile,valid,text/valid,nearby/valid,(weights[tiles/2-1]+text)/valid,
               need(.99),need(.999),need(.9999),need(.999999));
    }
}
} // namespace throughput::mass
