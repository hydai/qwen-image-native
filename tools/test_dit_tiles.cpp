// Compile the same coordinate functions on the host. An incorrect permutation
// can still cover every output and produce a bitwise identical image.
#include <cstdio>
#include <vector>

using uint = unsigned;
struct uint2 {
    uint x, y;
    uint2(uint x, uint y) : x(x), y(y) {}
};
#include "bench_dit_tiles.metal"

template<I8Order order>
bool check(uint cols) {
    constexpr uint rows = (8664 + 63) / 64;
    std::vector<bool> visited(rows * cols);
    for (uint id = 0; id < rows * cols; ++id) {
        auto tile = I8Region<order>::map(uint2(id % cols, id / cols), cols, rows);
        if (tile.x >= cols || tile.y >= rows) return false;
        const uint index = tile.y * cols + tile.x;
        if (visited[index]) return false;
        visited[index] = true;
        // Independently encode the returned coordinates into a dispatch ID.
        uint region = (tile.y / 8) * (cols / 8) + tile.x / 8;
        uint local = 0;
        if (order == I8Order::Panel)
            local = 8 * (tile.x % 8) + tile.y % 8;
        else if (order == I8Order::Row)
            local = 8 * (tile.y % 8) + tile.x % 8;
        else {
            for (uint bit = 4; bit; bit >>= 1) {
                uint m = (tile.y & bit) != 0, n = (tile.x & bit) != 0;
                local = 4 * local + (order == I8Order::MortonM ? 2 * n + m : 2 * m + n);
            }
        }
        if (64 * region + local != id) return false;
    }
    return true;
}

int main() {
    for (uint cols : {192u, 32u}) {
        if (!check<I8Order::Panel>(cols) || !check<I8Order::Row>(cols) ||
            !check<I8Order::MortonM>(cols) || !check<I8Order::MortonN>(cols)) {
            std::fprintf(stderr, "Incorrect tile order for %u columns\n", cols);
            return 1;
        }
        std::printf("PASS four tile orders on 136 x %u tiles\n", cols);
    }
}
