// Check the entire 114x76 grid without weights. The CPU enumerates anchors
// in scan order, independent of the GPU's packed-index arithmetic.
#include "common.h"
#include "kernels.h"
#include "bench_dit_query.h"

namespace {
using namespace throughput::query;
constexpr int block = 13;
bool anchor(int x, int y, int h, int divisor) {
    int phase = (block+h)%4;
    return divisor == 2 ? (x+y)%2 == phase%2 : x%2+2*(y%2) == phase;
}
float prior(int i, int c) { return float((i*5+c*7)%11-5); }
float change(int i, int c) { return float((i*7+c*3)%17-8); }

void run(int divisor) {
    const int count = rows/divisor;
    using Image = Buffers::Image;
    Image q, packed(count), old, fresh(count), out;
    for (int i = 0; i < rows*dim; ++i) q.data[i] = uint16_t(i ^ (i >> 16));
    metal::dispatch("query_gather",MTLSizeMake(count,heads,1),MTLSizeMake(32,1,1),true,
                    q.data,packed.data,divisor,block);
    hipDeviceSynchronize();
    for (int h = 0; h < heads; ++h) {
        int n = 0;
        for (int i = 0; i < rows; ++i) {
            int first = h*128;
            for (int c = first; c < first+128; ++c)
                old.data[i*dim+c] = host_f32_to_bf16(prior(i,c));
            if (!anchor(i%114,i/114,h,divisor)) continue;
            if (std::memcmp(packed.data+(h*count+n)*128,q.data+(h*rows+i)*128,256))
                throw std::runtime_error("Incorrect packed query");
            for (int c = first; c < first+128; ++c)
                fresh.data[n*dim+c] = host_f32_to_bf16(prior(i,c)+change(i,c));
            ++n;
        }
        if (n != count) throw std::runtime_error("Incorrect query count");
    }
    for (float gain : {0.f,0.5f,1.f}) {
        std::memset(out.data,0xff,rows*dim*2);
        metal::dispatch("query_restore",MTLSizeMake(rows,heads,1),MTLSizeMake(32,1,1),true,
                        old.data,fresh.data,out.data,divisor,block,gain);
        hipDeviceSynchronize();
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < rows; ++i) {
                int x = i%114, y = i/114;
                // Reflect outside neighbors and retain only sampled positions.
                int neighbors[9], n = 0;
                bool direct = anchor(x,y,h,divisor);
                if (direct) neighbors[n++] = i;
                else for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = x+dx, yy = y+dy;
                        if (xx < 0 || xx >= 114) xx = x-dx;
                        if (yy < 0 || yy >= 76) yy = y-dy;
                        if (anchor(xx,yy,h,divisor)) neighbors[n++] = yy*114+xx;
                    }
                if (!n || n > 4) throw std::runtime_error("Invalid spatial stencil");
                for (int c = h*128; c < h*128+128; ++c) {
                    float sum = 0;
                    for (int k = 0; k < n; ++k) sum += change(neighbors[k],c);
                    float want = prior(i,c) + (direct ? 1.f : gain)*sum/n;
                    if (out.data[i*dim+c] != host_f32_to_bf16(want))
                        throw std::runtime_error("Incorrect spatial update");
                }
            }
        }
        printf("PASS query divisor=%d gain=%.1f elements=%d\n",divisor,gain,rows*dim);
    }
}
} // namespace

int main() {
    @autoreleasepool {
        run(2);
        run(4);
    }
}
