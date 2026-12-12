#include "layout.h"

__device__ float4 readPixel(const float4* src, Frame f, int x, int y) {
    if (unsigned(x) >= unsigned(f.sw) || unsigned(y) >= unsigned(f.sh))
        return make_float4(0, 0, 0, 0);
    return src[y * f.srcPitch + x];
}

__device__ float4 mix4(float4 a, float4 b, float t) {
    return make_float4(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
                       a.z + t * (b.z - a.z), a.w + t * (b.w - a.w));
}

__device__ float4 over(const float4* src, Sample m, Frame f, int x, int y, float4 dst) {
    long long u = m.xx*x + m.yx*y + m.tx;
    long long v = m.xy*x + m.yy*y + m.ty;
    int i = int(u >> fracBits), j = int(v >> fracBits);
    if (i < -1 || j < -1 || i >= f.sw || j >= f.sh) return dst;
    float dx = float(u & (unit-1)) * (1.f/unit);
    float dy = float(v & (unit-1)) * (1.f/unit);
    src += m.source * f.srcPitch * f.sh;
    float4 a = mix4(readPixel(src, f, i, j), readPixel(src, f, i+1, j), dx);
    float4 b = mix4(readPixel(src, f, i, j+1), readPixel(src, f, i+1, j+1), dx);
    float4 p = mix4(a, b, dy);
    float t = 1.f - p.w;
    return make_float4(p.x + t * dst.x, p.y + t * dst.y, p.z + t * dst.z, p.w + t * dst.w);
}

// Baseline: tightly clipped, ordered launches on one stream. No per-draw sync.
extern "C" __global__ void single(const float4* src, float4* dst, Frame f,
                                 const Sample* draws, int index, int left, int top,
                                 int right, int bottom) {
    int x = left + blockIdx.x * blockDim.x + threadIdx.x;
    int y = top + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= right || y >= bottom) return;
    int pixel = y * f.dstPitch + x;
    dst[pixel] = over(src, draws[index], f, x, y, dst[pixel]);
}

// Each block owns a tile; its compact list is already in the original paint order.
extern "C" __global__ void tiled(const float4* src, float4* dst, Frame f,
                                const Sample* draws, const int* offsets, const int* ids) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= f.dw || y >= f.dh) return;
    int tile = blockIdx.y * gridDim.x + blockIdx.x;
    float4 p = make_float4(0, 0, 0, 0);
    for (int i = offsets[tile]; i < offsets[tile+1]; ++i)
        p = over(src, draws[ids[i]], f, x, y, p);
    dst[y * f.dstPitch + x] = p;
}

// Dense overlap: fuse without allocating, uploading or traversing tile lists.
extern "C" __global__ void fused(const float4* src, float4* dst, Frame f,
                                const Sample* draws, int count) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= f.dw || y >= f.dh) return;
    float4 p = make_float4(0, 0, 0, 0);
    for (int i = 0; i < count; ++i)
        p = over(src, draws[i], f, x, y, p);
    dst[y * f.dstPitch + x] = p;
}
