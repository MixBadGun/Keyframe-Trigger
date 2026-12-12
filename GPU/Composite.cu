#include "Batch.h"

namespace ktcuda {
__device__ float4 pixel(const Image& src, int x, int y) {
    if (unsigned(x) >= unsigned(src.width) || unsigned(y) >= unsigned(src.height))
        return make_float4(0, 0, 0, 0);
    return reinterpret_cast<const float4*>(src.address)[(long long)y * src.pitch + x];
}

__device__ float4 mix4(float4 a, float4 b, float t) {
    return make_float4(a.x + t*(b.x-a.x), a.y + t*(b.y-a.y),
                       a.z + t*(b.z-a.z), a.w + t*(b.w-a.w));
}

__device__ float4 sample(const Op& op, int x, int y) {
    const long long u = op.xx*x + op.yx*y + op.tx;
    const long long v = op.xy*x + op.yy*y + op.ty;
    const int i = int(u >> fraction) - op.src.x;
    const int j = int(v >> fraction) - op.src.y;
    if (((u | v) & (unit - 1)) == 0) return pixel(op.src, i, j);
    if (i < -1 || j < -1 || i >= op.src.width || j >= op.src.height)
        return make_float4(0, 0, 0, 0);
    const float dx = float(u & (unit-1)) * (1.f/unit);
    const float dy = float(v & (unit-1)) * (1.f/unit);
    if (unsigned(i) < unsigned(op.src.width-1) && unsigned(j) < unsigned(op.src.height-1)) {
        const auto* top = reinterpret_cast<const float4*>(op.src.address) + (long long)j*op.src.pitch + i;
        const auto* bottom = top + op.src.pitch;
        return mix4(mix4(top[0], top[1], dx), mix4(bottom[0], bottom[1], dx), dy);
    }
    return mix4(mix4(pixel(op.src, i, j), pixel(op.src, i+1, j), dx),
                mix4(pixel(op.src, i, j+1), pixel(op.src, i+1, j+1), dx), dy);
}

// One warp builds a 32-bit ordered draw list per tile. No CPU bin construction,
// index upload or atomics. All threads participate before partial-tile exits.
extern "C" __global__ void ktComposite(const __grid_constant__ Batch batch) {
    const int bx = batch.startX + int(blockIdx.x)*tile + batch.dst.x;
    const int by = batch.startY + int(blockIdx.y)*tile + batch.dst.y;
    __shared__ unsigned mask;
    const int lane = threadIdx.y*tile + threadIdx.x;
    if (lane < 32) {
        const Op& op = batch.ops[lane];
        const bool hit = lane < batch.count && bx < op.right && by < op.bottom &&
                         bx+tile > op.left && by+tile > op.top;
        const unsigned bits = __ballot_sync(0xffffffffu, hit);
        if (!lane) mask = bits;
    }
    __syncthreads();
    unsigned bits = mask;
    if (!bits && !batch.first) return;
    const int col = batch.startX + blockIdx.x*tile + threadIdx.x;
    const int row = batch.startY + blockIdx.y*tile + threadIdx.y;
    if (col >= batch.dst.width || row >= batch.dst.height) return;
    const int x = col + batch.dst.x, y = row + batch.dst.y;
    float4& dst = reinterpret_cast<float4*>(batch.dst.address)[(long long)row*batch.dst.pitch + col];
    float4 acc = batch.first ? make_float4(0, 0, 0, 0) : dst;
    while (bits) {
        const Op& op = batch.ops[__ffs(bits)-1];
        bits &= bits - 1;
        if (x < op.left || y < op.top || x >= op.right || y >= op.bottom) continue;
        const float4 p = sample(op, x, y);
        const float t = 1.f-p.w;
        acc = make_float4(p.x + t*acc.x, p.y + t*acc.y, p.z + t*acc.z, p.w + t*acc.w);
        for (int n = 1; n < op.repeats; ++n)
            acc = make_float4(p.x + t*acc.x, p.y + t*acc.y, p.z + t*acc.z, p.w + t*acc.w);
    }
    dst = acc;
}
}
