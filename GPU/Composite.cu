#include "Batch.h"

namespace ktcuda {
// AE hands effects straight (unmatted) colors, on the GPU as on the CPU. Every
// tap is premultiplied before filtering, so the color of a transparent
// neighbor can never bleed into an edge, and all blending below is done on
// premultiplied values. Only store() converts back.
__device__ __forceinline__ float4 premul(float4 p) {
    return make_float4(p.x*p.w, p.y*p.w, p.z*p.w, p.w);
}

__device__ __forceinline__ float4 pixel(const Image& src, int x, int y) {
    if (unsigned(x) >= unsigned(src.width) || unsigned(y) >= unsigned(src.height))
        return make_float4(0, 0, 0, 0);
    return premul(reinterpret_cast<const float4*>(src.address)[(long long)y * src.pitch + x]);
}

__device__ __forceinline__ float4 mix4(float4 a, float4 b, float t) {
    return make_float4(a.x + t*(b.x-a.x), a.y + t*(b.y-a.y),
                       a.z + t*(b.z-a.z), a.w + t*(b.w-a.w));
}

__device__ __forceinline__ float4 store(float4 p) {
    if (p.w == 0.f) return make_float4(0, 0, 0, 0);
    const float k = 1.f/p.w;
    return make_float4(p.x*k, p.y*k, p.z*k, p.w);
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
        return mix4(mix4(premul(top[0]), premul(top[1]), dx),
                    mix4(premul(bottom[0]), premul(bottom[1]), dx), dy);
    }
    return mix4(mix4(pixel(op.src, i, j), pixel(op.src, i+1, j), dx),
                mix4(pixel(op.src, i, j+1), pixel(op.src, i+1, j+1), dx), dy);
}

// Separable blends in premultiplied form. For source s and backdrop d:
//   s*(1-da) + d*(1-sa) + sa*da*B(s/sa,d/da).
// Folding the alpha product into B avoids divisions near transparent edges.
// Do not clip 32-bpc highlights or negative values between draws.
__device__ __forceinline__ float channel(Blend mode, float s, float d, float sa, float da) {
    const float outside = s*(1.f-da) + d*(1.f-sa);
    switch (mode) {
        case Blend::Behind:    return d + s*(1.f-da);
        case Blend::Add:       return s + d;
        case Blend::Multiply:  return outside + s*d;
        case Blend::Screen:    return s + d - s*d;
        case Blend::Darken:    return outside + fminf(s*da, d*sa);
        case Blend::Lighten:   return outside + fmaxf(s*da, d*sa);
        case Blend::Exclusion: return s + d - 2.f*s*d;
        case Blend::Subtract:  return d + s*(1.f - 2.f*da);
        case Blend::Overlay:
        case Blend::HardLight: {
            const bool multiply = mode == Blend::Overlay ? 2.f*d <= da : 2.f*s <= sa;
            return outside + (multiply ? 2.f*s*d : sa*da - 2.f*(sa-s)*(da-d));
        }
        default: return d; // Unsupported modes never pass host preflight.
    }
}

__device__ __forceinline__ float4 blend(Blend mode, float4 s, float4 d) {
    return make_float4(channel(mode, s.x, d.x, s.w, d.w),
                       channel(mode, s.y, d.y, s.w, d.w),
                       channel(mode, s.z, d.z, s.w, d.w),
                       s.w + (1.f-s.w)*d.w);
}

// Per-pixel work, shared by the device entry points and the host-side
// reference build in tests/ (which runs this exact code without a GPU).
// The output stays straight between batches, like every other AE world.
template<bool front>
__device__ __forceinline__ void shade(const Batch& batch, unsigned bits, int col, int row) {
    const int x = col + batch.dst.x, y = row + batch.dst.y;
    float4& dst = reinterpret_cast<float4*>(batch.dst.address)[(long long)row*batch.dst.pitch + col];
    float4 acc = batch.first ? make_float4(0, 0, 0, 0) : premul(dst);
    bool changed = batch.first != 0;
    while (bits) {
        const Op& op = batch.ops[__ffs(bits)-1];
        bits &= bits - 1;
        if (x < op.left || y < op.top || x >= op.right || y >= op.bottom) continue;
        // Draws arrive nearest first on the over path. Nothing can show
        // through an opaque pixel, so the clones behind it are never sampled.
        if (front && acc.w >= 1.f) break;
        float4 p = sample(op, x, y);
        if (p.w == 0.f && p.x == 0.f && p.y == 0.f && p.z == 0.f) continue;
        if (op.opacity != 1.f)
            p = make_float4(p.x*op.opacity,p.y*op.opacity,p.z*op.opacity,p.w*op.opacity);
        changed = true;
        if (front) {
            for (int n = 0; n < op.repeats; ++n) {
                const float t = 1.f-acc.w;
                if (t <= 0.f) break;
                acc = make_float4(acc.x + t*p.x, acc.y + t*p.y, acc.z + t*p.z, acc.w + t*p.w);
            }
        } else {
            for (int n = 0; n < op.repeats; ++n)
                acc = blend(batch.mode, p, acc);
        }
    }
    // Untouched pixels keep their exact stored value.
    if (changed) dst = store(acc);
}

__device__ __forceinline__ bool touches(const Batch& batch, int lane, int bx, int by) {
    const Op& op = batch.ops[lane];
    return lane < batch.count && bx < op.right && by < op.bottom &&
           bx+tile > op.left && by+tile > op.top;
}

#ifdef __CUDACC__
// One warp builds a 32-bit ordered draw list per tile. No CPU bin construction,
// index upload or atomics. All threads participate before partial-tile exits.
template<bool front>
__device__ __forceinline__ void composite(const Batch& batch) {
    const int bx = batch.startX + int(blockIdx.x)*tile + batch.dst.x;
    const int by = batch.startY + int(blockIdx.y)*tile + batch.dst.y;
    __shared__ unsigned mask;
    const int lane = threadIdx.y*tile + threadIdx.x;
    unsigned bits;
    if (batch.dense) {
        // All lanes take this branch together. Avoid a barrier and culling
        // work when most draws cover almost the entire launch region.
        bits = 0xffffffffu >> (maxDraws-batch.count);
    } else {
        if (lane < 32) {
            const unsigned vote = __ballot_sync(0xffffffffu, touches(batch, lane, bx, by));
            if (!lane) mask = vote;
        }
        __syncthreads();
        bits = mask;
    }
    if (!bits && !batch.first) return;
    const int col = batch.startX + blockIdx.x*tile + threadIdx.x;
    const int row = batch.startY + blockIdx.y*tile + threadIdx.y;
    if (col >= batch.dst.width || row >= batch.dst.height) return;
    shade<front>(batch, bits, col, row);
}

// The over path (In front, Behind) compiles without the extended blend switch.
extern "C" __global__ void ktComposite(const __grid_constant__ Batch batch) {
    composite<true>(batch);
}
extern "C" __global__ void ktBlend(const __grid_constant__ Batch batch) {
    composite<false>(batch);
}
#endif
}
