// Software stand-in for the CUDA driver. `python tests/run.py --emu` runs the
// real selectors, planner, batching and GPU/Composite.cu itself on the CPU, so
// the device path is checked on machines and CI runners without an NVIDIA GPU.
#pragma once
#include <cstdlib>
#include <cstring>
#include <intrin.h>
#include <malloc.h>
#include "../GPU/Cuda.h"

static const unsigned char kTriggerPtx[] = {0};
using CUdevice = int;
constexpr unsigned CU_STREAM_NON_BLOCKING = 1;

namespace ktemu {
inline CUcontext& current() { thread_local CUcontext ctx = nullptr; return ctx; }
}
inline CUresult cuGetErrorString(CUresult, const char** text) { *text = "emulated"; return 0; }
inline CUresult cuInit(unsigned) { return 0; }
inline CUresult cuDeviceGet(CUdevice* device, int) { *device = 0; return 0; }
inline CUresult cuDevicePrimaryCtxRetain(CUcontext* ctx, CUdevice) {
    *ctx = reinterpret_cast<CUcontext>(size_t(0x1000));
    return 0;
}
inline CUresult cuDevicePrimaryCtxRelease(CUdevice) { return 0; }
inline CUresult cuCtxSetCurrent(CUcontext ctx) { ktemu::current() = ctx; return 0; }
inline CUresult KT_CUDA_CALL cuCtxGetCurrent(CUcontext* ctx) { *ctx = ktemu::current(); return 0; }
inline CUresult KT_CUDA_CALL cuCtxPushCurrent(CUcontext ctx) { ktemu::current() = ctx; return 0; }
inline CUresult KT_CUDA_CALL cuCtxPopCurrent(CUcontext* ctx) {
    *ctx = ktemu::current();
    ktemu::current() = nullptr;
    return 0;
}
inline CUresult cuStreamCreate(CUstream* stream, unsigned) {
    *stream = reinterpret_cast<CUstream>(size_t(0x2000));
    return 0;
}
inline CUresult cuStreamDestroy(CUstream) { return 0; }
inline CUresult cuMemAlloc(CUdeviceptr* p, size_t bytes) {
    *p = reinterpret_cast<CUdeviceptr>(_aligned_malloc(bytes, 64));
    return *p ? 0 : 2;
}
inline CUresult cuMemFree(CUdeviceptr p) { _aligned_free(reinterpret_cast<void*>(p)); return 0; }
inline CUresult cuMemcpyHtoD(CUdeviceptr to, const void* from, size_t bytes) {
    std::memcpy(reinterpret_cast<void*>(to), from, bytes);
    return 0;
}
inline CUresult cuMemcpyDtoH(void* to, CUdeviceptr from, size_t bytes) {
    std::memcpy(to, reinterpret_cast<const void*>(from), bytes);
    return 0;
}

// What Composite.cu expects from the CUDA compiler.
struct float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline int __ffs(unsigned bits) {
    unsigned long index = 0;
    return _BitScanForward(&index, bits) ? int(index)+1 : 0;
}
#define __device__
#define __forceinline__ inline
