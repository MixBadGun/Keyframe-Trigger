#pragma once
#include <cstddef>

// The handful of CUDA Driver API declarations the plug-in needs. They follow
// the stable nvcuda.dll ABI, so the unified .aex builds without the CUDA
// Toolkit. When the real <cuda.h> was included first (device tests), use it.
#ifndef __cuda_cuda_h__
using CUresult = int;
constexpr CUresult CUDA_SUCCESS = 0;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using CUarray = struct CUarray_st*;
using CUdeviceptr = unsigned long long;
enum CUmemorytype : int {
    CU_MEMORYTYPE_HOST = 1, CU_MEMORYTYPE_DEVICE = 2,
    CU_MEMORYTYPE_ARRAY = 3, CU_MEMORYTYPE_UNIFIED = 4
};
struct CUDA_MEMCPY2D {
    size_t srcXInBytes, srcY;
    CUmemorytype srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    CUmemorytype dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
};
static_assert(sizeof(CUDA_MEMCPY2D) == 128, "Unexpected CUDA_MEMCPY2D layout");
#endif

#ifndef KT_CUDA_CALL
#ifdef _WIN32
#define KT_CUDA_CALL __stdcall
#else
#define KT_CUDA_CALL
#endif
#endif

namespace ktcuda {
namespace api {
using CtxGetCurrent = CUresult (KT_CUDA_CALL*)(CUcontext*);
using CtxPushCurrent = CUresult (KT_CUDA_CALL*)(CUcontext);
using CtxPopCurrent = CUresult (KT_CUDA_CALL*)(CUcontext*);
using ModuleLoadData = CUresult (KT_CUDA_CALL*)(CUmodule*, const void*);
using ModuleUnload = CUresult (KT_CUDA_CALL*)(CUmodule);
using ModuleGetFunction = CUresult (KT_CUDA_CALL*)(CUfunction*, CUmodule, const char*);
using LaunchKernel = CUresult (KT_CUDA_CALL*)(CUfunction, unsigned, unsigned, unsigned,
    unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
using StreamSynchronize = CUresult (KT_CUDA_CALL*)(CUstream);
using Memcpy2DAsync = CUresult (KT_CUDA_CALL*)(const CUDA_MEMCPY2D*, CUstream);
using MemGetInfo = CUresult (KT_CUDA_CALL*)(size_t*, size_t*);
}
}
