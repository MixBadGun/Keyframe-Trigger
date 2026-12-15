// Minimal GPU suite for the real CUDA selector tests. Worlds have null CPU data.
#pragma once
#include <Windows.h>
#ifdef KT_CUDA_EMU
#include "CudaEmu.h"
#else
#include <cuda.h>
#endif

constexpr int PF_GPU_Framework_CUDA = 3;
constexpr int PF_OutFlag2_SUPPORTS_GPU_RENDER_F32 = 1 << 25;
constexpr int PF_RenderOutputFlag_GPU_RENDER_POSSIBLE = 2;
constexpr int PF_Err_INTERNAL_STRUCT_DAMAGED = 512;
constexpr auto kPFGPUDeviceSuite = "GPU";
constexpr auto kPFWorldSuite = "World";
constexpr int kPFGPUDeviceSuiteVersion1 = 1, kPFWorldSuiteVersion2 = 2;
using PF_PixelFormat = int;
constexpr int PF_PixelFormat_GPU_BGRA128 = 42;
struct PF_GPUDeviceInfo {
    int device_framework;
    bool compatibleB;
    void* contextPV;
    void* command_queuePV;
};
struct PF_GPUDeviceSetupInput { int what_gpu; unsigned device_index; };
struct PF_GPUDeviceSetupOutput { void* gpu_data; };
struct PF_GPUDeviceSetupExtra { PF_GPUDeviceSetupInput* input; PF_GPUDeviceSetupOutput* output; };
struct PF_GPUDeviceSetdownInput { void* gpu_data; };
struct PF_GPUDeviceSetdownExtra { PF_GPUDeviceSetdownInput* input; };
struct PF_GPUDeviceSuite1 {
    PF_GPUDeviceInfo info{};
    mutable int allocations = 0;
    int AllocateDeviceMemory(int,unsigned,size_t bytes,void** p) const {
        CUdeviceptr d{};
        if (cuMemAlloc(&d,bytes)) return 4;
        ++allocations;
        *p = reinterpret_cast<void*>(d);
        return 0;
    }
    int FreeDeviceMemory(int,unsigned,void* p) const {
        --allocations;
        return int(cuMemFree(reinterpret_cast<CUdeviceptr>(p)));
    }
    int GetDeviceInfo(int, unsigned, PF_GPUDeviceInfo* target) const { *target = info; return 0; }
    int GetGPUWorldDeviceIndex(int, PF_EffectWorld*, unsigned* index) const { *index = 0; return 0; }
    int GetGPUWorldData(int, PF_EffectWorld* w, void** data) const { *data = w->device; return 0; }
};
struct PF_WorldSuite2 {
    int PF_GetPixelFormat(const PF_EffectWorld*, int* format) const {
        *format = PF_PixelFormat_GPU_BGRA128;
        return 0;
    }
};
struct SPBasicSuite {
    PF_GPUDeviceSuite1 gpu;
    PF_WorldSuite2 worlds;
    int acquired = 0;
    int AcquireSuite(const char*, int version, const void** ptr) {
        *ptr = version == 1 ? static_cast<void*>(&gpu) : static_cast<void*>(&worlds);
        ++acquired;
        return 0;
    }
    int ReleaseSuite(const char*, int) { --acquired; return 0; }
};
