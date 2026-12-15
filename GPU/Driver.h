#pragma once

#include <atomic>
#include "Cuda.h"
#include "Batch.h"
#include "InputCache.h"
#ifndef KT_CUDA_EMU
#include "KTriggerPtx.h"
#endif

namespace ktcuda {
// Resolve the driver only when AE offers a CUDA device. Static linking against
// cuda.lib would prevent Windows from loading the .aex on non-NVIDIA machines.
struct Driver {
    HMODULE dll = nullptr;
    api::CtxGetCurrent current = nullptr;
    api::CtxPushCurrent push = nullptr;
    api::CtxPopCurrent pop = nullptr;
    api::ModuleLoadData load = nullptr;
    api::ModuleUnload unload = nullptr;
    api::ModuleGetFunction function = nullptr;
    api::LaunchKernel launch = nullptr;
    api::StreamSynchronize sync = nullptr;
    api::Memcpy2DAsync copy = nullptr;
    api::MemGetInfo memory = nullptr;

#ifdef KT_CUDA_EMU
    // tests/CudaEmu.h runs Composite.cu on the CPU behind the same entry points.
    bool open();
#else
    template<class T>
    bool resolve(T& slot, const char* name) {
        auto address = GetProcAddress(dll, name);
        static_assert(sizeof(address) == sizeof(slot), "Unexpected driver pointer ABI");
        std::memcpy(&slot, &address, sizeof(slot));
        return slot != nullptr;
    }

    bool open() {
        dll = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (dll) {
            resolve(copy, "cuMemcpy2DAsync_v2"); // Optional frame reuse.
            resolve(memory, "cuMemGetInfo_v2");  // Optional cache sizing.
        }
        return dll && resolve(current, "cuCtxGetCurrent") &&
            resolve(push, "cuCtxPushCurrent_v2") && resolve(pop, "cuCtxPopCurrent_v2") &&
            resolve(load, "cuModuleLoadData") && resolve(unload, "cuModuleUnload") &&
            resolve(function, "cuModuleGetFunction") && resolve(launch, "cuLaunchKernel") &&
            resolve(sync, "cuStreamSynchronize");
    }
#endif

    ~Driver() { if (dll) FreeLibrary(dll); }
};

// Never create or reset a device. Restore the caller's CUDA context on every exit.
struct Context {
    const Driver& driver;
    bool valid = false, pushed = false;
    Context(const Driver& api, CUcontext target) : driver(api) {
        CUcontext previous = nullptr;
        if (!target || driver.current(&previous) != CUDA_SUCCESS) return;
        if (target != previous) {
            if (driver.push(target) != CUDA_SUCCESS) return;
            pushed = true;
        }
        valid = true;
    }
    ~Context() {
        CUcontext popped = nullptr;
        if (pushed) driver.pop(&popped);
    }
};

struct Device {
    Driver api;
    mutable FrameCache cache;
    A_u_long index = 0;
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr, blendKernel = nullptr;
    mutable std::atomic<bool> disabled{false};

    bool init(A_u_long deviceIndex, void* hostContext) {
        if (!api.open()) return false;
        index = deviceIndex;
        context = static_cast<CUcontext>(hostContext);
        if (!context && api.current(&context) != CUDA_SUCCESS) return false;
        Context scope(api, context);
        if (!scope.valid || api.load(&module, kTriggerPtx) != CUDA_SUCCESS ||
            api.function(&kernel, module, "ktComposite") != CUDA_SUCCESS) return false;
        // An unavailable extended entry must not break the original over path.
        if (api.function(&blendKernel, module, "ktBlend") != CUDA_SUCCESS) blendKernel = nullptr;
        // Device copies of repeatedly requested inputs may use an eighth of
        // the memory that is free right now, between 128 MiB and 1 GiB.
        size_t free = 0, total = 0;
        if (api.memory && api.memory(&free, &total) == CUDA_SUCCESS)
            cache.resize((std::min)(size_t(1) << 30, (std::max)(size_t(128) << 20, free/8)));
        return true;
    }

    bool submit(Batch& batch, CUstream stream) const {
        // First pass initializes every output pixel. Later passes only need
        // the union of this batch's contributing rectangles.
        int width = batch.dst.width, height = batch.dst.height;
        if (!batch.first) {
            int x0 = width, y0 = height, x1 = 0, y1 = 0;
            for (int n = 0; n < batch.count; ++n) {
                const auto& op = batch.ops[n];
                x0 = (std::min)(x0, op.left - batch.dst.x);
                y0 = (std::min)(y0, op.top - batch.dst.y);
                x1 = (std::max)(x1, op.right - batch.dst.x);
                y1 = (std::max)(y1, op.bottom - batch.dst.y);
            }
            batch.startX = (std::max)(x0, 0);
            batch.startY = (std::max)(y0, 0);
            width = (std::min)(x1, width) - batch.startX;
            height = (std::min)(y1, height) - batch.startY;
            if (width <= 0 || height <= 0) return true;
        }
        double coverage = 0;
        for (int i=0; i<batch.count; ++i) {
            const auto& op = batch.ops[i];
            const int x = batch.startX + batch.dst.x, y = batch.startY + batch.dst.y;
            const int w = (std::min)(x+width,op.right)-(std::max)(x,op.left);
            const int h = (std::min)(y+height,op.bottom)-(std::max)(y,op.top);
            if (w>0 && h>0) coverage += double(w)*h;
        }
        batch.dense = coverage >= .65 * double(width)*height*batch.count;
        void* params[] = {&batch};
        const auto entry = batch.mode == Blend::Front ? kernel : blendKernel;
        return api.launch(entry, (width + tile-1)/tile, (height + tile-1)/tile,
                          1, tile, tile, 1, 0, stream, params, nullptr) == CUDA_SUCCESS;
    }

    ~Device() {
        if (module) {
            Context scope(api, context);
            if (scope.valid) api.unload(module);
        }
    }
};
}
