// Standalone CUDA driver test. No Adobe libraries, plug-in installation or AE session.
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include "layout.h"

// Supply only the numeric SDK types used by the production affine functions.
#define SKELETON_H
using PF_FpLong = double;
using A_long = int;
struct PF_Rect { int left, top, right, bottom; };
struct PF_FloatMatrix { double mat[3][3]; };
constexpr double PF_PI = 3.141592653589793;
#include "../../KTrigger_Func.cpp"

static void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    std::fprintf(stderr, "CUDA %d: %s\n", int(status), message ? message : "unknown error");
    std::exit(1);
}

struct Buffer {
    CUdeviceptr ptr;
    template<class T> explicit Buffer(const std::vector<T>& data) {
        size_t bytes = sizeof(T) * data.size();
        check(cuMemAlloc(&ptr, bytes));
        check(cuMemcpyHtoD(ptr, data.data(), bytes));
    }
    ~Buffer() { cuMemFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

int tiles(int n) { return (n + tileSize - 1) / tileSize; }

struct Plan {
    std::vector<PF_FloatMatrix> inverse;
    std::vector<Sample> draws;
    std::vector<PF_Rect> bounds;
    std::vector<int> offsets, ids;

    void add(Frame f, int source, const PF_FloatMatrix& m) {
        PF_FloatMatrix inv{};
        if (!InvertAffine(m, inv)) return;
        // Bilinear sampling can reach half a source pixel beyond the image.
        PF_Rect box = ClipRect(MapRect({-1, -1, f.sw+1, f.sh+1}, m), {0, 0, f.dw, f.dh});
        if (!HasArea(box)) return;
        bounds.push_back(box);
        inverse.push_back(inv);
        auto& a = inv.mat;
        auto pack = [](double v) { return std::llround(v * unit); };
        double t[2];
        for (int i = 0; i < 2; ++i) {
            t[i] = a[2][i] + .5 * (a[0][i] + a[1][i] - 1);
            // Bound every term including partial sums. An AE adapter must
            // decline GPU rendering for an unrepresentable transform.
            double span = std::abs(t[i]) + f.dw*std::abs(a[0][i]) + f.dh*std::abs(a[1][i]);
            if (!(span < (1LL << (63-fracBits)) - 1)) {
                std::fprintf(stderr, "Transform outside fixed-point range\n");
                std::exit(2);
            }
        }
        draws.push_back({pack(a[0][0]), pack(a[1][0]), pack(t[0]),
                         pack(a[0][1]), pack(a[1][1]), pack(t[1]), source});
    }

    void bin(Frame f) {
        int cols = tiles(f.dw);
        offsets.assign(cols * tiles(f.dh) + 1, 0);
        auto visit = [&](auto emit) {
            for (int i = 0; i < int(bounds.size()); ++i) {
                const auto& r = bounds[i];
                for (int y = r.top / tileSize; y < tiles(r.bottom); ++y)
                    for (int x = r.left / tileSize; x < tiles(r.right); ++x)
                        emit(y * cols + x, i);
            }
        };
        visit([&](int t, int) { ++offsets[t+1]; });
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        ids.resize(offsets.back());
        auto cursor = offsets;
        visit([&](int t, int i) { ids[cursor[t]++] = i; });
    }
};

struct Pixel { float c[4]; };

// Independent double-precision reference: no tiling, no precomputed GPU bounds.
double referenceError(const Plan& plan, Frame f, const std::vector<Pixel>& src,
                      int x, int y, const Pixel& actual) {
    double dst[4]{};
    for (size_t k = 0; k < plan.draws.size(); ++k) {
        const auto& a = plan.inverse[k].mat;
        double u = (x+.5)*a[0][0] + (y+.5)*a[1][0] + a[2][0] - .5;
        double v = (x+.5)*a[0][1] + (y+.5)*a[1][1] + a[2][1] - .5;
        double rgba[4]{};
        for (int j = int(floor(v)); j <= int(floor(v))+1; ++j) {
            for (int i = int(floor(u)); i <= int(floor(u))+1; ++i) {
                if (i < 0 || i >= f.sw || j < 0 || j >= f.sh) continue;
                const auto& p = src[(plan.draws[k].source*f.sh+j)*f.srcPitch+i];
                double w = (1-std::abs(u-i)) * (1-std::abs(v-j));
                for (int c = 0; c < 4; ++c) rgba[c] += w*p.c[c];
            }
        }
        for (int c = 0; c < 4; ++c) dst[c] = rgba[c] + (1-rgba[3])*dst[c];
    }
    double error = 0;
    for (int c = 0; c < 4; ++c) {
        if (!std::isfinite(actual.c[c])) std::exit(2);
        error = std::max(error, std::abs(dst[c]-actual.c[c]));
    }
    return error;
}

template<class Run>
float medianMs(Run run) {
    CUevent start, end;
    check(cuEventCreate(&start, 0));
    check(cuEventCreate(&end, 0));
    for (int i = 0; i < 3; ++i) run();
    std::vector<float> times(15);
    for (auto& ms : times) {
        check(cuEventRecord(start, nullptr));
        run();
        check(cuEventRecord(end, nullptr));
        check(cuEventSynchronize(end));
        check(cuEventElapsedTime(&ms, start, end));
    }
    check(cuEventDestroy(start));
    check(cuEventDestroy(end));
    std::sort(times.begin(), times.end());
    return times[times.size()/2];
}

void run(CUmodule module, const char* label, Frame f, int count, bool sparse) {
    constexpr int sources = 3;
    std::vector<Pixel> src(sources * f.srcPitch * f.sh);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> rand01(0, 1);
    for (auto& p : src) {
        float a = rand01(rng);
        p = {{2*a*rand01(rng), a*rand01(rng), -.25f*a, a}};
    }
    Plan plan;
    for (int i = 0; i < count; ++i) {
        auto m = CloneMatrix({.9 + .05*(i%5), 1, 7.5, 0, 0}, i, i%2, 1, f.sw*.5, f.sh*.5);
        m.mat[2][0] += sparse ? rand01(rng)*f.dw - f.sw*.5 : i*.25;
        m.mat[2][1] += sparse ? rand01(rng)*f.dh - f.sh*.5 : -i*.125;
        plan.add(f, i%sources, m);
    }
    const auto begin = std::chrono::steady_clock::now();
    plan.bin(f);
    const double binMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();

    std::vector<Pixel> a(f.dh*f.dstPitch), b(a.size());
    Buffer input(src), dst(a), draws(plan.draws), offsets(plan.offsets), ids(plan.ids);
    CUfunction one, all, dense;
    check(cuModuleGetFunction(&one, module, "single"));
    check(cuModuleGetFunction(&all, module, "tiled"));
    check(cuModuleGetFunction(&dense, module, "fused"));
    auto single = [&] {
        check(cuMemsetD8Async(dst.ptr, 0, a.size()*sizeof(Pixel), nullptr));
        for (int i = 0; i < int(plan.draws.size()); ++i) {
            auto r = plan.bounds[i];
            void* args[]{&input.ptr, &dst.ptr, &f, &draws.ptr, &i, &r.left, &r.top, &r.right, &r.bottom};
            check(cuLaunchKernel(one, tiles(r.right-r.left), tiles(r.bottom-r.top), 1,
                                 tileSize, tileSize, 1, 0, nullptr, args, nullptr));
        }
    };
    auto tiled = [&] {
        void* args[]{&input.ptr, &dst.ptr, &f, &draws.ptr, &offsets.ptr, &ids.ptr};
        check(cuLaunchKernel(all, tiles(f.dw), tiles(f.dh), 1,
                             tileSize, tileSize, 1, 0, nullptr, args, nullptr));
    };
    auto fused = [&] {
        int n = int(plan.draws.size());
        void* args[]{&input.ptr, &dst.ptr, &f, &draws.ptr, &n};
        check(cuLaunchKernel(dense, tiles(f.dw), tiles(f.dh), 1,
                             tileSize, tileSize, 1, 0, nullptr, args, nullptr));
    };
    float first = medianMs(single);
    check(cuMemcpyDtoH(a.data(), dst.ptr, a.size()*sizeof(Pixel)));
    double maxErr = 0, diff = 0;
    auto compare = [&](auto render) {
        // Poison background and padding to detect missing stores and stray writes.
        check(cuMemsetD8(dst.ptr, 0xff, b.size()*sizeof(Pixel)));
        float ms = medianMs(render);
        check(cuMemcpyDtoH(b.data(), dst.ptr, b.size()*sizeof(Pixel)));
        for (int y = 0; y < f.dh; ++y) for (int x = 0; x < f.dstPitch; ++x) {
            int i = y*f.dstPitch+x;
            for (int c = 0; c < 4; ++c) {
                if (x >= f.dw) {
                    if (!std::isnan(b[i].c[c])) std::exit(2);
                    continue;
                }
                double d = std::abs(a[i].c[c] - b[i].c[c]);
                if (!std::isfinite(d)) std::exit(2);
                diff = std::max(diff, d);
            }
            if (x < f.dw && (f.dw < 128 || i % 257 == 0))
                maxErr = std::max(maxErr, referenceError(plan, f, src, x, y, b[i]));
        }
        return ms;
    };
    float second = compare(tiled);
    float third = compare(fused);
    std::printf("%s %dx%d: %zu draws; single %.3f ms, tiled %.3f ms, fused %.3f ms; "
                "bin %.3f ms (%zu IDs); max |delta| GPU %.3g, CPU %.3g\n",
                label, f.dw, f.dh, plan.draws.size(), first, second, third, binMs, plan.ids.size(), diff, maxErr);
    if (diff > 1e-6 || maxErr > 2e-6) std::exit(2);
}

int main() {
    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    char name[128]{};
    check(cuDeviceGetName(name, sizeof name, device));
    std::puts(name);
    CUcontext context;
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    CUmodule module;
    check(cuModuleLoad(&module, "composite.ptx"));
    run(module, "edges", {57, 41, 61, 97, 63, 101}, 17, true);
    run(module, "sparse", {128, 96, 128, 1920, 1080, 1920}, 100, true);
    run(module, "dense", {1920, 1080, 1920, 1920, 1080, 1920}, 24, false);
    run(module, "sparse", {128, 96, 128, 3840, 2160, 3840}, 100, true);
    run(module, "dense", {3840, 2160, 3840, 3840, 2160, 3840}, 24, false);
    check(cuModuleUnload(module));
    check(cuDevicePrimaryCtxRelease(device));
}
