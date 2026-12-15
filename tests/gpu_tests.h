// Run the plug-in selectors on actual device memory, with simulated AE callbacks.
#pragma once
#include <array>
#include <chrono>

#ifdef KT_CUDA_EMU
// The kernel source, compiled for the host. Each launch walks the same grid
// of 16x16 blocks and builds the same per-tile draw mask as the device entry.
#include "../GPU/Composite.cu"
namespace ktcuda {
static CUresult KT_CUDA_CALL emuLoad(CUmodule* module, const void*) {
    *module = reinterpret_cast<CUmodule>(size_t(1));
    return 0;
}
static CUresult KT_CUDA_CALL emuUnload(CUmodule) { return 0; }
static CUresult KT_CUDA_CALL emuFunction(CUfunction* f, CUmodule, const char* name) {
    *f = reinterpret_cast<CUfunction>(size_t(std::strcmp(name, "ktBlend") ? 1 : 2));
    return 0;
}
static CUresult KT_CUDA_CALL emuLaunch(CUfunction f, unsigned gx, unsigned gy, unsigned,
    unsigned, unsigned, unsigned, unsigned, CUstream, void** params, void**) {
    const Batch batch = *static_cast<const Batch*>(params[0]);
    const bool front = reinterpret_cast<size_t>(f) == 1;
    for (unsigned blockY = 0; blockY < gy; ++blockY) for (unsigned blockX = 0; blockX < gx; ++blockX) {
        const int bx = batch.startX + int(blockX)*tile + batch.dst.x;
        const int by = batch.startY + int(blockY)*tile + batch.dst.y;
        unsigned bits = 0;
        if (batch.dense) bits = 0xffffffffu >> (maxDraws-batch.count);
        else for (int lane = 0; lane < 32; ++lane) if (touches(batch, lane, bx, by)) bits |= 1u << lane;
        if (!bits && !batch.first) continue;
        for (int ty = 0; ty < tile; ++ty) for (int tx = 0; tx < tile; ++tx) {
            const int col = batch.startX + int(blockX)*tile + tx;
            const int row = batch.startY + int(blockY)*tile + ty;
            if (col >= batch.dst.width || row >= batch.dst.height) continue;
            if (front) shade<true>(batch, bits, col, row);
            else shade<false>(batch, bits, col, row);
        }
    }
    return 0;
}
static CUresult KT_CUDA_CALL emuSync(CUstream) { return 0; }
static CUresult KT_CUDA_CALL emuCopy(const CUDA_MEMCPY2D* op, CUstream) {
    for (size_t row = 0; row < op->Height; ++row)
        std::memcpy(reinterpret_cast<char*>(op->dstDevice) + row*op->dstPitch,
                    reinterpret_cast<const char*>(op->srcDevice) + row*op->srcPitch, op->WidthInBytes);
    return 0;
}
static CUresult KT_CUDA_CALL emuMemory(size_t* free, size_t* total) {
    *free = *total = size_t(8) << 30;
    return 0;
}
bool Driver::open() {
    current = cuCtxGetCurrent; push = cuCtxPushCurrent; pop = cuCtxPopCurrent;
    load = emuLoad; unload = emuUnload; function = emuFunction; launch = emuLaunch;
    sync = emuSync; copy = emuCopy; memory = emuMemory;
    return true;
}
}
#endif

namespace {
void checked(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(result, &msg);
        std::fprintf(stderr, "CUDA error %d: %s\n", int(result), msg ? msg : "?");
        std::exit(1);
    }
}

using Float4 = std::array<float, 4>;

// Reference uses straight colors and explicit coverage regions instead of
// the division-free premultiplied expressions in the device kernel.
double straightBlend(int id, double s, double d) {
    switch (id) {
        case 1: return s;
        case 2: return d;
        case 5: return s + d;
        case 6: return s * d;
        case 7: return 1 - (1-s)*(1-d);
        case 8: return d <= .5 ? 2*s*d : 1 - 2*(1-s)*(1-d);
        case 10: return s <= .5 ? 2*s*d : 1 - 2*(1-s)*(1-d);
        case 11: return std::min(s,d);
        case 12: return std::max(s,d);
        case 19: return s*(1-d) + d*(1-s);
        case 20: return d - s;
        default: std::abort();
    }
}

void reference(int id, const double* p, double* dst) {
    const double sa = p[3], da = dst[3];
    for (int c = 0; c < 3; ++c) {
        const double mixed = sa && da ? straightBlend(id, p[c]/sa, dst[c]/da) : 0;
        dst[c] = (1-da)*p[c] + (1-sa)*dst[c] + sa*da*mixed;
    }
    dst[3] = sa + da - sa*da;
}

int codeValue(double value, int levels) {
    return int(std::round(std::min(1., std::max(0., value)) * levels));
}

int levelsFor(int bpc) { return bpc == 8 ? 255 : bpc == 16 ? 32768 : 0; }

struct DevicePixels {
    std::vector<Float4> cpu;
    CUdeviceptr device{};
    DevicePixels(int seed, PF_EffectWorld& w, int x, int y, int width, int height, int pitch, int bpc = 0)
        : cpu(pitch * height, Float4{{-9, -9, -9, -9}}) {
        if (seed) {
            for (int j = 0; j < height; ++j) for (int i = 0; i < width; ++i) {
                float a = ((seed + 7*i + 3*j)%17) / 16.f;
                auto& pixel = cpu[j*pitch+i];
                pixel = {{-a*.25f, a*seed*.07f, a*i*.04f, a}};
                if (bpc) {
                    // Transparent edges, half-gray branches, black and white,
                    // independent channels, plus negative and HDR floats.
                    for (int c = 0; c < 3; ++c) {
                        float v = ((i*(c+1) + 3*j + seed*(c+3))%25) / 24.f;
                        if (bpc == 32 && c == 0) v = 1.25f*v - .125f;
                        pixel[c] = a*v;
                    }
                    const int levels = levelsFor(bpc);
                    if (levels)
                        for (float& v : pixel) v = float(codeValue(v, levels))/levels;
                }
            }
        }
        checked(cuMemAlloc(&device, bytes()));
        checked(cuMemcpyHtoD(device, cpu.data(), bytes()));
        w = {nullptr, width, height, pitch*16, x, y, {}, reinterpret_cast<void*>(device)};
    }
    size_t bytes() const { return cpu.size()*sizeof(Float4); }
    ~DevicePixels() { cuMemFree(device); }
};

void rejected(Request req) {
    Result out{};
    out.flags = PF_RenderOutputFlag_GPU_RENDER_POSSIBLE;
    PF_PreRenderExtra pre{&req, &out, &host};
    assert(!EffectMain(PF_Cmd_SMART_PRE_RENDER, &in, nullptr, nullptr, nullptr, &pre));
    assert(!(out.flags & PF_RenderOutputFlag_GPU_RENDER_POSSIBLE));
    req.pre_render_data = out.pre_render_data;
    PF_SmartRenderExtra cpu{&req, &host};
    host.output.rowbytes = 64*16;
    host.draws.clear();
    assert(!EffectMain(PF_Cmd_SMART_RENDER, &in, nullptr, nullptr, nullptr, &cpu) && !host.draws.empty() && host.live.empty());
    assert(host.lastXfer == GetXferMode(host.mode));
    out.delete_pre_render_data_func(out.pre_render_data);
    host.requests.clear();
}

struct Comparison {
    double maxError = 0;
    int maxCodes = 0;
};

Comparison compareGpu(Request req, const char* name, bool fail = false, bool palette = false, int cacheHits = 0) {
    Result result{};
    PF_PreRenderExtra pre{&req, &result, &host};
    assert(!EffectMain(PF_Cmd_SMART_PRE_RENDER, &in, nullptr, nullptr, nullptr, &pre));
    assert(result.flags & PF_RenderOutputFlag_GPU_RENDER_POSSIBLE);
    req.pre_render_data = result.pre_render_data;
    const auto& plan = *static_cast<const LayerPack*>(req.pre_render_data);
    const auto& r = req.output_request.rect;
    const int width = r.right-r.left, height = r.bottom-r.top, pitch = width+5;
    DevicePixels out(0, host.output, r.left, r.top, width, height, pitch);
    std::vector<std::unique_ptr<DevicePixels>> frames;
    for (size_t i = 0; i < plan.sources.size(); ++i) {
        frames.emplace_back(new DevicePixels(int(i+1), host.worlds[CheckoutId(i)], 1, 2, 63, 62, 66, palette ? req.bitdepth : 0));
    }
    PF_SmartRenderExtra render{&req, &host};
    if (fail) host.failCheckout = CheckoutId(2);
    const auto err = EffectMain(PF_Cmd_SMART_RENDER_GPU, &in, nullptr, nullptr, nullptr, &render);
    assert(host.live.empty() && host.peak <= ktcuda::maxLive);
    if (fail || host.cancelAfterInputs >= 0) {
        assert(err == (fail ? 73 : 93));
        result.delete_pre_render_data_func(result.pre_render_data);
        return {};
    }
    assert(!err && host.pixelCalls + cacheHits == int(frames.size()));
    if (plan.runtime) {
        const auto stats = plan.runtime->last;
        assert(std::string(stats.backend)=="CUDA" && stats.gpuHits==size_t(cacheHits));
        assert(stats.active>0 && stats.sources==frames.size());
    }
    checked(cuMemcpyDtoH(out.cpu.data(), out.device, out.bytes()));
    if (cacheHits) {
        // Simultaneous MFR readers pin the same immutable device copies,
        // but use independent outputs and host checkout lifetimes.
        CUcontext ctx = nullptr;
        checked(cuCtxGetCurrent(&ctx));
        std::thread readers[3];
        for (auto& reader: readers) reader = std::thread([&] {
            checked(cuCtxPushCurrent(ctx));
            {
                Host h;
                h.requests = host.requests;
                h.worlds = host.worlds;
                PF_InData data = in;
                data.utils = &h;
                DevicePixels target(0,h.output,r.left,r.top,width,height,pitch);
                PF_SmartRenderExtra concurrent{&req,&h};
                assert(!EffectMain(PF_Cmd_SMART_RENDER_GPU,&data,nullptr,nullptr,nullptr,&concurrent));
                assert(h.pixelCalls==1 && h.live.empty());
                checked(cuMemcpyDtoH(target.cpu.data(),target.device,target.bytes()));
                assert(target.cpu == out.cpu);
            }
            CUcontext popped = nullptr;
            checked(cuCtxPopCurrent(&popped));
        });
        for (auto& reader: readers) reader.join();
        puts("PASS: concurrent GPU readers, one checkout each");
    }
    Comparison error;
    const int levels = levelsFor(req.bitdepth);
    for (int row = 0; row < height; ++row) for (int col = 0; col < pitch; ++col) {
        const auto& actual = out.cpu[row*pitch+col];
        if (col >= width) {
            for (auto c : actual) assert(c == -9);
            continue;
        }
        double dst[4]{};
        for (const Draw& d : plan.draws) {
            PF_FloatMatrix inv{};
            assert(InvertAffine(d.matrix, inv));
            const auto& m = inv.mat;
            double x = r.left+col+.5, y = r.top+row+.5;
            double u = x*m[0][0]+y*m[1][0]+m[2][0]-1.5;
            double v = x*m[0][1]+y*m[1][1]+m[2][1]-2.5;
            double p[4]{};
            for (int j = int(floor(v)); j <= int(floor(v))+1; ++j) {
                for (int i = int(floor(u)); i <= int(floor(u))+1; ++i) {
                    if (i < 0 || i >= 63 || j < 0 || j >= 62) continue;
                    const auto& src = frames[d.source]->cpu[j*66+i];
                    // Inputs are straight: weight each tap's color by its alpha.
                    double w = (1-std::abs(u-i))*(1-std::abs(v-j));
                    for (int c = 0; c < 3; ++c) p[c] += w*src[c]*src[3];
                    p[3] += w*src[3];
                }
            }
            for (double& c:p) c *= d.opacity;
            for (int n = 0; n < d.repeats; ++n) reference(host.mode, p, dst);
        }
        // The output is straight again. Compare it in the premultiplied
        // domain of the reference, and directly wherever alpha is significant.
        for (int c = 0; c < 4; ++c) {
            assert(std::isfinite(actual[c]));
            const double value = c < 3 ? double(actual[c])*actual[3] : actual[c];
            error.maxError = std::max(error.maxError, std::abs(value-dst[c]));
            if (levels) error.maxCodes = std::max(error.maxCodes,
                std::abs(codeValue(value, levels) - codeValue(dst[c], levels)));
            if (c < 3 && dst[3] > .05) assert(std::abs(actual[c]-dst[c]/dst[3]) < 2e-4);
            if (c < 3 && dst[3] == 0) assert(actual[c] == 0);
        }
    }
    if (!palette || error.maxError >= 1e-5 || error.maxCodes > 1)
        printf("%s (mode %d, %d bpc): %zu ops, %d inputs, peak %zu, max error %.8g\n",
               name, host.mode, req.bitdepth, plan.gpu.size(), host.pixelCalls, host.peak, error.maxError);
    assert(error.maxError < 1e-5 && error.maxCodes <= 1);
    result.delete_pre_render_data_func(result.pre_render_data);
    return error;
}

// A white shape with a soft edge and white "matte" color left under its fully
// transparent pixels, stacked over an opaque dark one. Blending the straight
// colors as if they were premultiplied turns the whole soft edge white.
void edges(Request req) {
    host = Host{};
    host.keys = {0, 10};
    host.rate = 0;
    host.startAt = {{0, 0}, {10, 1}};
    host.offset = 0;
    Result result{};
    PF_PreRenderExtra pre{&req, &result, &host};
    assert(!EffectMain(PF_Cmd_SMART_PRE_RENDER, &in, nullptr, nullptr, nullptr, &pre));
    assert(result.flags & PF_RenderOutputFlag_GPU_RENDER_POSSIBLE);
    req.pre_render_data = result.pre_render_data;
    const auto& plan = *static_cast<const LayerPack*>(req.pre_render_data);
    assert(plan.sources.size() == 2 && plan.draws.size() == 2);
    const auto& r = req.output_request.rect;
    const int width = r.right-r.left, height = r.bottom-r.top;
    DevicePixels out(0, host.output, r.left, r.top, width, height, width);
    std::vector<std::unique_ptr<DevicePixels>> frames;
    for (size_t i = 0; i < 2; ++i) {
        frames.emplace_back(new DevicePixels(0, host.worlds[CheckoutId(i)], 0, 0, 64, 64, 64));
        const bool top = plan.draws[1].source == i;
        for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x) {
            const float ramp = std::min(1.f, std::max(0.f, (x-20)/8.f));
            frames[i]->cpu[y*64+x] = top ? Float4{{1, 1, 1, ramp}} : Float4{{.1f, .1f, .1f, 1}};
        }
        checked(cuMemcpyHtoD(frames[i]->device, frames[i]->cpu.data(), frames[i]->bytes()));
    }
    PF_SmartRenderExtra render{&req, &host};
    assert(!EffectMain(PF_Cmd_SMART_RENDER_GPU, &in, nullptr, nullptr, nullptr, &render) && host.live.empty());
    checked(cuMemcpyDtoH(out.cpu.data(), out.device, out.bytes()));
    for (int row = 0; row < height; ++row) for (int col = 0; col < width; ++col) {
        const float a = std::min(1.f, std::max(0.f, (r.left+col-20)/8.f));
        const auto& p = out.cpu[row*width+col];
        for (int c = 0; c < 3; ++c) assert(std::abs(p[c] - (a + (1-a)*.1f)) < 1e-5);
        assert(p[3] == 1);
    }
    result.delete_pre_render_data_func(result.pre_render_data);
    puts("PASS: soft edges over an opaque clone stay free of matte color");
}

void blendMatrix(Request req) {
    for (int bpc : {8, 16, 32}) {
        req.bitdepth = bpc;
        Comparison worst;
        for (int id : {1, 2, 5, 6, 7, 8, 10, 11, 12, 19, 20}) {
            host = Host{};
            host.mode = id;
            host.sequence = 1; host.copies = 2;
            host.keys = {0, 3, 9, 15, 20, 26};
            host.scalePercent = 97.5;
            auto error = compareGpu(req, "Blend matrix", false, true);
            worst.maxError = std::max(worst.maxError, error.maxError);
            worst.maxCodes = std::max(worst.maxCodes, error.maxCodes);
        }
        // Unsupported transfers must still reach AE, with their original IDs.
        for (int id : {3, 4, 9, 13, 14, 15, 16, 17, 18, 21, 22}) {
            host = Host{};
            host.mode = id;
            rejected(req);
        }
        printf("%d bpc: 11 modes, max float error %.8g, max integer code delta %d\n",
               bpc, worst.maxError, worst.maxCodes);
    }
}

#ifdef KT_BENCHMARK
// Real device timings for the integrated callback, excluding setup and test uploads.
void benchmark(Request req, const char* label, int w, int h, int copies, int sequence, int mode = 1) {
    host = Host{};
    host.mode = mode;
    host.copies = copies;
    host.sequence = sequence;
    host.content = host.maxBounds = {0, 0, w, h};
    host.offset = w == 128 ? 37 : 0;
    host.angle = sequence == 24 ? 7.5 : 0;
    host.centerX = w/2;
    host.centerY = h/2;
    req.output_request.rect = {0, 0, 3840, 2160};
    DevicePixels src(1, host.world, 0, 0, w, h, w, req.bitdepth == 32 ? 0 : req.bitdepth);
    DevicePixels dst(0, host.output, 0, 0, 3840, 2160, 3840);
    Result result{};
    PF_PreRenderExtra pre{&req, &result, &host};
    assert(!EffectMain(PF_Cmd_SMART_PRE_RENDER, &in, nullptr, nullptr, nullptr, &pre));
    assert(result.flags & PF_RenderOutputFlag_GPU_RENDER_POSSIBLE);
    req.pre_render_data = result.pre_render_data;
    PF_SmartRenderExtra render{&req, &host};
    const auto& plan = *static_cast<const LayerPack*>(req.pre_render_data);
    const auto batches = 1 + std::count_if(plan.gpu.begin(), plan.gpu.end(),
        [](const ktcuda::Prepared& op) { return op.flush; });
    std::vector<double> times;
    for (int i = 0; i < 12; ++i) {
        const auto start = std::chrono::steady_clock::now();
        assert(!EffectMain(PF_Cmd_SMART_RENDER_GPU, &in, nullptr, nullptr, nullptr, &render) && host.live.empty());
        const auto dt = std::chrono::steady_clock::now() - start;
        if (i >= 3) times.push_back(std::chrono::duration<double, std::milli>(dt).count());
    }
    std::sort(times.begin(), times.end());
    printf("4K %s: %zu ops, %d batches, %.3f ms median\n", label, plan.gpu.size(), int(batches), times[4]);
    result.delete_pre_render_data_func(result.pre_render_data);
}

#endif

void testCuda() {
    checked(cuInit(0));
    CUdevice gpu;
    CUcontext ctx;
    CUstream stream;
    checked(cuDeviceGet(&gpu, 0));
    checked(cuDevicePrimaryCtxRetain(&ctx, gpu));
    checked(cuCtxSetCurrent(ctx));
    checked(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    SPBasicSuite suitesMock{};
    suitesMock.gpu.info = {PF_GPU_Framework_CUDA, true, ctx, stream};
    in = PF_InData{&host};
    in.pica_basicP = &suitesMock;
    in.quality = PF_Quality_HI;
    PF_GPUDeviceSetupInput info{};
    PF_GPUDeviceSetupOutput state{};
    PF_GPUDeviceSetupExtra setup{&info, &state};
    PF_OutData output{};
    output.out_flags2 = PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
    assert(!EffectMain(PF_Cmd_GPU_DEVICE_SETUP, &in, &output, nullptr, nullptr, &setup) && !state.gpu_data && !output.out_flags2);
    info.what_gpu = PF_GPU_Framework_CUDA;
    suitesMock.gpu.info.compatibleB = false;
    assert(!EffectMain(PF_Cmd_GPU_DEVICE_SETUP, &in, &output, nullptr, nullptr, &setup) && !state.gpu_data && !output.out_flags2);
    suitesMock.gpu.info.compatibleB = true;
    assert(!EffectMain(PF_Cmd_GPU_DEVICE_SETUP, &in, &output, nullptr, nullptr, &setup) && state.gpu_data && output.out_flags2);
    Request req{{{3, 5, 54, 50}}, 32, nullptr, state.gpu_data, PF_GPU_Framework_CUDA, 0};
    host = Host{};
    auto other = req;
    other.bitdepth = 12; rejected(other);
    other = req; other.what_gpu = 1; rejected(other);
    other = req; other.gpu_data = nullptr; rejected(other);
    other = req; other.output_request.field = 1; rejected(other);
    other = req; other.output_request.channel_mask = PF_ChannelMask_ALPHA; rejected(other);
    blendMatrix(req);
    // The Renderer popup keeps an instance on the CPU even when AE offers CUDA.
    host = Host{};
    host.settings[KT_RENDERER] = 1;
    in.token = 77;
    rejected(req);
    assert(std::string(kt::runtime(77)->last.reason) == "CPU selected");
    kt::retire(77);
    in.token = 0;
    edges(req);
    host = Host{};
    auto* device = static_cast<ktcuda::Device*>(state.gpu_data);
    const auto saved = device->blendKernel;
    device->blendKernel = nullptr;
    host.mode = 5; rejected(req);
    device->blendKernel = saved;
    host = Host{};
    host.sequence = 1; host.copies = host.limit = 300;
    compareGpu(req, "Long repeat split");
    // Seventeen sources each needed twice cannot fit sixteen live worlds.
    host = Host{};
    host.rate = 0;
    host.keys.resize(34);
    for (int i = 0; i < 34; ++i) { host.keys[i] = i; host.startAt[i] = i%17; }
    in.current_time = 40;
    rejected(req);
    in.current_time = 30;
    // The same ID can stay open across a batch while others are evicted.
    host = Host{};
    host.rate = 0;
    host.keys = {0,1,2,3,4,5,6,7,8,9};
    for (int i = 0; i < 10; ++i) host.startAt[i] = i%5;
    host.startAt[4] = 0; host.startAt[6] = 5; host.startAt[7] = 6;
    host.startAt[8] = 7; host.startAt[9] = 0;
    host.peak = 0; host.pixelCalls = 0;
    compareGpu(req, "Interleaved reuse");
    host = Host{};
    host.sequence = 1; host.copies = 100;
    compareGpu(req, "Repeated over");
    host = Host{};
    host.offset = 1; host.copies = 67; host.sequence = 6;
    host.scalePercent = 97.5;
    compareGpu(req, "Subpixel batches");
    host = Host{};
    host.offset = 1; host.copies = 67;
    host.cancelAfterInputs = 1;
    compareGpu(req, "Cancel after asynchronous batch");
    host = Host{};
    host.keys = {0, 2, 4, 8, 9, 12, 17, 20, 21, 22, 23, 24};
    host.offset = 1;
    compareGpu(req, "Streaming");
    host = Host{};
    host.keys = {0, 2, 4, 8};
    compareGpu(req, "Checkout failure", true);
    host = Host{};
    host.keys = {4, 14, 20};
    host.angle = 15; host.centerX = 32; host.centerY = 32; host.flip = true;
    compareGpu(req, "Rotation and flip");
    in.token=501;
    host=Host{};
    host.extended=true;
    host.settings={{KT_POOL,2},{KT_LAYOUT,2},{KT_SLOTS,2},{KT_ALPHA,75},{KT_FADE_IN,2},
                   {KT_SPACING_X,8},{KT_SPACING_Y,12},{KT_SEED,35},{KT_JITTER_RATE,25}};
    host.layers={KT_LAYER_3,KT_LAYER_5};
    host.copies=4;
    compareGpu(req,"GPU fade + grid + pool");
    host=Host{};
    host.offset=1; host.sequence=33; host.copies=33; host.scalePercent=50;
    compareGpu(req,"Adaptive dispatch");
    assert(std::string(kt::runtime(in.token)->last.reason)=="Adaptive");
    for(int attempt=0; attempt<5; ++attempt) {
        host=Host{};
        host.keys={0,4,10}; host.rate=0;
        host.startAt={{0,0},{4,1},{10,2}};
        host.generation=attempt<3 ? 11 : 12;
        ++in.current_time;
        if (attempt==4) in.token=502;
        compareGpu(req,"GPU reuse",false,false,attempt==2 ? 2 : 0);
    }
    kt::retire(501); kt::retire(502);
    in.token=0; in.current_time=30;
#ifdef KT_BENCHMARK
    benchmark(req, "100 small sprites", 128, 96, 100, 100);
    benchmark(req, "24 rotated full frames", 3840, 2160, 24, 24);
    benchmark(req, "100 repeats", 3840, 2160, 100, 1);
    auto low = req;
    low.bitdepth = 8;
    benchmark(low, "8 bpc Add, 100 small sprites", 128, 96, 100, 100, 5);
    low.bitdepth = 16;
    benchmark(low, "16 bpc Screen, 24 full frames", 3840, 2160, 24, 24, 7);
#endif
    host = Host{};
    host.world.rowbytes = 17;
    Result result{};
    PF_PreRenderExtra pre{&req, &result, &host};
    assert(!EffectMain(PF_Cmd_SMART_PRE_RENDER, &in, nullptr, nullptr, nullptr, &pre));
    req.pre_render_data = result.pre_render_data;
    PF_SmartRenderExtra render{&req, &host};
    assert(EffectMain(PF_Cmd_SMART_RENDER_GPU, &in, nullptr, nullptr, nullptr, &render) && host.live.empty());
    result.delete_pre_render_data_func(result.pre_render_data);
    host = Host{};
    rejected(req); // A bad device layout disables subsequent GPU requests.
    PF_GPUDeviceSetdownInput release{state.gpu_data};
    PF_GPUDeviceSetdownExtra end{&release};
    assert(!EffectMain(PF_Cmd_GPU_DEVICE_SETDOWN, &in, &output, nullptr, nullptr, &end) && !suitesMock.acquired && !suitesMock.gpu.allocations);
    checked(cuStreamDestroy(stream));
    checked(cuDevicePrimaryCtxRelease(gpu));
    puts("PASS: CUDA dispatch, fallback, lifetime and error handling");
}
}
