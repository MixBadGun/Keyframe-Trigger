#pragma once
#include "Driver.h"

namespace ktcuda {
template<class T>
class Suite {
    SPBasicSuite* basic;
    const char* name;
    A_long version;
    const void* value = nullptr;
public:
    Suite(PF_InData* data, const char* id, A_long v) : basic(data->pica_basicP), name(id), version(v) {
        if (basic->AcquireSuite(name, version, &value)) value = nullptr;
    }
    ~Suite() { if (value) basic->ReleaseSuite(name, version); }
    const T* operator->() const { return static_cast<const T*>(value); }
    explicit operator bool() const { return value != nullptr; }
};

static PF_Err setup(PF_InData* in, PF_OutData* out, PF_GPUDeviceSetupExtra* extra) {
    out->out_flags2 &= ~PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
    extra->output->gpu_data = nullptr;
    if (extra->input->what_gpu != PF_GPU_Framework_CUDA) return PF_Err_NONE;
    Suite<PF_GPUDeviceSuite1> gpu(in, kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1);
    Suite<PF_WorldSuite2> worlds(in, kPFWorldSuite, kPFWorldSuiteVersion2);
    PF_GPUDeviceInfo info{};
    const auto index = extra->input->device_index;
    if (!gpu || !worlds || gpu->GetDeviceInfo(in->effect_ref, index, &info) ||
        !info.compatibleB || info.device_framework != PF_GPU_Framework_CUDA) return PF_Err_NONE;
    std::unique_ptr<Device> device(new (std::nothrow) Device{});
    if (!device || !device->init(index, info.contextPV)) return PF_Err_NONE;
    extra->output->gpu_data = device.release();
    out->out_flags2 |= PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
    return PF_Err_NONE;
}

static PF_Err setdown(PF_InData* in, PF_GPUDeviceSetdownExtra* extra) {
    auto* device = static_cast<Device*>(extra->input->gpu_data);
    if (!device) return PF_Err_NONE;
    Suite<PF_GPUDeviceSuite1> gpu(in,kPFGPUDeviceSuite,kPFGPUDeviceSuiteVersion1);
    {
        Context scope(device->api,device->context);
        if (gpu && scope.valid) device->cache.clear(in,gpu,device->index);
    }
    delete device;
    return PF_Err_NONE;
}

// Apply the half-pixel convention once, before quantization. The guard
// bounds every partial sum, not just the final translated coordinate.
static bool pack(const Draw& draw, const PF_Rect& bounds, Op& op) {
    PF_FloatMatrix inv{};
    if (!InvertAffine(draw.matrix, inv)) return false;
    const double x = (std::max)(std::abs(double(bounds.left)), std::abs(double(bounds.right)));
    const double y = (std::max)(std::abs(double(bounds.top)), std::abs(double(bounds.bottom)));
    auto& a = inv.mat;
    for (int axis = 0; axis < 2; ++axis) {
        a[2][axis] += .5 * (a[0][axis] + a[1][axis] - 1);
        const double span = std::abs(a[2][axis]) + (1+x)*std::abs(a[0][axis]) + (1+y)*std::abs(a[1][axis]);
        if (!(span < (1LL << (63-fraction)) - 1)) return false;
    }
    op.xx = std::llround(a[0][0]*unit); op.yx = std::llround(a[1][0]*unit);
    op.xy = std::llround(a[0][1]*unit); op.yy = std::llround(a[1][1]*unit);
    op.tx = std::llround(a[2][0]*unit); op.ty = std::llround(a[2][1]*unit);
    op.left = bounds.left; op.top = bounds.top;
    op.right = bounds.right; op.bottom = bounds.bottom;
    op.repeats = draw.repeats;
    op.opacity = draw.opacity;
    return true;
}

// Never infer a CUDA mode from an enum offset. The popup includes a separator,
// and several SDK transfer IDs are non-contiguous or have legacy variants.
static Blend gpuMode(A_long popup) {
    if (popup < 1 || popup > 21) return Blend::Unsupported;
    switch (GetXferMode(popup)) {
        case PF_Xfer_IN_FRONT:   return Blend::Front;
        case PF_Xfer_BEHIND:     return Blend::Behind;
        case PF_Xfer_ADD:        return Blend::Add;
        case PF_Xfer_MULTIPLY:   return Blend::Multiply;
        case PF_Xfer_SCREEN:     return Blend::Screen;
        case PF_Xfer_OVERLAY:    return Blend::Overlay;
        case PF_Xfer_HARD_LIGHT: return Blend::HardLight;
        case PF_Xfer_DARKEN:     return Blend::Darken;
        case PF_Xfer_LIGHTEN:    return Blend::Lighten;
        case PF_Xfer_EXCLUSION:  return Blend::Exclusion;
        case PF_Xfer_SUBTRACT:   return Blend::Subtract;
        default:                 return Blend::Unsupported;
    }
}

constexpr int maxLive = 16;
constexpr int maxBlends = 256;
constexpr size_t maxOps = 4096;

// Decide on CPU fallback before requesting GPU worlds. Plan the lifetime
// of each distinct checkout ID here; the render callback cannot re-open it.
static bool prepare(PF_InData* in, PF_PreRenderExtra* extra, LayerPack& plan) {
    const auto& input = *extra->input;
    const auto* dev = static_cast<const Device*>(input.gpu_data);
    // The requested depth and the device pixel layout are different contracts.
    // AE supplies GPU_BGRA128 worlds even for lower-depth requests. Leave
    // integer conversion to the host; never reinterpret a CPU world as float4.
    const auto mode = gpuMode(plan.xfer);
    const auto decline = [&](const char* why) { plan.status.reason = why; return false; };
    if (input.what_gpu != PF_GPU_Framework_CUDA || !dev) return decline("No CUDA device");
    if (dev->disabled || input.device_index != dev->index) return decline("Device unavailable");
    if (mode == Blend::Unsupported) return decline("CPU blend mode");
    // In front and Behind are the same accumulation in opposite directions:
    // walk the clones nearest first and stop at the first opaque pixel.
    const bool under = mode == Blend::Front || mode == Blend::Behind;
    if (!under && !dev->blendKernel) return decline("Missing blend kernel");
    if ((input.bitdepth != 8 && input.bitdepth != 16 && input.bitdepth != 32) ||
        input.output_request.channel_mask != PF_ChannelMask_ARGB ||
        input.output_request.field != PF_Field_FRAME || in->field != PF_Field_FRAME ||
        in->quality != PF_Quality_HI) return decline("Field / channels / quality");
    if (plan.draws.empty()) return decline("Empty request");
    if (plan.draws.size() > maxOps) return decline("Draw limit");

    // Limit outstanding input worlds for large layers. This is a nominal
    // footprint bound (row padding and the host's own caches are separate).
    constexpr double budget = 512.0 * 1024 * 1024;
    int slots = maxLive;
    for (const auto& draw : plan.draws) {
        const auto& r = plan.sources[draw.source].result;
        const double bytes = (double(r.right) - r.left) * (double(r.bottom) - r.top) * 16;
        while (slots && slots * bytes > budget) --slots;
        if (!slots) return decline("Input memory budget");
    }
    std::vector<Prepared> ops;
    ops.reserve(plan.draws.size());
    const size_t empty = plan.sources.size(), total = plan.draws.size();
    const auto at = [&](size_t step) { return mode == Blend::Front ? total-1-step : step; };
    std::vector<size_t> last(empty);
    for (size_t k = 0; k < total; ++k) last[plan.draws[at(k)].source] = k;
    size_t held[maxLive];
    std::fill_n(held, maxLive, empty);
    int count = 0, blends = 0;
    for (size_t k = 0; k < total; ++k) {
        const size_t i = at(k);
        const auto& draw = plan.draws[i];
        Prepared p{};
        p.drawIndex = i;
        p.step = k;
        p.last = last[draw.source];
        const auto& result = plan.sources[draw.source].result;
        const auto box = ClipRect(input.output_request.rect,
            MapRect(result, draw.matrix, PixelTranslation(draw.matrix) ? 0 : 1));
        if (!HasArea(box) || !pack(draw, box, p.op)) return decline("Transform range");
        int slot = slots;
        for (int j = 0; j < slots; ++j) {
            if (held[j] == draw.source) { slot = j; break; }
            if (held[j] == empty && slot == slots) slot = j;
        }
        p.flush = count == maxDraws || blends + (std::min)(int(draw.repeats), maxBlends) > maxBlends ||
                  slot == slots;
        if (p.flush) {
            int available = slots;
            for (int j = 0; j < slots; ++j) {
                if (held[j] == empty || last[held[j]] < k) {
                    held[j] = empty;
                    available = j;
                }
            }
            if (slot == slots) slot = available;
            if (slot == slots) return decline("Live input limit"); // Too many interleaved source lifetimes.
        }
        p.slot = slot;
        held[slot] = draw.source;
        // Split large identical runs instead of forcing thousands of CPU
        // transforms. Keep the same source checked out across these chunks.
        for (int left = draw.repeats; left > 0; left -= maxBlends) {
            if (ops.size() == maxOps) return decline("Batch limit");
            p.op.repeats = (std::min)(left, maxBlends);
            if (p.flush) count = blends = 0;
            ops.push_back(p);
            ++count;
            blends += p.op.repeats;
            p.flush = true;
        }
    }
    plan.status.reason = "AE selected CPU";
    if (dev->api.copy && plan.id && plan.sources.size() > 1) {
        AEGP_SuiteHandler suites(in->pica_basicP);
        plan.cacheable = kt::state(in,suites,PF_ParamIndex_CHECK_ALL,plan.inputStamp);
    }
    plan.gpuBlend = under ? Blend::Front : mode;
    plan.gpu.swap(ops);
    return true;
}

static PF_Err image(PF_InData* in, const Suite<PF_GPUDeviceSuite1>& gpu, const Suite<PF_WorldSuite2>& worlds,
                    PF_EffectWorld* world, A_u_long index, Image& out) {
    if (!world || world->width <= 0 || world->height <= 0 || world->rowbytes % 16 ||
        world->rowbytes/16 < world->width || world->height > 65535*tile ||
        std::abs(double(world->origin_x)) > (1<<29) || std::abs(double(world->origin_y)) > (1<<29))
        return PF_Err_BAD_CALLBACK_PARAM;
    PF_PixelFormat format{};
    A_u_long device = 0;
    void* address = nullptr;
    PF_Err err = worlds->PF_GetPixelFormat(world, &format);
    if (!err) err = gpu->GetGPUWorldDeviceIndex(in->effect_ref, world, &device);
    if (!err) err = gpu->GetGPUWorldData(in->effect_ref, world, &address);
    if (err) return err;
    const auto ptr = reinterpret_cast<unsigned long long>(address);
    if (!ptr || ptr % 16 || device != index || format != PF_PixelFormat_GPU_BGRA128)
        return PF_Err_BAD_CALLBACK_PARAM;
    out = {ptr, world->width, world->height, world->rowbytes/16, world->origin_x, world->origin_y};
    return PF_Err_NONE;
}

static PF_Err render(PF_InData* in, PF_SmartRenderExtra* extra) {
    const auto& input = *extra->input;
    const auto* dev = static_cast<const Device*>(input.gpu_data);
    const auto* plan = static_cast<const LayerPack*>(input.pre_render_data);
    if (input.what_gpu != PF_GPU_Framework_CUDA || !dev || input.device_index != dev->index ||
        !plan || plan->gpu.empty())
        return PF_Err_BAD_CALLBACK_PARAM;

    Suite<PF_GPUDeviceSuite1> gpu(in, kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1);
    Suite<PF_WorldSuite2> worlds(in, kPFWorldSuite, kPFWorldSuiteVersion2);
    PF_GPUDeviceInfo info{};
    const auto ref = in->effect_ref;
    Context scope(dev->api, dev->context);
    if (!scope.valid || !gpu || !worlds || gpu->GetDeviceInfo(ref, dev->index, &info) ||
        (info.contextPV && info.contextPV != dev->context)) {
        dev->disabled = true;
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    AEGP_SuiteHandler suites(in->pica_basicP);
    size_t hits = 0;
    bool direct = false, tiled = false;
    struct Slot {
        int ticket;
        A_long id;
        size_t last;
        Image image;
    } held[maxLive]{};
    Batch batch{};
    batch.first = 1;
    batch.mode = plan->gpuBlend;
    PF_Err err = PF_Err_NONE;
    const auto stream = static_cast<CUstream>(info.command_queuePV);
    bool pending = false;
    auto wait = [&]() {
        if (pending && dev->api.sync(stream) != CUDA_SUCCESS) {
            dev->disabled = true;
            if (!err) err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
        pending = false;
    };
    auto release = [&](size_t end) {
        for (auto& s : held) {
            if (!s.id || s.last >= end) continue;
            // AE can immediately reuse a checked-in buffer. Batches that
            // retain their inputs stay asynchronous on the same host stream.
            if (pending) wait();
            const PF_Err result = s.ticket > 0 ? PF_Err_NONE : extra->cb->checkin_layer_pixels(ref, s.id);
            if (!err) err = result;
            dev->cache.finish(s.ticket,!err);
            s = Slot{};
        }
    };
    auto flush = [&]() {
        if (dev->submit(batch, stream)) {
            pending = true;
            direct |= batch.dense != 0;
            tiled |= batch.dense == 0;
        } else {
            // A GPU callback has no CPU buffers. Never dereference a device
            // pointer on the CPU or report a partial frame as successful.
            dev->disabled = true;
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
        batch.count = batch.first = 0;
    };
    for (size_t i = 0; i < plan->gpu.size(); ++i) {
        const auto& p = plan->gpu[i];
        if (p.flush) {
            flush();
            release(p.step);
            if (err) break;
        }
        if (!batch.count && (err = PF_ABORT(in))) break;
        const auto source = plan->draws[p.drawIndex].source;
        auto& s = held[p.slot];
        if (!s.id) {
            const A_long id = CheckoutId(source);
            const auto& src = plan->sources[source];
            // AE requires a real first checkout before checkout_output.
            // Only repeatedly requested later inputs are admitted.
            bool admit = false;
            FrameKey key{};
            if (i && plan->cacheable) {
                key = {plan->id,src.layer,src.time,in->time_step,input.bitdepth,in->width,in->height,
                       in->time_scale,src.request,src.result,
                       double(in->downsample_x.num)/in->downsample_x.den,
                       double(in->downsample_y.num)/in->downsample_y.den,
                       double(in->pixel_aspect_ratio.num)/in->pixel_aspect_ratio.den};
                s.ticket = dev->cache.find(in,suites,key,plan->inputStamp,s.image,admit);
            }
            if (s.ticket > 0) {
                ++hits;
                s.id = id;
            } else {
                PF_EffectWorld* world = nullptr;
                err = extra->cb->checkout_layer_pixels(ref,id,&world);
                if (err) break;
                s.id = id;
                err = image(in,gpu,worlds,world,dev->index,s.image);
                if (err) { dev->disabled = true; break; }
                if (admit) {
                    s.ticket = dev->cache.stage(in,gpu,dev->index,key,plan->inputStamp,s.image,stream,dev->api.copy);
                    if (s.ticket) pending = true;
                }
            }
            s.last = p.last;
        }
        if (!i) {
            PF_EffectWorld* dst = nullptr;
            err = extra->cb->checkout_output(ref, &dst);
            if (err) break;
            err = image(in, gpu, worlds, dst, dev->index, batch.dst);
            if (err) { dev->disabled = true; break; }
        }
        if (s.image.address == batch.dst.address) {
            dev->disabled = true;
            err = PF_Err_BAD_CALLBACK_PARAM;
            break;
        }
        auto& op = batch.ops[batch.count++];
        op = p.op;
        op.src = s.image;
    }
    if (!err) flush();
    wait();
    release(size_t(-1));
    Publish(*plan, "CUDA", err ? "Aborted / GPU error" :
        (direct ? (tiled ? "Adaptive" : "Fused") : "Tiled"), hits);
    return err;
}
}
