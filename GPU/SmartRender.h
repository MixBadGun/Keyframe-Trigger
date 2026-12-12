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

static PF_Err setdown(PF_GPUDeviceSetdownExtra* extra) {
    delete static_cast<Device*>(extra->input->gpu_data);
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

constexpr int maxLive = 4;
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
    if (input.what_gpu != PF_GPU_Framework_CUDA || !dev || dev->disabled ||
        input.device_index != dev->index ||
        (input.bitdepth != 8 && input.bitdepth != 16 && input.bitdepth != 32) ||
        mode == Blend::Unsupported || (mode != Blend::Front && !dev->blendKernel) ||
        input.output_request.channel_mask != PF_ChannelMask_ARGB ||
        input.output_request.field != PF_Field_FRAME || in->field != PF_Field_FRAME ||
        in->quality != PF_Quality_HI || plan.draws.empty() ||
        plan.draws.size() > maxOps) return false;

    // Limit outstanding input worlds for large layers. This is a nominal
    // footprint bound (row padding and the host's own caches are separate).
    constexpr double budget = 512.0 * 1024 * 1024;
    int slots = maxLive;
    for (const auto& draw : plan.draws) {
        const auto& r = plan.sources[draw.source].result;
        const double bytes = (double(r.right) - r.left) * (double(r.bottom) - r.top) * 16;
        while (slots && slots * bytes > budget) --slots;
        if (!slots) return false;
    }
    std::vector<Prepared> ops;
    ops.reserve(plan.draws.size());
    const size_t empty = plan.sources.size();
    size_t held[maxLive];
    std::fill_n(held, maxLive, empty);
    int count = 0, blends = 0;
    for (size_t i = 0; i < plan.draws.size(); ++i) {
        const auto& draw = plan.draws[i];
        Prepared p{};
        p.drawIndex = i;
        const auto& result = plan.sources[draw.source].result;
        const auto box = ClipRect(input.output_request.rect,
            MapRect(result, draw.matrix, PixelTranslation(draw.matrix) ? 0 : 1));
        if (!HasArea(box) || !pack(draw, box, p.op)) return false;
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
                if (held[j] == empty || plan.sources[held[j]].lastDraw < i) {
                    held[j] = empty;
                    available = j;
                }
            }
            if (slot == slots) slot = available;
            if (slot == slots) return false; // Too many interleaved source lifetimes.
        }
        p.slot = slot;
        held[slot] = draw.source;
        // Split large identical runs instead of forcing thousands of CPU
        // transforms. Keep the same source checked out across these chunks.
        for (int left = draw.repeats; left > 0; left -= maxBlends) {
            if (ops.size() == maxOps) return false;
            p.op.repeats = (std::min)(left, maxBlends);
            if (p.flush) count = blends = 0;
            ops.push_back(p);
            ++count;
            blends += p.op.repeats;
            p.flush = true;
        }
    }
    plan.gpuBlend = mode;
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
    struct Slot {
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
            const PF_Err result = extra->cb->checkin_layer_pixels(ref, s.id);
            if (!err) err = result;
            s.id = 0;
        }
    };
    auto flush = [&]() {
        if (dev->submit(batch, stream)) {
            pending = true;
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
            release(p.drawIndex);
            if (err) break;
        }
        if (!batch.count && (err = PF_ABORT(in))) break;
        const auto source = plan->draws[p.drawIndex].source;
        auto& s = held[p.slot];
        if (!s.id) {
            PF_EffectWorld* src = nullptr;
            const A_long id = CheckoutId(source);
            err = extra->cb->checkout_layer_pixels(ref, id, &src);
            if (err) break;
            s.id = id;
            s.last = plan->sources[source].lastDraw;
            err = image(in, gpu, worlds, src, dev->index, s.image);
            if (err) { dev->disabled = true; break; }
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
    release(plan->draws.size());
    return err;
}
}
