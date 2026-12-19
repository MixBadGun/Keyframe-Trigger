// Host callbacks for exercising the production code without installing the plug-in.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <vector>
#include <string>
#include "HostV3.h"

using A_long = int;
using A_u_long = unsigned;
using PF_Err = int;
using PF_Boolean = unsigned char;
constexpr int PF_TimeDir_LESS_THAN_OR_EQUAL = 4097;
using PF_FpLong = double;
using PF_Handle = void**;
constexpr int PF_Err_NONE = 0, PF_Err_OUT_OF_MEMORY = 4, PF_Err_BAD_CALLBACK_PARAM = 516;
constexpr int PF_ChannelMask_ALPHA = 1, PF_ChannelMask_ARGB = 15;
// SDK enum values are intentionally distinct from the one-based menu.
enum {
    PF_Xfer_BEHIND = 1, PF_Xfer_IN_FRONT, PF_Xfer_DISSOLVE, PF_Xfer_ADD, PF_Xfer_MULTIPLY,
    PF_Xfer_SCREEN, PF_Xfer_OVERLAY, PF_Xfer_SOFT_LIGHT, PF_Xfer_HARD_LIGHT, PF_Xfer_DARKEN,
    PF_Xfer_LIGHTEN, PF_Xfer_DIFFERENCE, PF_Xfer_HUE, PF_Xfer_SATURATION, PF_Xfer_COLOR,
    PF_Xfer_LUMINOSITY, PF_Xfer_ALPHA_ADD = 22, PF_Xfer_EXCLUSION = 25, PF_Xfer_SUBTRACT = 37,
    PF_Xfer_DIVIDE
};
constexpr int PF_MF_Alpha_PREMUL = 0, PF_PUI_DISABLED = 32;
constexpr int TRUE = 1, PF_Field_FRAME = 0, PF_MAX_CHAN16 = 32768;
constexpr double PF_PI = 3.141592653589793;
struct PF_FloatMatrix { double mat[3][3]; };
struct PF_Rect { int left, top, right, bottom; };
struct PF_Pixel { unsigned char data[4]; };
struct PF_Pixel16 { unsigned short data[4]; };
struct PF_PixelFloat { float data[4]; };
struct PF_EffectWorld {
    void* data;
    int width, height, rowbytes, origin_x, origin_y;
    PF_Rect extent_hint;
#ifdef KTRIGGER_CUDA
    void* device = nullptr;
#endif
};
using PF_LayerDef = PF_EffectWorld;
struct PF_ParamDef {
    char name[32];
    int ui_flags;
    struct {
        struct { double value; } fs_d;
        struct { int value; } bd, pd, ad;
        struct { int x_value, y_value; } td;
        PF_LayerDef ld;
        struct { unsigned path_id; } path_d;
    } u;
};
struct PF_CompositeMode { int xfer, opacity, opacitySu; };
struct PF_RenderRequest { PF_Rect rect; int preserve_rgb_of_zero_alpha, field; int channel_mask = PF_ChannelMask_ARGB; };
struct PF_CheckoutResult { PF_Rect max_result_rect, result_rect; int ref_width, ref_height; bool solid; };
#ifdef KTRIGGER_CUDA
#include "GPUHost.h"
#else
struct SPBasicSuite;
#endif
struct Request {
    PF_RenderRequest output_request;
    int bitdepth;
    void* pre_render_data;
    const void* gpu_data = nullptr;
    int what_gpu = 0;
    unsigned device_index = 0;
};
struct Result { PF_Rect result_rect, max_result_rect; void (*delete_pre_render_data_func)(void*); void* pre_render_data; bool solid; int flags; };
struct Host;
struct PF_PreRenderExtra { Request* input; Result* output; Host* cb; };
struct PF_SmartRenderExtra { Request* input; Host* cb; };
struct Ratio { int num = 1, den = 1; };
struct PF_InData {
    Host* utils;
    int current_time = 30, time_step = 1, total_time = 20000;
    unsigned time_scale = 30;
    SPBasicSuite* pica_basicP = nullptr;
    int effect_ref = 0, width = 64, height = 64;
    int output_origin_x = 0, output_origin_y = 0, quality = 0, in_flags = 0, field = 0;
    Ratio downsample_x, downsample_y, pixel_aspect_ratio;
    InstanceId token = 0;
    PF_Handle sequence_data = nullptr;
    PF_Handle frame_data = nullptr;
};
struct PF_OutData { int out_flags2, out_flags; PF_Handle sequence_data; PF_Handle frame_data; int width, height; struct { int h, v; } origin; };

void UnionLRect(PF_Rect* a, PF_Rect* b) {
    if (a->left >= a->right || a->top >= a->bottom) return;
    if (b->left >= b->right || b->top >= b->bottom) { *b = *a; return; }
    b->left = std::min(a->left, b->left); b->top = std::min(a->top, b->top);
    b->right = std::max(a->right, b->right); b->bottom = std::max(a->bottom, b->bottom);
}
unsigned char buffer[64 * 64 * 16]{};
struct Host : TestSuites {
    bool extended = false;
    std::map<int,double> settings;
    std::set<int> layers;
    Iterate iterate_generic = nullptr;
    int lastOpacity = 0;
    std::vector<int> keys{0};
    std::map<int, double> copiesAt;
    double copies = 1, limit = 100, rate = 1, start = 0;
    bool second = false, frozen = false, flip = false, control = false, pingpong = false;
    int sequence = 10, offset = 0, timeScale = 30, failParam = -1, failDraw = 0;
    int abortAfter = -1, transformPixels = 0;
    int mode = 1, lastMask = 0, lastXfer = -1;
    double scalePercent = 100, angle = 0;
    int centerX = 0, centerY = 0;
    bool solid = false;
    int solidTime = -1;
    PF_Rect content{0, 0, 64, 64}, maxBounds{0, 0, 64, 64};
    int reads = 0, checkins = 0, timeCalls = 0, controls = 0, pixelCalls = 0, handles = 0;
    std::vector<int> transformTimes;
    std::vector<PF_FloatMatrix> draws;
    std::map<int, PF_Rect> requests;
    std::set<int> live;
    int firstPixelId = -1;
    PF_EffectWorld world{buffer, 64, 64, 256, 0, 0, {0, 0, 64, 64}};
    PF_EffectWorld output = world;
#ifdef KTRIGGER_CUDA
    std::map<int, PF_EffectWorld> worlds;
    size_t peak = 0;
    int failCheckout = -1;
    int cancelAfterInputs = -1;
    std::map<int, double> startAt;
#endif
    PF_Handle host_new_handle(size_t bytes) { ++handles; return new void*(::operator new(bytes)); }
    void* host_lock_handle(PF_Handle h) { return *h; }
    void host_unlock_handle(PF_Handle) {}
    void host_dispose_handle(PF_Handle h) { --handles; ::operator delete(*h); delete h; }
    int PF_FindKeyframeTime(int, int, int now, unsigned scale, int direction,
                            PF_Boolean* found, int* index, int* t, unsigned* s) {
        assert(direction == PF_TimeDir_LESS_THAN_OR_EQUAL);
        const auto end = std::upper_bound(keys.begin(), keys.end(), double(now) * timeScale / scale);
        *found = end != keys.begin();
        if (!*found) return 0;
        *index = int(end - keys.begin()) - 1;
        return PF_KeyIndexToTime(0, 0, *index, t, s);
    }
    int PF_KeyIndexToTime(int, int, int i, int* t, unsigned* s) {
        ++timeCalls; *t = keys.at(i); *s = timeScale; return 0;
    }
    int PF_CheckoutKeyframe(int, int, int, void*, void*, PF_ParamDef* p) {
        ++controls; p->u.fs_d.value = 2; return 0;
    }
    int PF_CheckinKeyframe(int, PF_ParamDef*) { return 0; }
    int checkout(int id, int time, PF_ParamDef* p);
    int checkin(PF_ParamDef* p) { ++checkins; *p = {}; return 0; }
    int checkout_layer(int, int layer, int id, PF_RenderRequest* req, int time, int, int, PF_CheckoutResult* r) {
        assert(id > 0 && requests.emplace(id, req->rect).second);
        if (layer == 0 || (layer==28 && second) || layers.count(layer)) {
            r->max_result_rect = maxBounds;
            r->solid = solid || time == solidTime;
            lastMask = req->channel_mask;
            const auto& rect = req->rect;
            r->result_rect = {std::max(rect.left, content.left), std::max(rect.top, content.top),
                              std::min(rect.right, content.right), std::min(rect.bottom, content.bottom)};
            r->ref_width = r->ref_height = 64;
        }
        return 0;
    }
    int checkout_layer_pixels(int, int id, PF_EffectWorld** w) {
#ifdef KTRIGGER_CUDA
        if (id == failCheckout) return 73;
#endif
        assert(requests.count(id) && live.insert(id).second);
        if (!pixelCalls) firstPixelId = id;
        ++pixelCalls;
        *w = &world;
#ifdef KTRIGGER_CUDA
        if (worlds.count(id)) *w = &worlds.at(id);
        peak = std::max(peak, live.size());
#endif
        return 0;
    }
    int checkin_layer_pixels(int, int id) { assert(live.erase(id)); return 0; }
    int checkout_output(int, PF_EffectWorld** w) { assert(!live.empty()); *w = &output; return 0; }
    int transform_world(int, int, int, int, PF_EffectWorld*, PF_CompositeMode* blend, void*,
                        PF_FloatMatrix* m, int, bool, PF_Rect* r, PF_EffectWorld* dst) {
        assert(r->left >= 0 && r->top >= 0 && r->right <= dst->width && r->bottom <= dst->height);
        lastXfer = blend->xfer; lastOpacity = blend->opacity;
        transformPixels += (r->right-r->left) * (r->bottom-r->top);
        draws.push_back(*m);
        return int(draws.size()) == failDraw ? 71 : 0;
    }
} host;
struct AEGP_SuiteHandler {
    Host* callbacks = &host;
    explicit AEGP_SuiteHandler(SPBasicSuite* = nullptr) {}
    Host* ParamUtilsSuite3() { return callbacks; }
    Host* PathQuerySuite1() { return callbacks; }
    Host* PathDataSuite1() { return callbacks; }
    Host* HandleSuite1() { return callbacks; }
};
InstanceId SequenceId(PF_InData* data) { return data->token; }
char* controlName(PF_ParamDef& p,int) { return p.name; }
#define PF_DISPOSE_HANDLE(h) host.host_dispose_handle(h)
#define PF_CHECKOUT_PARAM(in,id,t,dt,scale,p) (in)->utils->checkout(id,t,p)
#define PF_CHECKIN_PARAM(in,p) (in)->utils->checkin(p)
#ifdef KTRIGGER_CUDA
enum PF_Cmd {
    PF_Cmd_SEQUENCE_SETUP, PF_Cmd_SEQUENCE_RESETUP, PF_Cmd_SEQUENCE_SETDOWN, PF_Cmd_GLOBAL_SETDOWN,
    PF_Cmd_UPDATE_PARAMS_UI, PF_Cmd_USER_CHANGED_PARAM, PF_Cmd_ABOUT, PF_Cmd_GLOBAL_SETUP, PF_Cmd_PARAMS_SETUP, PF_Cmd_FRAME_SETUP,
    PF_Cmd_FRAME_SETDOWN, PF_Cmd_RENDER, PF_Cmd_SMART_PRE_RENDER, PF_Cmd_SMART_RENDER,
    PF_Cmd_GPU_DEVICE_SETUP, PF_Cmd_GPU_DEVICE_SETDOWN, PF_Cmd_SMART_RENDER_GPU
};
// UI and host registration are not used by the render tests.
int SetupSequence(...) { return 0; }
int About(...) { return 0; }
int GlobalSetup(...) { return 0; }
int ParamsSetup(...) { return 0; }
#define PF_ABORT(in) ((in)->utils->abortAfter == int((in)->utils->draws.size()) || (in)->utils->cancelAfterInputs == (in)->utils->pixelCalls ? 93 : 0)
#else
#define PF_ABORT(in) ((in)->utils->abortAfter == int((in)->utils->draws.size()) ? 93 : 0)
#endif
#define PF_WORLD_IS_DEEP(output) false
#define FIX_2_FLOAT(x) ((x)/65536.0)
#include "source.inc"

int Host::checkout(int id, int t, PF_ParamDef* p) {
    if (id == failParam) return 42;
    ++reads;
    switch (id) {
    case ANCHOR_DISK: p->u.td = {centerX*65536, centerY*65536}; break;
    case ROTATE_DISK: p->u.ad.value = int(angle * 65536); break;
    case COUNT_DISK: p->u.fs_d.value = copiesAt.count(t) ? copiesAt.at(t) : copies; break;
    case MAX_COUNT_DISK: p->u.fs_d.value = limit; break;
    case SKELETON_MAX_DUR: p->u.fs_d.value = 3; break;
    case PLAYRATE_DISK: p->u.fs_d.value = rate; break;
    case START_TIME_DISK:
        p->u.fs_d.value = start;
#ifdef KTRIGGER_CUDA
        if (startAt.count(t)) p->u.fs_d.value = startAt.at(t);
#endif
        break;
    case OFFSET_COUNT_DISK: p->u.fs_d.value = sequence; break;
    case RETURN_DISK: case RETURN2_DISK: p->u.bd.value = pingpong; break;
    case IS_FROZEN_DISK: p->u.bd.value = frozen; break;
    case IS_CONTROL_DISK: p->u.bd.value = control; break;
    case IS_FLIP_DISK: p->u.bd.value = flip; break;
    case OFFSET_DISK: p->u.td.x_value = offset * 65536; break;
    case SCALE_SIZE_DISK: transformTimes.push_back(t); p->u.fs_d.value = scalePercent; break;
    case SINGLE_SCALE_DISK: case ROTATE_SCALE_DISK: p->u.fs_d.value = 100; break;
    case XFER_MODE_DISK: p->u.pd.value = mode; break;
    case KT_ENABLE: p->u.bd.value = extended; break;
    case KT_LAYOUT: case KT_PLAY: case KT_POOL:
        p->u.pd.value = settings.count(id) ? int(settings.at(id)) : 1; break;
#ifdef KTRIGGER_CUDA
    case KT_RENDERER: p->u.pd.value = settings.count(id) ? int(settings.at(id)) : 2; break;
#endif
    case KT_MASK: p->u.path_d.path_id = unsigned(settings[id]); break;
    case KT_LAYER_3: case KT_LAYER_4: case KT_LAYER_5: case KT_LAYER_6:
    case SECOND_LAYER_DISK:
        if ((id==SECOND_LAYER_DISK && second) || layers.count(id)) p->u.ld = world;
        break;
    case SKELETON_INPUT: p->u.ld = world; break;
    default:
        assert(id > KT_ENABLE && id < KT_STATUS_GROUP);
        p->u.fs_d.value = settings.count(id) ? settings.at(id) : id==KT_ALPHA ? 100 : id==KT_CLIP ? 1 : 0;
    }
    return 0;
}

PF_InData in{&host};
AEGP_SuiteHandler suites;
LayerPack plan() {
    LayerPack result{};
    assert(!CalcLayerPack(&in, suites, result));
    assert(host.reads == host.checkins);
    return result;
}

void workload(int n, int copies, int now, int expectedReads, size_t sources) {
    host = Host{};
    host.keys.resize(n);
    for (int i = 0; i < n; ++i) host.keys[i] = i;
    host.offset = 1; // Sequence position affects the transform.
    host.copies = copies;
    in.current_time = now;
    auto p = plan();
    printf("%d x %d: %d times, %d params, %zu sources, %zu draws\n",
           n, copies, host.timeCalls, host.reads, p.sources.size(), p.draws.size());
    assert(host.timeCalls == n && host.reads == expectedReads);
    assert(p.sources.size() == sources && p.draws.size() == size_t(std::min(n * copies, 100)));
}

void tail() {
    host = Host{};
    host.sequence = 1;
    host.keys.resize(10000);
    for (int i = 0; i < 10000; ++i) host.keys[i] = i;
    host.copies = 100;
    in.current_time = 9999;
    auto p = plan();
    assert(host.reads == 19 && host.timeCalls == 1 && p.draws.size() == 1 && p.draws[0].repeats == 100);
    printf("10000 x 100 (default sequence): %d time, %d params, %zu record(s)\n",
           host.timeCalls, host.reads, p.draws.size());
    in.current_time = 400;
    host.second = true; host.copiesAt = {{400, 0}, {399, 2}};
    p = plan();
    assert(p.draws.size() == 2 && p.sources.size() == 2);
    assert(p.draws[0].repeats == 98 && p.draws[1].repeats == 2);
    assert(p.sources[0].time == 2 && p.sources[1].time == 1);
    assert(p.sources[1].layer == SECOND_LAYER_DISK);
    host.keys.clear();
    assert(plan().draws.empty());
}

void neutralHistory() {
    host = Host{};
    host.keys.resize(10000);
    for (int i = 0; i < 10000; ++i) host.keys[i] = i;
    host.copies = 100;
    in.current_time = 9999;
    auto p = plan();
    assert(host.reads == 19 && host.timeCalls == 1 && p.draws.size() == 1 && p.draws[0].repeats == 100);
    printf("Neutral sequence: %d params, %d time, %zu record\n", host.reads, host.timeCalls, p.draws.size());
    host.reads = host.checkins = host.timeCalls = 0;
    in.current_time = 10200;
    host.flip = true;
    assert(plan().draws.empty() && host.reads == 1 && host.timeCalls == 1);
    printf("Expired history: %d params, %d time\n", host.reads, host.timeCalls);
}

void playback() {
    host = Host{};
    host.keys = {15}; host.pingpong = true; host.sequence = 1; host.offset = 10;
    in.current_time = 14; assert(plan().draws.empty() && host.reads == 0);
    in.current_time = 15; assert(plan().draws.front().matrix.mat[2][0] == 0);
    assert(SequenceState(3, 3, true, true) == 1 && SequenceState(3, 3, true, false) == 2);
    assert(SequenceState(3000000001LL, 0, true, true) == 3000000001.0);

    host = Host{};
    in.current_time = 30;
    host.keys = {0, 20};
    assert(plan().sources.back().time == 10);
    host.keys.back() = 25;
    assert(plan().sources.back().time == 5);
    host.timeScale = 60; host.keys.back() = 50;
    assert(plan().sources.back().time == 5);
    host.rate = -1;
    assert(plan().draws.empty());
    host.start = 1; host.second = true;
    auto p = plan();
    assert(p.sources[0].layer == SECOND_LAYER_DISK && p.sources[0].time == 0);
    assert(p.sources[1].layer == SKELETON_INPUT && p.sources[1].time == 25);

    host = Host{};
    in.current_time = 120; host.keys = {0, 100, 110};
    host.flip = true; host.copies = 3.9; host.limit = 3.5; host.offset = 1;
    p = plan();
    assert(p.draws.size() == 4 && p.draws.front().matrix.mat[0][0] == -1);
    assert(p.draws.front().matrix.mat[2][0] == -5 && p.draws.back().matrix.mat[2][0] == 8);
    assert(host.transformTimes == std::vector<int>{120});
    host.transformTimes.clear(); host.frozen = host.control = true;
    p = plan();
    assert((host.transformTimes == std::vector<int>{100, 110}));
    assert(host.controls == 2 && p.draws.front().matrix.mat[2][0] == -2);
    host.failParam = SCALE_SIZE_DISK;
    LayerPack failed{};
    assert(CalcLayerPack(&in, suites, failed) == 42 && host.reads == host.checkins);
}

void smart() {
    host = Host{};
    in.current_time = 30;
    host.keys = {0, 10, 20}; host.rate = 0; host.offset = -5;
    Request request{{{5, 0, 15, 20}}, 8};
    Result result{};
    PF_PreRenderExtra pre{&request, &result, &host};
    assert(!PreRender(&in, nullptr, &pre));
    assert(result.max_result_rect.left == -10 && result.max_result_rect.right == 64);
    assert(result.result_rect.left == 5 && result.result_rect.right == 15);
    assert(host.requests.at(1).left == 3 && host.requests.at(1).right == 27);
    request.pre_render_data = result.pre_render_data;
    PF_SmartRenderExtra render{&request, &host};
    host.world.origin_x = 3; host.output.origin_x = 5;
    assert(!SmartRender(&in, &render));
    assert(host.pixelCalls == 1 && host.draws.size() == 3 && host.live.empty());
    assert(host.draws[0].mat[2][0] == -2 && host.draws[2].mat[2][0] == -12);
    host.draws.clear(); host.failDraw = 2;
    assert(SmartRender(&in, &render) == 71 && host.live.empty());
    assert(host.draws[0].mat[2][0] == -2);
    result.delete_pre_render_data_func(result.pre_render_data);

    host.requests.clear(); host.second = true; request.output_request.rect = {};
    assert(!PreRender(&in, nullptr, &pre));
    const auto& p = *static_cast<LayerPack*>(result.pre_render_data);
    assert(p.sources.size() == 2 && p.sources[0].layer == SECOND_LAYER_DISK);
    assert(result.max_result_rect.left == -10 && !HasArea(result.result_rect));
    result.delete_pre_render_data_func(result.pre_render_data); // No SmartRender.
}

void tiles() {
    host = Host{};
    host.keys = {10, 20, 30}; host.offset = 100;
    in.current_time = 30;
    Request request{{{96, 0, 120, 20}}, 8};
    Result result{};
    PF_PreRenderExtra pre{&request, &result, &host};
    assert(!PreRender(&in, nullptr, &pre));
    assert(result.max_result_rect.right == 264 && result.result_rect.left == 100);
    const auto& p = *static_cast<LayerPack*>(result.pre_render_data);
    assert(p.draws.size() == 1 && p.sources[p.draws[0].source].time == 10);
    request.pre_render_data = result.pre_render_data;
    host.output.origin_x = 100;
    PF_SmartRenderExtra render{&request, &host};
    assert(!SmartRender(&in, &render) && host.pixelCalls == 1 && host.live.empty());
    result.delete_pre_render_data_func(result.pre_render_data);

    host.requests.clear();
    request.output_request.rect = {70, 0, 90, 30}; // Gap between clones.
    assert(!PreRender(&in, nullptr, &pre));
    assert(result.max_result_rect.right == 264 && !HasArea(result.result_rect));
    result.delete_pre_render_data_func(result.pre_render_data);
}

void cancellation() {
    host = Host{};
    host.sequence = 1; host.copies = 10000; host.limit = 10000;
    Request request{{{0, 0, 64, 64}}, 8};
    Result result{};
    PF_PreRenderExtra pre{&request, &result, &host};
    assert(!PreRender(&in, nullptr, &pre));
    request.pre_render_data = result.pre_render_data;
    const auto& p = *static_cast<LayerPack*>(result.pre_render_data);
    assert(p.draws.size() == 1 && p.draws[0].repeats == 10000);
    PF_SmartRenderExtra render{&request, &host};
    host.abortAfter = 8;
    assert(SmartRender(&in, &render) == 93);
    assert(host.draws.size() == 8 && host.live.empty());
    result.delete_pre_render_data_func(result.pre_render_data);
}

void renderStack(Request req, bool expectedSolid) {
    Result result{};
    PF_PreRenderExtra pre{&req, &result, &host};
    assert(!PreRender(&in, nullptr, &pre));
    assert(result.solid == expectedSolid && result.max_result_rect.right >= 64);
    req.pre_render_data = result.pre_render_data;
    PF_SmartRenderExtra render{&req, &host};
    assert(!SmartRender(&in, &render) && host.live.empty());
    result.delete_pre_render_data_func(result.pre_render_data);
}

void opaqueStack() {
    // Only the newest input is guaranteed opaque. Earlier frames still
    // contribute metadata to maximum bounds, but none should fetch pixels.
    in.current_time = 89;
    for (int depth : {8, 16, 32}) {
        host = Host{};
        for (int t = 1; t < 90; ++t) host.keys.push_back(t);
        host.solidTime = 0;
        host.sequence = 1;
        const int bytes = depth / 2;
        const int pitchIn = 13 * bytes + 16, pitchOut = 6 * bytes + 8;
        std::vector<unsigned char> src(9 * pitchIn), dst(4 * pitchOut, 0xcd);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<unsigned char>(i % 251);
        host.world = {src.data(), 13, 9, pitchIn, 5, 8};
        host.output = {dst.data(), 6, 4, pitchOut, 8, 10};
        renderStack({{{8, 10, 14, 14}}, depth}, true);
        assert(host.pixelCalls == 1 && host.draws.empty());
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < pitchOut; ++x) {
                int expected = x < 6*bytes ? src[(y+2)*pitchIn + 3*bytes+x] : 0xcd;
                assert(dst[y*pitchOut+x] == expected);
            }
        }
    }
    printf("90 layers (opaque front): %d pixel checkout, %zu transforms\n", host.pixelCalls, host.draws.size());
    host = Host{};
    for (int t = 1; t < 90; ++t) host.keys.push_back(t);
    host.solidTime = 89; // First draw: oldest live trigger.
    host.mode = 2;
    renderStack({{{0, 0, 64, 64}}, 8}, true);
    assert(host.pixelCalls == 1 && host.firstPixelId == CheckoutId(0));
    printf("90 layers (opaque behind): %d pixel checkout\n", host.pixelCalls);

    in.current_time = 30;
    Request full{{{0, 0, 64, 64}}, 8};
    host = Host{};
    host.keys = {0, 10, 30}; host.mode = 2;
    host.solidTime = 0; // An opaque last draw must not discard earlier ones.
    renderStack(full, false);
    assert(host.pixelCalls == 3 && host.firstPixelId == CheckoutId(0));
    host = Host{};
    host.keys = {0, 10, 30}; host.mode = 2; host.solid = true; host.offset = 10;
    renderStack({{{0, 0, 84, 64}}, 8}, false);
    assert(host.pixelCalls == 3); // Partially overlapping, each contributes.

    for (int variant = 0; variant < 5; ++variant) {
        host = Host{};
        host.keys = {0, 10, 30}; host.solid = true;
        if (variant == 0) host.solid = false;
        if (variant == 1) host.mode = 5; // Add, not normal.
        if (variant == 2) host.offset = 5; // Only partial overlap.
        if (variant == 3) host.scalePercent = 110;
        if (variant == 4) in.field = 1;
        renderStack(full, false);
        assert(host.pixelCalls == 3 && host.draws.size() == 3);
        in.field = PF_Field_FRAME;
    }
    host = Host{};
    host.copies = 100; host.sequence = 1; host.solid = true;
    host.content = {4, 4, 60, 60};
    full.output_request.channel_mask = 2;
    renderStack(full, true);
    assert(host.lastMask == PF_ChannelMask_ARGB && host.draws.size() == 1);

    // The visible area is much smaller than the allocated backing world.
    host = Host{};
    host.content = {16, 16, 24, 24};
    host.copies = 100; host.sequence = 1;
    host.world.origin_x = 4; host.world.origin_y = 8;
    renderStack(full, false);
    assert(host.draws.size() == 100 && host.transformPixels == 100*8*8);
    printf("Sparse 8x8 in 64x64: %d destination pixels for 100 draws\n", host.transformPixels);

    // A padded output world extends beyond the opaque result: fall back to AE.
    host = Host{};
    host.solid = true; host.content = {4, 4, 60, 60};
    host.output.origin_x = -2;
    unsigned char out[64 * 64 * 4]{};
    host.output.data = out;
    full.output_request.channel_mask = PF_ChannelMask_ARGB;
    renderStack(full, true);
    assert(host.draws.size() == 1);
}

void geometry() {
    const auto m = CloneMatrix({0.5, 2, 45, 1, 2}, 2, true, 0.5, 8, 7);
    assert(std::abs(m.mat[0][1] + 1) < 1e-10 && std::abs(m.mat[1][0] + 1) < 1e-10);
    assert(std::abs(m.mat[2][0] - 11) < 1e-10 && std::abs(m.mat[2][1] - 13) < 1e-10);
    auto r = MapRect({0, 0, 5, 7}, CloneMatrix({0.5, 1, 0, -0.5, 0}, 1, false, 1, 0, 0));
    assert(r.left == -1 && r.right == 3 && r.bottom == 4);
    for (int depth : {8, 16, 32}) {
        unsigned char rows[80];
        std::memset(rows, 0xff, sizeof rows);
        PF_EffectWorld dst{rows, 2, 2, 40};
        assert(!ClearOutput(&dst, depth));
        for (int i = 0; i < 80; ++i) assert(rows[i] == (i % 40 < depth ? 0 : 255));
    }
}

void legacy() {
    host = Host{};
    host.copies = 100; host.sequence = 1;
    PF_OutData out{};
    PF_ParamDef input{}; input.u.ld = host.world;
    PF_ParamDef* params[] = {&input};
    assert(!FrameSetup(&in, &out, params, nullptr));
    in.frame_data = out.frame_data; in.output_origin_x = 3;
    const int before = host.reads;
    assert(!Render(&in, nullptr, params, &host.output));
    assert(host.reads == before + 1 && host.draws.size() == 100);
    host.failDraw = 101;
    assert(Render(&in, nullptr, params, &host.output) == 71 && host.reads == host.checkins);
    assert(host.draws.back().mat[2][0] == 3);
    assert(!FrameSetdown(&in, &out) && host.handles == 0);
    in.frame_data = nullptr;
}

#include "v3.h"
#ifdef KTRIGGER_CUDA
#include "gpu_tests.h"
#endif

int main() {
    setvbuf(stdout,nullptr,_IONBF,0);
    workload(1, 100, 30, 19, 1);
    workload(10, 10, 30, 55, 10);
    workload(90, 1, 90, 375, 90);
    workload(10000, 100, 10000, 10018, 1);
    tail();
    neutralHistory();
    geometry();
    playback();
    smart();
    tiles();
    cancellation();
    opaqueStack();
    legacy();
    v3();
#ifdef KTRIGGER_CUDA
    testCuda();
#endif
    puts("PASS: planner, SmartFX and legacy callback tests");
}
