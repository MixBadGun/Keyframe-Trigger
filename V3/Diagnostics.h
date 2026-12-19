#pragma once
#include "Log.h"

static PF_Err ReleaseSequence(PF_InData* in_data, PF_OutData* out) {
    KT_LOG("ReleaseSequence: enter has_handle=%d", in_data->sequence_data != nullptr);
    if (in_data->sequence_data) {
        auto id = SequenceId(in_data);
        if (id && !(in_data->in_flags & PF_InFlag_PROJECT_IS_RENDER_ONLY)) kt::retire(id);
        PF_DISPOSE_HANDLE(in_data->sequence_data);
    }
    out->sequence_data = nullptr;
    return PF_Err_NONE;
}

// UI changes only on the UI thread. Parallel render callbacks publish a
// completed snapshot, never a parameter update or a modal dialog.
static PF_Err SyncControls(PF_InData* in, PF_ParamDef* params[]) {
    if (!params) return PF_Err_NONE;
    KT_LOG("SyncControls: enter");
    AEGP_SuiteHandler suites(in->pica_basicP);
    if (params[KT_ENABLE] && params[KT_LAYOUT] && params[KT_POOL] && params[KT_PLAY]) {
        const bool enabled = params[KT_ENABLE]->u.bd.value != 0;
        const auto layout = params[KT_LAYOUT]->u.pd.value;
        for (int id=KT_ALPHA; id<KT_LAYOUT_END; ++id) {
            if (!params[id] || id==KT_LIFE_END || id==KT_RAND_GROUP || id==KT_RAND_END ||
                id==KT_POOL_GROUP || id==KT_POOL_END || id==KT_LAYOUT_GROUP) continue;
            bool active = enabled;
            if (id==KT_CLIP) active &= params[KT_PLAY]->u.pd.value!=1;
            if (id>=KT_LAYER_3 && id<=KT_LAYER_6) active &= params[KT_POOL]->u.pd.value!=1;
            if (id==KT_SLOTS) active &= layout>1;
            if (id==KT_SPACING_X || id==KT_SPACING_Y) active &= layout==2;
            if (id==KT_RADIUS || id==KT_PHASE) active &= layout==3 || layout==4;
            if (id==KT_GROWTH) active &= layout==4;
            if (id==KT_MASK) active &= layout==5;
            if (active == ((params[id]->ui_flags & PF_PUI_DISABLED)==0)) continue;
            PF_ParamDef def = *params[id];
            if (active) def.ui_flags &= ~PF_PUI_DISABLED;
            else def.ui_flags |= PF_PUI_DISABLED;
            PF_Err err = suites.ParamUtilsSuite3()->PF_UpdateParamUI(in->effect_ref,id,&def);
            if (err) { KT_LOG("SyncControls: UpdateParamUI id=%d err=%d", id, (int)err); return err; }
        }
    }
    return PF_Err_NONE;
}

#ifdef KTRIGGER_DIAGNOSTICS
static PF_Err Readouts(PF_InData* in, PF_ParamDef* params[]) {
    if (!params) return PF_Err_NONE;
    kt::Status s;
    auto run = kt::runtime(SequenceId(in));
    if (run) {
        std::lock_guard<std::mutex> guard(run->lock);
        s = run->last;
    }
    char lines[4][32]{};
    std::snprintf(lines[0],32,"%s @%ld",s.backend,long(s.time));
    std::snprintf(lines[1],32,"%s",s.reason);
    std::snprintf(lines[2],32,"%lld / %zu",static_cast<long long>(s.active),s.sources);
    std::snprintf(lines[3],32,"%zu / %zu",s.indexHits,s.gpuHits);
    AEGP_SuiteHandler suites(in->pica_basicP);
    for (int i=0; i<4; ++i) {
        if (!params[KT_ROUTE+i]) continue;
        PF_ParamDef d = *params[KT_ROUTE+i];
        if (!std::strncmp(controlName(d,0),lines[i],32)) continue;
        std::memcpy(controlName(d,0),lines[i],32);
        PF_Err err = suites.ParamUtilsSuite3()->PF_UpdateParamUI(in->effect_ref, KT_ROUTE+i, &d);
        if (err) return err;
    }
    return SyncControls(in, params);
}
#endif
