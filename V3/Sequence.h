#pragma once
#include <atomic>
#include "Log.h"

// Only a flat, process-local identity is copied into AE's render project.
// No mutex, host pointer, cached pixels or STL object is serialized.
using InstanceId = std::uint64_t;
static InstanceId SequenceId(PF_InData* in_data) {
    InstanceId id = 0;
    if (in_data->sequence_data && *in_data->sequence_data) {
        std::memcpy(&id, *in_data->sequence_data, sizeof id);
    } else {
        const void* ptr = nullptr;
        auto basic = in_data->pica_basicP;
        if (!basic->AcquireSuite(kPFEffectSequenceDataSuite, kPFEffectSequenceDataSuiteVersion1, &ptr)) {
            auto suite = static_cast<const PF_EffectSequenceDataSuite1*>(ptr);
            PF_ConstHandle sequence = nullptr;
            if (!suite->PF_GetConstSequenceData(in_data->effect_ref, &sequence) && sequence) {
                const void* data = PF_LOCK_HANDLE(sequence);
                if (data) {
                    std::memcpy(&id, data, sizeof id);
                    PF_UNLOCK_HANDLE(sequence);
                }
            }
            basic->ReleaseSuite(kPFEffectSequenceDataSuite, kPFEffectSequenceDataSuiteVersion1);
        }
    }
    return id;
}

static PF_Err SetupSequence(PF_InData* in_data, PF_OutData* out) {
    static std::atomic<InstanceId> next{1};
    KT_LOG("SetupSequence: enter has_handle=%d render_only=%d", in_data->sequence_data != nullptr,
        (in_data->in_flags & PF_InFlag_PROJECT_IS_RENDER_ONLY) != 0);
    auto handle = in_data->sequence_data;
    if (!handle) handle = PF_NEW_HANDLE(sizeof(InstanceId));
    if (!handle) { KT_LOG("SetupSequence: out of memory"); return PF_Err_OUT_OF_MEMORY; }
    if (!in_data->sequence_data || !(in_data->in_flags & PF_InFlag_PROJECT_IS_RENDER_ONLY)) {
        const InstanceId id = next.fetch_add(1);
        auto p = PF_LOCK_HANDLE(handle);
        if (!p) {
            if (!in_data->sequence_data) PF_DISPOSE_HANDLE(handle);
            KT_LOG("SetupSequence: lock failed");
            return PF_Err_OUT_OF_MEMORY;
        }
        std::memcpy(p, &id, sizeof id);
        PF_UNLOCK_HANDLE(handle);
        KT_LOG("SetupSequence: assigned id=%llu", (unsigned long long)id);
    }
    out->sequence_data = handle;
    KT_LOG("SetupSequence: done");
    return PF_Err_NONE;
}
