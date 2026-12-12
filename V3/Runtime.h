#pragma once
#include <mutex>
#include <cstdio>

namespace kt {
struct Status {
    const char* backend = "Waiting for render";
    const char* reason = "-";
    A_long time = 0;
    std::int64_t active = 0;
    size_t sources = 0, indexHits = 0, gpuHits = 0;
};
struct Prefix {
    struct Entry { std::int64_t time, sum; };
    PF_State stamp{};
    A_u_long scale;
    A_long step;
    std::mutex lock;
    std::vector<Entry> data;
};
struct Runtime {
    std::mutex lock;
    std::shared_ptr<Prefix> index;
    Status last;
};
static std::mutex bankLock;
static std::map<InstanceId, std::shared_ptr<Runtime>> bank;
static std::shared_ptr<Runtime> runtime(InstanceId id) {
    if (!id) return {};
    std::lock_guard<std::mutex> guard(bankLock);
    auto it = bank.find(id);
    if (it != bank.end()) return it->second;
    if (bank.size() >= 32) bank.erase(bank.begin());
    auto value = std::make_shared<Runtime>();
    bank.emplace(id, value);
    return value;
}
static void retire(InstanceId id) {
    std::lock_guard<std::mutex> guard(bankLock);
    if (id) bank.erase(id);
    else bank.clear();
}
static bool state(PF_InData* in, AEGP_SuiteHandler& suites, A_long scope, PF_State& result) {
    auto api = suites.ParamUtilsSuite3();
    return !api->PF_GetCurrentState(in->effect_ref, scope, nullptr, nullptr, &result);
}
static bool same(PF_InData* in, AEGP_SuiteHandler& suites, const PF_State& a, const PF_State& b) {
    A_Boolean equal = false;
    return !suites.ParamUtilsSuite3()->PF_AreStatesIdentical(in->effect_ref, &a, &b, &equal) && equal;
}
}
