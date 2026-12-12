#pragma once

// The fast reverse scan already found the visible tail. Only the absolute
// index of its first clone is missing. Cache a prefix sum for that part,
// never the live transforms, expressions' current values or layer worlds.
static PF_Err AddHistory(PF_InData* in, AEGP_SuiteHandler& suites, Samples& sample,
                         LayerPack& plan, A_long end, std::int64_t& total, bool& used) {
    using namespace kt;
    used = false;
    if (!plan.runtime || end < 64 || end > 262144) return PF_Err_NONE;
    PF_State stamp{};
    const auto scope = PF_ParamIndex_CHECK_ALL;
    if (!state(in, suites, scope, stamp)) return PF_Err_NONE;
    std::shared_ptr<Prefix> index;
    {
        std::lock_guard<std::mutex> guard(plan.runtime->lock);
        index = plan.runtime->index;
    }
    if (!index || index->scale != in->time_scale || index->step != in->time_step ||
        !same(in, suites, index->stamp, stamp)) {
        index = std::make_shared<Prefix>();
        index->stamp = stamp;
        index->scale = in->time_scale;
        index->step = in->time_step;
        std::lock_guard<std::mutex> guard(plan.runtime->lock);
        plan.runtime->index = index;
    }

    // MFR workers may extend the same prefix concurrently. Don't hold any
    // plug-in lock over a host checkout, even when filling a cold index.
    size_t first;
    std::int64_t sum = 0;
    {
        std::lock_guard<std::mutex> guard(index->lock);
        first = index->data.size();
        if (first) sum = index->data.back().sum;
    }
    if (first < size_t(end)) {
        std::vector<Prefix::Entry> added;
        added.reserve(end-first);
        for (A_long i = static_cast<A_long>(first); i < end; ++i) {
            if (i % 256 == 0) {
                PF_Err cancel = PF_ABORT(in);
                if (cancel) return cancel;
            }
            A_long tick = 0;
            A_u_long scale = 0;
            PF_Err err = suites.ParamUtilsSuite3()->PF_KeyIndexToTime(
                in->effect_ref, SKELETON_GAIN, i, &tick, &scale);
            if (err) return err;
            if (!scale) return PF_Err_BAD_CALLBACK_PARAM;
            const auto when = std::llround(double(tick)*in->time_scale/scale);
            if (when < (std::numeric_limits<A_long>::min)() || when > in->current_time) return PF_Err_NONE;
            // Only cache from the first key if the whole prefix is within
            // the host's legal checkout window on this render.
            if (in->current_time - when > in->total_time) return PF_Err_NONE;
            const auto copies = static_cast<A_long>(sample.slider(COUNT_DISK, static_cast<A_long>(when)));
            if (sample.err) return sample.err;
            if (copies > 0) sum += copies;
            added.push_back({when,sum});
        }
        PF_State after{};
        if (!state(in, suites, scope, after) || !same(in, suites, stamp, after)) return PF_Err_NONE;
        std::lock_guard<std::mutex> guard(index->lock);
        if (index->data.size() < size_t(end)) {
            const size_t skip = index->data.size() - first;
            index->data.insert(index->data.end(), added.begin()+skip, added.end());
        }
    }
    std::lock_guard<std::mutex> guard(index->lock);
    const auto begin = index->data.begin(), finish = begin + end;
    const auto threshold = std::int64_t(in->current_time) - in->total_time;
    const auto low = std::lower_bound(begin, finish, threshold,
        [](const Prefix::Entry& e, std::int64_t t) { return e.time < t; });
    total += (finish-1)->sum - (low == begin ? 0 : (low-1)->sum);
    plan.status.indexHits = (std::min)(first, size_t(end));
    used = true;
    return PF_Err_NONE;
}
