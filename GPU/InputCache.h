#pragma once
#include <mutex>

// Never retain an AE-owned GPU pointer beyond checkin. Copies belong to
// the device suite, and become visible only after stream completion.
namespace ktcuda {
struct FrameKey {
    InstanceId instance;
    A_long layer, time, step, depth, width, height;
    A_u_long scale;
    PF_Rect request, result;
    double dx, dy, par;
    // The same frame of the same layer. The requested region is compared
    // separately: a copy serves every request that it contains.
    bool operator==(const FrameKey& rhs) const {
        return instance == rhs.instance && layer == rhs.layer && time == rhs.time &&
            step == rhs.step && depth == rhs.depth && scale == rhs.scale &&
            width == rhs.width && height == rhs.height && dx == rhs.dx && dy == rhs.dy &&
            par == rhs.par;
    }
    bool covers(const FrameKey& rhs) const {
        return result.left <= rhs.result.left && result.top <= rhs.result.top &&
            result.right >= rhs.result.right && result.bottom >= rhs.result.bottom;
    }
};

class FrameCache {
    static constexpr int capacity = 32;
    size_t limit = 128u*1024*1024;
    struct Entry {
        FrameKey key{};
        PF_State stamp{};
        Image image{};
        void* data = nullptr;
        size_t bytes = 0;
        unsigned readers = 0;
        bool writing = false, ready = false;
        std::uint64_t age = 0;
    } entries[capacity];
    std::mutex guard;
    FrameKey recent[16]{};
    size_t cursor = 0, size = 0;
    std::uint64_t clock = 0;
    std::vector<void*> retired;

public:
    void resize(size_t bytes) { limit = bytes; }
    // Positive tickets are readers, negative tickets are pending writers.
    int find(PF_InData* in, AEGP_SuiteHandler& suites, const FrameKey& key,
             const PF_State& stamp, Image& image, bool& admit) {
        int ticket = 0;
        PF_State saved{};
        {
            std::lock_guard<std::mutex> lock(guard);
            for (int i=0; i<capacity; ++i) {
                auto& e = entries[i];
                if ((!e.ready && !e.writing) || !(e.key == key)) continue;
                if (e.writing) return 0; // No waiting on another render.
                if (!e.key.covers(key)) { admit = true; return 0; } // Replace with the larger region.
                ++e.readers;
                e.age = ++clock;
                ticket = i+1;
                image = e.image;
                saved = e.stamp;
                break;
            }
            if (!ticket) {
                for (const auto& seen : recent) if (seen == key) admit = true;
                recent[cursor++ % 16] = key;
            }
        }
        if (ticket && !kt::same(in,suites,saved,stamp)) {
            std::lock_guard<std::mutex> lock(guard);
            auto& e = entries[ticket-1];
            --e.readers;
            e.ready = false;
            admit = true;
            return 0;
        }
        return ticket;
    }

    template<class Suite, class Copy>
    int stage(PF_InData* in, const Suite& gpu, A_u_long index, const FrameKey& key,
              const PF_State& stamp, const Image& image, CUstream stream, Copy copy) {
        const size_t bytes = size_t(image.width)*image.height*16;
        if (!copy || bytes > limit || !bytes) return 0;
        int slot = -1;
        {
            std::lock_guard<std::mutex> lock(guard);
            for (int i=0; i<capacity; ++i) {
                auto& e = entries[i];
                if ((e.ready || e.writing) && e.key == key) {
                    // One copy per frame. Keep a busy or sufficient one.
                    if (e.writing || e.readers || e.key.covers(key) ||
                        size-e.bytes+bytes > limit) return 0;
                    slot = i;
                    break;
                }
            }
            // Evict the least recently used idle copies until this one fits.
            while (slot<0) {
                int oldest = -1;
                for (int i=0; i<capacity; ++i) {
                    auto& e = entries[i];
                    if (e.readers || e.writing) continue;
                    if (!e.data) { if (size+bytes <= limit) { slot = i; break; } continue; }
                    if (oldest<0 || e.age < entries[oldest].age) oldest = i;
                }
                if (slot>=0) break;
                if (oldest<0) return 0;
                auto& e = entries[oldest];
                if (size-e.bytes+bytes <= limit) { slot = oldest; break; }
                retired.push_back(e.data);
                size -= e.bytes;
                e = Entry{};
            }
            auto& e = entries[slot];
            size = size-e.bytes+bytes;
            e.bytes = bytes;
            e.key = key;
            e.ready = false;
            e.writing = true;
        }
        auto& e = entries[slot];
        if (e.data) {
            gpu->FreeDeviceMemory(in->effect_ref,index,e.data);
            e.data = nullptr;
        }
        sweep(in,gpu,index);
        if (gpu->AllocateDeviceMemory(in->effect_ref,index,bytes,&e.data) || !e.data) {
            std::lock_guard<std::mutex> lock(guard);
            size -= e.bytes;
            e = Entry{};
            return 0;
        }
        e.stamp = stamp;
        e.image = image;
        e.image.address = reinterpret_cast<unsigned long long>(e.data);
        e.image.pitch = image.width;
        CUDA_MEMCPY2D op{};
        op.srcMemoryType = op.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        op.srcDevice = image.address;
        op.srcPitch = size_t(image.pitch)*16;
        op.dstDevice = e.image.address;
        op.dstPitch = op.WidthInBytes = size_t(image.width)*16;
        op.Height = image.height;
        if (copy(&op,stream) != CUDA_SUCCESS) {
            finish(-slot-1,false);
            return 0;
        }
        return -slot-1;
    }

    void finish(int ticket, bool success) {
        if (!ticket) return;
        std::lock_guard<std::mutex> lock(guard);
        if (ticket > 0) --entries[ticket-1].readers;
        else {
            auto& e = entries[-ticket-1];
            e.age = ++clock;
            e.writing = false;
            e.ready = success;
        }
    }
    // Evicted buffers are returned to the host outside the lock.
    template<class Suite>
    void sweep(PF_InData* in, const Suite& gpu, A_u_long index) {
        std::vector<void*> old;
        {
            std::lock_guard<std::mutex> lock(guard);
            old.swap(retired);
        }
        for (void* data : old) gpu->FreeDeviceMemory(in->effect_ref,index,data);
    }
    template<class Suite>
    void clear(PF_InData* in, const Suite& gpu, A_u_long index) {
        sweep(in,gpu,index);
        for (auto& e : entries) if (e.data) gpu->FreeDeviceMemory(in->effect_ref,index,e.data);
    }
};
}
