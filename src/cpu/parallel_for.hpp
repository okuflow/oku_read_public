#pragma once
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef small
#endif

namespace okuread::cpu {
// Work on non-overlapping rows or crops. Join before the next inference
// so that the CPU transforms and the ORT pool never contend for cores.
template<class F>
void parallel_for(unsigned threads, int count, int grain, const F& run) {
    const int lanes=std::min(static_cast<int>(threads),count/grain);
    if (lanes<2) {
        for (int i=0;i<count;++i) run(i);
        return;
    }
    struct Work {
        const F& run;
        int count, lanes;
        std::atomic<int> next{};
        void process() noexcept {
            // Claim contiguous strips. A faster core can pick up more work
            // without pinning the pool to a processor group or SMT sibling.
            const int strip=std::max(1,count/(lanes*4));
            for (;;) {
                const int first=next.fetch_add(strip,std::memory_order_relaxed);
                if (first>=count) break;
                for (int i=first;i<std::min(count,first+strip);++i) run(i);
            }
        }
    } work{run,count,lanes};
#ifdef _WIN32
    auto* task=CreateThreadpoolWork([](PTP_CALLBACK_INSTANCE, void* data, PTP_WORK) noexcept {
        static_cast<Work*>(data)->process();
    }, &work, nullptr);
    if (!task) {
        for (int i=0;i<count;++i) run(i);
        return;
    }
    for (int i=1;i<lanes;++i) SubmitThreadpoolWork(task);
    work.process();
    WaitForThreadpoolWorkCallbacks(task,FALSE);
    CloseThreadpoolWork(task);
#else
    std::vector<std::jthread> pool;
    pool.reserve(lanes-1);
    for (int i=1;i<lanes;++i) pool.emplace_back([&work] { work.process(); });
    work.process();
#endif
}
}
