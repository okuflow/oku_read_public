#pragma once

#include "gpu_drain.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>

namespace okuread::amd::detail {

// Called only after a failed Signal, event registration or wait. A new
// signal covers all submitted commands, even if the old event is stale.
inline void drain_or_exit(ID3D12CommandQueue* queue, ID3D12Fence* fence, std::uint64_t& serial) noexcept {
    const auto start = GetTickCount64();
    const bool complete = queue_receipt(++serial,
        [&](std::uint64_t value) { return SUCCEEDED(queue->Signal(fence, value)); },
        [&] { return fence->GetCompletedValue(); },
        [&] {
            if (GetTickCount64() - start >= 10'000) return false;
            Sleep(1);
            return true;
        });
    if (!complete) gpu_fault();
}

} // namespace okuread::amd::detail
