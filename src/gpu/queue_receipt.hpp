#pragma once

#include "../prototype/read_failure.hpp"
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace okuread::gpu_fence {

// Used only in isolated workers and qualification executables. A pending
// GPU operation must not outlive an OS frame or a shared allocation.
[[noreturn]] inline void gpu_fault() noexcept {
    std::_Exit(prototype::worker_exit_gpu_fault);
}

// Recovery never relies on the original wait event. Signal a fresh fence
// value after the outstanding work and poll it for a bounded interval.
template<class Signal, class Completed, class Retry>
[[nodiscard]] bool queue_receipt(std::uint64_t target, Signal signal, Completed completed, Retry retry) noexcept {
    if (!target || target == UINT64_MAX || !signal(target)) return false;
    for (;;) {
        const auto value = completed();
        if (value == UINT64_MAX) return false; // Device removal sentinel.
        if (value >= target) return true;
        if (!retry()) return false;
    }
}

// Keep this inside the lifetime of every resource referenced by the copy.
// The normal path already waits on its fence and pays no second wait.
template<class Recover>
class PendingCopy {
public:
    static_assert(std::is_nothrow_move_constructible_v<Recover> &&
                  std::is_nothrow_invocable_r_v<bool, Recover&>);
    explicit PendingCopy(Recover recover) noexcept : recover_(std::move(recover)) {}
    PendingCopy(const PendingCopy&) = delete;
    PendingCopy& operator=(const PendingCopy&) = delete;
    ~PendingCopy() {
        if (pending_ && !recover_()) gpu_fault();
    }
    void complete() noexcept { pending_ = false; }

private:
    Recover recover_;
    bool pending_{true};
};

} // namespace okuread::gpu_fence
