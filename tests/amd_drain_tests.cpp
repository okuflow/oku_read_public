// Synthetic wait results only. No drivers, command queues or device faults.
#include "../src/amd/gpu_drain.hpp"
#include <cstdio>
#include <stdexcept>

namespace {
using namespace okuread::amd::detail;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void stream_waits() {
    unsigned calls{};
    auto receipt = stream_receipt([&] { ++calls; return 0; });
    require(receipt == 0 && calls == 1, "Successful HIP drain waited twice.");
    calls = 0;
    receipt = stream_receipt([&] { return ++calls == 1 ? 700 : 0; });
    require(receipt == 700 && calls == 2, "Recovered HIP drain lost the first error.");
    calls = 0;
    receipt = stream_receipt([&] { return ++calls == 1 ? 700 : 2; });
    require(!receipt && calls == 2, "Failed HIP drain permitted cleanup.");
}

void copy_lifetime() {
    unsigned calls{};
    bool held = true;
    const auto recover = [&]() noexcept {
        ++calls;
        return held;
    };
    {
        okuread::gpu_fence::PendingCopy pending(recover);
        pending.complete();
    }
    require(!calls, "Completed copy attempted a second wait.");
    struct CopyError {};
    try {
        okuread::gpu_fence::PendingCopy pending(recover);
        throw CopyError{};
    } catch (const CopyError&) {
        held = false;
    }
    require(calls == 1 && !held, "Failed copy released its source before recovery.");
}

void queue_waits() {
    constexpr std::uint64_t target = 42;
    unsigned signals{}, reads{}, retries{};
    auto signal = [&](std::uint64_t value) { ++signals; return value == target; };
    auto completed = [&] { return ++reads == 1 ? target - 1 : target; };
    auto retry = [&] { return ++retries <= 1; };
    require(queue_receipt(target, signal, completed, retry) && signals == 1 && reads == 2 && retries == 1,
            "A late D3D fence was not verified.");
    signals = reads = retries = 0;
    require(!queue_receipt(0, signal, completed, retry) &&
            !queue_receipt(UINT64_MAX, signal, completed, retry) && !signals,
            "Invalid D3D fence value was signalled.");
    require(!queue_receipt(target + 1, signal, completed, retry) && !reads && !retries,
            "Failed D3D Signal was treated as completion.");
    std::uint64_t fence = UINT64_MAX;
    const auto fixed = [&] { return fence; };
    require(!queue_receipt(target, signal, fixed, retry) && !retries,
            "Device removal was treated as completion.");
    fence = target - 1;
    require(!queue_receipt(target, signal, fixed, retry) && retries == 2,
            "A stale D3D fence permitted cleanup.");
    fence = target + 1;
    require(queue_receipt(target, signal, fixed, retry) && retries == 2,
            "A completed D3D fence incurred a retry.");
}
} // namespace

int main() {
    try {
        stream_waits();
        copy_lifetime();
        queue_waits();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
