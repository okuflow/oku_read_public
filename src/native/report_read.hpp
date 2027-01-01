#pragma once
// Request-bound diagnostics for the issue draft. No worker messages, text or
// pixels. Adapter LUIDs in WorkerTiming are only for local DXGI matching.
#include "accelerator.hpp"
#include "protocol.hpp"
#include <array>
#include <optional>

namespace okuread::native_app
{
struct WorkerSelection
{
    using Backend = prototype::accelerator::Backend;
    enum class Outcome { untried, driver_missing, worker_missing, declined, previous_fault, starting, ready };
    static constexpr unsigned count = static_cast<unsigned>(Backend::amd) + 1;
    std::array<Outcome, count> outcomes{};
    Backend selected{};

    void note(Backend engine, Outcome outcome) noexcept
    {
        outcomes[static_cast<unsigned>(engine)] = outcome;
        if (outcome == Outcome::ready)
            selected = engine;
    }
};

struct ReportRead
{
    RequestToken token{};
    unsigned preferred{};
    WorkerSelection selection;
    bool reused_worker{}, dispatched{}, extra_models{};
    std::optional<prototype::ipc::WorkerTiming> timing;

    [[nodiscard]] bool matches(RequestToken request) const noexcept
    {
        return request.session && request.request && token == request;
    }
};
} // namespace okuread::native_app
