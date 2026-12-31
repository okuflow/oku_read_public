#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace okuread::amd {
class Runtime;

// One fixed, single-stream sequence per instance. The caller owns its device
// allocations and resets the graph before changing any address or shape. Keep
// operations on per-read shared D3D12 buffers outside the captured sequence.
class Graph {
public:
    Graph() noexcept;
    Graph(Graph&&) noexcept;
    Graph& operator=(Graph&&) noexcept;
    ~Graph();

    // Call explicitly on a read. The callback records only kernel launches on
    // this runtime. No synchronization, allocation, copying or host side effects.
    // False means no work was submitted and the caller can enqueue directly.
    // Expected count is optional. A mismatch discards the capture.
    [[nodiscard]] bool capture(Runtime& runtime, const std::function<void()>& record,
                               std::size_t expected_nodes = 0);
    [[nodiscard]] bool ready() const noexcept { return executable_ != nullptr; }
    [[nodiscard]] const std::string& reason() const noexcept { return reason_; }
    [[nodiscard]] std::size_t node_count() const noexcept;

    // A submission failure may be partial. Propagate it, never retry this read.
    void launch(Runtime& runtime);
    // Drain pending work before release. Call runtime.synchronize() separately
    // at the read boundary to surface any asynchronous device errors.
    void reset() noexcept;

private:
    struct Executable;
    std::unique_ptr<Executable> executable_;
    std::string reason_;
};
} // namespace okuread::amd
