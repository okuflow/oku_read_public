#include "graph.hpp"
#include "gpu_drain.hpp"
#include "okuread/amd_hip_runtime.hpp"

#include <bit>
#include <exception>
#include <stdexcept>
#include <utility>

namespace okuread::amd {
namespace {
// Optional HIP graph API. Avoid a dependency on a particular SDK and
// keep a missing graph extension independent of basic kernel execution.
struct Api {
    int (*begin)(void*, int);
    int (*status)(void*, int*);
    int (*end)(void*, void**);
    int (*nodes)(void*, void**, std::size_t*);
    int (*instantiate)(void**, void*, void**, char*, std::size_t);
    int (*destroy)(void*);
    int (*launch)(void*, void*);
    int (*destroy_exec)(void*);
    int (*synchronize)(void*);
    int (*get_device)(int*);
    int (*set_device)(int);

    explicit Api(const Runtime& rt)
        : begin(std::bit_cast<decltype(begin)>(rt.symbol("hipStreamBeginCapture"))),
          status(std::bit_cast<decltype(status)>(rt.symbol("hipStreamIsCapturing"))),
          end(std::bit_cast<decltype(end)>(rt.symbol("hipStreamEndCapture"))),
          nodes(std::bit_cast<decltype(nodes)>(rt.symbol("hipGraphGetNodes"))),
          instantiate(std::bit_cast<decltype(instantiate)>(rt.symbol("hipGraphInstantiate"))),
          destroy(std::bit_cast<decltype(destroy)>(rt.symbol("hipGraphDestroy"))),
          launch(std::bit_cast<decltype(launch)>(rt.symbol("hipGraphLaunch"))),
          destroy_exec(std::bit_cast<decltype(destroy_exec)>(rt.symbol("hipGraphExecDestroy"))),
          synchronize(std::bit_cast<decltype(synchronize)>(rt.symbol("hipStreamSynchronize"))),
          get_device(std::bit_cast<decltype(get_device)>(rt.symbol("hipGetDevice"))),
          set_device(std::bit_cast<decltype(set_device)>(rt.symbol("hipSetDevice"))) {}

    bool complete() const noexcept {
        return begin && status && end && nodes && instantiate && destroy && launch &&
               destroy_exec && synchronize && get_device && set_device;
    }
};

struct Source {
    const Api& api;
    void* graph{};
    ~Source() { if (graph) api.destroy(graph); }
};

// Keep accidental unbounded recording out of the retained model cache.
constexpr std::size_t max_nodes = 4096;
constexpr int capture_thread_local = 1, capture_none = 0, capture_active = 1;
} // namespace

struct Graph::Executable {
    std::shared_ptr<const void> owner;
    Api api;
    int ordinal;
    void* stream;
    void* handle{};
    std::size_t count{};
    bool submitted{};

    explicit Executable(const Runtime& rt)
        : owner(rt.lifetime()), api(rt), ordinal(rt.info().ordinal), stream(rt.native_stream()) {}
    ~Executable() {
        if (!handle) return;
        int previous{-1};
        if (api.get_device(&previous)) previous = -1;
        if (previous != ordinal && api.set_device(ordinal)) detail::gpu_fault();
        if (submitted && !detail::stream_receipt([&] { return api.synchronize(stream); }))
            detail::gpu_fault();
        api.destroy_exec(handle);
        if (previous >= 0 && previous != ordinal) api.set_device(previous);
    }
};

Graph::Graph() noexcept = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;
Graph::~Graph() = default;

void Graph::reset() noexcept {
    executable_.reset();
    reason_.clear();
}

std::size_t Graph::node_count() const noexcept {
    return ready() ? executable_->count : 0;
}

bool Graph::capture(Runtime& rt, const std::function<void()>& record, std::size_t expected_nodes) {
    if (ready()) throw std::logic_error("Reset an existing HIP graph before capturing again.");
    if (!record) throw std::invalid_argument("Missing HIP graph recording callback.");
    reason_.clear();
    const auto decline = [&](std::string reason) {
        reason_ = std::move(reason);
        return false;
    };
    if (expected_nodes > max_nodes) return decline("HIP graph exceeds the node limit.");
    rt.activate();
    auto candidate = std::make_unique<Executable>(rt);
    const auto& api = candidate->api;
    if (!api.complete()) return decline("The installed HIP driver lacks the graph API.");
    auto* stream = candidate->stream;
    const auto require_idle = [&] {
        int status{};
        rt.check(api.status(stream, &status), "hipStreamIsCapturing");
        if (status != capture_none) throw std::runtime_error("HIP stream is still in capture mode.");
    };
    int status{};
    const auto probe = api.status(stream, &status);
    if (probe) return decline("HIP graph status unavailable (HIP " + std::to_string(probe) + ").");
    if (status != capture_none) throw std::logic_error("Nested HIP capture is unsupported.");
    const auto begin = api.begin(stream, capture_thread_local);
    if (begin) {
        require_idle();
        return decline("hipStreamBeginCapture failed (HIP " + std::to_string(begin) + ").");
    }

    // Always end a successful begin, including when the callback throws. Only a
    // confirmed return to normal stream operation permits a direct fallback.
    std::exception_ptr recording_error;
    try {
        rt.check(api.status(stream, &status), "hipStreamIsCapturing");
        if (status != capture_active) throw HipError("HIP stream capture was not active.");
        record();
    } catch (...) {
        recording_error = std::current_exception();
    }
    void* raw{};
    const auto end = api.end(stream, &raw);
    Source source{api, end ? nullptr : raw}; // output is undefined on error
    require_idle();
    // A failing kernel launch or cancellation in the callback must not
    // look like an optional graph capability declining the request.
    if (recording_error) std::rethrow_exception(recording_error);
    try {
        rt.check(end, "hipStreamEndCapture");
        if (!source.graph) return decline("HIP capture returned no graph.");
        rt.check(api.nodes(source.graph, nullptr, &candidate->count), "hipGraphGetNodes");
        if (!candidate->count || candidate->count > max_nodes ||
            (expected_nodes && candidate->count != expected_nodes))
            return decline("Unexpected HIP graph size " + std::to_string(candidate->count) + ".");
        void* executable{};
        rt.check(api.instantiate(&executable, source.graph, nullptr, nullptr, 0), "hipGraphInstantiate");
        if (!executable) return decline("HIP returned no executable graph.");
        candidate->handle = executable;
    } catch (const HipError& error) {
        return decline(error.what());
    }
    executable_ = std::move(candidate);
    return true;
}

void Graph::launch(Runtime& rt) {
    if (!ready() || executable_->stream != rt.native_stream())
        throw std::invalid_argument("No matching HIP graph for this stream.");
    rt.activate();
    executable_->submitted = true;
    const auto status = executable_->api.launch(executable_->handle, executable_->stream);
    if (status) {
        reset();
        rt.check(status, "hipGraphLaunch");
    }
}
} // namespace okuread::amd
