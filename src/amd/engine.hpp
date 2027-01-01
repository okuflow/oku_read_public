#pragma once

#include "interop.hpp"
#include "network.hpp"
#include "padding.hpp"
#include "../directml/context.hpp"

#include <utility>

namespace okuread::amd {

// Preserve the selected driver and stream through D3D12 setup. Loading HIP
// again after each adapter probe can dominate a cold read.
class Selection {
public:
    // Automatic leaves graphics integrated in the processor alone while the
    // PC has a faster card of another vendor. The user's own choice of this
    // engine accepts any supported AMD adapter.
    enum class Adapters { automatic, any };
    Selection() = default;
    explicit Selection(Adapters adapters) noexcept : adapters_(adapters) {}
    [[nodiscard]] directml::Context make_context(Runtime::Library library = {});
    [[nodiscard]] Program& selected() const;

private:
    friend class Session;
    Adapters adapters_{Adapters::automatic};
    std::unique_ptr<Runtime> selected_;
    std::unique_ptr<Program> program_;
    Microsoft::WRL::ComPtr<ID3D12Device> verified_device_;
};

class Session {
public:
    Session(const Selection& selection, const directml::Context& context);
    // Synthetic pre-readiness check. Does not open a capture or load models.
    [[nodiscard]] static Selection probe(Runtime::Library library = {},
                                         Selection::Adapters adapters = Selection::Adapters::automatic);
    // Shared neural network tensors only. The caller owns the buffers
    // during a read. A session may retain the fully cleared allocation.
    struct TensorBuffers {
        directml::Buffer input, output;
    };
    void begin_page();
    void end_page(bool reuse_empty_workspace, TensorBuffers tensors) noexcept;
    [[nodiscard]] TensorBuffers take_cleared_tensors() noexcept { return std::move(cleared_); }
    [[nodiscard]] bool has_workspace() const noexcept {
        return program.scratch.size() || cleared_.input.valid() || cleared_.output.valid();
    }
    void discard_workspace() noexcept;
    [[nodiscard]] bool reusable() const noexcept { return reusable_; }

    Runtime& runtime;
    Program& program;
    Interop bridge;
    bool measure{};
    double gpu_ms{};
    Event begin, end;

private:
    void clear_shared(const directml::Buffer& input, const directml::Buffer& output);
    const directml::Context& context_;
    TensorBuffers cleared_; // release imported resources before the bridge
    bool reusable_{true};
};

class Engine {
public:
    Engine(Session& session, const std::filesystem::path& path, std::string_view source_sha256, bool detector);
    Engine(Session& session, VerifiedWeights weights, Upload upload = Upload::immediate);
    static constexpr int batch_size(int available, bool detector, unsigned budget_mib) noexcept {
        if (available < 1) return 0;
        return !detector && available >= 4 && budget_mib >= 1536 ? 4 : 1;
    }
    void prepare(int batch, int height, int width) {
        network_.prepare(batch, height, width, !detector_ && width < static_cast<int>(padding::full));
    }
    void run(ID3D12Resource* input, ID3D12Resource* output, int batch, int height, int width,
             std::size_t score_offset = 0, Margins cut = {});

private:
    Session& session_;
    bool detector_;
    Network network_;
};

} // namespace okuread::amd
