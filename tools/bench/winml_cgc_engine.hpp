#pragma once
// Native Windows ML, compiled only by the opt-in, file-fed accuracy runner.
#if !defined(OKUREAD_BENCH_WINML_CGC) || defined(OKUREAD_INSTALLED_LAYOUT)
#error "Windows ML CGC is restricted to the standalone development benchmark."
#endif
#include "engine.hpp"
#include <future>

namespace okuread::bench {

class CgcEngine {
public:
    // Match the reference worker's device filter, shapes and batch limits.
    static constexpr auto supports_fp16 = directml::Engine::supports_fp16;
    static constexpr auto batch_size = directml::Engine::batch_size;

    CgcEngine(ID3D12Device* device, ID3D12CommandQueue* queue, const std::filesystem::path& model,
              std::string_view source_pin, bool detector);
    ~CgcEngine();
    void prepare(int batch, int height, int width);
    // Prepare a fixed recognizer or a previously compiled detector. Join
    // before using that engine or trimming the cache.
    [[nodiscard]] std::future<void> prepare_early(int batch, int height, int width);
    void run(ID3D12Resource* input, ID3D12Resource* output, int batch, int height, int width);
    static bool evict_oldest(std::span<CgcEngine* const> engines) noexcept;

    // Like prepare(), the first call can spend seconds in the compiler.
    // Count it in the cold read but not in the GPU throughput estimator.
    [[nodiscard]] bool first_run() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace okuread::bench
