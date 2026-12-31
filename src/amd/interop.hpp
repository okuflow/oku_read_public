#pragma once

#include <memory>

struct ID3D12CommandQueue;
struct ID3D12Device;
struct ID3D12Resource;

namespace okuread::amd {
class Runtime;

// One caller at a time on the worker's DIRECT queue and HIP stream. Only
// committed, shared, default-heap UAV buffers are eligible. The Runtime must
// outlive the bridge, and every acquisition must end before the next one.
class Interop {
public:
    [[nodiscard]] static bool matches(const Runtime& runtime, ID3D12Device* device) noexcept;

    // Tests an actual import before readiness. A device without usable
    // interop declines at startup instead of copying tensors through RAM.
    Interop(Runtime& runtime, ID3D12Device* device, ID3D12CommandQueue* queue);
    ~Interop();
    Interop(const Interop&) = delete;
    Interop& operator=(const Interop&) = delete;

    class Tensors {
    public:
        ~Tensors();
        Tensors(const Tensors&) = delete;
        Tensors& operator=(const Tensors&) = delete;

        [[nodiscard]] void* input() const noexcept { return input_; }
        [[nodiscard]] void* output() const noexcept { return output_; }
        // Complete HIP work before the caller submits another D3D12 command.
        // On exceptions the destructor also drains the stream.
        void finish();

    private:
        friend class Interop;
        Tensors(Interop& owner, ID3D12Resource* input, ID3D12Resource* output);
        Interop* bridge_;
        ID3D12Resource *source_, *target_;
        void *input_, *output_;
    };

    // Orders all prior work on the queue before HIP. As elsewhere in the
    // pipeline, the submitter owns all D3D resources through queue completion.
    [[nodiscard]] Tensors acquire(ID3D12Resource* input, ID3D12Resource* output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace okuread::amd
