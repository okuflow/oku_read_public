#include "engine.hpp"
#include "objects.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <future>
#include <utility>

namespace okuread::amd {

directml::Context Selection::make_context(Runtime::Library library) {
    const auto open = [library=std::move(library)](std::uint64_t luid) {
        return std::make_unique<Runtime>(-1, compiled_targets(), luid, Runtime::Access::shared_d3d12, library);
    };
    // Start HIP only for an AMD adapter, after DXGI has checked its
    // vendor. Capture only the LUID. The future also joins on early
    // exits, including failure to create the D3D12 device.
    std::future<std::unique_ptr<Runtime>> pending;
    std::string declined;
    const auto begin = [&](LUID id) {
        const auto luid = std::bit_cast<std::uint64_t>(id);
        if (selected_ || !luid) return;
        pending = {};
        try {
            pending = std::async(std::launch::async, open, luid);
        } catch (const std::system_error&) {
            // Thread creation failed. Discover the same device serially.
        }
    };
    const auto accept = [&](ID3D12Device* device) {
        if (!device || device->GetNodeCount() != 1) return false;
        const auto luid = std::bit_cast<std::uint64_t>(device->GetAdapterLuid());
        if (!luid) return false;
        if (!selected_) {
            std::unique_ptr<Runtime> rt;
            try {
                rt = pending.valid() ? pending.get() : open(luid);
                if (!Interop::matches(*rt, device))
                    throw NoDeviceError("AMD OCR requires matching D3D12 and HIP devices.");
            } catch (const NoDeviceError& e) {
                // This adapter has no usable driver or kernels. A PC with
                // an older Radeon can still have a second, supported one.
                declined += declined.empty() ? e.what() : std::string(" ") + e.what();
                return false;
            }
            // HIP's current device is per host thread.
            rt->activate();
            program_ = std::make_unique<Program>(*rt, ProjectionMath::prefer_int8);
            selected_ = std::move(rt);
        } else {
            // Recheck the actual device after readiness. Never switch
            // adapters silently after a topology change.
            if (!Interop::matches(*selected_, device)) return false;
            selected_->activate();
            verified_device_.Reset();
        }
        return true;
    };
    try {
        // A selected device must be found again, whatever its place.
        return directml::Context(accept, {.id=0x1002, .integrated=adapters_ == Adapters::any || selected_, .begin=begin});
    } catch (const directml::NoDeviceError& e) {
        throw NoDeviceError(declined.empty() ? e.what() : declined);
    }
}

Program& Selection::selected() const {
    if (!program_) throw NoDeviceError("No AMD HIP adapter was selected.");
    return *program_;
}

Session::Session(const Selection& selection, const directml::Context& context)
    : runtime(selection.selected().runtime), program(selection.selected()),
      bridge(runtime, context.device(), context.queue()), context_(context) {
    if (context.device_info().vendor_id != 0x1002)
        throw NoDeviceError("An AMD graphics adapter is required.");
}

Selection Session::probe(Runtime::Library library, Selection::Adapters adapters) {
    Selection selection(adapters);
    const auto context = selection.make_context(std::move(library));
    Session session(selection, context);
    std::array<std::uint32_t, 128> data{};
    std::array<float, 128> result{};
    for (unsigned i=0; i<data.size(); ++i)
        data[i] = i%2 ? 0x40003c00u : 0x3c00c000u; // half pairs (1,2), (-2,1)
    auto x = context.create_storage_buffer(sizeof(data), false, true);
    auto y = context.create_storage_buffer(sizeof(result), false, true);
    x.upload(data.data(), sizeof(data));
    auto tensors = session.bridge.acquire(x.handle(), y.handle());
    void* input = tensors.input();
    void* output = tensors.output();
    void* args[]{&input, &output};
    session.runtime.launch(session.runtime.kernel("verify_execution"), Dim3{}, Dim3{128}, args);
    tensors.finish();
    y.download(result.data(), sizeof(result));
    for (unsigned i=0; i<result.size(); ++i)
        if (result[i] != (i%2 ? 1.f : -4.f))
            throw NoDeviceError("AMD HIP arithmetic or shared tensor validation failed.");
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    // Qualify HIP zero-fill on the actual shared heap before allowing
    // reuse. Both patterns are synthetic and nonzero in every dword.
    session.clear_shared(x,y);
    for (const auto* buffer : {&x,&y}) {
        data.fill(~0u);
        buffer->download(data.data(),sizeof(data));
        if (std::ranges::any_of(data, [](auto word) { return word != 0; }))
            throw NoDeviceError("AMD HIP shared tensor clearing failed.");
    }
#endif
    session.program.verify();
    // D3D12CreateDevice reuses an existing device on the same adapter.
    // Keep just that reference until the worker revalidates the adapter.
    // The probe's queue, buffers and staging allocations still expire here.
    selection.verified_device_ = context.device();
    return selection;
}

void Session::begin_page() {
    if (!reusable_) throw NoDeviceError("AMD workspace cleanup failed.");
    program.launches = 0;
    gpu_ms = 0;
    if (measure) {
        begin = runtime.event();
        end = runtime.event();
    }
}

void Session::discard_workspace() noexcept {
    cleared_ = {};
    program.scratch = {};
}

void Session::clear_shared(const directml::Buffer& input, const directml::Buffer& output) {
    auto tensors = bridge.acquire(input.handle(),output.handle());
    // Include the inactive tails of earlier, larger tensors. No pointer
    // may be used again until the whole stream has completed.
    runtime.zero(tensors.input(),input.size());
    runtime.zero(tensors.output(),output.size());
    runtime.zero(program.scratch.data(),program.scratch.size());
    tensors.finish();
}

void Session::end_page(bool reuse_empty_workspace, TensorBuffers tensors) noexcept {
    auto& scratch = program.scratch;
    try {
        context_.release_page_staging();
        if (!reuse_empty_workspace || !scratch.size() || scratch.size() > (128u << 20)) {
            discard_workspace();
            return;
        }
        // At most one detector tile. Never retain a capture texture,
        // source image, readback, mask, crop description or result.
        constexpr auto map_bytes = 960u * 960u * sizeof(float);
        if (tensors.input.valid() && tensors.output.valid() &&
            tensors.input.size() <= 3*map_bytes && tensors.output.size() <= map_bytes) {
            clear_shared(tensors.input,tensors.output);
            cleared_ = std::move(tensors);
        } else {
            cleared_ = {};
            runtime.zero(scratch.data(), scratch.size());
            runtime.synchronize();
        }
    } catch (...) {
        // A finished document is still valid. Evict this session instead
        // of trusting a partial clear or a failed queue completion.
        discard_workspace();
        reusable_ = false;
    }
}

Engine::Engine(Session& session, const std::filesystem::path& path, std::string_view source_sha256, bool detector)
    : Engine(session, VerifiedWeights(recipe_by_source(source_sha256, detector), path)) {}

Engine::Engine(Session& session, VerifiedWeights weights, Upload upload)
    : session_(session), detector_(weights.detector()), network_(session.program, std::move(weights), upload) {}

void Engine::run(ID3D12Resource* input, ID3D12Resource* output, int batch, int height, int width,
                 std::size_t score_offset, Margins cut) {
    prepare(batch, height, width);
    if (!input || !output || input->GetDesc().Width < network_.input_bytes() ||
        (detector_ && score_offset) || score_offset % sizeof(ClassScore) ||
        score_offset > output->GetDesc().Width || output->GetDesc().Width - score_offset < network_.output_bytes(true))
        throw std::invalid_argument("AMD OCR tensor exceeds the D3D12 buffer.");
    auto tensors = session_.bridge.acquire(input, output);
    auto& runtime = session_.runtime;
    if (session_.measure) runtime.record(session_.begin);
    network_.run(tensors.input(), static_cast<std::byte*>(tensors.output()) + score_offset, nullptr, true, cut);
    if (session_.measure) runtime.record(session_.end);
    tensors.finish();
    if (session_.measure) session_.gpu_ms += runtime.elapsed_ms(session_.begin, session_.end);
}

} // namespace okuread::amd
