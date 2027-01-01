#include "word_kernels.hpp"
#ifdef OKUREAD_USE_D3D12
#include <okuread/directml/word_cells_dxil.hpp>
#include <okuread/directml/word_colors_dxil.hpp>
#include <okuread/directml/word_cover_dxil.hpp>
#include <okuread/directml/word_edges_dxil.hpp>
#include <okuread/directml/word_fill_dxil.hpp>
#include <okuread/directml/word_finish_dxil.hpp>
#include <okuread/directml/word_fit_dxil.hpp>
#include <okuread/directml/word_outline_dxil.hpp>
#include <okuread/directml/word_ring_dxil.hpp>
#else
#include <okuread/vulkan/spirv/word_cells_spv.hpp>
#include <okuread/vulkan/spirv/word_colors_spv.hpp>
#include <okuread/vulkan/spirv/word_cover_spv.hpp>
#include <okuread/vulkan/spirv/word_edges_spv.hpp>
#include <okuread/vulkan/spirv/word_fill_spv.hpp>
#include <okuread/vulkan/spirv/word_finish_spv.hpp>
#include <okuread/vulkan/spirv/word_fit_spv.hpp>
#include <okuread/vulkan/spirv/word_outline_spv.hpp>
#include <okuread/vulkan/spirv/word_ring_spv.hpp>
#endif
#include <deque>
#include <stdexcept>

namespace okuread::gpu_ocr {
namespace {
#ifdef OKUREAD_USE_D3D12
namespace code = directml::dxil;
constexpr auto storage_bindings(std::uint32_t count) { return count; }
#else
namespace code = vulkan::spirv;
std::vector<VkDescriptorSetLayoutBinding> storage_bindings(std::uint32_t count) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(count);
    for (std::uint32_t i = 0; i < count; ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    return bindings;
}
#endif

struct Push { int width, height, masks, first; };
using Steps = std::vector<Context::DispatchStep>;

void add_step(Steps& steps, const ComputePipeline& pipeline, std::vector<const Buffer*> buffers,
              const WordKernels::Screen& screen, WordPart part, std::uint32_t bands = 1) {
    if (part.count <= 0) return;
    const Push push{screen.width, screen.height, screen.masks->count, part.first};
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&push);
    steps.push_back({&pipeline, std::move(buffers), {bytes, bytes + sizeof(push)}, static_cast<std::uint32_t>(part.count), bands});
}

template <class T>
void read_back(const Buffer& buffer, std::vector<T>& values) {
    if (!values.empty()) buffer.download(values.data(), values.size() * sizeof(T));
}
int count_of(std::size_t size) {
    if (size > 65535) throw std::invalid_argument("Too many words for one appearance dispatch.");
    return static_cast<int>(size);
}
void check(const WordKernels::Screen& screen) {
    if (!screen.pixels || !screen.pixels->valid() || !screen.masks || screen.width < 1 || screen.height < 1 ||
        screen.width > 32768 || screen.height > 32768 || screen.pixels->size() < 4ULL * screen.width * screen.height)
        throw std::invalid_argument("Invalid word appearance surface.");
}
} // namespace

// Keep each binding stable until the GPU has finished the batch. Repeated
// creation and mapping of small committed resources is expensive on D3D12.
// Return only successfully completed, cleared allocations to the pipeline.
class WordKernels::Records {
public:
    explicit Records(const WordKernels& owner) : owner_(owner) {}
    const Buffer& allocate(std::size_t bytes) {
        auto& slot = buffers_.emplace_back();
#ifdef OKUREAD_USE_D3D12
        if (buffers_.size() <= owner_.spare_.size() && bytes <= 256 * 1024) {
            auto& spare = owner_.spare_[buffers_.size() - 1];
            if (spare.size() >= bytes) slot = std::move(spare);
            else bytes = (bytes + 65535) & ~std::size_t(65535);
        }
#endif
        if (!slot.valid()) slot = owner_.ctx_->create_storage_buffer(bytes, true);
        return slot;
    }
    template <class T>
    const Buffer& share(std::span<const T> values) {
        const auto& buffer = allocate(std::max<std::size_t>(1, values.size()) * sizeof(T));
        if (!values.empty()) buffer.upload(values.data(), values.size_bytes());
        return buffer;
    }
    void recycle() noexcept {
#ifdef OKUREAD_USE_D3D12
        for (std::size_t i = 0; i < std::min(buffers_.size(), owner_.spare_.size()); ++i) {
            if (buffers_[i].size() > 256 * 1024) continue;
            buffers_[i].clear_mapped();
            owner_.spare_[i] = std::move(buffers_[i]);
        }
#endif
    }

private:
    const WordKernels& owner_;
    std::deque<Buffer> buffers_;
};

WordKernels::WordKernels(const Context& context) : ctx_(&context) {
    const auto create = [&](const auto& shader, std::uint32_t bindings) {
        return ctx_->create_compute_pipeline(shader, storage_bindings(bindings), sizeof(Push));
    };
    colors_pipe_ = create(code::word_colors, 4);
    cells_pipe_ = create(code::word_cells, 6);
    fit_pipe_ = create(code::word_fit, 6);
    edges_pipe_ = create(code::word_edges, 6);
    outline_pipe_ = create(code::word_outline, 6);
    finish_pipe_ = create(code::word_finish, 6);
    ring_pipe_ = create(code::word_ring, 4);
    cover_pipe_ = create(code::word_cover, 7);
    fill_pipe_ = create(code::word_fill, 7);
}

std::vector<word::Colors> WordKernels::measure_colors(const Screen& screen, std::span<const word::ColorRequest> requests) const {
    check(screen);
    std::vector<word::Colors> colors(requests.size());
    if (requests.empty()) return colors;
    Records records(*this);
    const auto& palette = records.share<word::Colors>(colors);
    const auto& input = records.share(requests);
    Steps steps;
    add_step(steps, colors_pipe_, {screen.pixels, &screen.masks->buffer, &palette, &input}, screen, {0, count_of(requests.size())});
    ctx_->dispatch_batch_and_wait(steps);
    read_back(palette, colors);
    records.recycle();
    return colors;
}

void WordKernels::fit(const Screen& screen, std::span<const word::ColorRequest> color_requests, std::vector<word::Colors>& colors,
                      Search& search, std::span<word::FitRequest> outlines) const {
    check(screen);
    if (search.requests.empty()) return;
    (void)count_of(search.requests.size());
    if (!outlines.empty() && outlines.size() != search.requests.size()) throw std::invalid_argument("Light area counts need one request per fit.");
    if (!color_requests.empty()) colors.assign(color_requests.size(), {});
    for (const auto& request : search.requests)
        if (request.colors < 0 || static_cast<std::size_t>(request.colors) >= colors.size()) throw std::invalid_argument("A fit names no palette.");
    const auto layout = place_word_searches(search.requests);
    search.planes = ctx_->create_storage_buffer(layout.entries * 4);
    search.fits.assign(search.requests.size(), {});
    Records records(*this);
    const auto& palette = records.share<word::Colors>(colors);
    const auto& input = records.share<word::FitRequest>(search.requests);
    const auto& fits = records.allocate(search.fits.size() * sizeof(word::InkFit));
    Buffer outline_scratch;
    Steps steps;
    const auto* masks = &screen.masks->buffer;
    if (!color_requests.empty()) {
        const auto& color_input = records.share(color_requests);
        add_step(steps, colors_pipe_, {screen.pixels, masks, &palette, &color_input}, screen, {0, count_of(color_requests.size())});
    }
    for (const auto part : layout.parts)
        for (const auto* pipe : {&cells_pipe_, &fit_pipe_, &edges_pipe_})
            add_step(steps, *pipe, {screen.pixels, masks, &palette, &input, &fits, &search.planes}, screen, part);
    if (!outlines.empty()) {
        outline_scratch = ctx_->create_storage_buffer(std::max<std::size_t>(1, place_word_outlines(outlines)) * 4);
        const auto& outline_input = records.share<word::FitRequest>(outlines);
        add_step(steps, outline_pipe_, {screen.pixels, masks, &palette, &outline_input, &fits, &outline_scratch}, screen, {0, count_of(outlines.size())});
    }
    ctx_->dispatch_batch_and_wait(steps);
    if (!color_requests.empty()) read_back(palette, colors);
    read_back(fits, search.fits);
    records.recycle();
}

WordKernels::Covers WordKernels::cover(const Screen& screen, std::vector<word::Colors>& colors, std::span<Selection> selections,
                                       std::span<const word::RingRequest> rings) const {
    check(screen);
    Covers covers;
    const auto layout = place_word_covers(selections);
    covers.results.resize(layout.results);
    covers.state = ctx_->create_storage_buffer(std::max<std::size_t>(1, layout.state) * 4);
    std::vector<word::CoverRequest> requests;
    for (const auto& selection : selections) requests.insert(requests.end(), selection.covers.begin(), selection.covers.end());
    Records records(*this);
    const auto& palette = records.share<word::Colors>(colors);
    const auto& cover_input = records.share<word::CoverRequest>(requests);
    const auto& ring_input = records.share(rings);
    const auto& results = records.allocate(std::max<std::size_t>(1, layout.results) * 4);
    std::vector<const Buffer*> fits(selections.size());
    Steps steps;
    const auto* masks = &screen.masks->buffer;
    for (std::size_t i = 0; i < selections.size(); ++i) {
        const auto& selection = selections[i];
        if (selection.requests.empty()) continue;
        if (!selection.search || selection.fits.size() != selection.requests.size()) throw std::invalid_argument("Chosen fits need their search.");
        const auto& input = records.share<word::FitRequest>(selection.requests);
        fits[i] = &records.share<word::InkFit>(selection.fits);
        for (const auto part : word_parts(selection.requests))
            add_step(steps, finish_pipe_, {screen.pixels, masks, &palette, &input, fits[i], &selection.search->planes}, screen, part);
    }
    add_step(steps, ring_pipe_, {screen.pixels, masks, &palette, &ring_input}, screen, {0, count_of(rings.size())});
    int first = 0;
    for (const auto& selection : selections) {
        const int count = count_of(selection.covers.size());
        const bool planes = selection.search && selection.search->planes.valid();
        add_step(steps, cover_pipe_, {screen.pixels, masks, &palette, &cover_input, &results, &covers.state,
                                      planes ? &selection.search->planes : &cover_input}, screen, {first, count});
        first += count;
    }
    if (steps.empty()) return covers;
    ctx_->dispatch_batch_and_wait(steps);
    for (std::size_t i = 0; i < selections.size(); ++i)
        if (!selections[i].requests.empty()) read_back(*fits[i], selections[i].fits);
    read_back(palette, colors);
    read_back(results, covers.results);
    records.recycle();
    return covers;
}

std::vector<std::uint32_t> WordKernels::fill(const Screen& screen, std::span<const word::Colors> colors, const Covers& covers,
                                             std::span<const word::CoverRequest> requests, std::size_t pixels) const {
    check(screen);
    std::vector<std::uint32_t> result(pixels);
    if (requests.empty() || !pixels) return result;
    int highest = 0;
    for (const auto& request : requests) highest = std::max(highest, request.height);
    Records records(*this);
    const auto& palette = records.share(colors);
    const auto& input = records.share(requests);
    const auto& output = records.allocate(pixels * 4);
    Steps steps;
    add_step(steps, fill_pipe_, {screen.pixels, &screen.masks->buffer, &palette, &input, &output, &covers.state, &covers.state}, screen,
             {0, count_of(requests.size())}, static_cast<std::uint32_t>((highest + 15) / 16));
    ctx_->dispatch_batch_and_wait(steps);
    read_back(output, result);
    records.recycle();
    return result;
}
} // namespace okuread::gpu_ocr
