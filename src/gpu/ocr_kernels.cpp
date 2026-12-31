#include "ocr_kernels.hpp"
#ifdef OKUREAD_USE_AMD
#include "../amd/padding.hpp"
#include "amd_detect_boxes_dxil.hpp"
#endif
#include <okuread/prototype/ocr_types.hpp>
#ifdef OKUREAD_USE_D3D12
#include <okuread/directml/ocr_detect_axes_dxil.hpp>
#ifndef OKUREAD_USE_AMD
#include <okuread/directml/ocr_detect_boxes_dxil.hpp>
#endif
#include <okuread/directml/ocr_detect_connect_dxil.hpp>
#include <okuread/directml/ocr_detect_extents_dxil.hpp>
#include <okuread/directml/ocr_detect_init_dxil.hpp>
#include <okuread/directml/ocr_detect_input_dxil.hpp>
#include <okuread/directml/ocr_detect_moments_dxil.hpp>
#include <okuread/directml/ocr_proposal_bounds_dxil.hpp>
#include <okuread/directml/ocr_proposal_boxes_dxil.hpp>
#include <okuread/directml/ocr_recognize_argmax_dxil.hpp>
#include <okuread/directml/ocr_recognize_rectify_dxil.hpp>
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
#include "amd_word_palette_dxil.hpp"
#else
#include <okuread/directml/ocr_word_palette_dxil.hpp>
#endif
#else
#include <okuread/vulkan/spirv/ocr_detect_axes_spv.hpp>
#include <okuread/vulkan/spirv/ocr_detect_boxes_spv.hpp>
#include <okuread/vulkan/spirv/ocr_detect_connect_spv.hpp>
#include <okuread/vulkan/spirv/ocr_detect_extents_spv.hpp>
#include <okuread/vulkan/spirv/ocr_detect_init_spv.hpp>
#include <okuread/vulkan/spirv/ocr_detect_input_spv.hpp>
#include <okuread/vulkan/spirv/ocr_detect_moments_spv.hpp>
#include <okuread/vulkan/spirv/ocr_proposal_bounds_spv.hpp>
#include <okuread/vulkan/spirv/ocr_proposal_boxes_spv.hpp>
#include <okuread/vulkan/spirv/ocr_recognize_argmax_spv.hpp>
#include <okuread/vulkan/spirv/ocr_recognize_rectify_spv.hpp>
#include <okuread/vulkan/spirv/ocr_word_palette_spv.hpp>
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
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
    for (std::uint32_t i = 0; i < count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    return bindings;
}
#endif

template <class T>
std::vector<std::uint8_t> to_bytes(const T& value) {
    std::vector<std::uint8_t> out(sizeof(T));
    std::memcpy(out.data(), &value, sizeof(T));
    return out;
}

struct DetectInputPush {
    int img_w, img_h, privacy_count;
    int roi_x, roi_y, roi_w, roi_h;
    int scale, divisor, out_w, out_h;
    int tensor_w, tensor_h, dst_x, dst_y, fill;
};

struct DetectStatusGpu {
    int eligible;
    int invalid_probability;
    int above_threshold;
    std::uint32_t max_bits;
};
static_assert(sizeof(DetectStatusGpu) == 16);

struct ComponentGpu {
    int n;
    float score;
    std::uint32_t x_lo, x_hi;
    std::uint32_t y_lo, y_hi;
    std::uint32_t xx_lo, xx_hi;
    std::uint32_t yy_lo, yy_hi;
    std::uint32_t xy_lo, xy_hi;
    float c, s;
    int u0_bits, u1_bits, v0_bits, v1_bits;
    int pad0, pad1;
};
static_assert(sizeof(ComponentGpu) == 80);

struct EmittedQuadGpu {
    float xy[8];
    float score;
    int valid_width;
    int component_root;
    int reserved;
};
static_assert(sizeof(EmittedQuadGpu) == 48);

struct RectifyQuadGpu {
    float xy[8];
    int valid_width;
    int can_normalize;
    int stack_cells;
    int column, row_first, row_slots;
    int reserved[2];
};
static_assert(sizeof(RectifyQuadGpu) == 64);

struct RectifyPush {
    int img_w, img_h, privacy_count;
    int first_quad, samples, out_w, normalize_labels;
};

struct ArgmaxPush {
    int steps, classes, sample_stride, logits;
};

struct DetectBoxesPush {
    int w, h, sw, sh, max_quads;
};

struct Dim2Push {
    int w, h;
};

struct CountPush {
    int n;
};

struct ThresholdPush {
    int w, h;
    float threshold;
};

struct ProposalBoundsPush {
    int w, h, roi_w, roi_h;
};

struct ProposalBoxesPush {
    int n, max_boxes;
};

constexpr float kDetectorThreshold = 0.2f;

void check_detect_input(const Buffer& bgra_pixels, int img_w, int img_h, const DetectInput& tile) {
    const Rect& roi = tile.roi;
    const int scale = tile.scale, divisor = tile.divisor, out_w = tile.out_w, out_h = tile.out_h;
    if (!bgra_pixels.valid() || !tile.out_tensor || !tile.out_tensor->valid() || img_w < 1 || img_h < 1 ||
        roi.x < 0 || roi.y < 0 || roi.width < 1 || roi.height < 1 ||
        (scale != 1 && scale != 2) || divisor < 1 || divisor > 4 ||
        roi.x > (img_w * scale + divisor - 1) / divisor - roi.width ||
        roi.y > (img_h * scale + divisor - 1) / divisor - roi.height ||
        out_w < 32 || out_h < 32 || tile.full_w() > 960 || tile.full_h() > 960 ||
        (out_w % 32) != 0 || (out_h % 32) != 0 || (tile.full_w() % 32) != 0 || (tile.full_h() % 32) != 0 ||
        tile.x < 0 || tile.y < 0 || tile.x > tile.full_w() - out_w || tile.y > tile.full_h() - out_h ||
        (tile.outside == DetectInput::Outside::edge && divisor != 1) ||
        roi.width > out_w || roi.height > out_h) {
        throw std::invalid_argument("Unsupported GPU detector surface/shape.");
    }
    if (tile.tensor_offset > tile.out_tensor->size() ||
        tile.out_tensor->size() - tile.tensor_offset <
            static_cast<std::uint64_t>(3) * tile.full_w() * tile.full_h() * sizeof(float)) {
        throw std::invalid_argument("GPU detector output tensor buffer is too small.");
    }
}

} // namespace

OcrKernels::OcrKernels(const Context& context) : ctx_(&context) {
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    palette_pipe_ = ctx_->create_compute_pipeline(code::amd_word_palette, storage_bindings(3), 4 * sizeof(int));
#else
    palette_pipe_ = ctx_->create_compute_pipeline(code::ocr_word_palette, storage_bindings(3), 2 * sizeof(int));
#endif
    detect_input_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_detect_input, storage_bindings(3), sizeof(DetectInputPush));
    detect_init_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_detect_init, storage_bindings(4), sizeof(ThresholdPush));
    detect_connect_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_detect_connect, storage_bindings(2), sizeof(ThresholdPush));
    detect_moments_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_detect_moments, storage_bindings(2), sizeof(Dim2Push));
    detect_axes_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_detect_axes, storage_bindings(2), sizeof(CountPush));
    detect_extents_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_detect_extents, storage_bindings(2), sizeof(Dim2Push));
    detect_boxes_pipe_ = ctx_->create_compute_pipeline(
#ifdef OKUREAD_USE_AMD
        code::amd_detect_boxes, storage_bindings(5), sizeof(DetectBoxesPush));
#else
        code::ocr_detect_boxes, storage_bindings(5), sizeof(DetectBoxesPush));
#endif
    proposal_bounds_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_proposal_bounds, storage_bindings(2), sizeof(ProposalBoundsPush));
    proposal_boxes_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_proposal_boxes, storage_bindings(4), sizeof(ProposalBoxesPush));
    rectify_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_recognize_rectify, storage_bindings(4), sizeof(RectifyPush));
    argmax_pipe_ = ctx_->create_compute_pipeline(
        code::ocr_recognize_argmax, storage_bindings(4), sizeof(ArgmaxPush));
}

std::vector<WordInk> OcrKernels::measure_words(const Buffer& pixels, int width, int height,
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
                                               std::span<const WordFrame> words, const Buffer* retired,
                                               bool retry_palette) const {
#else
                                               std::span<const WordFrame> words) const {
#endif
    static_assert(sizeof(WordFrame) == 32 && sizeof(WordInk) == 72);
    if (words.empty()) return {};
    if (width <= 0 || height <= 0 || width > 32768 || height > 32768 ||
        pixels.size() < 4ULL * width * height || words.size() > 65535)
        throw std::invalid_argument("Invalid word surface or count.");
    if (!std::ranges::all_of(words, &WordFrame::valid)) throw std::invalid_argument("Invalid word frame.");
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    // No screen pixels leave the GPU. The frame prefix is consumed read-only,
    // and every 18-dword output is written in full to the disjoint suffix.
    const auto offset = words.size_bytes();
    const auto bytes = words.size() * sizeof(WordInk);
    Buffer local;
    if (retired && retired->valid() &&
        (retired->owner() != ctx_ || retired->handle() == pixels.handle()))
        throw std::invalid_argument("Invalid palette workspace.");
    if (!retired || !retired->valid() || retired->size() < offset + bytes) {
        local = ctx_->create_storage_buffer(offset + bytes, true);
        retired = &local;
    }
    std::vector<WordInk> result(words.size());
    retired->upload(words.data(), offset);
    // The vote uses the full 16 by 8 grid. Passing its size at dispatch
    // avoids a very expensive shader expansion on some AMD drivers.
    const std::array<int, 4> size{width, height, retry_palette ? 1 : 0, 128};
    const Context::DispatchStep step{&palette_pipe_, {&pixels, retired, retired}, to_bytes(size),
                                     static_cast<std::uint32_t>(words.size()), 1, 1, nullptr, {0, 0, offset}};
    ctx_->dispatch_batch_and_wait(std::span(&step, 1));
    retired->download(result.data(), bytes, offset);
#else
    auto frames = ctx_->create_storage_buffer(words.size_bytes(), true);
    frames.upload(words.data(), words.size_bytes());
    std::vector<WordInk> result(words.size());
    auto output = ctx_->create_storage_buffer(result.size() * sizeof(WordInk), true);
    const std::array<const Buffer*, 3> buffers{&pixels, &frames, &output};
    const std::array<int, 2> size{width, height};
    ctx_->dispatch_and_wait(palette_pipe_, buffers, size.data(), sizeof(size),
                            static_cast<std::uint32_t>(words.size()), 1, 1);
    output.download(result.data(), result.size() * sizeof(WordInk));
#endif
    return result;
}

// These are small CPU-generated geometry records, never captured pixels.
// Vulkan can consume them directly without a staging submission and wait.
#ifdef OKUREAD_USE_D3D12
static constexpr bool host_geometry=false;
#else
static constexpr bool host_geometry=true;
#endif

PrivacyBuffer OcrKernels::upload_privacy(std::span<const Rect> privacy) const {
    PrivacyBuffer out;
    // Binding 1 is always present; a zero count keeps the shader from reading it.
    out.buffer = ctx_->create_storage_buffer(privacy.empty() ? sizeof(Rect) : privacy.size_bytes(), host_geometry);
    if (!privacy.empty()) out.buffer.upload(privacy.data(), privacy.size_bytes());
    out.count = static_cast<int>(privacy.size());
    return out;
}

QuadBuffer OcrKernels::upload_quads(std::span<const DetectQuad> quads) const {
    if (quads.empty()) throw std::invalid_argument("No quads to upload for GPU rectification.");
    check_rows(quads);
    std::vector<RectifyQuadGpu> gpu_quads(quads.size());
    for (std::size_t i = 0; i < quads.size(); ++i) {
        std::memcpy(gpu_quads[i].xy, quads[i].xy.data(), sizeof(gpu_quads[i].xy));
        gpu_quads[i].valid_width = quads[i].valid_width;
        gpu_quads[i].can_normalize = can_normalize_label(quads[i]) ? 1 : 0;
        gpu_quads[i].stack_cells = quads[i].stack_cells;
        gpu_quads[i].column = quads[i].column;
        gpu_quads[i].row_first = quads[i].row_first;
        gpu_quads[i].row_slots = quads[i].row_slots;
    }
    QuadBuffer out;
    out.buffer = ctx_->create_storage_buffer(gpu_quads.size() * sizeof(RectifyQuadGpu), host_geometry);
    out.buffer.upload(gpu_quads.data(), gpu_quads.size() * sizeof(RectifyQuadGpu));
    out.count = static_cast<int>(gpu_quads.size());
    return out;
}

InferenceBatch::~InferenceBatch() {
#ifdef OKUREAD_USE_D3D12
    if (pending_) {
        // A cancelled or failed stage skipped the usual readback fence.
        // A device removal or a drained timeout may already be unwinding.
        try { pending_->wait_idle(); } catch (...) {}
    }
#endif
}

void InferenceBatch::enqueue(const Context& ctx, std::span<const Context::DispatchStep> steps) {
#ifdef OKUREAD_USE_D3D12
    pending_ = &ctx;
    ctx.enqueue_inputs(steps);
#else
    ctx.dispatch_batch_and_wait(steps);
#endif
}

void OcrKernels::normalize_detect(const Buffer& bgra_pixels, int img_w, int img_h,
                                  std::span<const Rect> privacy,
                                  Rect roi, int scale, int divisor,
                                  int out_w, int out_h,
                                  const Buffer& out_tensor) const {
    const DetectInput tile{roi, scale, divisor, out_w, out_h, &out_tensor};
    check_detect_input(bgra_pixels, img_w, img_h, tile); // before any upload
    normalize_detect_batch(bgra_pixels, img_w, img_h, upload_privacy(privacy), std::span(&tile, 1));
}

void OcrKernels::normalize_detect_batch(const Buffer& bgra_pixels, int img_w, int img_h,
                                        const PrivacyBuffer& privacy,
                                        std::span<const DetectInput> tiles, InferenceBatch* batch) const {
    std::vector<Context::DispatchStep> steps;
    steps.reserve(tiles.size());
    for (const auto& tile : tiles) {
        check_detect_input(bgra_pixels, img_w, img_h, tile);
        const DetectInputPush push{
            img_w, img_h, privacy.count,
            tile.roi.x, tile.roi.y, tile.roi.width, tile.roi.height,
            tile.scale, tile.divisor, tile.out_w, tile.out_h,
            tile.full_w(), tile.full_h(), tile.x, tile.y, static_cast<int>(tile.outside),
        };
        const auto groups = static_cast<std::uint32_t>((tile.out_w * tile.out_h + 127) / 128);
        steps.push_back({&detect_input_pipe_, {&bgra_pixels, &privacy.buffer, tile.out_tensor},
                         to_bytes(push), groups, 1, 1, nullptr});
#ifdef OKUREAD_USE_D3D12
        steps.back().offsets = {0, 0, tile.tensor_offset};
#endif
    }
    if (batch) batch->enqueue(*ctx_, steps);
    else ctx_->dispatch_batch_and_wait(steps);
}

void OcrKernels::detect_post(const Buffer& prob_map, int map_w, int map_h,
                             int source_w, int source_h,
                             DetectStatus& out_status,
                             std::vector<DetectQuad>& out_quads,
                             int max_quads) const {
    const DetectPostJob job{&prob_map, map_w, map_h, source_w, source_h};
    auto results = detect_post_batch(std::span(&job, 1), max_quads);
    out_status = results.front().status;
    out_quads = std::move(results.front().quads);
}

namespace {
// Every map overwrites all labels and initializes all possible roots.
// Barriers between passes let maps share one set of scratch buffers.
void prepare_post(const Context& ctx, std::span<const DetectPostJob> jobs, std::uint64_t record_bytes, DetectScratch& scratch) {
    int largest = 0;
    for (const auto& job : jobs) {
        if (!job.prob_map || !job.prob_map->valid() || job.map_w < 1 || job.map_h < 1 ||
            job.map_w > 960 || job.map_h > 960 || job.source_w < 1 || job.source_h < 1) {
            throw std::invalid_argument("Unsupported GPU detector post-processing dimensions.");
        }
        const int n = job.map_w * job.map_h;
        if (job.map_offset > job.prob_map->size() ||
            job.prob_map->size() - job.map_offset < static_cast<std::uint64_t>(n) * sizeof(float)) {
            throw std::invalid_argument("GPU probability map buffer is too small.");
        }
        largest = std::max(largest, n);
    }
    const auto pixels = std::max<std::uint64_t>(largest, scratch.reserve_pixels);
    if (scratch.labels.size() < pixels * sizeof(int))
        scratch.labels = ctx.create_storage_buffer(pixels * sizeof(int));
    if (scratch.components.size() < pixels * sizeof(ComponentGpu))
        scratch.components = ctx.create_storage_buffer(pixels * sizeof(ComponentGpu));
    while (scratch.status.size() < jobs.size())
        scratch.status.push_back(ctx.create_storage_buffer(sizeof(DetectStatusGpu)));
    if (scratch.quads.size() < jobs.size()) scratch.quads.resize(jobs.size());
    for (std::size_t i = 0; i < jobs.size(); ++i)
        if (scratch.quads[i].size() < record_bytes) scratch.quads[i] = ctx.create_storage_buffer(record_bytes, true);
}

// Runs the recorded passes and reads the status of every map. Keeps
// high-contention atomics device-local. One compact readback for the whole
// batch avoids submitting a transfer for every tile.
std::vector<DetectStatusGpu> run_post(const Context& ctx, std::span<const Context::DispatchStep> steps, std::size_t maps,
                                      DetectScratch& scratch) {
    std::vector<DetectStatusGpu> statuses(maps);
    const auto bytes = maps * sizeof(DetectStatusGpu);
    if (scratch.summary.size() < bytes) scratch.summary = ctx.create_storage_buffer(bytes, true);
    ctx.dispatch_batch_and_wait(steps, std::span(scratch.status).first(maps), &scratch.summary);
    scratch.summary.download(statuses.data(), bytes);
    return statuses;
}
} // namespace

#ifdef OKUREAD_USE_D3D12
void OcrKernels::reserve_detector(Buffer& input, Buffer& map, DetectScratch& scratch, std::uint64_t map_bytes) const {
    const std::uint64_t pixels = map_bytes / sizeof(float);
    const std::array<std::uint64_t, 5> sizes{3 * map_bytes, map_bytes, pixels * sizeof(int),
                                             pixels * sizeof(ComponentGpu), sizeof(DetectStatusGpu)};
    auto group = ctx_->try_create_storage_group(sizes);
    if (group.empty()) return;
    input = std::move(group[0]);
    map = std::move(group[1]);
    scratch.labels = std::move(group[2]);
    scratch.components = std::move(group[3]);
    scratch.status.push_back(std::move(group[4]));
}
#endif

std::vector<DetectProposals> OcrKernels::propose_batch(std::span<const DetectPostJob> jobs, float threshold,
                                                       int max_boxes, DetectScratch* scratch) const {
    if (max_boxes < 1 || max_boxes > 8192 || !(threshold > 0.0f && threshold < 1.0f))
        throw std::invalid_argument("Unsupported GPU proposal limits.");
    std::vector<DetectProposals> results(jobs.size());
    if (jobs.empty()) return results;
    DetectScratch local;
    auto& shared = scratch ? *scratch : local;
    prepare_post(*ctx_, jobs, static_cast<std::uint64_t>(max_boxes) * sizeof(Rect), shared);
    std::vector<Context::DispatchStep> steps;
    steps.reserve(jobs.size() * 4);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const auto& job = jobs[i];
        const int n = job.map_w * job.map_h;
        const auto groups = static_cast<std::uint32_t>((n + 127) / 128);
        const ThresholdPush connect{job.map_w, job.map_h, threshold};
        const ProposalBoundsPush bounds{job.map_w, job.map_h, job.source_w, job.source_h};
        const ProposalBoxesPush boxes{n, max_boxes};
        steps.push_back({&detect_init_pipe_, {job.prob_map, &shared.labels, &shared.components, &shared.status[i]},
                         to_bytes(connect), groups, 1, 1, &shared.status[i]});
#ifdef OKUREAD_USE_D3D12
        steps.back().offsets = {job.map_offset, 0, 0, 0};
#endif
        steps.push_back({&detect_connect_pipe_, {&shared.labels, job.prob_map}, to_bytes(connect), groups, 1, 1, nullptr});
#ifdef OKUREAD_USE_D3D12
        steps.back().offsets = {0, job.map_offset};
#endif
        steps.push_back({&proposal_bounds_pipe_, {&shared.labels, &shared.components}, to_bytes(bounds), groups, 1, 1, nullptr});
        steps.push_back({&proposal_boxes_pipe_, {&shared.labels, &shared.components, &shared.status[i], &shared.quads[i]},
                         to_bytes(boxes), groups, 1, 1, nullptr});
    }
    const auto statuses = run_post(*ctx_, steps, jobs.size(), shared);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        auto& out = results[i];
        out.overflow = statuses[i].eligible > max_boxes;
        out.invalid_probability = statuses[i].invalid_probability != 0;
        out.boxes.resize(static_cast<std::size_t>(std::clamp(statuses[i].eligible, 0, max_boxes)));
        if (!out.boxes.empty()) shared.quads[i].download(out.boxes.data(), out.boxes.size() * sizeof(Rect));
    }
    return results;
}

std::vector<DetectPostResult> OcrKernels::detect_post_batch(std::span<const DetectPostJob> jobs,
                                                            int max_quads, DetectScratch* scratch) const {
    if (max_quads < 1 || max_quads > 1024) throw std::invalid_argument("Unsupported GPU detector quad limit.");
    std::vector<DetectPostResult> results(jobs.size());
    if (jobs.empty()) return results;
    DetectScratch local;
    auto& shared = scratch ? *scratch : local;
    prepare_post(*ctx_, jobs, static_cast<std::uint64_t>(max_quads) * sizeof(EmittedQuadGpu), shared);
    const auto& labels = shared.labels;
    const auto& comps = shared.components;
    std::vector<Context::DispatchStep> steps;
    steps.reserve(jobs.size() * 6);
    for (std::size_t index = 0; index < jobs.size(); ++index) {
        const auto& job = jobs[index];
        const Buffer& status_buf = shared.status[index];
        const Buffer& quads_buf = shared.quads[index];
        const int n = job.map_w * job.map_h;
        const auto groups = static_cast<std::uint32_t>((n + 127) / 128);
        const CountPush count_push{n};
        const ThresholdPush connect_push{job.map_w, job.map_h, kDetectorThreshold};
        const Dim2Push dim_push{job.map_w, job.map_h};
        const DetectBoxesPush boxes_push{job.map_w, job.map_h, job.source_w, job.source_h, max_quads};
        steps.push_back({&detect_init_pipe_, {job.prob_map, &labels, &comps, &status_buf}, to_bytes(connect_push), groups, 1, 1, &status_buf});
#ifdef OKUREAD_USE_D3D12
        steps.back().offsets = {job.map_offset, 0, 0, 0};
#endif
        steps.push_back({&detect_connect_pipe_, {&labels, job.prob_map}, to_bytes(connect_push), groups, 1, 1, nullptr});
#ifdef OKUREAD_USE_D3D12
        steps.back().offsets = {0, job.map_offset};
#endif
        steps.push_back({&detect_moments_pipe_, {&labels, &comps}, to_bytes(dim_push), groups, 1, 1, nullptr});
        steps.push_back({&detect_axes_pipe_, {&comps, &labels}, to_bytes(count_push), groups, 1, 1, nullptr});
        steps.push_back({&detect_extents_pipe_, {&labels, &comps}, to_bytes(dim_push), groups, 1, 1, nullptr});
        steps.push_back({&detect_boxes_pipe_, {job.prob_map, &labels, &comps, &status_buf, &quads_buf}, to_bytes(boxes_push), groups, 1, 1, nullptr});
#ifdef OKUREAD_USE_D3D12
        steps.back().offsets = {job.map_offset, 0, 0, 0, 0};
#endif
    }
    const auto statuses = run_post(*ctx_, steps, jobs.size(), shared);

    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const auto& gpu_status = statuses[i];
        auto& [status, quads] = results[i];
        status.eligible = gpu_status.eligible;
        status.invalid_probability = gpu_status.invalid_probability;
        status.above_threshold = gpu_status.above_threshold;
        status.maximum = std::bit_cast<float>(gpu_status.max_bits);

        const int emitted = std::clamp(gpu_status.eligible, 0, max_quads);
        if (emitted == 0) continue;
        std::vector<EmittedQuadGpu> raw(static_cast<std::size_t>(emitted));
        shared.quads[i].download(raw.data(), raw.size() * sizeof(EmittedQuadGpu));
        quads.reserve(raw.size());
        for (const auto& q : raw) {
            DetectQuad dq{};
            std::memcpy(dq.xy.data(), q.xy, sizeof(q.xy));
            dq.score = q.score;
            dq.valid_width = q.valid_width;
            dq.component_root = q.component_root;
            quads.push_back(dq);
        }
        std::sort(quads.begin(), quads.end(), [](const DetectQuad& a, const DetectQuad& b) {
            return a.component_root < b.component_root;
        });
    }
    return results;
}

void OcrKernels::rectify_batch(const Buffer& bgra_pixels, int img_w, int img_h,
                               std::span<const Rect> privacy,
                               std::span<const DetectQuad> quads,
                               int first_quad, int samples, int out_w,
                               bool normalize_labels,
                               const Buffer& out_tensor) const {
    rectify_batch(bgra_pixels, img_w, img_h, upload_privacy(privacy), upload_quads(quads),
                  first_quad, samples, out_w, normalize_labels, out_tensor);
}

void OcrKernels::rectify_batch(const Buffer& bgra_pixels, int img_w, int img_h,
                               const PrivacyBuffer& privacy,
                               const QuadBuffer& quads,
                               int first_quad, int samples, int out_w,
                               bool normalize_labels,
                               const Buffer& out_tensor, InferenceBatch* batch) const {
    if (!bgra_pixels.valid() || !out_tensor.valid() || img_w < 1 || img_h < 1 ||
        samples < 1 || samples > 32 || first_quad < 0 || samples > quads.count ||
        first_quad > quads.count - samples ||
#ifdef OKUREAD_USE_AMD
        !amd::padding::supported(static_cast<unsigned>(out_w))) {
#else
        (out_w != 256 && out_w != 512 && out_w != 1024)) {
#endif
        throw std::invalid_argument("Unsupported GPU recognizer surface/shape.");
    }
    const std::uint64_t needed = static_cast<std::uint64_t>(samples) * 3 * 48 * out_w * sizeof(float);
    if (out_tensor.size() < needed) {
        throw std::invalid_argument("GPU recognizer input buffer is too small.");
    }
    const RectifyPush push{
        img_w, img_h, privacy.count,
        first_quad, samples, out_w, normalize_labels ? 1 : 0,
    };
    const std::uint32_t groups_x = static_cast<std::uint32_t>((out_w * 48 + 127) / 128);
    const Context::DispatchStep step{&rectify_pipe_, {&bgra_pixels, &privacy.buffer, &quads.buffer, &out_tensor},
                                     to_bytes(push), groups_x, static_cast<std::uint32_t>(samples), 1, nullptr};
    if (batch) batch->enqueue(*ctx_, std::span(&step, 1));
    else ctx_->dispatch_batch_and_wait(std::span(&step, 1));
}

void OcrKernels::decode_argmax(const Buffer& probs, int samples, int steps, int classes,
                               std::vector<int>& out_ids,
                               std::vector<float>& out_scores) const {
    auto result = decode_argmax(probs, samples, steps, classes);
    out_ids = std::move(result.ids);
    out_scores = std::move(result.scores);
}

namespace {

ArgmaxPush argmax_shape(const Buffer& probs, int samples, int steps, int classes, std::size_t stride, bool logits) {
    if (!probs.valid() || samples < 1 || samples > 32 || steps < 1 || steps > 1024 ||
        classes < 1 || classes > 32768) {
        throw std::invalid_argument("Unsupported GPU CTC argmax shape.");
    }
    const auto row = static_cast<std::size_t>(steps) * classes;
    if (!stride) stride = row;
    if (stride < row || stride > (std::size_t{1} << 26) ||
        probs.size() < ((static_cast<std::size_t>(samples) - 1) * stride + row) * sizeof(float)) {
        throw std::invalid_argument("GPU probability buffer is smaller than CTC shape.");
    }
    return {steps, classes, static_cast<int>(stride), logits ? 1 : 0};
}

void reserve_scores(const Context& ctx, ArgmaxScratch& scratch, std::size_t count) {
    // Host-visible storage saves three transfer submissions. Grow only
    // before the first dispatch, never while a GPU writer is using it.
    const auto bytes = count * sizeof(float);
#ifdef OKUREAD_USE_D3D12
    if (scratch.packed.size() < 3 * bytes) scratch.packed = ctx.create_storage_buffer(3 * bytes, true);
#else
    for (auto* buffer : {&scratch.ids, &scratch.scores, &scratch.spaces})
        if (buffer->size() < bytes) *buffer = ctx.create_storage_buffer(bytes, true);
#endif
}

ArgmaxResult read_scores(const ArgmaxScratch& scratch, std::size_t count) {
    ArgmaxResult result;
    result.ids.resize(count);
    result.scores.resize(count);
    result.space_scores.resize(count);
#ifdef OKUREAD_USE_D3D12
    static_assert(sizeof(int) == sizeof(float));
    const auto bytes = count * sizeof(float);
    scratch.packed.download(result.ids.data(), bytes);
    scratch.packed.download(result.scores.data(), bytes, bytes);
    scratch.packed.download(result.space_scores.data(), bytes, 2 * bytes);
#else
    scratch.ids.download(result.ids.data(), count * sizeof(int));
    scratch.scores.download(result.scores.data(), count * sizeof(float));
    scratch.spaces.download(result.space_scores.data(), count * sizeof(float));
#endif
    return result;
}

} // namespace

ArgmaxResult OcrKernels::decode_argmax(const Buffer& probs, int samples, int steps, int classes,
                                       std::size_t sample_stride, ArgmaxScratch* scratch, bool logits) const {
    ArgmaxScratch local;
    auto& storage = scratch ? *scratch : local;
#ifdef OKUREAD_USE_D3D12
    ArgmaxReadback group(storage, samples, steps, classes);
    return append_argmax(group, probs, samples, sample_stride, logits);
#else
    const auto push = argmax_shape(probs, samples, steps, classes, sample_stride, logits);
    const auto count = static_cast<std::size_t>(samples) * steps;
    reserve_scores(*ctx_, storage, count);
    const std::array<const Buffer*, 4> buffers{&probs, &storage.ids, &storage.scores, &storage.spaces};
    ctx_->dispatch_and_wait(argmax_pipe_, buffers, &push, sizeof(push),
                            static_cast<std::uint32_t>(steps), static_cast<std::uint32_t>(samples), 1);
    return read_scores(storage, count);
#endif
}

#ifdef OKUREAD_USE_D3D12
ArgmaxResult OcrKernels::append_argmax(ArgmaxReadback& group, const Buffer& probs, int samples,
                                       std::size_t sample_stride, bool logits) const {
    if (group.rows_ < 1 || group.rows_ > 32 || samples > group.rows_ - group.written_) {
        throw std::invalid_argument("Invalid GPU CTC readback range.");
    }
    const auto push = argmax_shape(probs, samples, group.steps_, group.classes_, sample_stride, logits);
    auto& storage = group.storage_;
    const auto count = static_cast<std::size_t>(group.rows_) * group.steps_;
    if (!group.written_) reserve_scores(*ctx_, storage, count);
    const auto offset = static_cast<std::uint64_t>(group.written_) * group.steps_ * sizeof(float);
    const auto plane = count * sizeof(float);
    const auto* packed = &storage.packed;
    const Context::DispatchStep step{&argmax_pipe_, {&probs, packed, packed, packed}, to_bytes(push),
                                     static_cast<std::uint32_t>(group.steps_), static_cast<std::uint32_t>(samples),
                                     1, nullptr, {0, offset, plane + offset, 2 * plane + offset}};
    if (group.written_ + samples < group.rows_) {
        group.pending.enqueue(*ctx_, std::span(&step, 1));
        group.written_ += samples;
        return {};
    }
    ctx_->dispatch_batch_and_wait(std::span(&step, 1));
    group.pending.readback_complete();
    group.written_ += samples;
    return read_scores(storage, count);
}
#endif

} // namespace okuread::gpu_ocr
