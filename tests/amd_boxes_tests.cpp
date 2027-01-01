// Generated data only. Exercise the AMD cooperative box shader
// through the worker's actual six passes, offsets, barriers and readback.
#include "ocr_kernels.hpp"
#include "word_appearance_cases.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace okuread;
constexpr int width = 516, height = 321; // partial final workgroup
constexpr int pixels = width * height;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void adapter_order() {
    using Vendor = directml::Context::Vendor;
    using Candidate = Vendor::Candidate;
    constexpr std::uint32_t radeon = 0x1002, intel = 0x8086, nvidia = 0x10de;
    const Vendor automatic{.id = radeon}, chosen{.id = radeon, .integrated = true};
    for (const auto display : {intel, nvidia}) {
        check(automatic.candidate(display, true) == Candidate::skip && chosen.candidate(display, true) == Candidate::skip,
              "A different display vendor must not start HIP discovery.");
        check(Vendor{}.candidate(display, true) == Candidate::any, "DirectML must remain vendor independent.");
    }
    check(automatic.candidate(radeon, true) == Candidate::any, "Primary Radeon should be eligible.");
    check(automatic.candidate(radeon, false) == Candidate::discrete_only, "Secondary discrete Radeon must be considered.");
    check(chosen.candidate(radeon, false) == Candidate::any, "An explicit choice must allow integrated Radeon graphics.");
}

void exercise(const directml::Context& context) {
    const gpu_ocr::OcrKernels kernels(context);
    gpu_ocr::word_appearance_cases(context, kernels);
    std::vector<float> probabilities(2 * pixels);
    // Five roots in the same workgroup, including the floats immediately
    // below and above the decision threshold. Each area is a power of two.
    const std::array levels{.39f, std::nextafter(.4f, 0.f), .4f, std::nextafter(.4f, 1.f), .9f};
    for (int j = 0; j < static_cast<int>(levels.size()); ++j)
        for (int y = 1; y <= 8; ++y)
            std::fill_n(probabilities.begin() + y * width + 4 + 22 * j, 16, levels[j]);
    // A single component spanning several hundred iterations per lane.
    for (int y = 40; y < 210; ++y)
        for (int x = 52; x < 452; ++x)
            probabilities[pixels + y * width + x] = (x & 1) ? .875f : .375f;

    auto map = context.create_storage_buffer(probabilities.size() * sizeof(float));
    map.upload(probabilities.data(), probabilities.size() * sizeof(float));
    const std::array<gpu_ocr::DetectPostJob, 2> jobs{{
        {&map, width, height, width, height, 0},
        {&map, width, height, width, height, pixels * sizeof(float)},
    }};
    gpu_ocr::DetectScratch scratch;
    const auto results = kernels.detect_post_batch(jobs, 128, &scratch);
    const auto& small = results.at(0);
    check(small.status.eligible == 3 && small.quads.size() == 3 &&
          small.status.above_threshold == 5 * 128 && small.status.maximum == .9f &&
          !small.status.invalid_probability, "Threshold or root count mismatch.");
    for (int j = 0; j < 3; ++j) {
        const auto& quad = small.quads[j];
        check(quad.component_root == width + 4 + 22 * (j + 2) && quad.score == levels[j + 2] &&
              quad.valid_width > 48, "Small component score, order or geometry mismatch.");
    }
    const auto& large = results.at(1);
    check(large.status.eligible == 1 && large.quads.size() == 1 &&
          large.status.above_threshold == 400 * 170 && !large.status.invalid_probability &&
          large.quads[0].component_root == width * 40 + 52 &&
          std::abs(large.quads[0].score - .625f) < 1.e-6f, "Large component reduction mismatch.");

    const auto limited = kernels.detect_post_batch(jobs, 2, &scratch);
    check(limited[0].status.eligible == 3 && limited[0].quads.size() == 2,
          "Overflow did not preserve the full eligible count.");
    std::fill(probabilities.begin(), probabilities.end(), 0.f);
    probabilities.back() = std::numeric_limits<float>::quiet_NaN();
    map.upload(probabilities.data(), probabilities.size() * sizeof(float));
    const auto empty = kernels.detect_post_batch(jobs, 128, &scratch);
    check(empty[0].quads.empty() && !empty[0].status.invalid_probability &&
          empty[1].quads.empty() && empty[1].status.invalid_probability,
          "Empty and invalid maps were not kept separate.");
    std::puts("AMD box scoring, threshold, offsets, overflow and invalid-map checks passed.");
}
} // namespace

int main() {
    try {
        adapter_order();
        const okuread::directml::Context context({}, {.id = 0x1002, .integrated = true});
        check(context.device_info().vendor_id == 0x1002, "Expected Radeon compute adapter.");
        exercise(context);
        return 0;
    } catch (const okuread::directml::NoDeviceError& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 77;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
