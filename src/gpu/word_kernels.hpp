#pragma once
// The appearance kernels for recognized words: colors, exact ink, letter
// places, the paper around each word and the cover over its original letters.
// One source (src/vulkan/shaders/word_*.glsl) serves every portable engine.
// Screen pixels stay with the engine. Only bounded records come back.
#include "ocr_kernels.hpp"
#include <array>

namespace okuread::gpu_ocr {
namespace word {
using uint = std::uint32_t;
#include "../vulkan/shaders/word_types.glsl"
}

class WordKernels {
public:
    struct Screen {
        const Buffer* pixels{}; // BGRA8
        int width{}, height{};
        const PrivacyBuffer* masks{};
    };
    // One search for the ink of several words. The planes hold the bits of
    // every fit until cover() has used them.
    struct Search {
        std::vector<word::FitRequest> requests; // planes and scratch are set here
        std::vector<word::InkFit> fits;
        Buffer planes;
    };
    // The chosen fits and the covers that read their bits.
    struct Selection {
        const Search* search{};
        std::vector<word::FitRequest> requests; // in the order of the search
        std::vector<word::InkFit> fits;
        std::vector<word::CoverRequest> covers;
    };
    struct Covers {
        // Four entries per cover (kind, insets, textured, masked pixels), then
        // the mask and paper colors where each request says.
        std::vector<std::uint32_t> results;
        Buffer state;
    };

    explicit WordKernels(const Context& context);

    [[nodiscard]] std::vector<word::Colors> measure_colors(const Screen& screen, std::span<const word::ColorRequest> requests) const;
    // Measures the palettes first when there are color requests. With outlines
    // it also counts the light areas of each request there, in the same order.
    void fit(const Screen& screen, std::span<const word::ColorRequest> color_requests, std::vector<word::Colors>& colors,
             Search& search, std::span<word::FitRequest> outlines = {}) const;
    // Finishes the chosen fits, measures the paper right around every box and
    // then draws the covers. Requests of a cover index colors.
    [[nodiscard]] Covers cover(const Screen& screen, std::vector<word::Colors>& colors, std::span<Selection> selections,
                               std::span<const word::RingRequest> rings) const;
    // One color per covered pixel for the covers on textured paper.
    [[nodiscard]] std::vector<std::uint32_t> fill(const Screen& screen, std::span<const word::Colors> colors,
                                                  const Covers& covers, std::span<const word::CoverRequest> requests,
                                                  std::size_t pixels) const;

private:
    const Context* ctx_;
#ifndef OKUREAD_USE_CPU
    class Records;
#ifdef OKUREAD_USE_D3D12
    // The pipeline serializes pages. Retain at most 2 MiB of cleared
    // metadata buffers per pipeline, never pixels or ink planes.
    mutable std::array<Buffer, 8> spare_;
#endif
    ComputePipeline colors_pipe_, cells_pipe_, fit_pipe_, edges_pipe_, outline_pipe_;
    ComputePipeline finish_pipe_, ring_pipe_, cover_pipe_, fill_pipe_;
#endif
};

// Requests for the kernels from boxes in screen pixels, four corners each. A
// box that cannot be measured gives a request without rows.
[[nodiscard]] word::ColorRequest word_color_request(const std::array<float, 8>& box, bool plain = false);
[[nodiscard]] word::FitRequest word_fit_request(const std::array<float, 8>& search, const std::array<float, 8>& detected, int colors, int flags);
[[nodiscard]] word::FitRequest word_outline_request(const std::array<float, 8>& search, int colors, int tall);
[[nodiscard]] word::Projection word_projection(const std::array<float, 8>& search);

// Places for the bits and the scratch memory of every fit. Searches that need
// more scratch memory than one buffer should have run in several parts.
struct WordPart { int first{}, count{}; };
struct WordSearchLayout {
    std::size_t entries{};
    std::vector<WordPart> parts;
};
[[nodiscard]] WordSearchLayout place_word_searches(std::span<word::FitRequest> requests);
// The parts of chosen fits, in the order of their search.
[[nodiscard]] std::vector<WordPart> word_parts(std::span<const word::FitRequest> requests);
// Scratch memory of the light area counts.
[[nodiscard]] std::size_t place_word_outlines(std::span<word::FitRequest> requests);
// Gives every cover its state and results, and returns the entries of both.
struct WordCoverLayout { std::size_t state{}, results{}; };
[[nodiscard]] WordCoverLayout place_word_covers(std::span<WordKernels::Selection> selections);

} // namespace okuread::gpu_ocr
