#pragma once
// The appearance stage of the portable engines: exact ink boxes, colors,
// letter places, weights and the cover over the original letters. It follows
// src/prototype/pipeline_appearance.cpp of the CUDA engine and shares its
// rules (src/prototype/word_appearance.hpp).
#include "word_appearance.hpp"
#include "word_kernels.hpp"
#include <functional>
#include <span>
#include <vector>

namespace okuread::gpu_ocr {

struct AppearanceInput {
    WordKernels::Screen screen;
    // The reading direction and place of every line. Word::line counts from 1.
    std::span<const prototype::gpu::Quad> lines;
    std::span<const prototype::gpu::Region> masks;
    std::function<void()> checkpoint; // throws after a cancellation
    // Called with the words whose ink no search could fit. May adjust their
    // boxes and colors.
    std::function<void(std::span<prototype::Word* const>)> unfitted;
};

// Measures every word and removes the ones that reach into a protected area.
void measure_appearance(const WordKernels& kernels, const AppearanceInput& input, std::vector<prototype::Word>& words);

} // namespace okuread::gpu_ocr
