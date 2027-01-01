#pragma once
#include "appearance.hpp"
#include <array>
#include <stdexcept>

// Run the same generated pixels through the production appearance stage on
// each engine. Never use screen capture or an installed model here.
namespace okuread::gpu_ocr {
inline void word_appearance_cases(const Context& context, const OcrKernels& kernels) {
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    constexpr int width = 112, height = 56;
    const WordKernels appearance(context);
    const auto pixels = context.create_storage_buffer(width * height * 4);
    const std::array<prototype::gpu::Quad, 1> lines{{{{16, 12, 96, 12, 96, 44, 16, 44}}}};
    const auto measure = [&](bool hidden) {
        const std::array<Rect, 1> regions{{{47, 16, 10, 24}}};
        const std::array<prototype::gpu::Region, 1> masks{{{47, 16, 10, 24}}};
        const auto privacy = kernels.upload_privacy(std::span(regions).first(hidden ? 1 : 0));
        std::vector<prototype::Word> words(1);
        auto& word = words.front();
        word.text = "HHHH";
        word.line = 1;
        word.confidence = .99f;
        word.quad = {17, 14, 95, 14, 95, 42, 17, 42};
        word.search_quad = {12, 8, 100, 8, 100, 48, 12, 48};
        measure_appearance(appearance, {{&pixels, width, height, &privacy}, lines,
                                        std::span(masks).first(hidden ? 1 : 0), {}, {}}, words);
        return words;
    };
    const auto draw_letters = [](auto& image, std::uint32_t ink) {
        for (int x = 18; x < 94; ++x)
            for (int y = 16; y < 40; ++y) {
                const int column = (x - 18) % 20;
                if (column < 4 || (column >= 12 && column < 16) || (column < 16 && y >= 26 && y < 30))
                    image[y * width + x] = ink;
            }
    };
    for (const bool dark : {false, true}) {
        std::array<std::uint32_t, width * height> image{};
        image.fill(dark ? 0xff181818u : 0xffeeeeeeu);
        draw_letters(image, dark ? 0xffeeeeeeu : 0xff181818u);
        pixels.upload(image.data(), sizeof(image));
        const auto words = measure(false);
        require(words.size() == 1 && words.front().ink_fitted, "Missing generated ink fit");
        const auto& word = words.front();
        require(word.colors.valid && (dark ? word.colors.foreground[0] > 220 && word.colors.background[0] < 40
                                           : word.colors.foreground[0] < 40 && word.colors.background[0] > 220),
                "Wrong generated paper or letter color");
        require(bool(word.ink_cover), "Missing generated cover");
        const auto& cover = *word.ink_cover;
        cover.validate();
        // In the middle row the crossbar of the second H should be covered.
        // A gap between letters must remain clear.
        const auto mid = cover.height / 2U;
        require(cover.masked(cover.width * 3U / 8U, mid) && !cover.masked(cover.width / 2U, mid),
                "Cover missed a stroke or painted a gap");
        require(measure(true).empty(), "Protected word retained after appearance measurement");
    }
    // Paper under the same strokes can also vary across a word. A smooth
    // gradient needs a grid. On texture each masked pixel also gets a fill.
    for (const bool texture : {false, true}) {
        std::array<std::uint32_t, width * height> image{};
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const int value = texture ? 168 + x / 2 + (x + y) % 2 * 30 : 140 + x;
                image[y * width + x] = 0xff000000u | (static_cast<unsigned>(value) * 0x010101u);
            }
        draw_letters(image, 0xff181818u);
        pixels.upload(image.data(), sizeof(image));
        const auto words = measure(false);
        require(words.size() == 1 && words.front().ink_cover, "Missing cover on varying paper");
        const auto& cover = *words.front().ink_cover;
        cover.validate();
        require(cover.cell && cover.grid.size() > 3, "Varying paper flattened to a single color");
        require(texture ? cover.fill.size() == 3 * cover.masked_pixels() : cover.fill.empty(), "Unexpected ink fill");
    }
    // Sparse selections from different batches may overlap even when their
    // starting offsets are increasing.
    std::array<word::FitRequest, 2> requests{};
    for (auto& request : requests) request.rows = request.columns = 32;
    const auto layout = place_word_searches(requests);
    require(layout.parts.size() == 1 && word_parts(requests).size() == 1, "Contiguous fit batch split");
    requests.back().scratch = requests.front().scratch + 1;
    require(word_parts(requests).size() == 2, "Overlapping fit scratch reused in one dispatch");
}
} // namespace okuread::gpu_ocr
