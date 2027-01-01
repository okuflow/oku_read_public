#pragma once
// Host rules for the look of recognized words: which ink searches a word
// gets, which of their fits is used, and where the cover over its original
// letters goes. The CUDA pipeline and the portable engines share them. Only
// bounded numbers pass through here, never screen pixels.
#include "candidate_geometry.hpp"
#include "line_appearance.hpp"
#include "paper_cover.hpp"
#include "peripheral_ink.hpp"
#include "reading_geometry.hpp"

namespace okuread::prototype {
inline constexpr std::size_t maximum_ink_masks = 4096;
inline constexpr std::size_t ink_mask_state_bytes = 4ULL * 1024 * 1024;
inline constexpr std::size_t ink_mask_output_bytes = 2ULL * 1024 * 1024;
inline constexpr std::size_t ink_fill_packed_bytes = 2ULL * 1024 * 1024;
inline constexpr std::size_t speculative_ink_limit = 512;
inline constexpr int foreground_retry_fit = gpu::foreground_band_fit | gpu::strict_foreground_fit;
inline constexpr int peripheral_retry_fit = foreground_retry_fit | gpu::peripheral_scene_fit;
// The swapped ink is the letters' fill: bound it by fill-coloured cells in
// its dominant band, and let no picture patch touching the outline veto it.
inline constexpr int polarity_retry_fit = foreground_retry_fit | gpu::outline_fill_fit;

inline int ink_search_flags(const Word& word) noexcept {
    int flags = word.reading_fallback ? gpu::strict_foreground_fit : 0;
    const auto& text = word.text;
    if (!source_detached_marks(text)) flags |= gpu::no_detached_ink_fit;
    if (simple_letter_run(text)) {
        if (word.tracked_letters) flags |= gpu::tracked_letter_fit;
        const auto quote = text.find(char(0x27));
        flags |= gpu::LetterRunFlags(static_cast<int>(text.size()),
                                     quote != std::string::npos ? static_cast<int>(quote + 1) : 0, text.back() == '!');
    }
    return flags;
}
inline bool complete_ink_fit(const gpu::OrientedFit& fit) noexcept {
    return fit.fitted && fit.propagationComplete && fit.reason == gpu::OrientedFitReason::Fitted;
}

// Outlined display text (white letters in a black outline, as on meme
// captions) over a bright picture: the colour pass can measure the letters'
// white fill as the paper and their outline as the ink. Such a word gets one
// more search with the two colours swapped. Returns the height of its band.
inline std::optional<double> polarity_retry_band(const Word& word, const gpu::OrientedFit& fit, const gpu::Colors& c) noexcept {
    if (word.from_curve || c.valid != 1 || c.has_outline == 1 || source_luma(c.foreground) > 80 || source_luma(c.background) < 224 ||
        !complete_ink_fit(fit)) return {};
    const auto& s = word.search_quad;
    const double band = std::hypot(double(s[6]) - s[0], double(s[7]) - s[1]);
    if (!std::isfinite(band) || band < 32) return {};
    return band;
}
inline gpu::Colors swapped_palette(gpu::Colors c) noexcept {
    std::swap(c.foreground, c.background);
    std::fill(std::begin(c.outline), std::end(c.outline), 0);
    c.outline_width = 0;
    return c;
}
// A fill spans most of its letter: at least 62% of the dark fit's height.
inline int polarity_fill_height(const gpu::OrientedFit& dark) noexcept {
    return static_cast<int>(std::ceil(.62 * (dark.v1 - dark.v0)));
}
// Adopt a complete swapped fit that shows enough enclosed fills for its text,
// or one that is clearly taller and no narrower than a shrunken dark fit.
// edge_width is the width of the first search when this one is wider: it then
// expands a first swapped fit only at a clipped edge, with a new source proof
// and a materially wider foreground.
inline bool adopt_polarity_fit(const Word& word, const gpu::OrientedFit& old, const gpu::OrientedFit& fit, int fills, double band,
                               std::optional<double> edge_width = {}) noexcept {
    if (!complete_ink_fit(fit) || fit.v1 - fit.v0 < .5 * band) return false;
    const double width = fit.u1 - fit.u0, old_width = old.u1 - old.u0;
    const bool outlined = fills >= outline_fills_required(word.text) && width >= .8 * old_width;
    if (edge_width) return outlined && (old.u0 <= 1 || old.u1 >= *edge_width - 1) && width >= old_width + 2;
    const bool shrunk = old.v1 - old.v0 <= .7 * band && fit.v1 - fit.v0 >= 1.25 * (old.v1 - old.v0) && width >= .9 * old_width;
    return shrunk || outlined;
}

// Moves the word's box to its ink.
inline void apply_ink_fit(Word& word, const gpu::OrientedFit& fit) noexcept {
    if (!fit.fitted || !fit.propagationComplete || !(word.geometry_valid || !word.from_curve)) return;
    const auto& q = word.search_quad;
    const auto w = std::hypot(q[2] - double(q[0]), q[3] - double(q[1])), h = std::hypot(q[6] - double(q[0]), q[7] - double(q[1]));
    // CPU/GPU hypot may differ by a final double ULP. Accept only a
    // sub-micro-pixel numeric excess, then constrain to the exact local
    // frame; this never clamps or invents a curved mapping.
    constexpr double epsilon = 1e-6;
    if (!(w > 0 && h > 0 && fit.u0 >= -epsilon && fit.u1 <= w + epsilon && fit.v0 >= -epsilon && fit.v1 <= h + epsilon &&
          fit.u1 > fit.u0 && fit.v1 > fit.v0)) return;
    const auto mapped = fitted_quad(q, fit);
    for (unsigned k = 0; k < 8; ++k) word.quad[k] = static_cast<float>(mapped[k]);
    word.ink_fitted = true;
}
inline void qualify_drawn_geometry(Word& word, const gpu::OrientedFit& fit, bool needs_palette, int width, int height) noexcept {
    if (!word.ink_fitted) word.geometry_valid = false;
    if (word.reading_fallback) word.geometry_valid = qualified_flat_fallback(word, fit, width, height);
    // An unrelated refused ribbon must not permanently veto a separately
    // recognized rectangle with a complete qualified fit in the original
    // pixels. Never promote a warped word.
    else if (!word.geometry_valid && word.independently_qualified_rectangle && !word.from_curve && !needs_palette)
        word.geometry_valid = qualified_unwarped_ink(word, fit, width, height);
}
// Letter places and core colours measured inside the accepted fit.
inline void apply_finished_ink(Word& word, const gpu::OrientedFit& fit) noexcept {
    if (!word.geometry_valid || !word.ink_fitted) return;
    if (!word.from_curve && fit.letters.count == word.text.size()) word.letters = fit.letters;
    if (!fit.coreRgb) return;
    word.seeded_core = true;
    for (int ch = 0; ch < 3; ++ch) {
        const int shift = (2 - ch) * 8;
        word.colors.foreground[ch] = (fit.coreRgb >> shift) & 255;
        if (fit.rimRgb) word.colors.outline[ch] = (fit.rimRgb >> shift) & 255;
    }
}

// The word's box in whole pixels, as the native export rounds it
// (snapshot_native.hpp): left, top, right, bottom. Empty off the screen.
inline std::optional<std::array<float, 4>> exported_box(const Word& word, int width, int height) {
    const auto geometry = bounded_reading_geometry(word.quad, width, height);
    if (!geometry) return {};
    const auto box = bounds(geometry->quad.data());
    const auto whole = [](float v) { return static_cast<float>(std::ceil(double(v) - .5)); };
    return std::array<float, 4>{whole(box.left), whole(box.top), whole(box.right), whole(box.bottom)};
}
// Round 9: anti-aliasing and an outline can reach past a tight box, and a
// detector box that was not fitted to the ink can cut a letter; the cover's
// rectangle is the box plus a tenth of its height (2 to 6 pixels; a fifth plus
// 2, at most 16, when not fitted) and the outline width, inside the image.
struct CoverPlan {
    int x{}, y{}, width{}, height{}, cell{};
    int inner_x{}, inner_y{}, inner_width{}, inner_height{};
    [[nodiscard]] int cells() const noexcept { return ((width + cell - 1) / cell) * ((height + cell - 1) / cell); }
    [[nodiscard]] std::size_t area() const noexcept { return static_cast<std::size_t>(width) * height; }
    [[nodiscard]] std::size_t record_bytes() const noexcept {
        return InkCover::header_bytes + static_cast<std::size_t>((width + 7) / 8) * height + static_cast<std::size_t>(cells()) * 3;
    }
};
inline std::optional<CoverPlan> plan_cover(const Word& word, const std::array<float, 4>& box, int width, int height, bool padded = true) noexcept {
    const int bx = static_cast<int>(box[0]), by = static_cast<int>(box[1]);
    const int bw = static_cast<int>(box[2]) - bx, bh = static_cast<int>(box[3]) - by;
    if (word.colors.valid != 1 || bw < 2 || bh < 2) return {};
    const int outline = word.colors.has_outline == 1 ? std::clamp(word.colors.outline_width, 0, 4) : 0;
    const bool fitted = word.ink_fitted && word.geometry_valid;
    const int pad = !padded ? 0 : (fitted ? std::clamp(bh / 10 + 1, 2, 6) : std::clamp(bh / 5 + 2, 3, 16)) + outline;
    CoverPlan plan;
    plan.x = std::max(0, bx - pad);
    plan.y = std::max(0, by - pad);
    plan.width = std::min(width, bx + bw + pad) - plan.x;
    plan.height = std::min(height, by + bh + pad) - plan.y;
    if (plan.width < bw || plan.height < bh || plan.width > static_cast<int>(InkCover::maximum_side) ||
        plan.height > static_cast<int>(InkCover::maximum_side) || plan.area() > InkCover::maximum_area) return {};
    plan.cell = std::clamp((bh + 2) / 4, 3, 12);
    while (plan.cells() > static_cast<int>(InkCover::maximum_cells)) ++plan.cell;
    if (plan.cell > static_cast<int>(InkCover::maximum_cell)) return {};
    plan.inner_x = bx - plan.x;
    plan.inner_y = by - plan.y;
    plan.inner_width = bw;
    plan.inner_height = bh;
    return plan;
}
// Bounds of one page's covers.
struct CoverBudget {
    std::size_t count{}, state{}, output{};
    [[nodiscard]] bool take(const CoverPlan& plan) noexcept {
        if (count >= maximum_ink_masks || state + plan.area() > ink_mask_state_bytes ||
            output + plan.record_bytes() > ink_mask_output_bytes) return false;
        ++count;
        state += plan.area();
        output += (plan.record_bytes() + 3) & ~std::size_t{3};
        return true;
    }
};
inline InkCover cover_frame(const CoverPlan& plan) noexcept {
    InkCover cover;
    cover.width = static_cast<std::uint16_t>(plan.width);
    cover.height = static_cast<std::uint16_t>(plan.height);
    cover.cell = static_cast<std::uint8_t>(plan.cell);
    cover.dx = static_cast<std::int16_t>(-plan.inner_x);
    cover.dy = static_cast<std::int16_t>(-plan.inner_y);
    cover.box_width = static_cast<std::uint16_t>(plan.inner_width);
    cover.box_height = static_cast<std::uint16_t>(plan.inner_height);
    return cover;
}
// Flat paper (decision 0026) or a background grid without visible steps
// travels as one colour. Returns whether it does.
inline bool flatten_cover(InkCover& cover, const Word& word) {
    std::array<int, 3> low{255, 255, 255}, high{}, sum{};
    for (std::size_t k = 0; k < cover.grid.size(); k += 3)
        for (int c = 0; c < 3; ++c) {
            low[c] = std::min<int>(low[c], cover.grid[k + c]);
            high[c] = std::max<int>(high[c], cover.grid[k + c]);
            sum[c] += cover.grid[k + c];
        }
    const bool flat = word.paper_spread <= flat_paper_limit;
    if (!flat && (high[0] - low[0] > 4 || high[1] - low[1] > 4 || high[2] - low[2] > 4)) return false;
    const auto cells = static_cast<int>(cover.grid.size() / 3);
    std::array<std::uint8_t, 3> one{};
    for (int c = 0; c < 3; ++c) one[c] = static_cast<std::uint8_t>(flat ? word.colors.background[c] : (sum[c] + cells / 2) / cells);
    cover.cell = 0;
    cover.grid.assign(one.begin(), one.end());
    return true;
}
}
