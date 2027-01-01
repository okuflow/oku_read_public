#include "appearance.hpp"
#include "candidate_merge.hpp"
#include "recognition_words.hpp"
#include <okuread/prototype/text_style.hpp>
#include <bit>
#include <deque>

namespace okuread::gpu_ocr {
namespace {
using prototype::Word;
using Fit = prototype::gpu::OrientedFit;
using Palette = prototype::gpu::Colors;
using Box = std::array<float, 8>;

static_assert(sizeof(Palette) == sizeof(word::Colors));
Palette palette_of(const word::Colors& c) { return std::bit_cast<Palette>(c); }
word::Colors record_of(const Palette& c) { return std::bit_cast<word::Colors>(c); }

// The kernels work with 32-bit floats. Their last cell ends at the rounded
// frame size, so limit it to the exact one.
Fit fit_of(const word::InkFit& ink, const Box& search) {
    const auto side = [&](int k) { return std::hypot(search[k] - double(search[0]), search[k + 1] - double(search[1])); };
    Fit fit;
    fit.u0 = ink.u0;
    fit.u1 = std::min(double(ink.u1), side(2));
    fit.v0 = ink.v0;
    fit.v1 = std::min(double(ink.v1), side(6));
    fit.fitted = ink.fitted;
    fit.propagationComplete = ink.complete;
    if (ink.reason < 0 || ink.reason >= static_cast<int>(prototype::gpu::oriented_fit_reason_count))
        throw std::runtime_error("Source color/geometry metadata is invalid.");
    fit.reason = static_cast<prototype::gpu::OrientedFitReason>(ink.reason);
    fit.inkArea = ink.area;
    fit.inkEdges = ink.edges;
    fit.sampleStep = ink.step;
    fit.coreRgb = ink.core_rgb;
    fit.rimRgb = ink.rim_rgb;
    fit.letters.count = std::min(ink.letter_count, LetterBands::capacity);
    for (unsigned k = 0; k < fit.letters.count; ++k) {
        const auto band = ink.letters[k];
        fit.letters.values[k] = {static_cast<std::uint8_t>(band), static_cast<std::uint8_t>(band >> 8),
                                 static_cast<std::uint8_t>(band >> 16), static_cast<std::uint8_t>(band >> 24)};
    }
    return fit;
}
void check_palette(const Palette& c) {
    const auto channels = [](const int* rgb) { return std::all_of(rgb, rgb + 3, [](int v) { return v >= 0 && v <= 255; }); };
    if (c.valid < 0 || c.valid > 1 || c.has_outline < 0 || c.has_outline > 1 || c.outline_width < 0 || c.outline_width > 4 ||
        !channels(c.foreground) || !channels(c.background) || !channels(c.outline))
        throw std::runtime_error("Source color metadata is outside its range.");
}

class Stage {
public:
    Stage(const WordKernels& kernels, const AppearanceInput& input, std::vector<Word>& words)
        : kernels_(kernels), input_(input), words_(words), chosen_(words.size()), recovered_(words.size()), needs_palette_(words.size()) {}

    void run() {
        fit();
        confirm_line_palettes();
        retry_outlined_display();
        place();
        cover();
        approximate();
        finish();
    }

private:
    // The search and the record of a word's fit.
    struct Chosen {
        std::size_t search{};
        int index{};
        Fit fit;
    };
    struct Variant { Box search{}; int flags{}; };

    void checkpoint() const { if (input_.checkpoint) input_.checkpoint(); }
    WordKernels::Search& open_search() { return searches_.emplace_back(); }
    void choose(std::size_t i, int index, const Fit& fit) {
        chosen_[i] = {searches_.size() - 1, index, fit};
        recovered_[i] = true;
    }

    // Search each word once. Most words fit on the first attempt.
    // Allocate retry planes only for the words that still need them.
    void fit() {
        const auto n = words_.size();
        std::vector<word::ColorRequest> color_requests;
        auto& search = open_search();
        search.requests.reserve(n);
        flags_.reserve(n);
        std::vector<std::size_t> retries;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& word = words_[i];
            flags_.push_back(prototype::ink_search_flags(word));
            color_requests.push_back(word_color_request(word.search_quad));
            search.requests.push_back(word_fit_request(word.search_quad, word.quad, static_cast<int>(i), flags_[i]));
            if (prototype::unwarped_ink_retry_word(word)) retries.push_back(i);
        }
        std::vector<word::Colors> measured;
        kernels_.fit(input_.screen, color_requests, measured, search);
        checkpoint();
        for (const auto& c : measured) {
            colors_.push_back(palette_of(c));
            check_palette(colors_.back());
        }
        for (std::size_t i = 0; i < n; ++i) chosen_[i] = {0, static_cast<int>(i), fit_of(search.fits[i], words_[i].search_quad)};

        // A complete fit may be refused by unrelated crop-edge scene color.
        // Retry only that diagnosed condition.
        const auto waits = [&](std::size_t i) {
            const auto& fit = chosen_[i].fit;
            return fit.reason == prototype::gpu::OrientedFitReason::UnanchoredInk && fit.propagationComplete && !fit.fitted &&
                   prototype::unwarped_ink_retry_authority(words_[i], colors_[i]);
        };
        std::erase_if(retries, [&](std::size_t i) { return !waits(i); });
        for (const int flags : {prototype::foreground_retry_fit, prototype::peripheral_retry_fit}) {
            if (retries.empty()) return;
            auto& next = open_search();
            for (const auto i : retries)
                next.requests.push_back(word_fit_request(words_[i].search_quad, words_[i].quad, static_cast<int>(i), flags_[i] | flags));
            kernels_.fit(input_.screen, {}, measured, next);
            checkpoint();
            std::vector<std::size_t> rest;
            for (std::size_t j = 0; j < retries.size(); ++j) {
                const auto i = retries[j];
                const auto fit = fit_of(next.fits[j], words_[i].search_quad);
                if (prototype::complete_ink_fit(fit)) choose(i, static_cast<int>(j), fit);
                else if (prototype::can_retry_peripheral_ink(words_[i], colors_[i], chosen_[i].fit, fit)) rest.push_back(i);
            }
            retries = std::move(rest);
        }
    }

    // A word that looks inside out between its neighbours is measured again
    // in the band of its line.
    void confirm_line_palettes() {
        std::vector<Fit> fits;
        for (const auto& c : chosen_) fits.push_back(c.fit);
        const auto windows = prototype::line_palette_windows(words_, colors_, fits);
        if (windows.empty()) return;
        auto& search = open_search();
        std::vector<word::ColorRequest> color_requests;
        std::vector<Box> boxes;
        for (std::size_t j = 0; j < windows.size(); ++j) {
            const auto i = windows[j].index;
            std::copy(std::begin(windows[j].quad.xy), std::end(windows[j].quad.xy), boxes.emplace_back().begin());
            color_requests.push_back(word_color_request(boxes[j]));
            search.requests.push_back(word_fit_request(boxes[j], words_[i].quad, static_cast<int>(j),
                                                       flags_[i] | prototype::foreground_retry_fit));
        }
        std::vector<word::Colors> measured;
        kernels_.fit(input_.screen, color_requests, measured, search);
        checkpoint();
        for (std::size_t j = 0; j < windows.size(); ++j) {
            const auto i = windows[j].index;
            auto& word = words_[i];
            if (!word.geometry_valid) needs_palette_[i] = true;
            const auto palette = palette_of(measured[j]);
            check_palette(palette);
            if (!prototype::measured_line_palette(palette, windows[j]) || word.reading_fallback) continue;
            auto candidate = word;
            candidate.search_quad = boxes[j];
            const auto fit = fit_of(search.fits[j], boxes[j]);
            if (!prototype::complete_line_palette_fit(candidate, fit, windows[j])) continue;
            word.search_quad = boxes[j];
            colors_[i] = palette;
            choose(i, static_cast<int>(j), fit);
            needs_palette_[i] = false;
        }
    }

    // See prototype::polarity_retry_band.
    void retry_outlined_display() {
        struct Retry { std::size_t word; Box search; double band; bool expanded; };
        std::vector<Retry> retries;
        std::vector<word::Colors> palettes;
        std::vector<word::FitRequest> outlines;
        std::vector<unsigned> words_in_line(input_.lines.size() + 1);
        for (const auto& word : words_) if (word.line < words_in_line.size()) ++words_in_line[word.line];
        WordKernels::Search search;
        const auto add = [&](std::size_t i, const Box& box, double band, int tall, bool expanded) {
            const int index = static_cast<int>(retries.size());
            retries.push_back({i, box, band, expanded});
            palettes.push_back(record_of(prototype::swapped_palette(colors_[i])));
            search.requests.push_back(word_fit_request(box, words_[i].quad, index, flags_[i] | prototype::polarity_retry_fit));
            outlines.push_back(word_outline_request(box, index, tall));
        };
        for (std::size_t i = 0; i < words_.size() && retries.size() < prototype::maximum_ink_masks; ++i) {
            const auto& word = words_[i];
            if (recovered_[i]) continue;
            const auto band = prototype::polarity_retry_band(word, chosen_[i].fit, colors_[i]);
            if (!band) continue;
            const int tall = prototype::polarity_fill_height(chosen_[i].fit);
            add(i, word.search_quad, *band, tall, false);
            if (retries.size() == prototype::maximum_ink_masks || !word.line || word.line >= words_in_line.size() ||
                words_in_line[word.line] != 1 || word.needs_verification) continue;
            if (const auto wide = prototype::outline_edge_search(word, input_.lines[word.line - 1])) add(i, *wide, *band, tall, true);
        }
        if (retries.empty()) return;
        kernels_.fit(input_.screen, {}, palettes, search, outlines);
        checkpoint();
        searches_.push_back(std::move(search));
        for (std::size_t k = 0; k < retries.size(); ++k) {
            const auto& retry = retries[k];
            auto& word = words_[retry.word];
            const auto& ink = searches_.back().fits[k];
            const auto fit = fit_of(ink, retry.search);
            std::optional<double> edge;
            if (retry.expanded) {
                if (!recovered_[retry.word]) continue;
                const auto& q = word.search_quad;
                edge = std::hypot(double(q[2]) - q[0], double(q[3]) - q[1]);
            }
            if (!prototype::adopt_polarity_fit(word, chosen_[retry.word].fit, fit, ink.fills, retry.band, edge)) continue;
            word.search_quad = retry.search;
            colors_[retry.word] = palette_of(palettes[k]);
            choose(retry.word, static_cast<int>(k), fit);
        }
    }

    void place() {
        for (std::size_t i = 0; i < words_.size(); ++i) {
            auto& word = words_[i];
            const auto& fit = chosen_[i].fit;
            word.colors = colors_[i];
            word.fit_reason = static_cast<std::uint8_t>(fit.reason);
            prototype::apply_ink_fit(word, fit);
            prototype::qualify_drawn_geometry(word, fit, needs_palette_[i], input_.screen.width, input_.screen.height);
        }
    }

    void cover() {
        const int width = input_.screen.width, height = input_.screen.height;
        std::vector<word::Colors> palettes(words_.size());
        std::vector<word::RingRequest> rings;
        std::vector<std::vector<std::size_t>> by_search(searches_.size());
        for (std::size_t i = 0; i < words_.size(); ++i)
            if (chosen_[i].fit.fitted) by_search[chosen_[i].search].push_back(i);
        std::vector<WordKernels::Selection> selections(searches_.size());
        std::vector<std::vector<std::size_t>> covered(searches_.size());
        std::vector<prototype::CoverPlan> plans(words_.size());
        prototype::CoverBudget budget;
        for (std::size_t i = 0; i < words_.size(); ++i) {
            const auto& word = words_[i];
            const auto& chosen = chosen_[i];
            palettes[i] = record_of(colors_[i]);
            const auto box = prototype::exported_box(word, width, height);
            if (!box) { palettes[i].valid = 0; continue; }
            const auto& b = *box;
            rings.push_back({static_cast<int>(i), static_cast<int>(b[0]), static_cast<int>(b[1]), static_cast<int>(b[2]), static_cast<int>(b[3])});
            const auto plan = colors_[i].valid == 1 ? prototype::plan_cover(word, b, width, height) : std::nullopt;
            if (!plan || !budget.take(*plan)) continue;
            plans[i] = *plan;
            const auto& request = searches_[chosen.search].requests[chosen.index];
            word::CoverRequest cover{};
            cover.projection = word_projection(word.search_quad);
            cover.colors = static_cast<int>(i);
            cover.step = request.step;
            cover.columns = request.columns;
            cover.rows = request.rows;
            cover.planes = chosen.fit.fitted ? request.planes : -1;
            cover.x = plan->x;
            cover.y = plan->y;
            cover.width = plan->width;
            cover.height = plan->height;
            cover.cell = plan->cell;
            cover.box_x = plan->inner_x;
            cover.box_y = plan->inner_y;
            cover.box_width = plan->inner_width;
            cover.box_height = plan->inner_height;
            cover.flat_limit = static_cast<int>(prototype::flat_paper_limit);
            selections[chosen.search].covers.push_back(cover);
            covered[chosen.search].push_back(i);
        }
        for (std::size_t s = 0; s < searches_.size(); ++s) {
            selections[s].search = &searches_[s];
            std::ranges::sort(by_search[s], {}, [&](std::size_t i) { return chosen_[i].index; });
            for (const auto i : by_search[s]) {
                auto request = searches_[s].requests[chosen_[i].index];
                request.colors = static_cast<int>(i);
                request.recolor = words_[i].geometry_valid && words_[i].ink_fitted;
                selections[s].requests.push_back(request);
                selections[s].fits.push_back(searches_[s].fits[chosen_[i].index]);
            }
        }
        const auto records = kernels_.cover(input_.screen, palettes, selections, rings);
        checkpoint();
        for (std::size_t s = 0; s < searches_.size(); ++s)
            for (std::size_t k = 0; k < by_search[s].size(); ++k) {
                const auto i = by_search[s][k];
                chosen_[i].fit = fit_of(selections[s].fits[k], words_[i].search_quad);
                prototype::apply_finished_ink(words_[i], chosen_[i].fit);
            }
        for (std::size_t i = 0; i < words_.size(); ++i) words_[i].paper_spread = prototype::paper_spread_unknown;
        for (const auto& ring : rings) {
            const int spread = palettes[ring.colors].valid;
            if (spread < 0 || spread > 255) throw std::runtime_error("Paper metadata is outside its range.");
            words_[ring.colors].paper_spread = static_cast<std::uint8_t>(spread);
        }
        read_covers(records, selections, covered, plans, palettes);
    }

    void read_covers(const WordKernels::Covers& records, std::span<const WordKernels::Selection> selections,
                     const std::vector<std::vector<std::size_t>>& covered, std::span<const prototype::CoverPlan> plans,
                     std::span<const word::Colors> palettes) {
        struct Filled { std::size_t word; InkCover cover; std::uint32_t pixels; int first; };
        std::vector<Filled> filled;
        std::vector<word::CoverRequest> fills;
        std::size_t pixels = 0, at = 0;
        for (std::size_t s = 0; s < selections.size(); ++s)
            for (std::size_t k = 0; k < covered[s].size(); ++k, at += 4) {
                const auto* head = &records.results[at];
                if (head[0] < InkCover::grown || head[0] > InkCover::thinned || !head[3]) continue;
                const auto i = covered[s][k];
                auto request = selections[s].covers[k];
                auto cover = prototype::cover_frame(plans[i]);
                cover.kind = static_cast<std::uint8_t>(head[0]);
                cover.paper_insets = static_cast<std::uint8_t>(head[1]);
                const auto* from = &records.results[request.result];
                const auto entries = (cover.width + 31U) / 32;
                cover.bits.reserve(static_cast<std::size_t>(cover.stride()) * cover.height);
                for (unsigned y = 0; y < cover.height; ++y, from += entries)
                    for (unsigned b = 0; b < cover.stride(); ++b) cover.bits.push_back(static_cast<std::uint8_t>(from[b / 4] >> (8 * (b % 4))));
                append_colors(cover.grid, {from, static_cast<std::size_t>(plans[i].cells())});
                if (cover.masked_pixels() != head[3]) throw std::runtime_error("Ink mask metadata is invalid.");
                // A fill color per pixel on textured paper, while the buffer
                // lasts. A word past it keeps the grid.
                if (!prototype::flatten_cover(cover, words_[i]) && head[2] == 1 &&
                    3 * (pixels + head[3]) <= prototype::ink_fill_packed_bytes) {
                    request.fill = static_cast<int>(pixels);
                    fills.push_back(request);
                    filled.push_back({i, std::move(cover), head[3], request.fill});
                    pixels += head[3];
                } else {
                    attach(i, std::move(cover));
                }
            }
        if (fills.empty()) return;
        const auto colors = kernels_.fill(input_.screen, palettes, records, fills, pixels);
        checkpoint();
        for (auto& [i, cover, count, first] : filled) {
            append_colors(cover.fill, std::span(colors).subspan(static_cast<std::size_t>(first), count));
            attach(i, std::move(cover));
        }
    }
    static void append_colors(std::vector<std::uint8_t>& bytes, std::span<const std::uint32_t> colors) {
        bytes.reserve(3 * colors.size());
        for (const auto rgb : colors)
            for (const int shift : {16, 8, 0}) bytes.push_back(static_cast<std::uint8_t>(rgb >> shift));
    }
    void attach(std::size_t i, InkCover&& cover) {
        cover.validate();
        words_[i].ink_cover = std::make_shared<const InkCover>(std::move(cover));
    }

    // The boxes of words without a fit may shrink now. Their covers stay on
    // the pixels they were measured on.
    void approximate() {
        std::vector<Word*> unfitted;
        for (auto& word : words_) if (!word.ink_fitted) unfitted.push_back(&word);
        if (!input_.unfitted || unfitted.empty()) return;
        std::vector<Box> before;
        for (const auto* word : unfitted) before.push_back(word->quad);
        input_.unfitted(unfitted);
        for (std::size_t k = 0; k < unfitted.size(); ++k) {
            auto& word = *unfitted[k];
            if (word.quad == before[k]) continue;
            // The paper rings belong to the old box. A mask can move
            // relative to the new box, a whole-box fill cannot.
            word.paper_spread = prototype::paper_spread_unknown;
            if (!word.ink_cover) continue;
            const auto box = prototype::exported_box(word, input_.screen.width, input_.screen.height);
            word.quad.swap(before[k]);
            const auto old = prototype::exported_box(word, input_.screen.width, input_.screen.height);
            word.quad.swap(before[k]);
            if (!box || !old) { word.ink_cover = {}; continue; }
            const auto& [left, top, right, bottom] = *box;
            word.ink_cover = rebase_ink_cover(word.ink_cover, static_cast<int>(left - (*old)[0]), static_cast<int>(top - (*old)[1]),
                                              static_cast<int>(right - left), static_cast<int>(bottom - top));
            // The worker wire limits offsets to the original padding.
            // Never let a large adjustment invalidate the entire document.
            if (word.ink_cover && (std::abs(word.ink_cover->dx) > InkCover::maximum_padding ||
                                   std::abs(word.ink_cover->dy) > InkCover::maximum_padding))
                word.ink_cover.reset();
        }
    }

    // One look per line, outline and style run.
    void finish() {
        std::vector<Word> kept;
        std::vector<Fit> fits;
        kept.reserve(words_.size());
        for (std::size_t i = 0; i < words_.size(); ++i) {
            if (prototype::overlaps_privacy(words_[i], input_.masks)) continue;
            kept.push_back(std::move(words_[i]));
            fits.push_back(chosen_[i].fit);
        }
        words_ = std::move(kept);
        const auto recolored = prototype::vote_row_colours<Word>(words_);
        prototype::propagate_line_outlines<Word>(words_);
        std::vector<prototype::StrokeVote> votes(words_.size());
        for (std::size_t i = 0; i < words_.size(); ++i)
            if (words_[i].ink_fitted && std::ranges::find(recolored, i) == recolored.end())
                votes[i] = prototype::measure_word_stroke_vote(words_[i].text, fits[i], words_[i].colors);
        prototype::smooth_line_weights<Word>(words_, votes);
    }

    const WordKernels& kernels_;
    const AppearanceInput& input_;
    std::vector<Word>& words_;
    std::vector<int> flags_;
    std::vector<Palette> colors_;
    std::deque<WordKernels::Search> searches_;
    std::vector<Chosen> chosen_;
    std::vector<char> recovered_, needs_palette_;
};
} // namespace

void measure_appearance(const WordKernels& kernels, const AppearanceInput& input, std::vector<Word>& words) {
    if (!words.empty()) Stage(kernels, input, words).run();
}
} // namespace okuread::gpu_ocr
