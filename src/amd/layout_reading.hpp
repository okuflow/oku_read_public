#pragma once

#include <okuread/prototype/ocr_types.hpp>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>

namespace okuread::amd::layout {

// The two models see the same complete crop. A matching second reading
// may resolve a borderline mean, never a weak cut, clipped label, blank,
// unverified word or disagreement (including a missing space).
struct Reading {
    using Token = prototype::gpu::Token;
    using Quad = prototype::gpu::Quad;

    // Give a short page up to eight independent checks. Bound the cost
    // on dense pages, where wholesale retries suggest a poor proposal.
    static constexpr std::size_t retry_limit(std::size_t labels) {
        return std::max({std::size_t{2}, labels/8, std::min(std::size_t{8}, labels/2)});
    }

    // A sparse page proposes too few regions for the shared native-scale
    // policy. Medium can still read it at its own scale first. The trial
    // checks every label that Tiny saw, rereads the misses close up and
    // falls back to double scale. Require one region it can judge, using
    // the same limits as NativeTrial, so an empty check is never a pass.
    [[nodiscard]] static bool native_first(std::span<const prototype::gpu::Region> components) {
        return std::ranges::any_of(components, [](const auto& r) {
            return r.height <= 64 && (r.width >= 5 ? r.height >= 4 : r.width >= 2 && r.height >= 6);
        });
    }

    [[nodiscard]] static bool eligible(const Quad& view, std::span<const Token> tokens, int steps) {
        if (!prototype::gpu::WholeWindow(view) || view.ribbon.valid || view.ribbon.unsupported ||
            view.validWidth <= 0 || steps <= 0 || tokens.size() < 2 || tokens.size() >= static_cast<std::size_t>(steps))
            return false;
        const auto count = static_cast<float>(tokens.size());
        if (count*48.f/static_cast<float>(view.validWidth) < .12f) return false;
        float mean = 0.f;
        for (const auto& token : tokens) {
            if (!(token.confidence >= .5f && token.confidence <= 1.f)) return false;
            mean += token.confidence/count;
        }
        return mean >= .93f;
    }

    [[nodiscard]] static bool same_labels(std::span<const Token> first, std::span<const Token> second) {
        return !first.empty() && std::ranges::equal(first,second,{},&Token::id,&Token::id);
    }

    // A compressed crop can end exactly at an eight-column boundary.
    // CTC can place a repeated last letter one step into the padding.
    // Inspect that step only inside this row, with two more steps clear
    // of the next packed label. Preserve the normal word-space veto.
    [[nodiscard]] static bool repeated_tail(const Quad& view, int original_width, std::optional<int> next, int classes,
                                            std::span<const int> ids, std::span<const float> scores,
                                            std::span<const float> spaces) {
        if (!prototype::gpu::WholeWindow(view) || view.ribbon.valid || view.ribbon.unsupported ||
            view.validWidth < 32 || view.validWidth >= original_width || view.validWidth % 8 ||
            original_width > prototype::gpu::pack_width || classes < 3) return false;
        const auto end = static_cast<std::size_t>(view.validWidth / 8);
        if ((next && *next < static_cast<int>(end)+3) || end >= ids.size() || end >= scores.size() ||
            end >= spaces.size() || ids[end] <= 0 || ids[end] >= classes-1 ||
            !(scores[end] >= .97f && scores[end] <= 1.f) || ids[end-1] != 0) return false;
        auto previous = end-2;
        if (!ids[previous]) --previous;
        if (ids[previous] != ids[end]) return false;
        for (auto i=previous+1; i<end; ++i)
            if (!(spaces[i] >= 0.f && spaces[i] < .01f)) return false;
        return true;
    }
};

} // namespace okuread::amd::layout
