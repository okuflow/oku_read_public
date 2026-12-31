#pragma once

#include "text_layout.hpp"

#include <okuread/prototype/ocr_types.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace okuread::amd::layout {

// On small type the initial capital dotted I can look like a lowercase i.
// Request the dotted-I check only when the page already distinguishes
// dotted and dotless forms. Every result comes from a model reading.
struct InitialCase {
    using Token = prototype::gpu::Token;
    using Quad = prototype::gpu::Quad;
    static constexpr std::string_view capital = "\xc4\xb0", dotless = "\xc4\xb1";
    static constexpr std::size_t limit = 16;

    const std::vector<std::string>& dictionary;
    bool distinct{};

    void observe(std::span<const Token> tokens) {
        if (distinct) return;
        for (const auto& token : tokens) {
            const auto& ch = dictionary.at(token.id);
            if (ch == capital || ch == dotless) { distinct = true; break; }
        }
    }

    [[nodiscard]] std::optional<Quad> sample(std::span<const Token> tokens, Quad q, int height) const {
        if (!distinct || tokens.size()<2 || dictionary.at(tokens.front().id)!="i" ||
            dictionary.at(tokens[1].id)==" ") return {};
        return inset_view(q,height,.13f);
    }

    [[nodiscard]] static std::optional<Quad> inset_view(Quad q, int height, float fraction) {
        if (!prototype::gpu::WholeWindow(q) ||
            q.ribbon.valid || q.ribbon.unsupported || q.xy[1]<=0 || q.xy[5]>=static_cast<float>(height) ||
            q.xy[1]!=q.xy[3] || q.xy[5]!=q.xy[7] || q.xy[0]!=q.xy[6] || q.xy[2]!=q.xy[4] ||
            q.xy[1]>=q.xy[5] || q.xy[0]>=q.xy[2]) return {};
        // Keep a margin around all the ink in the alternate sample.
        if (!(fraction>0 && fraction*(1.f+2*vertical_padding)<vertical_padding)) return {};
        const float inset = fraction*(q.xy[5]-q.xy[1]);
        q.xy[1] += inset; q.xy[3] += inset;
        q.xy[5] -= inset; q.xy[7] -= inset;
        const float width = std::ceil(48.f*(q.xy[2]-q.xy[0])/(q.xy[5]-q.xy[1]));
        if (!(inset>0 && width>=1 && width<=prototype::gpu::pack_width)) return {};
        q.validWidth = static_cast<int>(width);
        return q;
    }

    // Only adopt the complete alternate reading, with every other token
    // (including word separators) confirmed independently.
    [[nodiscard]] bool confirms(std::span<const Token> before, std::span<const Token> after) const {
        return distinct && before.size()>=2 && before.size()==after.size() &&
               dictionary.at(before.front().id)=="i" && dictionary.at(after.front().id)==capital &&
               std::equal(before.begin()+1,before.end(),after.begin()+1,
                          [](const Token& a, const Token& b) { return a.id==b.id; });
    }

    // A run of four blank steps can conceal a narrow leading letter. A
    // low-confidence multibyte initial can also have lost its case. Use
    // two unshared Medium rows at the original width and a small inset.
    [[nodiscard]] std::optional<Quad> leading(std::span<const Token> text, Quad q, int height) const {
        if (text.size()<3 || q.validWidth<1 || q.validWidth>prototype::gpu::pack_width ||
            (text.front().first<blank_steps && !uncertain_case(text.front()))) return {};
        return inset_view(q,height,.07f);
    }

    struct Reading {
        std::span<const Token> tokens;
        int width;
    };

    template<class SameLetter, class Alphanumeric>
    [[nodiscard]] bool consensus(Reading original, Reading regular, Reading inset,
                                 SameLetter same_letter, Alphanumeric alphanumeric) const {
        const auto text = original.tokens, full = regular.tokens, tight = inset.tokens;
        const auto same_id = [](const Token& a, const Token& b) { return a.id==b.id; };
        if (text.size()<3 || full.empty() || !std::equal(full.begin(),full.end(),tight.begin(),tight.end(),same_id))
            return false;
        const auto& previous = text.front();
        const auto& next = full.front();
        if (previous.id==next.id || !next.id || dictionary.at(next.id)==" ") return false;
        const float lower = std::min(next.confidence,tight.front().confidence);
        if (full.size()==text.size()+1) {
            // A nearby decoration can look like another token. Require a
            // letter or digit inside the old blank interval in both views.
            // CTC indices are inclusive, with one step per eight columns.
            const auto precedes = [&](Reading reading) {
                const auto& symbol = reading.tokens.front();
                return reading.width>0 && reading.width<=prototype::gpu::pack_width &&
                       symbol.first>=0 && symbol.last>=symbol.first && symbol.last<prototype::gpu::pack_width/8 &&
                       (symbol.last+1)*original.width<=previous.first*reading.width;
            };
            return previous.first>=blank_steps && previous.first<prototype::gpu::pack_width/8 &&
                   original.width>0 && original.width<=prototype::gpu::pack_width && lower>=.97f &&
                   precedes(regular) && precedes(inset) && alphanumeric(dictionary.at(next.id)) &&
                   std::equal(text.begin(),text.end(),full.begin()+1,same_id);
        }
        return full.size()==text.size() && uncertain_case(previous) &&
               lower>=.80f && lower>previous.confidence &&
               std::max(next.confidence,tight.front().confidence)>=.90f &&
               std::equal(text.begin()+1,text.end(),full.begin()+1,same_id) &&
               same_letter(dictionary.at(previous.id),dictionary.at(next.id));
    }

private:
    static constexpr int blank_steps = 4;
    [[nodiscard]] bool uncertain_case(const Token& initial) const {
        if (initial.confidence>=.90f) return false;
        const auto& symbol = dictionary.at(initial.id);
        return symbol.size()>1 && symbol!=capital;
    }
};

} // namespace okuread::amd::layout
