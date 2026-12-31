#pragma once

#include <okuread/prototype/ocr_types.hpp>

#include <algorithm>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace okuread::gpu_ocr {

// The shared decoder adds a space between two characters that the model read
// without one, as soon as the space scores one percent. Most of those are
// wrong: they split letter-spaced words and code, and 8-bit weights add
// more. Each also makes its line look doubtful and costs a second reading.
// Keep an added space only where the page or the text itself supports it.
struct WordSpaces {
    using Token = prototype::gpu::Token;
    enum class Kind : unsigned char { other, letter, capital, digit };

    const std::vector<std::string>& dictionary; // the last class is the space
    Kind (*kind)(std::string_view);

    // winners holds the best class of every step, zero for none. Returns true
    // if the reading remains in doubt because a dropped space scored well.
    [[nodiscard]] bool filter(std::vector<Token>& tokens, std::span<const int> winners) const {
        return keep_plausible(tokens,[&](const Token& t) {
            return t.id == space() && winners[static_cast<std::size_t>(t.first)] == 0;
        });
    }

    // The CUDA decoder keeps the winners on the GPU. It negates the class of a
    // space that it added. The ones that stay become ordinary spaces here.
    [[nodiscard]] bool filter(std::vector<Token>& tokens) const {
        return keep_plausible(tokens,[](const Token& t) { return t.id < 0; });
    }

private:
    [[nodiscard]] int space() const noexcept { return static_cast<int>(dictionary.size())-1; }

    template<class Added>
    [[nodiscard]] bool keep_plausible(std::vector<Token>& tokens, Added added) const {
        if (std::ranges::none_of(tokens,added)) return false;
        std::vector<int> gaps; // blank steps between neighbors
        for (const Token* left = nullptr; const auto& t : tokens) {
            if (added(t)) continue;
            if (left && left->id != space() && t.id != space()) gaps.push_back(t.first-left->last-1);
            left = &t;
        }
        std::ranges::sort(gaps);
        bool doubt = false;
        std::size_t kept = 0;
        for (std::size_t i=0; i<tokens.size(); ++i) {
            // An added space always stands between two other characters.
            if (added(tokens[i]) && !plausible(tokens[kept-1],tokens[i],tokens[i+1],gaps)) {
                doubt |= tokens[i].confidence >= .2f;
                continue;
            }
            tokens[kept] = tokens[i];
            tokens[kept].id = std::abs(tokens[kept].id);
            ++kept;
        }
        tokens.resize(kept);
        return doubt;
    }

    [[nodiscard]] bool plausible(const Token& left, const Token& t, const Token& right, std::span<const int> gaps) const {
        const auto &before = dictionary[static_cast<std::size_t>(left.id)], &after = dictionary[static_cast<std::size_t>(right.id)];
        const auto a = kind(before), b = kind(after);
        if (a == Kind::other) return false; // white after a comma or a quote is part of it
        // Two words meet here more often than one: "page 7", "4 mm", "Noir G6".
        if (b != Kind::other && (a == Kind::digit) != (b == Kind::digit)) return true;
        if (a == Kind::letter && b == Kind::capital) return true;
        // Otherwise the gap itself has to be wider.
        constexpr float score = .1f;
        constexpr int wider = 2;
        const int gap = right.first-left.last-1;
        return t.confidence >= score && gaps.size() > 1 &&
               2*(gap-width(before)-width(after)-wider) >= twice_usual(gaps,gap);
    }

    // Twice the median of all other gaps. In a line as short as "I AM" the
    // gap in question would otherwise raise it.
    [[nodiscard]] static int twice_usual(std::span<const int> gaps, int gap) {
        const auto skipped = static_cast<std::size_t>(std::ranges::lower_bound(gaps,gap)-gaps.begin());
        const auto other = [&](std::size_t i) { return gaps[i+(i >= skipped)]; };
        const auto n = gaps.size()-1;
        return other((n-1)/2)+other(n/2);
    }

    // The model places a character at its center. The blank steps beside a
    // narrow one are fewer than usual, and beside a wide one more.
    [[nodiscard]] static int width(std::string_view s) {
        for (const std::string_view narrow : {"i","\xc4\xb1","\xc4\xb0","I","l","j","t","f","r"}) if (s == narrow) return -1;
        for (const std::string_view wide : {"m","w","M","W"}) if (s == wide) return 1;
        return 0;
    }
};

} // namespace okuread::gpu_ocr
