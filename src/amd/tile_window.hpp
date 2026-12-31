#pragma once

#include "text_layout.hpp"

#include <algorithm>
#include <limits>

namespace okuread::amd::layout {

// What the page scan saw, one box per block of 128 columns and 32 rows.
struct Marks {
    std::vector<Bounds> edges;   // every edge: no drawing or letter lies outside
    std::vector<Bounds> strokes; // edges as in text
};

// A stroke has an opposite edge nearby. Sides of panels, bars and dividers
// have none, and a lone thin line is seldom a letter.
[[nodiscard]] inline Marks marks(std::span<const Strip> strips, int width, int height) {
    constexpr int narrow = 5, unset = std::numeric_limits<int>::max();
    const auto columns = static_cast<std::size_t>((width+127)/128), rows = static_cast<std::size_t>((height+31)/32);
    Marks found;
    found.edges.assign(columns*rows,{unset,unset,0,0});
    found.strokes = found.edges;
    for (const auto& s : strips) {
        const Bounds b{static_cast<int>(s.x&0xffffu),static_cast<int>(s.y&0xffffu),
                       static_cast<int>(s.x>>16),static_cast<int>(s.y>>16)};
        const auto at = static_cast<std::size_t>(b.top/32)*columns + static_cast<std::size_t>(b.left/128);
        const auto add = [&](Bounds& block) {
            // The step at one column is between it and the column before.
            block = {std::min(block.left,std::max(0,b.left-1)),std::min(block.top,b.top),
                     std::max(block.right,b.right+1),std::max(block.bottom,b.bottom)};
        };
        add(found.edges.at(at));
        if (s.axis != unmatched_axis && b.width() >= narrow) add(found.strokes.at(at));
    }
    for (auto* blocks : {&found.edges,&found.strokes})
        std::erase_if(*blocks,[](const Bounds& b) { return b.right == 0; });
    return found;
}

// The part of one axis of a detector tile that its tensor covers.
struct Span { int start{}, valid{}, padded{}; };

// Several blocks of the Medium detector weigh their channels by a mean over
// the whole map. The network adds the cells that a tile left out back to
// those means. It copies cells this far inside the tensor: past the effect
// of its padded side, and still in the margin without text.
inline constexpr int blank_margin = 64;
inline constexpr unsigned blank_inset = 48;

// A tile can end between two labels, well inside its tensor. Keep some white
// there: a text box may reach a little past that end, but not past the tensor.
inline constexpr int end_room = 16;

// Leave out the margins of a tile where no text can be. HIP runs any tensor
// size, so a smaller one costs nothing to set up. first and last bound the
// content in source pixels of the whole page. Keep a margin around it, and
// move the start by whole detector cells only: text then falls on the same
// feature grid as in the full tile. The rest of the tensor stays real
// pixels where the tile has them, and white beyond.
[[nodiscard]] inline Span trim(int origin, int valid, int padded, int first, int last, int scale, int divisor) {
    constexpr int cell = 32, least = 64;
    const int begin = std::clamp(first*scale/divisor-origin-blank_margin,0,valid)/cell*cell;
    const int end = std::clamp((last*scale+divisor-1)/divisor-origin+blank_margin,0,valid);
    const int room = end == valid ? end_room : 0;
    const int size = std::min(padded-begin,std::max(least,(end-begin+room+cell-1)/cell*cell));
    return {begin,std::min(valid-begin,size),size};
}

// The whole axis, without most of the white filler of a tensor of fixed size.
[[nodiscard]] inline Span whole(int valid, int padded) {
    return {0,valid,std::min(padded,(valid+end_room+31)/32*32)};
}

// Even a clean cut can move a borderline reading. Make it only if it saves
// time that shows on a page: a quarter of the largest tile.
[[nodiscard]] inline bool worthwhile(Span x, Span y, Span full_x, Span full_y) {
    return full_x.padded*full_y.padded - x.padded*y.padded >= 960*960/4;
}

} // namespace okuread::amd::layout
