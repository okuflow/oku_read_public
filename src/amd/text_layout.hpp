#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace okuread::amd::layout {

// A proposal is usable only when two independent whole-screen measurements
// agree. A decline returns to the ordinary detector at the requested scale.
enum class Route { standard, complex, disagreement, uncertain, accepted };
constexpr const char* route_name(Route value) noexcept {
    switch (value) {
    case Route::standard: return "standard";
    case Route::complex: return "complex";
    case Route::disagreement: return "disagreement";
    case Route::uncertain: return "uncertain";
    case Route::accepted: return "accepted";
    }
    return "unknown";
}

// Wire formats shared with the scan and evidence shaders. One horizontal strip
// describes the extent of edges in up to four rows. The axis packs
// three signed directions (biased by 63) and the four occupied row
// bits in the high byte, or a tag for edges without a nearby opposite.
// Absolute colors stay on the device.
struct ScanCounts {
    std::uint32_t runs, edges, strong, paired;
};
struct Strip {
    std::uint32_t x, y, axis, contrast;
};
inline constexpr std::uint32_t unmatched_axis = 0x80000000u;
inline constexpr std::size_t max_runs = 32'768;
inline constexpr std::size_t max_lines = 512;
inline constexpr unsigned max_tiles = 16;
inline constexpr int max_height = 192;
inline constexpr float vertical_padding = .24f; // fraction of ink height on each side
// A centroid uses an offset from the outer edge, including both margins
// and the padding on both sides of the ink. Bound even a full set of maps.
inline constexpr int max_padding = max_height*15/100;
inline constexpr int max_offset = max_height + 2*(max_padding+16);
static_assert(960ULL*960*max_tiles*max_offset < (1ULL<<32));
static_assert(max_padding <= 32);
struct Bounds {
    int left, top, right, bottom;
    [[nodiscard]] int width() const noexcept { return right-left; }
    [[nodiscard]] int height() const noexcept { return bottom-top; }
};
struct Line {
    Bounds ink;
    float left, top, right, bottom;
};
struct Proposal {
    std::vector<Line> lines;
    int divisor{1};
};

// The first record carries the invalid-probability and uncovered-pixel
// counts. Subsequent records contain compact summaries of the HIP detector
// map inside each proposed line. Float maxima are ordered as positive bits.
struct Evidence {
    std::uint32_t count, peak, occupied, left_count, left_sum, right_count, right_sum, reserved;
};
static_assert(sizeof(ScanCounts) == 16 && sizeof(Strip) == 16);
static_assert(sizeof(Bounds) == 16 && sizeof(Evidence) == 32);

// A proposal with a gap in a thick stroke or two adjacent panel edges
// requires additional evidence at the original resolution. A verifier
// returns only a verdict. No colors or pixels leave the GPU.
struct Stroke {
    Bounds ink, background;
};
inline constexpr std::size_t max_strokes = 8, max_gutters = 16;
using Verify = std::function<bool(std::span<const Stroke>, std::span<const Bounds>)>;

[[nodiscard]] Proposal propose(int width, int height, ScanCounts counts, std::span<const Strip> runs,
                               const Verify& verify = {});
[[nodiscard]] bool confirmed(const Proposal& proposal, std::span<const Evidence> votes);

// Shorten only the horizontal sampling grid of long, well-resolved labels.
// Neither the source rectangle nor the height of the model input changes.
[[nodiscard]] constexpr int sampling_width(int columns, float pixel_height, std::size_t labels) noexcept {
    if (labels < 8 || !(pixel_height >= 32.f) || columns < 224 || columns > 1024) return columns;
    return (columns*82+50)/100;
}

} // namespace okuread::amd::layout
