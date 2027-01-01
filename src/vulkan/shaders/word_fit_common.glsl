// State shared by the kernels that fit one word: word_cells, word_fit and
// word_edges run in this order on the same request. word_finish measures the
// fits that were chosen.
#include "word_common.glsl"
#include "word_view.glsl"

// Search flags, as in okuread/prototype/ocr_types.hpp.
CONST int STRICT_INK = 8, INK_BAND = 16, PERIPHERAL = 32, NO_DETACHED = 64, TRACKED_LETTERS = 1 << 22, OUTLINE_FILL = 1 << 28;
CONST int INVALID_INPUT = 0, INCOMPLETE = 1, UNANCHORED_INK = 2, TOO_FEW_SAMPLES = 3, AMBIGUOUS_BANDS = 4, SHRINK_GUARD = 5, FITTED = 6;
CONST int MAX_BLOCKS = 8192;
CONST uint NO_BLOCK = 0xffffu;

PRIVATE FitRequest request;
// The dominant band of a retry, once it is known.
PRIVATE bool has_core;
PRIVATE int band_first, band_last;
PRIVATE ivec3 ink, paper, rim;
PRIVATE int ink_luma, paper_luma, threshold, columns, rows, grid, stride, blocks_wide;
PRIVATE bool dark_ink, has_outline, strict_requested, strict_ink, colored_outline, bright_core, in_band, peripheral, outline_fill;
// Offsets in scratch: two bit planes, one entry per 2x2 block, one per row.
PRIVATE int ink_plane, compatible_plane, block_base, row_base, plane_words;

// False when this word cannot be fitted at all.
bool open_request(int index)
{
    request = requests[index];
    view = request.view;
    Colors c = colors[request.colors];
    ink = ivec3(c.foreground[0], c.foreground[1], c.foreground[2]);
    paper = ivec3(c.background[0], c.background[1], c.background[2]);
    rim = ivec3(c.outline[0], c.outline[1], c.outline[2]);
    has_outline = c.has_outline != 0;
    ink_luma = luma(ink);
    paper_luma = luma(paper);
    threshold = (ink_luma + paper_luma) / 2;
    dark_ink = ink_luma < paper_luma;
    bright_core = smallest(ink) >= 224 && ink_luma - paper_luma >= 24;
    colored_outline = c.valid != 0 && has_outline && chroma(ink) >= 60;
    strict_requested = (request.flags & STRICT_INK) != 0;
    strict_ink = strict_requested || bright_core || colored_outline;
    has_core = false;
    in_band = strict_requested && (request.flags & INK_BAND) != 0;
    peripheral = in_band && (request.flags & PERIPHERAL) != 0;
    outline_fill = in_band && (request.flags & OUTLINE_FILL) != 0;
    grid = request.step;
    columns = request.columns;
    rows = request.rows;
    stride = ceil_div(columns, 32);
    blocks_wide = ceil_div(columns, 2);
    plane_words = stride * rows;
    ink_plane = request.scratch;
    compatible_plane = ink_plane + plane_words;
    block_base = compatible_plane + plane_words;
    row_base = block_base + blocks_wide * ceil_div(rows, 2);
    return rows > 0 && c.valid != 0 && (colored_outline || abs(ink_luma - paper_luma) >= 24);
}
uint cell_bit(int plane, int x, int y) { return (scratch[plane + y * stride + (x >> 5)] >> uint(x & 31)) & 1u; }
bool is_ink(int x, int y) { return cell_bit(ink_plane, x, y) != 0u; }
bool is_compatible(int x, int y) { return cell_bit(compatible_plane, x, y) != 0u; }
// What the ink region of this cell touches: the left, right, top and bottom
// edge (1, 2, 4, 8), a cell of the ink's own color (16), the interior (32).
uint region_labels(int x, int y) { return (scratch[block_base + (y >> 1) * blocks_wide + (x >> 1)] >> 24) & 63u; }
bool keeps(uint labels)
{
    uint sides = labels & 15u;
    return ((labels & 16u) != 0u || sides == 0u) && (sides & 3u) != 3u && (sides & 12u) != 12u;
}
bool is_kept(int x, int y) { return is_ink(x, y) && keeps(region_labels(x, y)); }
// Whether a brightness is at least this far from the paper, towards the ink.
bool reaches(int value, int level) { return dark_ink ? value <= level : value >= level; }
uint cell_pixel(int x, int y) { return view_pixel(x * grid, y * grid); }
// The word's ink. A strict search takes only cells of the measured color.
bool ink_at(int x, int y)
{
    if (!is_kept(x, y)) return false;
    if (!strict_ink) return true;
    if (!is_compatible(x, y)) return false;
    if (has_core && (y < band_first || y > band_last)) {
        // A mark beside the dominant band needs a second cell.
        for (int k = 0; k < 9; ++k) {
            int nx = x + k % 3 - 1, ny = y + k / 3 - 1;
            if (k != 4 && nx >= 0 && ny >= 0 && nx < columns && ny < rows && is_compatible(nx, ny)) return true;
        }
        return false;
    }
    return true;
}
