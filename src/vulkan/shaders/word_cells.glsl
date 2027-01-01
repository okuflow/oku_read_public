// Classifies the cells of one word and joins its ink into regions: the first
// part of orientedInk() in cuda/ocr_ink_fit.cu.
#include "word_fit_common.glsl"
#include "word_regions.glsl"

// Ink of a 2x2 block: its left and right cells in the upper and lower row.
uint block_ink(int bx, int by)
{
    int x = 2 * bx, y = 2 * by;
    uint bits = (scratch[ink_plane + y * stride + (x >> 5)] >> uint(x & 31)) & 3u;
    if (y + 1 < rows) bits |= ((scratch[ink_plane + (y + 1) * stride + (x >> 5)] >> uint(x & 31)) & 3u) << 2;
    return bits;
}
uint cell_labels(int x, int y)
{
    return (x == 0 ? 1u : 0u) | (x == columns - 1 ? 2u : 0u) | (y == 0 ? 4u : 0u) | (y == rows - 1 ? 8u : 0u) |
           (is_compatible(x, y) ? 16u : 0u) | (x != 0 && y != 0 && x < columns - 1 && y < rows - 1 ? 32u : 0u);
}
int distance2(ivec3 a, ivec3 b) { ivec3 d = a - b; return d.x * d.x + d.y * d.y + d.z * d.z; }

void classify_cells(int index)
{
    bool usable = open_request(index);
    if (LANE == 0) {
        InkFit empty;
        empty.u0 = 0.0f; empty.u1 = 0.0f; empty.v0 = 0.0f; empty.v1 = 0.0f;
        empty.fitted = 0; empty.complete = 0;
        empty.reason = usable ? INCOMPLETE : INVALID_INPUT;
        empty.left = 0; empty.right = -1; empty.top = 0; empty.bottom = -1;
        empty.core = 0; empty.core_top = 0; empty.core_bottom = -1;
        empty.display = 0; empty.fills = 0; empty.area = 0; empty.edges = 0; empty.step = 0;
        empty.core_rgb = 0u; empty.rim_rgb = 0u; empty.letter_count = 0u;
        for (int k = 0; k < 16; ++k) empty.letters[k] = 0u;
        fits[index] = empty;
    }
    int blocks_high = ceil_div(rows, 2), blocks = blocks_wide * blocks_high;
    if (!usable || blocks > MAX_BLOCKS) return;
    for (int word = LANE; word < plane_words; word += LANES) {
        int y = word / stride, first = (word % stride) * 32;
        uint ink_bits = 0u, near_bits = 0u;
        for (int k = 0; k < 32 && first + k < columns; ++k) {
            uint px = cell_pixel(first + k, y);
            if (px == 0u) continue;
            bool is_near = near_color(px, ink);
            bool inked = dark_ink ? luma(px) < threshold : luma(px) > threshold;
            if (colored_outline) {
                ivec3 c = rgb(px);
                int to_ink = distance2(c, ink);
                inked = chroma(c) >= 45 && to_ink < distance2(c, rim) && to_ink < distance2(c, paper);
                is_near = inked && to_ink <= 3 * 56 * 56;
            }
            if (inked) ink_bits |= 1u << uint(k);
            if (is_near) near_bits |= 1u << uint(k);
        }
        scratch[ink_plane + word] = ink_bits;
        scratch[compatible_plane + word] = near_bits;
    }
    SYNC();
    for (int b = LANE; b < blocks; b += LANES)
        scratch[block_base + b] = block_ink(b % blocks_wide, b / blocks_wide) != 0u ? uint(b) : NO_BLOCK;
    SYNC();
    for (int b = LANE; b < blocks; b += LANES) {
        int bx = b % blocks_wide, by = b / blocks_wide;
        uint own = block_ink(bx, by);
        if (own == 0u) continue;
        uint west = bx > 0 ? block_ink(bx - 1, by) : 0u;
        if ((own & 5u) != 0u && (west & 10u) != 0u) join_blocks(b, b - 1);
        if (by == 0) continue;
        uint north = block_ink(bx, by - 1);
        if ((own & 3u) != 0u && (north & 12u) != 0u) join_blocks(b, b - blocks_wide);
        if (bx > 0 && (own & 1u) != 0u && (block_ink(bx - 1, by - 1) & 8u) != 0u) join_blocks(b, b - blocks_wide - 1);
        if (bx + 1 < blocks_wide && (own & 2u) != 0u && (block_ink(bx + 1, by - 1) & 4u) != 0u) join_blocks(b, b - blocks_wide + 1);
    }
    SYNC();
    for (int b = LANE; b < blocks; b += LANES)
        if (scratch[block_base + b] != NO_BLOCK) atomicMin(scratch[block_base + b], block_root(uint(block_base + b)) - uint(block_base));
    SYNC();
    // Gather the labels of each region at its root, then hand them back.
    for (int b = LANE; b < blocks; b += LANES) {
        int bx = b % blocks_wide, by = b / blocks_wide;
        uint own = block_ink(bx, by), labels = 0u;
        if (own == 0u) continue;
        for (int k = 0; k < 4; ++k)
            if ((own >> uint(k) & 1u) != 0u) labels |= cell_labels(2 * bx + (k & 1), 2 * by + (k >> 1));
        atomicOr(scratch[block_base + int(scratch[block_base + b] & 0xffffu)], labels << 16);
    }
    SYNC();
    for (int b = LANE; b < blocks; b += LANES) {
        uint root = scratch[block_base + b] & 0xffffu;
        if (root == NO_BLOCK) continue;
        atomicOr(scratch[block_base + b], ((scratch[block_base + int(root)] >> 16) & 63u) << 24);
    }
    if (LANE == 0) fits[index].complete = 1;
}
