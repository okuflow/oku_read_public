// Counts the tall light areas that the dark ink of one word encloses:
// outlineFills() in cuda/ocr_ink_fit.cu. The grid has a ring of light cells
// around the frame, so the root of everything outside is cell 0.
#include "word_fit_common.glsl"
#include "word_regions.glsl"

SHARED int found;

void count_fills(int index)
{
    request = requests[index];
    view = request.view;
    columns = request.columns;
    block_base = request.scratch;
    int cells = columns * request.rows, bottom_base = block_base + cells;
    Colors c = colors[request.colors];
    int level = (luma(ivec3(c.foreground[0], c.foreground[1], c.foreground[2])) + luma(ivec3(c.background[0], c.background[1], c.background[2]))) / 2;
    if (LANE == 0) found = 0;
    for (int k = LANE; k < cells; k += LANES) {
        int x = k % columns, y = k / columns;
        bool light = true;
        if (x > 0 && y > 0 && x < columns - 1 && y < request.rows - 1) {
            uint px = view_pixel((x - 1) * request.step, (y - 1) * request.step);
            light = px != 0u && luma(px) > level;
        }
        scratch[block_base + k] = light ? uint(k) : NO_BLOCK;
        scratch[bottom_base + k] = 0u;
    }
    SYNC();
    for (int k = LANE; k < cells; k += LANES) {
        if (scratch[block_base + k] == NO_BLOCK) continue;
        int x = k % columns, y = k / columns;
        for (int n = 0; n < 4; ++n) {
            int nx = n < 3 ? x + n - 1 : x - 1, ny = n < 3 ? y - 1 : y;
            if (nx < 0 || ny < 0 || nx >= columns || scratch[block_base + ny * columns + nx] == NO_BLOCK) continue;
            join_blocks(k, ny * columns + nx);
        }
    }
    SYNC();
    for (int k = LANE; k < cells; k += LANES)
        if (scratch[block_base + k] != NO_BLOCK)
            atomicMax(scratch[bottom_base + int(block_root(uint(block_base + k))) - block_base], uint(k / columns));
    SYNC();
    for (int k = LANE; k < cells; k += LANES)
        if (k > 0 && scratch[block_base + k] == uint(k) && (int(scratch[bottom_base + k]) - k / columns + 1) * request.step >= request.tall)
            atomicAdd(found, 1);
    SYNC();
    if (LANE == 0) fits[index].fills = found;
}
