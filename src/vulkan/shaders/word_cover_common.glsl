// State of one cover rectangle: one entry per pixel with its color in the low
// 24 bits and these marks above it.
#include "word_common.glsl"

CONST uint REGION = 1u << 24, GROWS = 1u << 25, RIM = 1u << 26, NEXT = 1u << 27;
CONST uint NEAR_INK = 1u << 28, KEEP = 1u << 29, INK = 1u << 30, FRINGE = 1u << 31;
CONST uint PRESENT = 1u << 24; // of a cell color

PRIVATE CoverRequest request;
PRIVATE ivec3 ink, paper, rim;
PRIVATE int wide, high, area, box_left, box_top, box_right, box_bottom, mask_stride;
PRIVATE int cell_columns, cells, cell_base, start_base, mask_base, paper_base;

void open_cover(int index)
{
    request = requests[index];
    Colors c = colors[request.colors];
    ink = ivec3(c.foreground[0], c.foreground[1], c.foreground[2]);
    paper = ivec3(c.background[0], c.background[1], c.background[2]);
    rim = ivec3(c.outline[0], c.outline[1], c.outline[2]);
    wide = request.width;
    high = request.height;
    area = wide * high;
    box_left = request.box_x;
    box_top = request.box_y;
    box_right = box_left + request.box_width;
    box_bottom = box_top + request.box_height;
    mask_stride = ceil_div(wide, 32);
    cell_columns = ceil_div(wide, request.cell);
    cells = cell_columns * ceil_div(high, request.cell);
    cell_base = request.scratch + area;
    start_base = cell_base + 8 * cells;
    mask_base = start_base + high;
    paper_base = request.result + mask_stride * high;
}
uint state_at(int x, int y) { return scratch[request.scratch + y * wide + x]; }
bool in_rectangle(int x, int y) { return x >= 0 && y >= 0 && x < wide && y < high; }
bool in_box(int x, int y) { return x >= box_left && y >= box_top && x < box_right && y < box_bottom; }
int cell_of(int x, int y) { return (y / request.cell) * cell_columns + x / request.cell; }
