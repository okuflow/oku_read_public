// One color per covered pixel for a word on textured paper: inkFill() in
// cuda/ocr_ink_cover.cu. Each pixel takes the mean of the nearest paper in
// eight directions, so the patch meets the picture without a seam.
#include "word_cover_common.glsl"

CONST int BAND = 16;
PRIVATE bool outlined;
PRIVATE int margin;

uint pixel_at(int x, int y)
{
    if (in_rectangle(x, y)) return 0x1000000u | (state_at(x, y) & 0xffffffu);
    return screen_pixel(request.x + x, request.y + y);
}
// Nearer to the word's ink or outline than to its paper.
bool is_ink_like(uint px)
{
    int to_paper = distance_of(rgb(px), paper), to_ink = distance_of(rgb(px), ink);
    if (outlined) to_ink = min(to_ink, distance_of(rgb(px), rim));
    return to_paper >= 64 && 4 * to_ink < 3 * to_paper;
}
bool is_plain_ink(uint px) { return !outlined && distance_of(rgb(px), ink) <= 24 && distance_of(rgb(px), paper) >= 96; }
bool near_box(int x, int y)
{
    return x >= box_left - margin && y >= box_top - margin && x < box_right + margin && y < box_bottom + margin;
}
uint fill_color(int x, int y, int reach)
{
    vec3 total = vec3(0.0f), kept = vec3(0.0f);
    float weight = 0.0f, kept_weight = 0.0f;
    bool within = in_box(x, y), clamped = request.box_height <= 24 && near_box(x, y);
    for (int k = 0; k < 9; ++k) {
        int ex = k % 3 - 1, ey = k / 3 - 1;
        if (k == 4) continue;
        bool first = true;
        for (int away = 1; away <= reach; ++away) {
            int nx = x + away * ex, ny = y + away * ey;
            if (clamped && !near_box(nx, ny)) break;
            if (in_rectangle(nx, ny) && (state_at(nx, ny) & REGION) != 0u) continue;
            uint px = pixel_at(nx, ny);
            if (px == 0u) break;
            float share = 1.0f / (float(away * away) * (ex != 0 && ey != 0 ? 2.0f : 1.0f));
            vec3 color = vec3(rgb(px));
            if (!within) {
                if (!in_box(nx, ny) && is_plain_ink(px)) continue;
                total += share * color;
                weight += share;
                break;
            }
            if (first) { total += share * color; weight += share; first = false; }
            if (!in_box(nx, ny) && is_ink_like(px)) continue;
            kept += share * color;
            kept_weight += share;
            break;
        }
    }
    if (within && kept_weight > 0.0f) { total = kept; weight = kept_weight; }
    if (weight <= 0.0f) return scratch[cell_base + 8 * cell_of(x, y) + 6] & 0xffffffu;
    ivec3 mean = ivec3(clamp(roundEven(total / weight), vec3(0.0f), vec3(255.0f)));
    return uint(mean.x << 16 | mean.y << 8 | mean.z);
}

void fill_word(int index, int band)
{
    open_cover(index);
    if (band * BAND >= high) return;
    outlined = colors[request.colors].has_outline == 1;
    margin = min(4, max(2, request.box_height / 4));
    int reach = min(24, max(8, request.box_height));
    for (int i = LANE; i < min(BAND, high - band * BAND) * wide; i += LANES) {
        int x = i % wide, y = band * BAND + i / wide, row = mask_base + y * mask_stride;
        uint bits = scratch[row + (x >> 5)];
        if (((bits >> uint(x & 31)) & 1u) == 0u) continue;
        int at = int(scratch[start_base + y]) + bitCount(bits & ((1u << uint(x & 31)) - 1u));
        for (int k = 0; k < x >> 5; ++k) at += bitCount(scratch[row + k]);
        results[request.fill + at] = fill_color(x, y, reach);
    }
}
