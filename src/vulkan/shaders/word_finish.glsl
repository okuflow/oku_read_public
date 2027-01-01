// Measures the ink of a chosen fit: its letter core, its weight and the place
// of each letter. finishInkFits() and measureWordMask() in cuda/ocr_ink_fit.cu
// and grow_display_core() in cuda/display_core.cuh.
#include "word_fit_common.glsl"

CONST int MAX_LETTERS = 16;
SHARED int strokes_seen, seeds_seen, area, boundary, core_found, rims_seen;
SHARED int seed_color[3], rim_sum[3];
SHARED uint core_rgb, rim_rgb;
SHARED int expected, found;
SHARED uint letters[16];

PRIVATE InkFit fit;
PRIVATE int stroke_plane, anchor_plane, allowed_plane, seed_plane, active_plane, next_plane, column_base;

bool stroke_at(int x, int y)
{
    return x >= fit.left && x <= fit.right && y >= fit.top && y <= fit.bottom && cell_bit(stroke_plane, x, y) != 0u;
}
uint plane_word(int plane, int column, int y)
{
    return column < 0 || column >= stride || y < fit.top || y > fit.bottom ? 0u : scratch[plane + y * stride + column];
}
// Every cell that touches one of this plane from the left, right, top or bottom.
uint around(int plane, int column, int y)
{
    uint own = plane_word(plane, column, y);
    return (own << 1) | (own >> 1) | (plane_word(plane, column - 1, y) >> 31) | (plane_word(plane, column + 1, y) << 31) |
           plane_word(plane, column, y - 1) | plane_word(plane, column, y + 1);
}
// Grows the letter core from cells of the exact ink color, four steps and only
// over colors close to it. Keeps it when its size agrees with the first ink.
void grow_core()
{
    int first_word = fit.top * stride, words = (fit.bottom - fit.top + 1) * stride;
    for (int word = LANE; word < words; word += LANES) {
        int at = first_word + word, y = at / stride;
        uint anchors = scratch[anchor_plane + at], allowed = 0u, seeds = 0u;
        atomicAdd(strokes_seen, bitCount(anchors));
        for (int k = 0; k < 32; ++k) {
            int x = (at % stride) * 32 + k;
            if (x < fit.left || x > fit.right) continue;
            uint px = cell_pixel(x, y);
            if (px == 0u) continue;
            int to_ink = distance_of(rgb(px), ink);
            if (to_ink > 76 || to_ink + 8 >= distance_of(rgb(px), paper) || (has_outline && to_ink + 8 >= distance_of(rgb(px), rim))) continue;
            allowed |= 1u << uint(k);
            if (to_ink > 22 || ((anchors >> uint(k)) & 1u) == 0u) continue;
            seeds |= 1u << uint(k);
            atomicAdd(seeds_seen, 1);
            atomicAdd(seed_color[0], red(px));
            atomicAdd(seed_color[1], green(px));
            atomicAdd(seed_color[2], blue(px));
        }
        scratch[allowed_plane + at] = allowed;
        scratch[seed_plane + at] = seeds;
        scratch[active_plane + at] = seeds;
    }
    SYNC();
    if (seeds_seen < 8 || seeds_seen * 5 < strokes_seen) return;
    int from = active_plane, to = next_plane;
    for (int pass = 0; pass < 4; ++pass) {
        for (int word = LANE; word < words; word += LANES) {
            int at = first_word + word, column = at % stride, y = at / stride;
            scratch[to + at] = (scratch[from + at] | around(from, column, y)) & scratch[allowed_plane + at];
        }
        SYNC();
        int other = from;
        from = to;
        to = other;
    }
    for (int word = LANE; word < words; word += LANES) atomicAdd(area, bitCount(scratch[from + first_word + word]));
    SYNC();
    int cells = (fit.right - fit.left + 1) * (fit.bottom - fit.top + 1);
    if (area * 3 < strokes_seen || area * 2 > 3 * strokes_seen || area * 4 > cells * 3) return;
    for (int word = LANE; word < words; word += LANES) {
        int at = first_word + word, y = at / stride;
        uint core = scratch[from + at];
        scratch[stroke_plane + at] = core;
        scratch[anchor_plane + at] = scratch[seed_plane + at];
        if (!has_outline) continue;
        for (uint bits = around(from, at % stride, y) & ~core; bits != 0u; bits &= bits - 1u) {
            int x = (at % stride) * 32 + findLSB(bits);
            if (x < fit.left || x > fit.right) continue;
            uint px = cell_pixel(x, y);
            if (px == 0u || distance_of(rgb(px), rim) > 40) continue;
            atomicAdd(rims_seen, 1);
            atomicAdd(rim_sum[0], red(px));
            atomicAdd(rim_sum[1], green(px));
            atomicAdd(rim_sum[2], blue(px));
        }
    }
    SYNC();
    if (LANE == 0) {
        int n = seeds_seen;
        core_rgb = 0x1000000u | uint((seed_color[0] + n / 2) / n) << 16 | uint((seed_color[1] + n / 2) / n) << 8 | uint((seed_color[2] + n / 2) / n);
        n = rims_seen;
        if (n >= 8) rim_rgb = 0x1000000u | uint((rim_sum[0] + n / 2) / n) << 16 | uint((rim_sum[1] + n / 2) / n) << 8 | uint((rim_sum[2] + n / 2) / n);
        core_found = 1;
    }
    SYNC();
}

int column_top(int x) { return int(scratch[column_base + 2 * x]); }
int column_bottom(int x) { return int(scratch[column_base + 2 * x + 1]); }
uint part(float value) { return uint(clamp(floor(value * 255.0f + 0.5f), 0.0f, 255.0f)); }
int byte_of(uint word, int shift) { return int((word >> uint(shift)) & 255u); }
// One letter for each run of columns with ink. Zero unless every run can be a
// letter of the recognized text.
int read_letters()
{
    uint bands[MAX_LETTERS];
    int count = 0, raised = (request.flags >> 16) & 31;
    bool final_bang = (request.flags & (1 << 21)) != 0;
    float s = float(grid), wide = fit.u1 - fit.u0, high = fit.v1 - fit.v0;
    for (int x = fit.left; x <= fit.right;) {
        if (column_bottom(x) < 0) { ++x; continue; }
        int start = x, low = rows, deep = -1;
        for (; x <= fit.right && column_bottom(x) >= 0; ++x) {
            low = min(low, column_top(x));
            deep = max(deep, column_bottom(x));
        }
        int end = x;
        // A flourish below the baseline can join the dot of a final bang.
        if (final_bang && count + 1 == expected && count >= 3) {
            int base_low = 255, base_high = 0;
            for (int k = 0; k < count; ++k) {
                base_low = min(base_low, byte_of(bands[k], 24));
                base_high = max(base_high, byte_of(bands[k], 24));
            }
            float base = fit.v0 + float(base_low + base_high) / 510.0f * high;
            if (base_high - base_low <= 35 && float(deep + 1) * s > base + 0.1f * high) {
                float fringe = base - 0.06f * high;
                while (end > start && float(column_top(end - 1)) * s >= fringe) --end;
                if (end == start || end - start > (fit.right - fit.left + 1) / 3) return 0;
                deep = -1;
                for (int column = start; column < end; ++column) deep = max(deep, column_bottom(column));
                if (abs(float(deep + 1) * s - base) > 0.1f * high) return 0;
            }
        }
        float least = count + 1 == raised ? 0.12f : 0.34f;
        if (count >= expected || float((deep - low + 1) * grid) < least * high) return 0;
        uint band_left = part((float(start) * s - fit.u0) / wide), band_right = part((float(end) * s - fit.u0) / wide);
        uint band_top = part((float(low) * s - fit.v0) / high), band_bottom = part((float(deep + 1) * s - fit.v0) / high);
        if (band_left >= band_right || band_top >= band_bottom || (count > 0 && int(band_left) <= byte_of(bands[count - 1], 8))) return 0;
        bands[count] = band_left | band_right << 8 | band_top << 16 | band_bottom << 24;
        ++count;
    }
    if (count != expected) return 0;
    for (int k = 0; k < count; ++k) letters[k] = bands[k];
    return count;
}
void find_letters()
{
    bool outlined = has_outline && core_found != 0;
    int least = (request.flags & TRACKED_LETTERS) != 0 ? 10 : outlined ? 16 : 25;
    float high = fit.v1 - fit.v0;
    if (expected < 2 || expected > MAX_LETTERS || columns > 2048 || high < float(least) || fit.u1 - fit.u0 < 18.0f || high > 240.0f) return;
    // A weak bridge can join two outlined capitals. Then only strong columns count.
    for (int attempt = 0; attempt < (outlined ? 3 : 1) && found == 0; ++attempt) {
        for (int x = fit.left + LANE; x <= fit.right; x += LANES) {
            int low = rows, deep = -1, seeds = 0;
            for (int y = fit.top; y <= fit.bottom; ++y) {
                bool seed = cell_bit(anchor_plane, x, y) != 0u;
                if (seed) ++seeds;
                if (core_found != 0 ? cell_bit(stroke_plane, x, y) == 0u : !seed) continue;
                low = min(low, y);
                deep = y;
            }
            if (attempt > 0 && seeds <= (attempt == 1 ? 0 : (fit.bottom - fit.top + 1) / 14)) deep = -1;
            scratch[column_base + 2 * x] = uint(low);
            scratch[column_base + 2 * x + 1] = uint(deep);
        }
        SYNC();
        if (LANE == 0) found = read_letters();
        SYNC();
    }
}

void finish_word(int index)
{
    bool open = open_request(index);
    fit = fits[index];
    if (!open || fit.fitted == 0) return;
    stroke_plane = request.planes;
    anchor_plane = stroke_plane + plane_words;
    allowed_plane = request.scratch;
    seed_plane = allowed_plane + plane_words;
    active_plane = seed_plane + plane_words;
    next_plane = active_plane + plane_words;
    column_base = next_plane + plane_words;
    if (LANE == 0) {
        strokes_seen = 0; seeds_seen = 0; area = 0; boundary = 0; core_found = 0; rims_seen = 0;
        core_rgb = 0u; rim_rgb = 0u; found = 0;
        expected = (request.flags >> 8) & 255;
        for (int c = 0; c < 3; ++c) { seed_color[c] = 0; rim_sum[c] = 0; }
    }
    SYNC();
    if (fit.display != 0) grow_core();
    SYNC();
    if (LANE == 0) area = 0;
    SYNC();
    for (int word = LANE; word < plane_words; word += LANES) {
        int column = word % stride, y = word / stride;
        uint own = plane_word(stroke_plane, column, y);
        if (own == 0u) continue;
        uint west = (own << 1) | (plane_word(stroke_plane, column - 1, y) >> 31);
        uint east = (own >> 1) | (plane_word(stroke_plane, column + 1, y) << 31);
        atomicAdd(area, bitCount(own));
        atomicAdd(boundary, bitCount(own & ~west) + bitCount(own & ~east) + bitCount(own & ~plane_word(stroke_plane, column, y - 1)) +
                                bitCount(own & ~plane_word(stroke_plane, column, y + 1)));
    }
    find_letters();
    SYNC();
    if (LANE != 0) return;
    fits[index].area = area;
    fits[index].edges = boundary;
    fits[index].step = grid;
    fits[index].core_rgb = core_rgb;
    fits[index].rim_rgb = rim_rgb;
    fits[index].letter_count = uint(found);
    for (int k = 0; k < found; ++k) fits[index].letters[k] = letters[k];
    if (core_found == 0 || request.recolor == 0) return;
    for (int c = 0; c < 3; ++c) {
        colors[request.colors].foreground[c] = channel(core_rgb, c);
        if (rim_rgb != 0u) colors[request.colors].outline[c] = channel(rim_rgb, c);
    }
}
