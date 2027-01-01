// Finds the rows and columns of one word's ink and refuses a doubtful word:
// the middle part of orientedInk() in cuda/ocr_ink_fit.cu.
#include "word_fit_common.glsl"

SHARED int total, usable, reason, top, bottom, left, right;
SHARED int core, core_top, core_bottom, core_left, core_right, core_margin, seen_left, seen_right;
SHARED int body_top, body_rows, body_mass;
SHARED int mark_rows, mark_first, mark_last, mark_left, mark_right, mark_run, mark_blocked, check_left, check_right;
SHARED int tint[8];
SHARED float fitted[4]; // u0, u1, v0, v1

CONST int FOREIGN = 1 << 30, COUNTED = (1 << 15) - 1;
PRIVATE int band_top, band_bottom, band_mass;

int row_mass(int y) { return int(scratch[row_base + y]); }
// The heaviest run of rows with ink. Gaps of up to two rows do not end a run,
// and the first of two equal runs wins.
void find_band()
{
    band_top = -1;
    band_bottom = -1;
    band_mass = -1;
    int first = -1, last = -1, mass = 0;
    for (int y = 0; y <= rows; ++y) {
        int here = y < rows ? row_mass(y) : 0;
        if (y < rows && here == 0) continue;
        if (y < rows && first >= 0 && y - last <= 2) { last = y; mass += here; continue; }
        if (first >= 0 && mass > band_mass) { band_top = first; band_bottom = last; band_mass = mass; }
        first = y;
        last = y;
        mass = here;
    }
}
// Eight joined cells of a foreign stroke can be a real letter.
bool is_substantial(int x, int y)
{
    int nodes[8];
    nodes[0] = y * columns + x;
    int count = 1;
    for (int next = 0; next < count && count < 8; ++next) {
        int cx = nodes[next] % columns, cy = nodes[next] / columns;
        for (int k = 0; k < 9 && count < 8; ++k) {
            int nx = cx + k % 3 - 1, ny = cy + k / 3 - 1;
            if (nx < 0 || ny < 0 || nx >= columns || ny >= rows || !is_ink(nx, ny)) continue;
            bool known = false;
            for (int i = 0; i < count; ++i) known = known || nodes[i] == ny * columns + nx;
            if (!known) { nodes[count] = ny * columns + nx; ++count; }
        }
    }
    return count == 8;
}
int quarter_level() { return (3 * paper_luma + ink_luma) / 4; }
int eighth_level() { return (7 * paper_luma + ink_luma) / 8; }

// A retry measures the band that most cells of the ink's own color share.
void measure_core()
{
    for (int y = LANE; y < rows; y += LANES) scratch[row_base + y] = 0u;
    if (LANE == 0) {
        total = 0;
        core = 0;
        core_top = 0;
        core_bottom = -1;
        core_margin = max(2, int(ceil(view.height * 0.08f / float(grid))));
        core_left = columns;
        core_right = -1;
    }
    SYNC();
    for (int word = LANE; word < plane_words; word += LANES) {
        uint bits = scratch[ink_plane + word] & scratch[compatible_plane + word];
        int y = word / stride, count = 0;
        for (; bits != 0u; bits &= bits - 1u) {
            uint sides = region_labels((word % stride) * 32 + findLSB(bits), y) & 15u;
            if ((sides & 3u) != 3u && (sides & 12u) != 12u) ++count;
        }
        if (count == 0) continue;
        atomicAdd(scratch[row_base + y], uint(count));
        atomicAdd(total, count);
    }
    SYNC();
    if (LANE == 0) {
        find_band();
        core = total >= 8 && band_mass * 100 >= total * 55 ? 1 : 0;
        core_top = band_top;
        core_bottom = band_bottom;
        core_margin = max(2, int(ceil(float(band_bottom - band_top + 1) * 0.08f)));
    }
    SYNC();
    if (core != 0) {
        for (int word = LANE; word < stride * (core_bottom - core_top + 1); word += LANES) {
            int at = core_top * stride + word, first = (word % stride) * 32;
            uint bits = scratch[ink_plane + at] & scratch[compatible_plane + at];
            if (bits == 0u) continue;
            atomicMin(core_left, first + findLSB(bits));
            atomicMax(core_right, first + findMSB(bits));
        }
    }
    SYNC();
    if (LANE == 0) {
        seen_left = core_left;
        seen_right = core_right;
        if (core != 0) {
            core_left = min(core_left, max(0, int(floor(request.first / float(grid)))));
            core_right = max(core_right, min(columns - 1, int(ceil(request.last / float(grid))) - 1));
        }
    }
    SYNC();
    has_core = core != 0;
    band_first = core_top;
    band_last = core_bottom;
}

// A separate region that is not of the word's color can be a real letter.
// Then the whole fit is refused, unless it is clearly scenery.
void refuse_foreign_ink()
{
    int fringe = peripheral && core != 0 ? max(1, (core_bottom - core_top + 1) / 10) : 0;
    for (int word = LANE; word < plane_words && usable != 0; word += LANES) {
        int y = word / stride;
        for (uint bits = scratch[ink_plane + word]; bits != 0u; bits &= bits - 1u) {
            int x = (word % stride) * 32 + findLSB(bits);
            uint labels = region_labels(x, y), sides = labels & 15u;
            if ((labels & 16u) != 0u || outline_fill) continue;
            if (peripheral && core != 0 && y >= core_top + fringe && y <= core_bottom - fringe && x >= seen_left && x <= seen_right) {
                atomicAnd(usable, 0);
                break;
            }
            // Opposite edges or a corner: this is not a letter of the word.
            if ((sides & (sides - 1u)) != 0u || (sides == 0u && !peripheral) || (labels & 32u) == 0u) continue;
            if (in_band && core != 0) {
                bool shallow = peripheral && (sides == 4u || sides == 8u);
                int first_row = shallow ? core_top + fringe : core_top - core_margin;
                int last_row = shallow ? core_bottom - fringe : core_bottom + core_margin;
                int first_column = peripheral ? seen_left : core_left - core_margin;
                int last_column = peripheral ? seen_right : core_right + core_margin;
                if (y < first_row || y > last_row || x < first_column || x > last_column) continue;
            }
            if (is_substantial(x, y)) { atomicAnd(usable, 0); break; }
        }
    }
}

// The body and the marks that the rules below keep: dots and accents close
// to it, and one further mark above it that is checked later.
void choose_rows()
{
    find_band();
    usable = total >= 8 ? 1 : 0;
    reason = usable != 0 ? AMBIGUOUS_BANDS : TOO_FEW_SAMPLES;
    if (band_mass * 100 < total * 55) usable = 0;
    top = band_top;
    bottom = band_bottom;
    body_top = band_top;
    body_rows = band_bottom - band_top + 1;
    body_mass = band_mass;
    mark_first = -1;
    mark_last = -1;
    mark_left = 1 << 30;
    mark_right = -1;
    mark_run = 0;
    mark_blocked = 0;
    for (int k = 0; k < 8; ++k) tint[k] = 0;
    if (usable == 0 || (request.flags & NO_DETACHED) != 0) return;
    int first = -1, last = -1, mass = 0, limit = max(2, body_rows / 2);
    for (int y = 0; y <= rows; ++y) {
        int here = y < rows ? row_mass(y) : 0;
        if (y < rows && here == 0) continue;
        if (y < rows && first >= 0 && y - last <= 2) { last = y; mass += here; continue; }
        bool heavy = mass * 10 > body_mass * 3;
        if (first >= 0 && last < body_top && heavy) mark_first = -1;
        if (first >= 0 && first != body_top && !heavy) {
            int gap = max(max(top - last, first - bottom), 0) * grid;
            if (gap <= 2 || gap * 10 <= body_rows * grid * 3) { top = min(top, first); bottom = max(bottom, last); }
            else if (last < body_top && first > 0 && last - first + 1 <= limit && top - last - 1 <= limit) {
                if (mark_first < 0) mark_first = first;
                mark_last = last;
            }
            else if (last < body_top) mark_first = -1;
        }
        first = y;
        last = y;
        mass = here;
    }
}

// A dot or accent too faint for the ink threshold. Looks once above the body
// for one compact mark with a clear row above it and little noise around it.
void find_faint_mark()
{
    int span = right - left + 1;
    for (int y = LANE; y < mark_rows; y += LANES) scratch[row_base + top - 1 - y] = 0u;
    SYNC();
    for (int k = LANE; k < span * mark_rows; k += LANES) {
        int x = left + k % span, y = top - 1 - k / span;
        if (is_ink(x, y) && (!strict_ink || !is_kept(x, y) || ink_at(x, y))) {
            atomicOr(scratch[row_base + y], uint(FOREIGN));
            continue;
        }
        uint px = view_pixel(x, y);
        if (px == 0u) continue;
        if (reaches(luma(px), quarter_level())) atomicAdd(scratch[row_base + y], 1u);
        else if (reaches(luma(px), eighth_level())) atomicAdd(scratch[row_base + y], 1u << 15);
    }
    SYNC();
    if (LANE != 0) return;
    int limit = max(2, body_rows / 2), lowest = top - mark_rows, y = top - 1, clear_rows = 0, noise = 0;
    bool own = true;
    // The row that touches the body may hold its soft edge.
    if ((row_mass(y) & (FOREIGN | COUNTED)) != 0) { own = (row_mass(y) & FOREIGN) == 0; --y; }
    while (y >= lowest && (row_mass(y) & (FOREIGN | COUNTED)) == 0 && clear_rows <= limit) {
        if (y < top - 1) noise += (row_mass(y) >> 15) & COUNTED;
        --y;
        ++clear_rows;
    }
    if (!own || y < lowest || (row_mass(y) & (FOREIGN | COUNTED)) == 0 || clear_rows > limit) return;
    int last = y, first = y, weight = 0, widest = 0;
    while (y >= lowest && (row_mass(y) & (FOREIGN | COUNTED)) != 0) {
        int here = row_mass(y);
        own = own && (here & FOREIGN) == 0;
        weight += here & COUNTED;
        widest = max(widest, here & COUNTED);
        noise += (here >> 15) & COUNTED;
        first = y;
        --y;
    }
    if (y >= lowest) noise += (row_mass(y) >> 15) & COUNTED;
    if (own && y >= lowest && last - first + 1 <= limit && weight * 10 <= body_mass * 3 && widest * 10 < span * 9 && noise <= 2 * weight + 2) {
        mark_first = first;
        mark_last = last;
        check_left = left;
        check_right = right;
    }
}
bool is_strong(int x, int y)
{
    uint px = cell_pixel(x, y);
    return px != 0u && reaches(luma(px), quarter_level());
}
// A mark must be short, of the word's own colors and stand out from the clear
// row above it.
void check_mark()
{
    int wide = check_right - check_left + 1;
    for (int k = LANE; k < wide * (mark_last - mark_first + 1); k += LANES) {
        int x = check_left + k % wide, y = mark_first + k / wide;
        uint px = cell_pixel(x, y);
        if (px == 0u || !reaches(luma(px), eighth_level())) continue;
        uint above = cell_pixel(x, mark_first - 1);
        ivec3 surface = above != 0u ? rgb(above) : paper, offset = rgb(px) - surface;
        atomicAdd(tint[0], offset.x);
        atomicAdd(tint[1], offset.y);
        atomicAdd(tint[2], offset.z);
        atomicAdd(tint[3], 1);
        atomicAdd(tint[4], surface.x);
        atomicAdd(tint[5], surface.y);
        atomicAdd(tint[6], surface.z);
        if (!reaches(luma(px), quarter_level())) continue;
        atomicAdd(tint[7], 1);
        if (x > check_left && is_strong(x - 1, y)) continue;
        int run = 1;
        while (x + run <= check_right && is_strong(x + run, y)) ++run;
        atomicMax(mark_run, run);
    }
    SYNC();
    if (LANE != 0) return;
    float samples = float(max(1, tint[3]));
    vec3 offset = vec3(float(tint[0]), float(tint[1]), float(tint[2]));
    vec3 line = vec3(ink) - vec3(float(tint[4]), float(tint[5]), float(tint[6])) / samples;
    float norm = dot(line, line), along = norm > 0.0f ? dot(offset, line) / norm : 0.0f;
    vec3 reached = abs(along * line), off = abs(offset - along * line);
    float most = max(reached.x, max(reached.y, reached.z)), beside = max(off.x, max(off.y, off.z));
    if (mark_blocked == 0 && mark_run <= body_rows + 2 && along > 0.0f && along * 4.0f >= float(tint[7]) &&
        beside <= max(8.0f * float(tint[3]), 0.5f * most)) {
        top = mark_first;
        if (mark_right >= mark_left) { left = min(left, mark_left); right = max(right, mark_right); }
    }
}

void search_word()
{
    if (in_band) measure_core();
    if (peripheral && (core == 0 || core_bottom - core_top + 1 < 10)) return;
    refuse_foreign_ink();
    SYNC();
    if (usable == 0) return;
    for (int y = LANE; y < rows; y += LANES) scratch[row_base + y] = 0u;
    if (LANE == 0) { total = 0; left = 1 << 30; right = -1; }
    SYNC();
    for (int word = LANE; word < plane_words; word += LANES) {
        int y = word / stride, count = 0;
        for (uint bits = scratch[ink_plane + word]; bits != 0u; bits &= bits - 1u)
            if (ink_at((word % stride) * 32 + findLSB(bits), y)) ++count;
        if (count == 0) continue;
        atomicAdd(scratch[row_base + y], uint(count));
        atomicAdd(total, count);
    }
    SYNC();
    if (LANE == 0) choose_rows();
    SYNC();
    if (usable == 0) return;
    int scan_top = mark_first >= 0 ? mark_first : top;
    for (int word = LANE; word < stride * (bottom - scan_top + 1); word += LANES) {
        int y = scan_top + word / stride;
        for (uint bits = scratch[ink_plane + y * stride + word % stride]; bits != 0u; bits &= bits - 1u) {
            int x = (word % stride) * 32 + findLSB(bits);
            if (!ink_at(x, y)) continue;
            if (y < top) { atomicMin(mark_left, x); atomicMax(mark_right, x); }
            else { atomicMin(left, x); atomicMax(right, x); }
        }
    }
    SYNC();
    if (LANE == 0) {
        mark_rows = 0;
        if (mark_first >= 0) {
            if (right < left || mark_right < mark_left) mark_first = -1;
            else { check_left = max(0, mark_left - 1); check_right = min(columns - 1, mark_right + 1); }
        } else if ((request.flags & NO_DETACHED) == 0 && grid == 1 && !strict_requested && right >= left && top == body_top && top > 1)
            mark_rows = min(top, 2 * max(2, body_rows / 2) + 2);
    }
    SYNC();
    if (mark_first >= 0) {
        // Ink of a refused region between the mark and the body ends it.
        int gap_left = min(left, mark_left), gap_wide = max(right, mark_right) - gap_left + 1;
        for (int k = LANE; k < gap_wide * (top - 1 - mark_last); k += LANES) {
            int x = gap_left + k % gap_wide, y = mark_last + 1 + k / gap_wide;
            if (is_ink(x, y) && !is_kept(x, y)) atomicOr(mark_blocked, 1);
        }
    }
    if (mark_rows > 0) find_faint_mark();
    SYNC();
    if (mark_first >= 0) check_mark();
    SYNC();
    if (LANE != 0 || right < left) return;
    float s = float(grid);
    float u0 = float(left) * s, u1 = min(view.width, float(right) * s + s);
    float v0 = float(top) * s, v1 = min(view.height, float(bottom) * s + s);
    reason = SHRINK_GUARD;
    // Ink must reach both ends of the recognized word on the final retry.
    float slack = max(s, min(0.15f * (v1 - v0), 0.05f * (u1 - u0)));
    bool complete = !peripheral || (u0 <= request.first + slack && u1 >= request.last - slack && v0 >= s && v1 <= view.height - s);
    if (!complete || u1 - u0 < request.detected_width * 0.35f || v1 - v0 < max(4.0f, view.height * 0.25f)) return;
    fitted[0] = u0;
    fitted[1] = u1;
    fitted[2] = v0;
    fitted[3] = v1;
    reason = FITTED;
}

void fit_word(int index)
{
    bool open = open_request(index);
    if (!open || fits[index].complete == 0) return;
    if (LANE == 0) { usable = 1; total = 0; core = 0; core_top = 0; core_bottom = -1; reason = UNANCHORED_INK; }
    SYNC();
    search_word();
    SYNC();
    if (LANE != 0) return;
    fits[index].reason = reason;
    fits[index].core = core;
    fits[index].core_top = core_top;
    fits[index].core_bottom = core_bottom;
    if (reason != FITTED) return;
    fits[index].u0 = fitted[0];
    fits[index].u1 = fitted[1];
    fits[index].v0 = fitted[2];
    fits[index].v1 = fitted[3];
    fits[index].left = left;
    fits[index].right = right;
    fits[index].top = top;
    fits[index].bottom = bottom;
    fits[index].fitted = 1;
}
