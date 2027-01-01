// The pixels of one word's original letters and the paper around them:
// projectInkMasks() and inkMask() in cuda/ocr_ink_cover.cu.
#include "word_cover_common.glsl"

CONST int REFUSED = 0, GROWN = 1, TWO_COLORS = 2, THINNED = 3;
SHARED uint seeds, region, two_colors, changed, hits[32];
SHARED uint band_own[4], band_far[4], band_foreign[4], inner_own, inner_far;
SHARED uint texture_sum, measured_cells, rough_cells;
SHARED int kind, insets, low[3], high_color[3];

// From a screen pixel back to the cells of the word's fit.
bool measured_ink(int x, int y)
{
    Projection a = request.projection;
    float dx = float(x) - a.ox + 0.5f, dy = float(y) - a.oy + 0.5f;
    float u0 = dx * a.ux + dy * a.uy, v0 = dx * a.vx + dy * a.vy, u = u0, v = v0;
    float warp_u = a.warp_u, warp_v = a.warp_v;
    if (warp_u != 0.0f || warp_v != 0.0f) {
        float d = 1.0f + warp_u * v0 - warp_v * u0, disc = d * d + 4.0f * warp_v * u0;
        if (disc < 0.0f) return false;
        float denom = d + sqrt(disc);
        if (denom <= 1e-6f) return false;
        u = 2.0f * u0 / denom;
        float scale = 1.0f + warp_v * u;
        if (abs(scale) < 1e-6f) return false;
        v = v0 / scale;
    }
    float cell = 1.0f / float(request.step);
    int column = int(ceil((u + 0.5f) * cell)) - 1, row = int(ceil((v + 0.5f) * cell)) - 1;
    if (column < 0 || row < 0 || column >= request.columns || row >= request.rows) return false;
    return ((planes[request.planes + row * ceil_div(request.columns, 32) + (column >> 5)] >> uint(column & 31)) & 1u) != 0u;
}

bool touches(int x, int y, uint marks)
{
    for (int k = 0; k < 9; ++k) {
        int nx = x + k % 3 - 1, ny = y + k / 3 - 1;
        if (k != 4 && in_rectangle(nx, ny) && (state_at(nx, ny) & marks) != 0u) return true;
    }
    return false;
}
// Adds the neighbours of `from` pixels that carry an `allowed` mark (zero for
// any pixel), one step per pass and each from the pass before.
void spread(uint from, uint allowed, int passes, bool outside)
{
    for (int pass = 0; pass < passes; ++pass) {
        if (LANE == 0) changed = 0u;
        SYNC();
        for (int i = LANE; i < area; i += LANES) {
            int x = i % wide, y = i / wide;
            if (outside && in_box(x, y)) continue;
            uint v = state_at(x, y);
            if ((v & from) != 0u || (allowed != 0u && (v & allowed) == 0u) || !touches(x, y, from)) continue;
            scratch[request.scratch + i] = v | NEXT;
            atomicOr(changed, 1u);
        }
        SYNC();
        bool again = changed != 0u;
        if (again) {
            for (int i = request.scratch + LANE; i < request.scratch + area; i += LANES)
                if ((scratch[i] & NEXT) != 0u) scratch[i] = (scratch[i] | from) & ~NEXT;
        }
        SYNC();
        if (!again) break;
    }
}
// The region becomes what is marked to keep.
void keep_marked()
{
    for (int i = request.scratch + LANE; i < request.scratch + area; i += LANES)
        scratch[i] = scratch[i] & ~((scratch[i] & KEEP) != 0u ? KEEP : REGION);
    SYNC();
}
void count_region()
{
    if (LANE == 0) region = 0u;
    SYNC();
    uint own = 0u;
    for (int i = request.scratch + LANE; i < request.scratch + area; i += LANES)
        if ((scratch[i] & REGION) != 0u) ++own;
    atomicAdd(region, own);
    SYNC();
}

// The free columns at both ends of the drawn box, up to sixteen.
void measure_insets(int contrast)
{
    int w = request.box_width, h = request.box_height;
    for (int i = LANE; i < 32; i += LANES) hits[i] = 0u;
    SYNC();
    if (w < 4 || h < 4 || h > 120) return;
    ivec3 delta = ink - paper;
    int norm = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
    int reach = min(w, h > 24 ? 16 : 4);
    for (int i = LANE; i < 2 * reach * h; i += LANES) {
        int column = i % reach, side = (i / reach) % 2, y = box_top + i / (2 * reach);
        uint px = state_at(side == 0 ? box_left + column : box_right - 1 - column, y);
        ivec3 offset = rgb(px) - paper;
        bool hit = h <= 24 ? 3 * (offset.x * delta.x + offset.y * delta.y + offset.z * delta.z) >= norm
                           : distance_of(rgb(px), ink) <= max(20, contrast / 5);
        if (hit) atomicAdd(hits[16 * side + column], 1u);
    }
    SYNC();
    if (LANE != 0) return;
    uint least = uint(max(1, h / (h <= 24 ? 16 : 9)));
    int first = -1, last = -1;
    for (int k = reach - 1; k >= 0; --k) {
        if (hits[k] >= least) first = k;
        if (hits[16 + k] >= least) last = k;
    }
    if (first >= 0 && last >= 0 && first + last < w) insets = first | last << 4;
}

// The region ran into paper of the ink's own color. What survives an erosion
// wider than a stroke goes, with everything that touches it. Strokes stay.
void thin_region()
{
    int erosions = min(8, max(2, request.box_height * 9 / 50));
    for (int i = request.scratch + LANE; i < request.scratch + area; i += LANES)
        scratch[i] = (scratch[i] & REGION) != 0u ? scratch[i] | KEEP : scratch[i] & ~KEEP;
    SYNC();
    for (int pass = 0; pass < erosions; ++pass) {
        if (LANE == 0) changed = 0u;
        SYNC();
        for (int i = LANE; i < area; i += LANES) {
            int x = i % wide, y = i / wide;
            uint v = state_at(x, y);
            if ((v & KEEP) == 0u) continue;
            bool edge = false;
            for (int k = 0; k < 9 && !edge; ++k) {
                int nx = x + k % 3 - 1, ny = y + k / 3 - 1;
                edge = in_rectangle(nx, ny) && (state_at(nx, ny) & KEEP) == 0u;
            }
            if (edge) scratch[request.scratch + i] = v | NEXT;
            else atomicOr(changed, 1u);
        }
        SYNC();
        bool left = changed != 0u;
        for (int i = request.scratch + LANE; i < request.scratch + area; i += LANES)
            if ((scratch[i] & NEXT) != 0u) scratch[i] = scratch[i] & ~(KEEP | NEXT);
        SYNC();
        if (!left) break;
    }
    spread(KEEP, REGION, erosions + 1, false);
    for (int i = request.scratch + LANE; i < request.scratch + area; i += LANES)
        scratch[i] = scratch[i] & ~((scratch[i] & KEEP) != 0u ? REGION | KEEP : KEEP);
    SYNC();
    count_region();
    if (LANE == 0 && region >= 4u && region * 100u <= uint(area) * 75u) kind = THINNED;
    SYNC();
}

// ClearType draws the edge of plain text in other colors than paper and ink.
// Each channel lies between the two, and they lie clearly apart.
bool is_subpixel_edge(ivec3 color)
{
    int least = 1 << 20, most = -(1 << 20), along = 0, norm = 0;
    for (int c = 0; c < 3; ++c) {
        int d = c == 0 ? ink.x - paper.x : c == 1 ? ink.y - paper.y : ink.z - paper.z;
        int v = c == 0 ? color.x - paper.x : c == 1 ? color.y - paper.y : color.z - paper.z;
        along += v * d;
        norm += d * d;
        if (abs(d) >= 32) {
            int covered = v * 256 / d;
            if (covered < -26 || covered > 282) return false;
            least = min(least, covered);
            most = max(most, covered);
        } else if (abs(v) > 24) return false;
    }
    return most - least >= 64 && 4 * along >= norm;
}

// The cover keeps what reaches the drawn box, then takes the soft edge.
void finish_region(bool outlined, int rim_width, int contrast)
{
    int limit = max(24, contrast / 2);
    bool fringes = !outlined && contrast >= 96 && chroma(paper) <= 16;
    for (int i = LANE; i < area; i += LANES) {
        int x = i % wide, y = i / wide;
        uint v = state_at(x, y);
        ivec3 color = rgb(v);
        int to_ink = distance_of(color, ink);
        v &= 0xffffffu | (kind == TWO_COLORS ? NEAR_INK : REGION);
        if (kind == TWO_COLORS && (v & NEAR_INK) != 0u) v = (v & 0xffffffu) | REGION;
        if (to_ink < distance_of(color, paper)) {
            v |= NEAR_INK;
            if (to_ink <= limit) v |= INK;
        } else if (fringes && is_subpixel_edge(color)) v |= FRINGE;
        if ((v & REGION) != 0u && in_box(x, y)) v |= KEEP;
        scratch[request.scratch + i] = v;
    }
    SYNC();
    int padding = max(max(box_left, box_top), max(wide - box_right, high - box_bottom));
    if (padding > 0) spread(KEEP, REGION, padding + 2, true);
    keep_marked();
    if (outlined) {
        // Outline color far from any letter core belongs to the picture.
        if (LANE == 0) region = 0u;
        SYNC();
        for (int i = request.scratch + LANE; i < request.scratch + area; i += LANES)
            if ((scratch[i] & (REGION | INK)) == (REGION | INK)) { scratch[i] |= KEEP; atomicOr(region, 1u); }
        SYNC();
        if (region == 0u) return;
        spread(KEEP, REGION, rim_width + 1, false);
        keep_marked();
    }
    spread(REGION, 0u, request.box_height >= 40 ? 2 : 1, false);
    if (fringes) {
        for (int i = LANE; i < area; i += LANES) {
            uint v = scratch[request.scratch + i];
            if ((v & FRINGE) == 0u || (v & REGION) != 0u) continue;
            bool beside = false;
            for (int k = 0; k < 4 && !beside; ++k) {
                int nx = i % wide + side_x(k), ny = i / wide + side_y(k);
                beside = in_rectangle(nx, ny) && (state_at(nx, ny) & (REGION | INK)) == (REGION | INK);
            }
            if (!beside) scratch[request.scratch + i] = v & ~FRINGE;
        }
        SYNC();
    }
    spread(REGION, NEAR_INK | (fringes ? FRINGE : 0u), 1, false);
    count_region();
}

// One paper color per cell, from the pixels that do not touch the cover. Cells
// under the letters take the mean of their neighbours.
void measure_paper()
{
    for (int c = cell_base + LANE; c < start_base; c += LANES) scratch[c] = 0u;
    for (int i = LANE; i < 4; i += LANES) { band_own[i] = 0u; band_far[i] = 0u; band_foreign[i] = 0u; }
    if (LANE == 0) { inner_own = 0u; inner_far = 0u; texture_sum = 0u; measured_cells = 0u; rough_cells = 0u; }
    SYNC();
    bool voting = request.flat_limit >= 0;
    for (int i = LANE; i < area; i += LANES) {
        int x = i % wide, y = i / wide;
        uint v = state_at(x, y);
        if ((v & REGION) != 0u || touches(x, y, REGION)) continue;
        int c = cell_base + 8 * cell_of(x, y), brightness = luma(v);
        atomicAdd(scratch[c], uint(red(v)));
        atomicAdd(scratch[c + 1], uint(green(v)));
        atomicAdd(scratch[c + 2], uint(blue(v)));
        atomicAdd(scratch[c + 3], 1u);
        atomicAdd(scratch[c + 4], uint(brightness * brightness));
        atomicAdd(scratch[c + 5], uint(brightness));
        if (!voting) continue;
        uint exceeds = distance_of(rgb(v), paper) > request.flat_limit ? 1u : 0u;
        if (in_box(x, y)) { atomicAdd(inner_own, 1u); atomicAdd(inner_far, exceeds); continue; }
        int side = y < box_top ? 0 : y >= box_bottom ? 1 : x < box_left ? 2 : 3;
        // Ink colors out here belong to a neighbouring word.
        if ((v & (NEAR_INK | FRINGE)) != 0u || touches(x, y, NEAR_INK | FRINGE)) { atomicAdd(band_foreign[side], 1u); continue; }
        atomicAdd(band_own[side], 1u);
        atomicAdd(band_far[side], exceeds);
    }
    SYNC();
    // Flat paper on three sides: the cover is the measured paper color.
    bool flat_paper = false;
    if (voting) {
        int sides = 0;
        for (int k = 0; k < 4; ++k)
            if (band_own[k] >= 4u && band_foreign[k] <= band_own[k] && 100u * band_far[k] <= 15u * band_own[k]) ++sides;
        flat_paper = sides >= 3 && (inner_own < 4u || 100u * inner_far <= 15u * inner_own);
    }
    uint least = uint(max(1, request.cell * request.cell / 8));
    uint paper_rgb = uint(paper.x << 16 | paper.y << 8 | paper.z);
    for (int k = LANE; k < cells; k += LANES) {
        int c = cell_base + 8 * k;
        uint n = scratch[c + 3], known = paper_rgb;
        bool present = n >= least;
        if (present) known = PRESENT | ((scratch[c] + n / 2u) / n) << 16 | ((scratch[c + 1] + n / 2u) / n) << 8 | ((scratch[c + 2] + n / 2u) / n);
        if (present && n >= 4u) {
            float mean = float(scratch[c + 5]) / float(n);
            float deviation = sqrt(max(0.0f, float(scratch[c + 4]) / float(n) - mean * mean));
            atomicAdd(texture_sum, uint(deviation * 256.0f));
            atomicAdd(measured_cells, 1u);
            if (deviation > 5.0f) atomicAdd(rough_cells, 1u);
        }
        scratch[c + 6] = flat_paper ? PRESENT | paper_rgb : known;
        scratch[c + 7] = 0u;
    }
    SYNC();
    for (int pass = 0; pass < 64; ++pass) {
        if (LANE == 0) changed = 0u;
        SYNC();
        for (int k = LANE; k < cells; k += LANES) {
            int c = cell_base + 8 * k, cx = k % cell_columns, cy = k / cell_columns, n = 0;
            if ((scratch[c + 6] & PRESENT) != 0u) continue;
            ivec3 total = ivec3(0);
            for (int j = 0; j < 9; ++j) {
                int nx = cx + j % 3 - 1, ny = cy + j / 3 - 1;
                if (nx < 0 || ny < 0 || nx >= cell_columns || ny * cell_columns + nx >= cells) continue;
                uint other = scratch[cell_base + 8 * (ny * cell_columns + nx) + 6];
                if ((other & PRESENT) == 0u) continue;
                total += rgb(other);
                ++n;
            }
            if (n == 0) continue;
            scratch[c + 7] = PRESENT | uint((total.x + n / 2) / n) << 16 | uint((total.y + n / 2) / n) << 8 | uint((total.z + n / 2) / n);
            atomicOr(changed, 1u);
        }
        SYNC();
        bool again = changed != 0u;
        for (int c = cell_base + 8 * LANE; c < start_base; c += 8 * LANES)
            if (scratch[c + 7] != 0u) { scratch[c + 6] = scratch[c + 7]; scratch[c + 7] = 0u; }
        SYNC();
        if (!again) break;
    }
}

void cover_word(int index)
{
    open_cover(index);
    if (LANE == 0) {
        kind = REFUSED; insets = 0; seeds = 0u; region = 0u; two_colors = 0u;
        for (int c = 0; c < 3; ++c) { low[c] = 255; high_color[c] = 0; }
        for (int k = 0; k < 4; ++k) results[4 * index + k] = 0u;
    }
    int contrast = distance_of(ink, paper), to_rim = distance_of(ink, rim);
    int rim_width = colors[request.colors].outline_width;
    bool outlined = colors[request.colors].has_outline == 1 && rim_width >= 1 && rim_width <= 4 && to_rim >= 48;
    if (contrast < 32) return;
    bool measured = request.planes >= 0 && (request.projection.ux != 0.0f || request.projection.uy != 0.0f);
    int seed_limit = max(12, contrast / 4), grow_limit = max(24, contrast / 2), rim_limit = max(24, to_rim / 3);
    for (int i = LANE; i < area; i += LANES) {
        int x = request.x + i % wide, y = request.y + i / wide;
        uint v = screen_pixel(x, y) & 0xffffffu;
        ivec3 color = rgb(v);
        int from_ink = distance_of(color, ink), from_paper = distance_of(color, paper), from_rim = distance_of(color, rim);
        if (from_ink < from_paper) {
            v |= NEAR_INK;
            if (request.planes < 0 && from_ink <= seed_limit) v |= REGION;
            if (from_ink <= grow_limit) v |= GROWS;
        }
        if (outlined && from_rim <= rim_limit && from_rim < from_paper) v |= RIM;
        if (measured && measured_ink(x, y)) v |= REGION;
        if ((v & REGION) != 0u) atomicAdd(seeds, 1u);
        if ((v & NEAR_INK) != 0u) atomicAdd(two_colors, 1u);
        scratch[request.scratch + i] = v;
    }
    SYNC();
    measure_insets(contrast);
    spread(REGION, GROWS | (outlined ? RIM : 0u), (request.planes >= 0 ? 1 : 3) + (outlined ? rim_width + 2 : 0), false);
    count_region();
    if (LANE == 0) {
        if (seeds >= 4u && region * 100u <= uint(area) * (outlined ? 85u : 75u)) kind = GROWN;
        else if (two_colors >= 4u && two_colors * 100u <= uint(area) * 75u) kind = TWO_COLORS;
    }
    SYNC();
    if (kind == REFUSED && seeds >= 4u) thin_region();
    if (kind == REFUSED) return;
    finish_region(outlined, rim_width, contrast);
    if (region == 0u) return;
    measure_paper();
    for (int k = LANE; k < cells; k += LANES) {
        uint color = scratch[cell_base + 8 * k + 6];
        results[paper_base + k] = color & 0xffffffu;
        for (int c = 0; c < 3; ++c) { atomicMin(low[c], channel(color, c)); atomicMax(high_color[c], channel(color, c)); }
    }
    for (int k = LANE; k < mask_stride * high; k += LANES) {
        uint bits = 0u;
        for (int b = 0; b < 32; ++b) {
            int x = (k % mask_stride) * 32 + b;
            if (x < wide && (state_at(x, k / mask_stride) & REGION) != 0u) bits |= 1u << uint(b);
        }
        scratch[mask_base + k] = bits;
        results[request.result + k] = bits;
    }
    SYNC();
    // Paper with texture, as in a photo, gets one color per covered pixel.
    bool uniform_paper = high_color[0] - low[0] <= 4 && high_color[1] - low[1] <= 4 && high_color[2] - low[2] <= 4;
    int ring = colors[request.colors].valid;
    bool flat_ring = request.flat_limit >= 0 && ring >= 0 && ring <= request.flat_limit;
    bool textured = !uniform_paper && !flat_ring && measured_cells > 0u && texture_sum > 1280u * measured_cells && 3u * rough_cells >= measured_cells;
    if (textured) {
        for (int y = LANE; y < high; y += LANES) {
            int own = 0;
            for (int k = 0; k < mask_stride; ++k) own += bitCount(scratch[mask_base + y * mask_stride + k]);
            scratch[start_base + y] = uint(own);
        }
        SYNC();
    }
    if (LANE != 0) return;
    if (textured) {
        uint before = 0u;
        for (int y = 0; y < high; ++y) {
            uint own = scratch[start_base + y];
            scratch[start_base + y] = before;
            before += own;
        }
    }
    results[4 * index] = uint(kind);
    results[4 * index + 1] = uint(insets);
    results[4 * index + 2] = textured ? 1u : 0u;
    results[4 * index + 3] = region;
}
