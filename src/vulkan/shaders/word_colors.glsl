// Ink, paper and outline colors of one word: colors() of cuda/ocr_palette.cu.
#include "word_common.glsl"
#include "word_view.glsl"

SHARED uint hist[1536]; // [side][channel][value], reused by every pass
SHARED uint luma_hist[512];
SHARED uint body_sum, body_valid;
SHARED uint body_counts[2], ring_counts[2], corner_votes[2];
SHARED uint side_counts[8], side_totals[4]; // [edge][side]
SHARED uint width_sum, width_count, rim_count, hue_bins[12], win_hits;
SHARED int threshold, endpoints[2], ink_side, adjacent, winner;
SHARED int body_r[2], body_g[2], body_b[2];
SHARED int ink_r, ink_g, ink_b, paper_r, paper_g, paper_b;
SHARED int measured_valid, outlined;

PRIVATE ColorRequest request;

int median(int base, uint count)
{
    uint total = 0u;
    for (int value = 0; value < 256; ++value) {
        total += hist[base + value];
        if (total > count / 2u) return value;
    }
    return 0;
}
void count_color(int side, uint px)
{
    atomicAdd(hist[768 * side + red(px)], 1u);
    atomicAdd(hist[768 * side + 256 + green(px)], 1u);
    atomicAdd(hist[768 * side + 512 + blue(px)], 1u);
}
void clear_colors()
{
    for (int i = LANE; i < 1536; i += LANES) hist[i] = 0u;
}
void clear_ring()
{
    clear_colors();
    for (int i = LANE; i < 8; i += LANES) side_counts[i] = 0u;
    for (int i = LANE; i < 4; i += LANES) side_totals[i] = 0u;
    for (int i = LANE; i < 2; i += LANES) ring_counts[i] = 0u;
}
ivec3 body_color(int side) { return ivec3(body_r[side], body_g[side], body_b[side]); }
int side_of(uint px) { return luma(px) < threshold ? 0 : 1; }
uint body_pixel(int i) { return view_pixel((i % request.columns) * request.step, (i / request.columns) * request.step); }
void count_edge(int edge, int x, int y, int w, int h)
{
    int sw = (w + 1) / 2, sh = (h + 1) / 2;
    for (int i = LANE; i < sw * sh; i += LANES) {
        uint px = view_pixel(x + (i % sw) * 2, y + (i / sw) * 2);
        if (px == 0u) continue;
        int side = side_of(px);
        atomicAdd(side_totals[edge], 1u);
        if (!near_color(px, body_color(side))) continue;
        atomicAdd(side_counts[2 * edge + side], 1u);
        atomicAdd(ring_counts[side], 1u);
        count_color(side, px);
    }
}
// The pixels right around the word outrank a wider ring.
int adjacent_background()
{
    for (int color = 0; color < 2; ++color) {
        bool all_sides = true;
        for (int edge = 0; edge < 4; ++edge)
            all_sides = all_sides && side_totals[edge] >= 3u && side_counts[2 * edge + color] * 4u >= side_totals[edge] * 3u;
        if (all_sides) return color;
    }
    return -1;
}
int expanded_background(OUT(bool) use_ring)
{
    int first = 0, second = 0;
    for (int edge = 0; edge < 4; ++edge) {
        if (side_totals[edge] < 3u) continue;
        if (side_counts[2 * edge] * 4u >= side_totals[edge] * 3u) ++first;
        if (side_counts[2 * edge + 1] * 4u >= side_totals[edge] * 3u) ++second;
    }
    use_ring = true;
    if (first >= 3 && corner_votes[0] >= 2u) return 0;
    if (second >= 3 && corner_votes[1] >= 2u) return 1;
    use_ring = false;
    if (corner_votes[0] != corner_votes[1] && (corner_votes[0] >= 2u || corner_votes[1] >= 2u))
        return corner_votes[0] > corner_votes[1] ? 0 : 1;
    return body_counts[0] <= body_counts[1] ? 1 : 0;
}
int hue_bin(ivec3 c)
{
    int x = 2 * c.x - c.y - c.z, y = c.y - c.z;
    if (x == 0 && y == 0) return -1;
    int half_turn = 0;
    if (y < 0 || (y == 0 && x < 0)) { x = -x; y = -y; half_turn = 6; }
    if (x > 0) return half_turn + (3 * y < x ? 0 : y < x ? 1 : 2);
    return half_turn + (y > -x ? 3 : 3 * y > -x ? 4 : 5);
}
bool in_hue_pair(int bin, int first) { return first >= 0 && bin >= 0 && (bin == first || bin == (first + 1) % 12); }

// What the outline search looks for. Set from the measured palette.
PRIVATE int rim_kind, rim_limit, bright_limit, dark_luma;
PRIVATE ivec3 dark, bright, rim_color;

// A color's rest beside the line from the dark to the bright color.
vec3 off_line(ivec3 color, OUT(float) along)
{
    vec3 s = vec3(bright - dark), d = vec3(color - dark);
    float length2 = dot(s, s);
    along = 0.0f;
    if (length2 < 100.0f) return vec3(0.0f);
    along = clamp(dot(d, s) / length2, 0.0f, 1.0f);
    return d - along * s;
}
float beside_line(ivec3 color)
{
    float along;
    vec3 r = abs(off_line(color, along));
    return max(r.x, max(r.y, r.z));
}
bool is_rim(uint px)
{
    if (px == 0u) return false;
    if (rim_kind == 1) return near_color(px, rim_color) || (luma(px) <= rim_limit && chroma(rgb(px)) <= 60);
    if (rim_kind == 2) return luma(px) <= rim_limit && beside_line(rgb(px)) < 45.0f;
    return luma(px) <= rim_limit && chroma(rgb(px)) <= 60;
}
bool in_word(int x, int y) { return x >= 0 && y >= 0 && x < view.columns && y < view.rows; }
// Dark rims in the four directions, and the widths of those that end.
uint rims_around(int x, int y, OUT(uvec4) widths)
{
    uint found = 0u;
    widths = uvec4(0u);
    for (int side = 0; side < 4; ++side) {
        int dx = side_x(side), dy = side_y(side);
        for (int away = 1; away <= request.radius; ++away) {
            int ex = x + dx * away, ey = y + dy * away;
            if (!in_word(ex, ey)) break;
            if (!is_rim(view_pixel(ex, ey))) continue;
            found |= 1u << uint(side);
            uint wide = 1u;
            for (int extra = 1; extra <= 5; ++extra) {
                int nx = ex + dx * extra, ny = ey + dy * extra;
                if (!in_word(nx, ny)) break;
                if (is_rim(view_pixel(nx, ny))) { ++wide; continue; }
                if (side == 0) widths.x = wide;
                else if (side == 1) widths.y = wide;
                else if (side == 2) widths.z = wide;
                else widths.w = wide;
                break;
            }
            break;
        }
    }
    return found;
}
void count_width(uint wide)
{
    if (wide == 0u) return;
    atomicAdd(width_sum, wide);
    atomicAdd(width_count, 1u);
}
void count_widths(uvec4 widths) { count_width(widths.x); count_width(widths.y); count_width(widths.z); count_width(widths.w); }
bool opposite(uint rims) { return (rims & 3u) == 3u || (rims & 12u) == 12u; }
int outline_width() { return width_count != 0u ? clamp(int((width_sum + width_count / 2u) / width_count), 1, 4) : 2; }
void clear_outline()
{
    clear_colors();
    for (int i = LANE; i < 2; i += LANES) ring_counts[i] = 0u;
    for (int i = LANE; i < 12; i += LANES) hue_bins[i] = 0u;
    if (LANE == 0) { width_sum = 0u; width_count = 0u; rim_count = 0u; win_hits = 0u; winner = -1; }
}
void store_palette(int index, ivec3 ink, ivec3 paper, int valid)
{
    colors[index].foreground[0] = ink.x;
    colors[index].foreground[1] = ink.y;
    colors[index].foreground[2] = ink.z;
    colors[index].background[0] = paper.x;
    colors[index].background[1] = paper.y;
    colors[index].background[2] = paper.z;
    colors[index].valid = valid;
}
void store_outline(int index, ivec3 rim, int has_outline, int wide)
{
    colors[index].outline[0] = rim.x;
    colors[index].outline[1] = rim.y;
    colors[index].outline[2] = rim.z;
    colors[index].has_outline = has_outline;
    colors[index].outline_width = wide;
}

// A light core whose dark outline was measured as the ink.
void find_light_core(int index, ivec3 ink, ivec3 paper)
{
    clear_outline();
    SYNC();
    rim_kind = 1;
    rim_color = ink;
    rim_limit = min(75, luma(paper) - 45);
    bright_limit = max(224, luma(paper) + 24);
    for (int i = LANE; i < request.columns * request.rows; i += LANES) {
        uint core = body_pixel(i);
        if (core == 0u || smallest(rgb(core)) < bright_limit) continue;
        atomicAdd(ring_counts[1], 1u);
        uvec4 widths;
        uint rims = rims_around((i % request.columns) * request.step, (i / request.columns) * request.step, widths);
        count_widths(widths);
        if (!opposite(rims)) continue;
        atomicAdd(ring_counts[0], 1u);
        count_color(0, core);
    }
    SYNC();
    if (LANE == 0 && ring_counts[0] >= 8u && ring_counts[0] * 10u >= ring_counts[1] * 7u) {
        ivec3 core = ivec3(median(0, ring_counts[0]), median(256, ring_counts[0]), median(512, ring_counts[0]));
        if (luma(core) - luma(paper) >= 24) {
            store_palette(index, core, paper, 1);
            store_outline(index, ink, 1, outline_width());
            outlined = 1;
        }
    }
    SYNC();
}

// A dark sub-pixel fringe touches the stroke, the bright end, or a fringe of
// the opposite color. A caption's core touches its own color and its outline.
bool is_fringe(int x, int y, uint core)
{
    int sx, sy;
    float rx, ry, along;
    if (!view_point(x, y, sx, sy, rx, ry)) return false;
    vec3 own = off_line(rgb(core), along);
    for (int k = 0; k < 4; ++k) {
        uint px = screen_pixel(sx + side_x(k), sy + side_y(k));
        if (px == 0u) continue;
        vec3 other = off_line(rgb(px), along);
        vec3 size = abs(other);
        float off = max(size.x, max(size.y, size.z));
        if ((off < 45.0f && along >= 0.5f) || (off >= 20.0f && dot(other, own) < 0.0f)) return true;
    }
    return false;
}
bool is_third_color(uint px)
{
    return px != 0u && chroma(rgb(px)) >= 70 && luma(px) >= dark_luma + 15 && beside_line(rgb(px)) >= 55.0f;
}
void find_colored_core(int index, ivec3 ink, ivec3 paper)
{
    bool dark_paper = luma(paper) <= 55 && luma(ink) >= 85;
    dark = dark_paper ? paper : ink;
    bright = dark_paper ? ink : paper;
    dark_luma = luma(dark);
    rim_kind = 2;
    rim_limit = min(55, dark_luma + 28);
    // Dark paper is a caption's outline only with a bright surface around it.
    bool surrounded = true;
    if (dark_paper) {
        int bright_sides = 0;
        uint bright_ring = 0u, dark_ring = 0u;
        for (int edge = 0; edge < 4; ++edge) {
            bright_ring += side_counts[2 * edge + 1];
            dark_ring += side_counts[2 * edge];
            if (side_totals[edge] >= 4u && 4u * side_counts[2 * edge + 1] >= 3u * side_totals[edge]) ++bright_sides;
        }
        surrounded = adjacent < 0 && bright_sides >= 3 && bright_ring > dark_ring && distance_of(bright, body_color(1)) <= 24;
    }
    clear_outline();
    SYNC();
    int count = request.columns * request.rows;
    if (surrounded) {
        for (int i = LANE; i < count; i += LANES) {
            int x = (i % request.columns) * request.step, y = (i / request.columns) * request.step;
            uint core = view_pixel(x, y);
            if (is_rim(core)) { atomicAdd(rim_count, 1u); count_color(1, core); }
            if (!is_third_color(core)) continue;
            atomicAdd(ring_counts[1], 1u);
            if (is_fringe(x, y, core)) continue;
            uvec4 widths;
            if (!opposite(rims_around(x, y, widths))) continue;
            atomicAdd(ring_counts[0], 1u);
            int bin = hue_bin(rgb(core));
            if (bin >= 0) atomicAdd(hue_bins[bin], 1u);
        }
    }
    SYNC();
    // One color: four fifths of the cores lie in one sixth of the circle.
    if (LANE == 0 && ring_counts[0] >= uint(max(24, count / 16)) && ring_counts[0] * 10u >= ring_counts[1] * 6u) {
        int best = -1;
        uint most = 0u;
        for (int bin = 0; bin < 12; ++bin) {
            uint hits = hue_bins[bin] + hue_bins[(bin + 1) % 12];
            if (hits > most) { most = hits; best = bin; }
        }
        if (best >= 0 && 5u * most >= 4u * ring_counts[0]) winner = best;
    }
    SYNC();
    if (winner >= 0) {
        for (int i = LANE; i < count; i += LANES) {
            int x = (i % request.columns) * request.step, y = (i / request.columns) * request.step;
            uint core = view_pixel(x, y);
            if (!is_third_color(core) || !in_hue_pair(hue_bin(rgb(core)), winner) || is_fringe(x, y, core)) continue;
            uvec4 widths;
            uint rims = rims_around(x, y, widths);
            if (!opposite(rims)) continue;
            atomicAdd(win_hits, 1u);
            count_color(0, core);
            if ((rims & 3u) == 3u) { count_width(widths.x); count_width(widths.y); }
            if ((rims & 12u) == 12u) { count_width(widths.z); count_width(widths.w); }
        }
    }
    SYNC();
    if (LANE == 0 && win_hits > 0u) {
        // Edge pixels pull the bright channels down. Take their upper quartile.
        ivec3 core = ivec3(median(0, win_hits), median(256, win_hits), median(512, win_hits));
        int top = largest(core);
        for (int c = 0; c < 3; ++c) {
            if ((c == 0 ? core.x : c == 1 ? core.y : core.z) < top - 16) continue;
            uint seen = 0u;
            for (int value = 0; value < 256; ++value) {
                seen += hist[256 * c + value];
                if (seen <= (win_hits * 3u) / 4u) continue;
                if (c == 0) core.x = value;
                else if (c == 1) core.y = value;
                else core.z = value;
                break;
            }
        }
        if (chroma(core) >= 70 && beside_line(core) >= 55.0f && in_hue_pair(hue_bin(core), winner)) {
            ivec3 rim = rim_count >= 8u ? ivec3(median(768, rim_count), median(1024, rim_count), median(1280, rim_count)) : dark;
            store_palette(index, core, bright, 1);
            store_outline(index, rim, 1, outline_width());
            outlined = 1;
        }
    }
    SYNC();
}

// The ink is already light or colored. Record a dark rim around it.
bool is_ink_core(uint px, ivec3 ink, bool white)
{
    if (px == 0u) return false;
    if (white) return smallest(rgb(px)) >= 210;
    return chroma(rgb(px)) >= 50 && distance_of(rgb(px), ink) <= 45;
}
void find_outline(int index, ivec3 ink, int limit)
{
    clear_outline();
    SYNC();
    rim_kind = 3;
    rim_limit = limit;
    bool white = smallest(ink) >= 210;
    for (int i = LANE; i < request.columns * request.rows; i += LANES) {
        uint px = body_pixel(i);
        if (is_rim(px)) { atomicAdd(rim_count, 1u); count_color(1, px); }
        if (!is_ink_core(px, ink, white)) continue;
        atomicAdd(ring_counts[1], 1u);
        uvec4 widths;
        uint rims = rims_around((i % request.columns) * request.step, (i / request.columns) * request.step, widths);
        count_widths(widths);
        if (opposite(rims)) atomicAdd(ring_counts[0], 1u);
    }
    SYNC();
    if (LANE == 0 && ring_counts[0] >= 8u && ring_counts[0] * 10u >= ring_counts[1] * 5u && rim_count >= 8u)
        store_outline(index, ivec3(median(768, rim_count), median(1024, rim_count), median(1280, rim_count)), 1, outline_width());
}

void measure_colors(int index)
{
    request = requests[index];
    view = request.view;
    if (LANE == 0) {
        store_palette(index, ivec3(0), ivec3(255), 0);
        store_outline(index, ivec3(0), 0, 0);
    }
    if (request.rows == 0) return;
    for (int i = LANE; i < 512; i += LANES) luma_hist[i] = 0u;
    clear_ring();
    if (LANE == 0) {
        body_sum = 0u; body_valid = 0u; adjacent = -1; outlined = 0; measured_valid = 0;
        body_counts[0] = 0u; body_counts[1] = 0u; corner_votes[0] = 0u; corner_votes[1] = 0u;
    }
    SYNC();
    int count = request.columns * request.rows, w = view.columns, h = view.rows;
    uint sum = 0u, valid = 0u;
    for (int i = LANE; i < count; i += LANES) {
        uint px = body_pixel(i);
        if (px != 0u) { sum += uint(luma(px)); ++valid; }
    }
    atomicAdd(body_sum, sum);
    atomicAdd(body_valid, valid);
    SYNC();
    if (LANE == 0) threshold = body_valid != 0u ? int(body_sum / body_valid) : 0;
    SYNC();
    for (int i = LANE; i < count; i += LANES) {
        uint px = body_pixel(i);
        if (px == 0u) continue;
        int side = side_of(px);
        atomicAdd(body_counts[side], 1u);
        atomicAdd(luma_hist[256 * side + luma(px)], 1u);
        count_color(side, px);
    }
    SYNC();
    if (body_counts[0] == 0u || body_counts[1] == 0u) return;
    if (LANE == 0) {
        for (int side = 0; side < 2; ++side) {
            body_r[side] = median(768 * side, body_counts[side]);
            body_g[side] = median(768 * side + 256, body_counts[side]);
            body_b[side] = median(768 * side + 512, body_counts[side]);
            // Opaque ink is the darker or lighter quarter.
            uint total = 0u;
            endpoints[side] = side == 0 ? 0 : 255;
            for (int i = 0; i < 256; ++i) {
                int value = side == 0 ? i : 255 - i;
                total += luma_hist[256 * side + value];
                if (total >= (body_counts[side] + 3u) / 4u) { endpoints[side] = value; break; }
            }
        }
        if (w >= 3 && h >= 3)
            for (int corner = 0; corner < 4; ++corner) {
                int left = corner % 2 != 0 ? w - 3 : 0, top = corner / 2 != 0 ? h - 3 : 0;
                int first = 0, second = 0;
                for (int k = 0; k < 9; ++k) {
                    uint px = view_pixel(left + k % 3, top + k / 3);
                    if (px == 0u) continue;
                    int side = side_of(px);
                    if (!near_color(px, body_color(side))) continue;
                    if (side == 0) ++first;
                    else ++second;
                }
                if (first >= 5) ++corner_votes[0];
                if (second >= 5) ++corner_votes[1];
            }
    }
    SYNC();
    clear_colors();
    SYNC();
    count_edge(0, 0, -1, w, 1);
    count_edge(1, 0, h, w, 1);
    count_edge(2, -1, 0, 1, h);
    count_edge(3, w, 0, 1, h);
    SYNC();
    if (LANE == 0) {
        adjacent = adjacent_background();
        if (adjacent >= 0) {
            ink_side = 1 - adjacent;
            paper_r = median(768 * adjacent, ring_counts[adjacent]);
            paper_g = median(768 * adjacent + 256, ring_counts[adjacent]);
            paper_b = median(768 * adjacent + 512, ring_counts[adjacent]);
        }
    }
    SYNC();
    if (adjacent < 0) {
        clear_ring();
        SYNC();
        int m = request.strip;
        count_edge(0, 0, -m, w, m);
        count_edge(1, 0, h, w, m);
        count_edge(2, -m, 0, m, h);
        count_edge(3, w, 0, m, h);
        SYNC();
        if (LANE == 0) {
            bool use_ring;
            int paper = expanded_background(use_ring);
            ink_side = 1 - paper;
            bool ring = use_ring && ring_counts[paper] >= 8u;
            paper_r = ring ? median(768 * paper, ring_counts[paper]) : body_r[paper];
            paper_g = ring ? median(768 * paper + 256, ring_counts[paper]) : body_g[paper];
            paper_b = ring ? median(768 * paper + 512, ring_counts[paper]) : body_b[paper];
        }
    }
    SYNC();
    clear_colors();
    if (LANE == 0) ring_counts[0] = 0u;
    SYNC();
    for (int i = LANE; i < count; i += LANES) {
        uint px = body_pixel(i);
        if (px == 0u || side_of(px) != ink_side) continue;
        int value = luma(px);
        if (ink_side == 0 ? value > endpoints[0] : value < endpoints[1]) continue;
        atomicAdd(ring_counts[0], 1u);
        count_color(ink_side, px);
    }
    SYNC();
    if (LANE == 0) {
        ink_r = median(768 * ink_side, ring_counts[0]);
        ink_g = median(768 * ink_side + 256, ring_counts[0]);
        ink_b = median(768 * ink_side + 512, ring_counts[0]);
        measured_valid = ring_counts[0] > 0u ? 1 : 0;
        store_palette(index, ivec3(ink_r, ink_g, ink_b), ivec3(paper_r, paper_g, paper_b), measured_valid);
    }
    SYNC();
    if (request.plain != 0 || measured_valid == 0) return;
    ivec3 ink = ivec3(ink_r, ink_g, ink_b), paper = ivec3(paper_r, paper_g, paper_b);
    int ink_luma = luma(ink), paper_luma = luma(paper);
    if (ink_luma <= 80 && paper_luma >= 80 && paper_luma <= 235) find_light_core(index, ink, paper);
    if (outlined == 0 && h >= 16 && ((ink_luma <= 80 && paper_luma >= 70) || (paper_luma <= 55 && ink_luma >= 85)))
        find_colored_core(index, ink, paper);
    if (outlined == 0 && h >= 16 && paper_luma >= 55) {
        int limit = min(70, min(ink_luma - 70, paper_luma - 28));
        if ((smallest(ink) >= 210 || chroma(ink) >= 70) && limit >= 15) find_outline(index, ink, limit);
    }
}
