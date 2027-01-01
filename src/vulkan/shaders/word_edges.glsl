// Refines the edges of a fitted word to parts of a pixel and keeps its ink as
// two bit planes: the last part of orientedInk() in cuda/ocr_ink_fit.cu.
#include "word_fit_common.glsl"

CONST int UNSEEN = 1 << 30;
SHARED int left, right, top, bottom;
SHARED int edges[4]; // left, right, top, bottom in 1/256 pixel
SHARED int slots[128];

PRIVATE int contrast;
PRIVATE vec3 paper_color, color_step;

// On the line between paper and ink, or on it after a shift of red against
// blue, as ClearType draws the left and right edges of letters.
bool is_blend(uint px, bool subpixel)
{
    if (ink_luma == paper_luma) return false;
    ivec3 c = rgb(px), low = min(paper, ink) - 24, high = max(paper, ink) + 24;
    if (c.x < low.x || c.y < low.y || c.z < low.z || c.x > high.x || c.y > high.y || c.z > high.z) return false;
    float span = float(ink_luma - paper_luma);
    float alpha = clamp(float(luma(px) - paper_luma) / span, 0.0f, 1.0f);
    vec3 color = vec3(c), rest = color - (paper_color + alpha * color_step), size = abs(rest);
    if (max(size.x, max(size.y, size.z)) <= 32.0f) return true;
    if (!subpixel || size.y > 28.0f) return false;
    float norm = color_step.x * color_step.x + color_step.z * color_step.z;
    if (norm < 1.0f) return false;
    float shift = clamp((rest.x * color_step.x - rest.z * color_step.z) / norm, -0.38f, 0.38f);
    float middle = clamp(alpha - shift * (77.0f * color_step.x - 29.0f * color_step.z) / (256.0f * span), 0.0f, 1.0f);
    vec3 cover = vec3(clamp(middle + shift, 0.0f, 1.0f), middle, clamp(middle - shift, 0.0f, 1.0f));
    size = abs(color - (paper_color + cover * color_step));
    return max(size.x, max(size.y, size.z)) <= 28.0f;
}
bool has_contrast(uint px, int parts)
{
    int reached = dark_ink ? paper_luma - luma(px) : luma(px) - paper_luma;
    return contrast > 0 && reached * parts >= contrast;
}
bool inside(int u, int v) { return u >= 0 && v >= 0 && u < view.columns && v < view.rows; }
bool is_refused(int x, int y) { return x >= 0 && y >= 0 && x < columns && y < rows && is_ink(x, y) && !is_kept(x, y); }
bool is_anchor(int x, int y, bool subpixel)
{
    if (ink_at(x, y)) return true;
    if (strict_requested || !strict_ink || !is_kept(x, y)) return false;
    uint px = cell_pixel(x, y);
    return px != 0u && has_contrast(px, 2) && is_blend(px, subpixel);
}
bool on_grid(int u, int v) { return u % grid == 0 && v % grid == 0; }
bool is_full_ink(int u, int v)
{
    if (!inside(u, v) || (on_grid(u, v) && is_refused(u / grid, v / grid))) return false;
    uint px = view_pixel(u, v);
    if (px == 0u || !(dark_ink ? luma(px) < threshold : luma(px) > threshold)) return false;
    return !strict_ink || near_color(px, ink);
}
bool is_soft_edge(int u, int v, bool subpixel)
{
    if (strict_requested || colored_outline || !inside(u, v)) return false;
    if (on_grid(u, v)) {
        int x = u / grid, y = v / grid;
        if (is_ink(x, y) && (!strict_ink || !is_kept(x, y))) return false;
    }
    uint px = view_pixel(u, v);
    return px != 0u && has_contrast(px, 4) && is_blend(px, subpixel);
}
bool is_bright_part(int x, int y, bool subpixel)
{
    if (!is_kept(x, y)) return false;
    uint px = view_pixel(x, y);
    return px != 0u && (near_color(px, ink) || is_blend(px, subpixel));
}
// Follows kept ink outwards from an edge, over gaps of up to max_gap lines.
int follow(int base, int count, int max_gap)
{
    int reached = 0, gap = 0;
    for (int d = 0; d < count; ++d) {
        if (slots[base + d] != 0) { reached = d + 1; gap = 0; }
        else if (++gap > max_gap) break;
    }
    return reached;
}
// The strict core of white text leaves out its soft strokes. Take them back.
void extend_bright(bool level_rows, bool level_columns)
{
    int height = bottom - top + 1, limit = min(64, max(3, height));
    int before = min(limit, left), after = min(limit, columns - 1 - right);
    for (int i = LANE; i < 128; i += LANES) slots[i] = 0;
    SYNC();
    for (int k = LANE; k < (before + after) * height; k += LANES) {
        int line = k / height, y = top + k % height;
        int x = line < before ? left - 1 - line : right + 1 + line - before;
        if (is_bright_part(x, y, level_rows)) atomicOr(slots[line < before ? line : 64 + line - before], 1);
    }
    SYNC();
    if (LANE == 0) { left -= follow(0, before, 2); right += follow(64, after, 2); }
    SYNC();
    limit = min(64, max(2, height / 2));
    before = min(limit, top);
    after = min(limit, rows - 1 - bottom);
    int width = right - left + 1;
    for (int i = LANE; i < 128; i += LANES) slots[i] = 0;
    SYNC();
    for (int k = LANE; k < (before + after) * width; k += LANES) {
        int line = k / width, x = left + k % width;
        int y = line < before ? top - 1 - line : bottom + 1 + line - before;
        if (is_bright_part(x, y, level_columns)) atomicOr(slots[line < before ? line : 64 + line - before], 1);
    }
    SYNC();
    if (LANE == 0) { top -= follow(0, before, 0); bottom += follow(64, after, (request.flags & NO_DETACHED) == 0 ? 1 : 0); }
    SYNC();
}
// The outer side of the screen pixel that one edge cell reaches.
void measure_edge(int edge, int x, int y, bool subpixel)
{
    if (!is_anchor(x, y, subpixel)) return;
    int step_u = side_x(edge), step_v = side_y(edge), u = x * grid, v = y * grid;
    bool closed = is_refused(x + step_u, y + step_v);
    if (!closed)
        for (int k = 1; k < grid && is_full_ink(u + step_u, v + step_v); ++k) { u += step_u; v += step_v; }
    if (!closed && is_soft_edge(u + step_u, v + step_v, subpixel)) { u += step_u; v += step_v; }
    int sx, sy;
    float rest_x, rest_y;
    if (!view_point(u, v, sx, sy, rest_x, rest_y)) return;
    float area = view.width * view.height;
    float xu = float(view.along_x) + view.rest_along_x + view.warp_x * float(v) / area;
    float xv = float(view.down_x) + view.rest_down_x + view.warp_x * float(u) / area;
    float yu = float(view.along_y) + view.rest_along_y + view.warp_y * float(v) / area;
    float yv = float(view.down_y) + view.rest_down_y + view.warp_y * float(u) / area;
    float det = xu * yv - xv * yu;
    if (!(abs(det) >= 0.5f)) return;
    float low = 1e6f, high = -1e6f;
    for (int corner = 0; corner < 4; ++corner) {
        float ex = float(corner & 1) - rest_x, ey = float(corner >> 1) - rest_y;
        float beyond = edge < 2 ? (yv * ex - xv * ey) / det : (xu * ey - yu * ex) / det;
        low = min(low, beyond);
        high = max(high, beyond);
    }
    int base = (edge < 2 ? u : v) * 256;
    if (edge % 2 == 0) atomicMin(edges[edge], base + int(floor(low * 256.0f)));
    else atomicMax(edges[edge], base + int(ceil(high * 256.0f)));
}

void refine_edges(int index)
{
    bool open = open_request(index);
    if (!open || fits[index].fitted == 0) return;
    has_core = fits[index].core != 0;
    band_first = fits[index].core_top;
    band_last = fits[index].core_bottom;
    contrast = dark_ink ? paper_luma - ink_luma : ink_luma - paper_luma;
    paper_color = vec3(paper);
    color_step = vec3(ink - paper);
    bool level_rows = abs(float(view.along_x) + view.rest_along_x) >= abs(float(view.along_y) + view.rest_along_y);
    bool level_columns = abs(float(view.down_x) + view.rest_down_x) >= abs(float(view.down_y) + view.rest_down_y);
    if (LANE == 0) {
        left = fits[index].left;
        right = fits[index].right;
        top = fits[index].top;
        bottom = fits[index].bottom;
        edges[0] = UNSEEN;
        edges[1] = -UNSEEN;
        edges[2] = UNSEEN;
        edges[3] = -UNSEEN;
    }
    SYNC();
    if (bright_core && !strict_requested && grid == 1) extend_bright(level_rows, level_columns);
    int high = bottom - top + 1, wide = right - left + 1;
    for (int k = LANE; k < 2 * (high + wide); k += LANES) {
        if (k < 2 * high) measure_edge(k / high, k < high ? left : right, top + k % high, level_rows);
        else measure_edge(2 + (k - 2 * high) / wide, left + (k - 2 * high) % wide, k < 2 * high + wide ? top : bottom, level_columns);
    }
    // The ink for the measurements and the cover, over the whole grid.
    for (int word = LANE; word < plane_words; word += LANES) {
        int y = word / stride, first = (word % stride) * 32;
        uint strokes = 0u, anchors = 0u;
        uint bits = y >= top && y <= bottom ? scratch[ink_plane + word] : 0u;
        for (; bits != 0u; bits &= bits - 1u) {
            int k = findLSB(bits), x = first + k;
            if (x < left || x > right) continue;
            bool anchor = ink_at(x, y);
            if (anchor) anchors |= 1u << uint(k);
            if (strict_requested ? anchor : is_kept(x, y)) strokes |= 1u << uint(k);
        }
        scratch[request.planes + word] = strokes;
        scratch[request.planes + plane_words + word] = anchors;
    }
    SYNC();
    if (LANE != 0) return;
    float s = float(grid), pad = 0.4f, v0 = fits[index].v0, v1 = fits[index].v1;
    float bu0 = float(left) * s, bu1 = min(view.width, float(right) * s + s);
    float bv0 = float(top) * s, bv1 = min(view.height, float(bottom) * s + s);
    float nu0 = edges[0] != UNSEEN ? min(bu0, max(bu0 - s - 2.0f, float(edges[0]) / 256.0f)) : bu0;
    float nu1 = edges[1] != -UNSEEN ? max(bu1 - s, min(bu1 + 2.0f + pad, float(edges[1]) / 256.0f + pad)) : bu1;
    float nv0 = edges[2] != UNSEEN ? min(bv0, max(bv0 - s - 2.0f, float(edges[2]) / 256.0f)) : bv0;
    float nv1 = edges[3] != -UNSEEN ? max(bv1 - s, min(bv1 + 2.0f + pad, float(edges[3]) / 256.0f + pad)) : bv1;
    nu0 = max(0.0f, nu0);
    nu1 = min(view.width, nu1);
    nv0 = max(v0 >= 1.0f ? 1.0f : 0.0f, nv0);
    nv1 = min(v1 <= view.height - 1.0f ? view.height - 1.0f : view.height, nv1);
    if (nu1 > nu0 && nv1 > nv0) {
        fits[index].u0 = nu0;
        fits[index].u1 = nu1;
        fits[index].v0 = nv0;
        fits[index].v1 = nv1;
    }
    fits[index].left = left;
    fits[index].right = right;
    fits[index].top = top;
    fits[index].bottom = bottom;
    // Display type gets a second, exact measurement of its letter core. Near
    // body size a few shadow pixels would upset it, and an outline close to
    // the paper color cannot be told from a soft shadow.
    float fit_height = fits[index].v1 - fits[index].v0;
    bool vivid = chroma(ink) >= 60;
    bool display = has_outline ? distance_of(paper, rim) > 84 && (vivid || fit_height >= 25.0f)
                               : ((request.flags >> 8) & 255) >= 2 && fit_height >= 38.0f && (dark_ink || vivid);
    fits[index].display = display && bottom - top >= 7 && right - left >= 3 ? 1 : 0;
}
