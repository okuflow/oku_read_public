// How far the paper right around one drawn box is from its measured color:
// paperRing() in cuda/ocr_palette.cu. Replaces the valid mark of the palette.
#include "word_common.glsl"

SHARED uint distances[256];

void measure_ring(int index)
{
    RingRequest request = requests[index];
    for (int i = LANE; i < 256; i += LANES) distances[i] = 0u;
    SYNC();
    int w = request.right - request.left, h = request.bottom - request.top;
    bool usable = colors[request.colors].valid == 1 && w >= 1 && h >= 1 && w <= 8192 && h <= 8192;
    ivec3 paper = ivec3(colors[request.colors].background[0], colors[request.colors].background[1], colors[request.colors].background[2]);
    // Two rows above and below, two pixels wider than the box on both sides,
    // and two columns on the left and right.
    int line = w + 4, level = 4 * line, total = usable ? level + 4 * h : 0;
    for (int i = LANE; i < total; i += LANES) {
        int k = i < level ? i / line : (i - level) / h;
        int beside = k < 2 ? k - 2 : k - 2 + (i < level ? h : w);
        int x = i < level ? i % line - 2 : beside, y = i < level ? beside : (i - level) % h;
        uint px = screen_pixel(request.left + x, request.top + y);
        if (px != 0u) atomicAdd(distances[min(distance_of(rgb(px), paper), 254)], 1u);
    }
    SYNC();
    if (LANE != 0) return;
    uint samples = 0u, seen = 0u;
    for (int i = 0; i < 255; ++i) samples += distances[i];
    int spread = 255;
    if (samples >= 8u)
        for (int i = 0; i < 255; ++i) {
            seen += distances[i];
            if (seen >= (samples * 85u + 99u) / 100u) { spread = i; break; }
        }
    colors[request.colors].valid = spread;
}
