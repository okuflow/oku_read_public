// Shared helpers of the word kernels. A kernel runs one word per workgroup.
// Each lane takes every LANES-th item, and barriers end each phase. On the CPU
// a kernel is a C++ struct with one lane, see src/cpu/word_kernels.cpp.
#ifndef OKUREAD_KERNEL_HOST
#define CONST const
#define SHARED shared
#define PRIVATE
#define OUT(T) out T
#define INOUT(T) inout T
#define LANES 64
#define LANE int(gl_LocalInvocationIndex)
#define SYNC() memoryBarrierBuffer(); memoryBarrierShared(); barrier()
#endif

// Pixels are 0x1RRGGBB, and zero outside the screen. Protected areas are white.
uint screen_pixel(int x, int y)
{
    if (x < 0 || y < 0 || x >= p.width || y >= p.height) return 0u;
    for (int i = 0; i < p.masks; ++i) {
        int dx = x - masks[4 * i], dy = y - masks[4 * i + 1];
        if (dx >= 0 && dy >= 0 && dx < masks[4 * i + 2] && dy < masks[4 * i + 3]) return 0x1ffffffu;
    }
    return 0x1000000u | (pixels[y * p.width + x] & 0xffffffu);
}
int red(uint px) { return int((px >> 16) & 255u); }
int green(uint px) { return int((px >> 8) & 255u); }
int blue(uint px) { return int(px & 255u); }
int channel(uint px, int c) { return int((px >> uint(16 - 8 * c)) & 255u); }
ivec3 rgb(uint px) { return ivec3(red(px), green(px), blue(px)); }
int luma(uint px) { return (77 * red(px) + 150 * green(px) + 29 * blue(px)) >> 8; }
int luma(ivec3 c) { return (77 * c.x + 150 * c.y + 29 * c.z) >> 8; }
int largest(ivec3 c) { return max(c.x, max(c.y, c.z)); }
int smallest(ivec3 c) { return min(c.x, min(c.y, c.z)); }
int chroma(ivec3 c) { return largest(c) - smallest(c); }
int distance_of(ivec3 a, ivec3 b) { return largest(abs(a - b)); }
bool near_color(uint px, ivec3 color) { return px != 0u && distance_of(rgb(px), color) <= 24; }
int ceil_div(int a, int b) { return (a + b - 1) / b; }
// The four direct neighbours: left, right, up, down.
int side_x(int k) { return k == 0 ? -1 : k == 1 ? 1 : 0; }
int side_y(int k) { return k == 2 ? -1 : k == 3 ? 1 : 0; }
