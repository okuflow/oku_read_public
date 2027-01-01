// Records of the word appearance kernels. GLSL and C++ both include this file,
// so the host and every backend share one layout. Scalars and arrays only.
// The word_*.glsl files are the portable form of cuda/ocr_palette.cu,
// ocr_ink_fit.cu, display_core.cuh and ocr_ink_cover.cu. The comments there
// explain the measurements.

// A word's own frame on the screen, sampled at whole steps along and down.
// Origin and axes are split into whole pixels and a remainder, so 32-bit
// floats place the samples of level text exactly.
struct WordView {
    int x, y;
    float fx, fy;
    int along_x, along_y, down_x, down_y;
    float rest_along_x, rest_along_y, rest_down_x, rest_down_y;
    float warp_x, warp_y;
    float width, height;
    int columns, rows; // width and height, rounded up
};

// A measured palette, as gpu::Colors. The ring replaces `valid` by the spread
// of the paper.
struct Colors {
    int foreground[3];
    int background[3];
    int valid;
    int outline[3];
    int has_outline;
    int outline_width;
};

struct ColorRequest {
    WordView view;
    int step, columns, rows; // body sampling grid
    int radius;              // how far an outline is searched
    int strip;               // width of the expanded surface ring
    int plain;               // no search for outlined lettering
};

struct FitRequest {
    WordView view;
    int colors;              // index of the measured palette
    int flags;               // search flags of gpu::Quad
    int step, columns, rows; // sample grid, zero rows for an unusable frame
    int planes;              // stroke and anchor bits of this fit in the pool
    int scratch;
    float detected_width, first, last; // extent of the detected word along the frame
    int recolor;             // finish: the cover uses the measured core colors
    int tall;                // outline check: least height of an enclosed fill
};

struct InkFit {
    float u0, u1, v0, v1;
    int fitted, complete, reason;
    int left, right, top, bottom;            // retained cells
    int core, core_top, core_bottom;         // dominant foreground band of a retry
    int display;
    int fills;                               // tall light areas that dark ink encloses
    int area, edges, step;
    uint core_rgb, rim_rgb;
    uint letter_count;
    uint letters[16]; // left, right, top, bottom in bytes, lowest first
};

// Inverse of the original sampling grid for one fitted word.
struct Projection {
    float ox, oy, ux, uy, vx, vy, warp_u, warp_v;
};

// One word's cover rectangle. box_* is the drawn box inside it.
struct CoverRequest {
    Projection projection;
    int colors;
    int step, columns, rows, planes; // grid of the accepted fit, planes -1 without one
    int x, y, width, height, cell;
    int box_x, box_y, box_width, box_height;
    int flat_limit;
    int scratch; // one state per pixel, eight values per cell, then for textured
                 // paper the covered pixels before each row and the mask
    int result;  // mask rows of whole words, then one paper color per cell
    int fill;    // one color per masked pixel, for textured paper
};

struct RingRequest {
    int colors, left, top, right, bottom;
};
