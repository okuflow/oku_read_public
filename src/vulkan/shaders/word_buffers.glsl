// Buffers of the word kernels. REQUEST is the record of one workgroup.
#include "word_types.glsl"
layout(local_size_x = 64) in;
layout(binding = 0, std430) readonly buffer Screen { uint pixels[]; };
layout(binding = 1, std430) readonly buffer Masks { int masks[]; };
layout(binding = 2, std430) coherent buffer Palettes { Colors colors[]; };
layout(binding = 3, std430) readonly buffer Requests { REQUEST requests[]; };
#if defined(WORD_FIT)
layout(binding = 4, std430) coherent buffer Fits { InkFit fits[]; };
layout(binding = 5, std430) coherent buffer Scratch { uint scratch[]; };
#elif defined(WORD_COVER)
// Four entries per word: kind, insets, textured, masked pixels. Then the
// mask, paper colors and fill at the places each request names.
layout(binding = 4, std430) coherent buffer Results { uint results[]; };
layout(binding = 5, std430) coherent buffer Scratch { uint scratch[]; };
layout(binding = 6, std430) readonly buffer Planes { uint planes[]; };
#endif
layout(push_constant) uniform Params { int width, height, masks, first; } p; // first: request of workgroup 0
