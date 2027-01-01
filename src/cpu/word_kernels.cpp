// The word appearance kernels on the CPU. Each kernel file becomes a struct,
// with its shared and private variables as members and one lane per word. The
// small types below give the GLSL text its meaning in C++.
#include "../gpu/word_kernels.hpp"
#include "parallel_for.hpp"
#include <bit>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace okuread::gpu_ocr {
namespace word {
namespace {
struct ivec3 {
    int x{}, y{}, z{};
    ivec3() = default;
    explicit ivec3(int v) : x(v), y(v), z(v) {}
    ivec3(int a, int b, int c) : x(a), y(b), z(c) {}
    explicit ivec3(struct vec3 v);
};
struct vec3 {
    float x{}, y{}, z{};
    vec3() = default;
    explicit vec3(float v) : x(v), y(v), z(v) {}
    vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    explicit vec3(ivec3 v) : x(float(v.x)), y(float(v.y)), z(float(v.z)) {}
};
inline ivec3::ivec3(vec3 v) : x(int(v.x)), y(int(v.y)), z(int(v.z)) {}
struct uvec4 {
    uint x{}, y{}, z{}, w{};
    uvec4() = default;
    explicit uvec4(uint v) : x(v), y(v), z(v), w(v) {}
};
inline ivec3 operator-(ivec3 a, ivec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline ivec3 operator-(ivec3 a, int b) { return {a.x - b, a.y - b, a.z - b}; }
inline ivec3 operator+(ivec3 a, int b) { return {a.x + b, a.y + b, a.z + b}; }
inline ivec3& operator+=(ivec3& a, ivec3 b) { a = {a.x + b.x, a.y + b.y, a.z + b.z}; return a; }
inline vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline vec3 operator*(vec3 a, vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline vec3 operator*(float a, vec3 b) { return {a * b.x, a * b.y, a * b.z}; }
inline vec3 operator/(vec3 a, float b) { return {a.x / b, a.y / b, a.z / b}; }
inline vec3& operator+=(vec3& a, vec3 b) { a = a + b; return a; }
template <class T> concept Scalar = std::is_arithmetic_v<T>;
template <Scalar T> T min(T a, T b) { return b < a ? b : a; }
template <Scalar T> T max(T a, T b) { return a < b ? b : a; }
template <Scalar T> T clamp(T v, T low, T high) { return min(max(v, low), high); }
template <Scalar T> T abs(T v) { return v < T(0) ? -v : v; }
inline ivec3 min(ivec3 a, ivec3 b) { return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)}; }
inline ivec3 max(ivec3 a, ivec3 b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)}; }
inline ivec3 abs(ivec3 v) { return {abs(v.x), abs(v.y), abs(v.z)}; }
inline vec3 abs(vec3 v) { return {abs(v.x), abs(v.y), abs(v.z)}; }
inline vec3 clamp(vec3 v, vec3 low, vec3 high) {
    return {clamp(v.x, low.x, high.x), clamp(v.y, low.y, high.y), clamp(v.z, low.z, high.z)};
}
inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float floor(float v) { return std::floor(v); }
inline float ceil(float v) { return std::ceil(v); }
inline float sqrt(float v) { return std::sqrt(v); }
inline vec3 roundEven(vec3 v) { return {std::nearbyint(v.x), std::nearbyint(v.y), std::nearbyint(v.z)}; }
inline int bitCount(uint v) { return std::popcount(v); }
inline int findLSB(uint v) { return v ? std::countr_zero(v) : -1; }
inline int findMSB(uint v) { return 31 - std::countl_zero(v); }
template <Scalar T> T atomicAdd(T& a, std::type_identity_t<T> b) { const T old = a; a += b; return old; }
template <Scalar T> T atomicOr(T& a, std::type_identity_t<T> b) { const T old = a; a |= b; return old; }
template <Scalar T> T atomicAnd(T& a, std::type_identity_t<T> b) { const T old = a; a &= b; return old; }
template <Scalar T> T atomicMin(T& a, std::type_identity_t<T> b) { const T old = a; a = min(a, b); return old; }
template <Scalar T> T atomicMax(T& a, std::type_identity_t<T> b) { const T old = a; a = max(a, b); return old; }
template <Scalar T> T atomicCompSwap(T& a, std::type_identity_t<T> expected, std::type_identity_t<T> value) {
    const T old = a;
    if (old == expected) a = value;
    return old;
}

struct Push { int width, height, masks; };
// What every kernel reads. Buffers that a kernel does not have stay null.
template <class Request>
struct Buffers {
    const uint* pixels{};
    const int* masks{};
    Push p{};
    Colors* colors{};
    const Request* requests{};
    InkFit* fits{};
    uint* scratch{};
    uint* results{};
    const uint* planes{};
};

// The Windows SDK uses these names for parameter annotations.
#ifdef _WIN32
#pragma push_macro("CONST")
#pragma push_macro("OUT")
#undef CONST
#undef OUT
#endif
#define OKUREAD_KERNEL_HOST 1
#define CONST static constexpr
#define SHARED
#define PRIVATE
#define OUT(T) T&
#define INOUT(T) T&
#define LANES 1
// Keep the shared shader's lane tests ordinary expressions for MSVC.
// The optimizer folds them away in the single-lane CPU implementation.
inline int cpu_lane() noexcept { return 0; }
#define LANE cpu_lane()
#define SYNC() static_cast<void>(0)
struct ColorKernel : Buffers<ColorRequest> {
#include "../vulkan/shaders/word_colors.glsl"
};
struct CellKernel : Buffers<FitRequest> {
#include "../vulkan/shaders/word_cells.glsl"
};
struct FitKernel : Buffers<FitRequest> {
#include "../vulkan/shaders/word_fit.glsl"
};
struct EdgeKernel : Buffers<FitRequest> {
#include "../vulkan/shaders/word_edges.glsl"
};
struct OutlineKernel : Buffers<FitRequest> {
#include "../vulkan/shaders/word_outline.glsl"
};
struct FinishKernel : Buffers<FitRequest> {
#include "../vulkan/shaders/word_finish.glsl"
};
struct RingKernel : Buffers<RingRequest> {
#include "../vulkan/shaders/word_ring.glsl"
};
struct CoverKernel : Buffers<CoverRequest> {
#include "../vulkan/shaders/word_cover.glsl"
};
struct FillKernel : Buffers<CoverRequest> {
#include "../vulkan/shaders/word_fill.glsl"
};
#undef CONST
#undef SHARED
#undef PRIVATE
#undef OUT
#undef INOUT
#undef LANES
#undef LANE
#undef SYNC
#undef OKUREAD_KERNEL_HOST
#ifdef _WIN32
#pragma pop_macro("OUT")
#pragma pop_macro("CONST")
#endif

template <class Kernel>
Kernel open_kernel(const WordKernels::Screen& screen) {
    Kernel kernel;
    kernel.pixels = reinterpret_cast<const uint*>(screen.pixels->handle());
    static_assert(sizeof(Rect) == 4 * sizeof(int));
    kernel.masks = reinterpret_cast<const int*>(screen.masks->data());
    kernel.p = {screen.width, screen.height, static_cast<int>(screen.masks->size())};
    return kernel;
}
uint* entries(const Buffer& buffer) { return reinterpret_cast<uint*>(buffer.handle()); }
} // namespace
} // namespace word

namespace {
void check(const WordKernels::Screen& screen) {
    if (!screen.pixels || !screen.pixels->valid() || !screen.masks || screen.width < 1 || screen.height < 1 ||
        screen.pixels->size() < 4ULL * screen.width * screen.height)
        throw std::invalid_argument("Invalid word appearance surface.");
}
}

WordKernels::WordKernels(const Context& context) : ctx_(&context) {}

std::vector<word::Colors> WordKernels::measure_colors(const Screen& screen, std::span<const word::ColorRequest> requests) const {
    check(screen);
    std::vector<word::Colors> colors(requests.size());
    cpu::parallel_for(ctx_->threads, static_cast<int>(requests.size()), 4, [&](int i) noexcept {
        auto kernel = word::open_kernel<word::ColorKernel>(screen);
        kernel.colors = colors.data();
        kernel.requests = requests.data();
        kernel.measure_colors(i);
    });
    return colors;
}

void WordKernels::fit(const Screen& screen, std::span<const word::ColorRequest> color_requests, std::vector<word::Colors>& colors,
                      Search& search, std::span<word::FitRequest> outlines) const {
    check(screen);
    if (search.requests.empty()) return;
    if (!outlines.empty() && outlines.size() != search.requests.size()) throw std::invalid_argument("Light area counts need one request per fit.");
    if (!color_requests.empty()) colors = measure_colors(screen, color_requests);
    for (const auto& request : search.requests)
        if (request.colors < 0 || static_cast<std::size_t>(request.colors) >= colors.size()) throw std::invalid_argument("A fit names no palette.");
    const auto layout = place_word_searches(search.requests);
    search.planes = ctx_->create_storage_buffer(layout.entries * 4);
    search.fits.assign(search.requests.size(), {});
    for (const auto part : layout.parts)
        cpu::parallel_for(ctx_->threads, part.count, 2, [&](int k) noexcept {
            const int i = part.first + k;
            const auto run = [&](auto kernel, auto step) {
                kernel.colors = colors.data();
                kernel.requests = search.requests.data();
                kernel.fits = search.fits.data();
                kernel.scratch = word::entries(search.planes);
                (kernel.*step)(i);
            };
            run(word::open_kernel<word::CellKernel>(screen), &word::CellKernel::classify_cells);
            run(word::open_kernel<word::FitKernel>(screen), &word::FitKernel::fit_word);
            run(word::open_kernel<word::EdgeKernel>(screen), &word::EdgeKernel::refine_edges);
        });
    if (outlines.empty()) return;
    const auto scratch = ctx_->create_storage_buffer(std::max<std::size_t>(1, place_word_outlines(outlines)) * 4);
    cpu::parallel_for(ctx_->threads, static_cast<int>(outlines.size()), 2, [&](int i) noexcept {
        auto kernel = word::open_kernel<word::OutlineKernel>(screen);
        kernel.colors = colors.data();
        kernel.requests = outlines.data();
        kernel.fits = search.fits.data();
        kernel.scratch = word::entries(scratch);
        kernel.count_fills(i);
    });
}

WordKernels::Covers WordKernels::cover(const Screen& screen, std::vector<word::Colors>& colors, std::span<Selection> selections,
                                       std::span<const word::RingRequest> rings) const {
    check(screen);
    Covers covers;
    const auto layout = place_word_covers(selections);
    covers.results.resize(layout.results);
    covers.state = ctx_->create_storage_buffer(std::max<std::size_t>(1, layout.state) * 4);
    std::vector<word::CoverRequest> requests;
    std::vector<const word::uint*> planes;
    for (auto& selection : selections) {
        for (const auto part : word_parts(selection.requests))
            cpu::parallel_for(ctx_->threads, part.count, 4, [&](int k) noexcept {
                auto kernel = word::open_kernel<word::FinishKernel>(screen);
                kernel.colors = colors.data();
                kernel.requests = selection.requests.data();
                kernel.fits = selection.fits.data();
                kernel.scratch = word::entries(selection.search->planes);
                kernel.finish_word(part.first + k);
            });
        requests.insert(requests.end(), selection.covers.begin(), selection.covers.end());
        planes.resize(requests.size(), selection.search && selection.search->planes.valid() ? word::entries(selection.search->planes) : nullptr);
    }
    cpu::parallel_for(ctx_->threads, static_cast<int>(rings.size()), 8, [&](int i) noexcept {
        auto kernel = word::open_kernel<word::RingKernel>(screen);
        kernel.colors = colors.data();
        kernel.requests = rings.data();
        kernel.measure_ring(i);
    });
    cpu::parallel_for(ctx_->threads, static_cast<int>(requests.size()), 2, [&](int i) noexcept {
        auto kernel = word::open_kernel<word::CoverKernel>(screen);
        kernel.colors = colors.data();
        kernel.requests = requests.data();
        kernel.results = covers.results.data();
        kernel.scratch = word::entries(covers.state);
        kernel.planes = planes[i];
        kernel.cover_word(i);
    });
    return covers;
}

std::vector<std::uint32_t> WordKernels::fill(const Screen& screen, std::span<const word::Colors> colors, const Covers& covers,
                                             std::span<const word::CoverRequest> requests, std::size_t pixels) const {
    check(screen);
    std::vector<std::uint32_t> result(pixels);
    std::vector<word::Colors> palette(colors.begin(), colors.end());
    std::vector<std::pair<int, int>> bands;
    for (int i = 0; i < static_cast<int>(requests.size()); ++i)
        for (int band = 0; band * 16 < requests[i].height; ++band) bands.emplace_back(i, band);
    cpu::parallel_for(ctx_->threads, static_cast<int>(bands.size()), 1, [&](int i) noexcept {
        auto kernel = word::open_kernel<word::FillKernel>(screen);
        kernel.colors = palette.data();
        kernel.requests = requests.data();
        kernel.results = result.data();
        kernel.scratch = word::entries(covers.state);
        kernel.fill_word(bands[i].first, bands[i].second);
    });
    return result;
}
} // namespace okuread::gpu_ocr
