#include "word_kernels.hpp"
#include <okuread/prototype/color_policy.hpp>
#include <cmath>

namespace okuread::gpu_ocr {
namespace {
constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }
constexpr std::size_t maximum_part = 16U << 20; // entries of four bytes

int rounded_up(double v) { return static_cast<int>(std::ceil(v)); }
// Width, height and axes of a word box, as color_frame() in
// cuda/ocr_color_sampling.cuh. The origin is the first corner.
struct Frame {
    double width{}, height{}, ux{}, uy{}, vx{}, vy{};
    explicit Frame(const float* q) {
        const double w = std::hypot(double(q[2]) - q[0], double(q[3]) - q[1]), h = std::hypot(double(q[6]) - q[0], double(q[7]) - q[1]);
        if (!(w >= 1 && h >= 1 && std::isfinite(w) && std::isfinite(h))) return;
        width = w;
        height = h;
        ux = (q[2] - double(q[0])) / w;
        uy = (q[3] - double(q[1])) / w;
        vx = (q[6] - double(q[0])) / h;
        vy = (q[7] - double(q[1])) / h;
    }
    [[nodiscard]] bool usable() const { return width >= 1 && width <= 65536 && height <= 65536; }
};
word::WordView view_of(const float* q, const Frame& frame) {
    word::WordView view{};
    const auto split = [](double value, int& whole, float& rest, double floor) {
        whole = static_cast<int>(floor);
        rest = static_cast<float>(value - floor);
    };
    split(q[0], view.x, view.fx, std::floor(double(q[0])));
    split(q[1], view.y, view.fy, std::floor(double(q[1])));
    split(frame.ux, view.along_x, view.rest_along_x, std::round(frame.ux));
    split(frame.uy, view.along_y, view.rest_along_y, std::round(frame.uy));
    split(frame.vx, view.down_x, view.rest_down_x, std::round(frame.vx));
    split(frame.vy, view.down_y, view.rest_down_y, std::round(frame.vy));
    view.warp_x = static_cast<float>(double(q[4]) - q[2] - q[6] + q[0]);
    view.warp_y = static_cast<float>(double(q[5]) - q[3] - q[7] + q[1]);
    view.width = static_cast<float>(frame.width);
    view.height = static_cast<float>(frame.height);
    view.columns = rounded_up(frame.width);
    view.rows = rounded_up(frame.height);
    return view;
}
std::size_t search_entries(const word::FitRequest& request) {
    const auto plane = static_cast<std::size_t>(ceil_div(request.columns, 32)) * request.rows;
    const auto blocks = static_cast<std::size_t>(ceil_div(request.columns, 2)) * ceil_div(request.rows, 2);
    // The search needs two planes, its blocks and its rows. The later
    // measurement needs four planes and two entries per column.
    return std::max(2 * plane + blocks + request.rows, 4 * plane + 2 * static_cast<std::size_t>(request.columns));
}
bool on_screen(const float* q) {
    for (int k = 0; k < 8; ++k)
        if (!(std::abs(q[k]) <= 65536)) return false;
    return true;
}
}

word::Projection word_projection(const std::array<float, 8>& q) {
    // Match CUDA's maskProjection. Invert once in double precision so
    // pixels on a cell boundary round the same way on FP32-only devices.
    const Frame f(q.data());
    const double det = f.ux * f.vy - f.uy * f.vx;
    if (!f.usable() || !on_screen(q.data()) || std::abs(det) < 1e-8) return {};
    const double ux = f.vy / det, uy = -f.vx / det, vx = -f.uy / det, vy = f.ux / det;
    const double wx = double(q[4]) - q[2] - q[6] + q[0], wy = double(q[5]) - q[3] - q[7] + q[1];
    const double area = f.width * f.height;
    return {q[0], q[1], float(ux), float(uy), float(vx), float(vy),
            float((wx * ux + wy * uy) / area), float((wx * vx + wy * vy) / area)};
}

word::ColorRequest word_color_request(const std::array<float, 8>& box, bool plain) {
    word::ColorRequest request{};
    const Frame frame(box.data());
    if (!on_screen(box.data()) || !frame.usable()) return request;
    request.view = view_of(box.data(), frame);
    request.step = prototype::color_policy::BodySampleStep(request.view.columns, request.view.rows);
    request.columns = ceil_div(request.view.columns, request.step);
    request.rows = ceil_div(request.view.rows, request.step);
    request.radius = std::min(32, std::max(2, rounded_up(frame.height * .22)));
    request.strip = std::min(12, std::max(2, request.view.rows / 6));
    request.plain = plain;
    return request;
}

word::FitRequest word_fit_request(const std::array<float, 8>& search, const std::array<float, 8>& detected, int colors, int flags) {
    word::FitRequest request{};
    request.colors = colors;
    request.flags = flags;
    request.step = 1;
    const Frame frame(search.data());
    if (!on_screen(search.data()) || !on_screen(detected.data()) || !frame.usable()) return request;
    const double w = frame.width, h = frame.height;
    const int step = std::max({1, rounded_up(std::sqrt(w * h / 16384.0)), rounded_up(h / 4096.0), rounded_up(w / 8192.0)});
    const int columns = rounded_up(w / step), rows = rounded_up(h / step);
    if (rows > 4096 || columns > 8192 || static_cast<long long>(columns) * rows > 32768) return request;
    request.view = view_of(search.data(), frame);
    request.step = step;
    request.columns = columns;
    request.rows = rows;
    request.detected_width = static_cast<float>(Frame(detected.data()).width);
    double first = w, last = 0;
    for (int k = 0; k < 4; ++k) {
        const double u = (detected[2 * k] - double(search[0])) * frame.ux + (detected[2 * k + 1] - double(search[1])) * frame.uy;
        first = std::min(first, u);
        last = std::max(last, u);
    }
    request.first = static_cast<float>(first);
    request.last = static_cast<float>(last);
    return request;
}

word::FitRequest word_outline_request(const std::array<float, 8>& search, int colors, int tall) {
    constexpr int maximum_cells = 6400;
    word::FitRequest request{};
    request.colors = colors;
    request.step = 1;
    const Frame frame(search.data());
    if (tall < 1 || !on_screen(search.data()) || !frame.usable()) return request;
    const double w = frame.width, h = frame.height;
    int step = std::max(1, rounded_up(std::sqrt(w * h / double(maximum_cells))));
    while ((rounded_up(w / step) + 2) * (rounded_up(h / step) + 2) > maximum_cells) ++step;
    request.view = view_of(search.data(), frame);
    request.step = step;
    request.columns = rounded_up(w / step) + 2;
    request.rows = rounded_up(h / step) + 2;
    request.tall = tall;
    return request;
}

WordSearchLayout place_word_searches(std::span<word::FitRequest> requests) {
    WordSearchLayout layout;
    std::size_t planes = 0;
    for (auto& request : requests) {
        request.planes = static_cast<int>(planes);
        planes += 2 * static_cast<std::size_t>(ceil_div(request.columns, 32)) * request.rows;
    }
    std::size_t used = 0, largest = 0;
    for (int i = 0; i < static_cast<int>(requests.size()); ++i) {
        auto& request = requests[i];
        const auto need = search_entries(request);
        if (layout.parts.empty() || used + need > maximum_part) {
            layout.parts.push_back({i, 0});
            used = 0;
        }
        request.scratch = static_cast<int>(planes + used);
        used += need;
        largest = std::max(largest, used);
        ++layout.parts.back().count;
    }
    layout.entries = std::max<std::size_t>(1, planes + largest);
    return layout;
}

std::vector<WordPart> word_parts(std::span<const word::FitRequest> requests) {
    std::vector<WordPart> parts;
    for (int i = 0; i < static_cast<int>(requests.size()); ++i) {
        // Only chosen fits remain. The first retained request in a reused
        // batch can start inside the previous fit's scratch range.
        if (i == 0 || static_cast<std::size_t>(requests[i].scratch) <
                          static_cast<std::size_t>(requests[i - 1].scratch) + search_entries(requests[i - 1]))
            parts.push_back({i, 0});
        ++parts.back().count;
    }
    return parts;
}

std::size_t place_word_outlines(std::span<word::FitRequest> requests) {
    std::size_t entries = 0;
    for (auto& request : requests) {
        request.scratch = static_cast<int>(entries);
        entries += 2 * static_cast<std::size_t>(request.columns) * request.rows;
    }
    return entries;
}

WordCoverLayout place_word_covers(std::span<WordKernels::Selection> selections) {
    WordCoverLayout layout;
    for (const auto& selection : selections) layout.results += 4 * selection.covers.size();
    for (auto& selection : selections)
        for (auto& cover : selection.covers) {
            const int cells = ceil_div(cover.width, cover.cell) * ceil_div(cover.height, cover.cell);
            const int mask = ceil_div(cover.width, 32) * cover.height;
            cover.scratch = static_cast<int>(layout.state);
            cover.result = static_cast<int>(layout.results);
            layout.state += static_cast<std::size_t>(cover.width) * cover.height + 8 * static_cast<std::size_t>(cells) + cover.height + mask;
            layout.results += static_cast<std::size_t>(mask) + cells;
        }
    return layout;
}
} // namespace okuread::gpu_ocr
