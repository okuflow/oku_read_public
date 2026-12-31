#pragma once

#include "tile_window.hpp"
#include "../directml/context.hpp"

#include <optional>

namespace okuread::amd::layout {

// Owned by one page. No pixel data, masks or proposals are retained
// between reads. The maps passed to observe stay on the device.
struct Measurement {
    Proposal proposal;
    std::optional<Marks> marks; // unless there are too many to record
    directml::Buffer records;
    directml::Buffer totals;
    std::vector<Evidence> evidence;
    unsigned tiles{};
};

class Scanner {
public:
    explicit Scanner(const directml::Context& context);
    [[nodiscard]] Measurement scan(const directml::Buffer& pixels, int width, int height) const;
    // All valid responses can veto the proposal. Only the non-overlapping
    // interior of each tile can add support for a line.
    [[nodiscard]] bool observe(Measurement& page, const directml::Buffer& map, int stride, int rows,
                               Bounds valid, Bounds interior) const;
    [[nodiscard]] bool finish(Measurement& page) const;

private:
    const directml::Context& context_;
    directml::ComputePipeline scan_, check_, observe_;
};

} // namespace okuread::amd::layout
