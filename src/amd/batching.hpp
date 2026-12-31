#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace okuread::amd {

// Rows arrive widest first. A group may pad shorter rows to the longest
// member. Never move or shorten a label. Charge one launch (in equivalent
// columns of CNN work) per group, balancing padding against small calls.
// The pacer and the current memory budget still cap actual submissions.
template<class Row>
void group_widths(std::vector<Row>& rows, std::size_t batch, unsigned launch_columns) {
    if (batch < 2 || rows.size() < 2) return;
    struct Choice { std::size_t cost{}, first{}; };
    std::vector<Choice> best(rows.size()+1);
    for (std::size_t end=1; end<=rows.size(); ++end) {
        for (std::size_t size=1; size<=std::min(batch,end); ++size) {
            const auto first = end-size;
            const auto cost = best[first].cost + size*static_cast<unsigned>(rows[first].width) + launch_columns;
            if (size == 1 || cost <= best[end].cost) best[end] = {cost,first};
        }
    }
    for (std::size_t end=rows.size(); end; end=best[end].first) {
        const auto first = best[end].first;
        for (std::size_t i=first+1; i<end; ++i) rows[i].width = rows[first].width;
    }
}

} // namespace okuread::amd
