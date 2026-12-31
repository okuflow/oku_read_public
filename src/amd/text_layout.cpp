#include "text_layout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace okuread::amd::layout {
namespace {

// Use color direction to separate e.g. a solid badge from a nearby
// caption. Opposite sides of a stroke have opposite signs.
struct Component : Bounds {
    std::array<int, 3> axis;
    unsigned contrast;
    // Relative to top. Components taller than the mask can never
    // become text proposals, even after merging.
    std::bitset<max_height> occupied{};
    [[nodiscard]] bool parallel(const Component& other) const {
        const auto dot = [](const auto& a, const auto& b) {
            return static_cast<double>(a[0]*b[0] + a[1]*b[1] + a[2]*b[2]);
        };
        const auto d = dot(axis, other.axis);
        return d*d >= .99 * dot(axis, axis) * dot(other.axis, other.axis);
    }
    void include(const Component& other) {
        left = std::min(left, other.left);
        const int start = std::min(top,other.top);
        occupied = (occupied << (top-start)) | (other.occupied << (other.top-start));
        top = start;
        right = std::max(right, other.right);
        bottom = std::max(bottom, other.bottom);
        if (other.contrast > contrast) {
            axis = other.axis;
            contrast = other.contrast;
        }
    }
};

Component unpack(const Strip& run, int width, int height) {
    const auto low = [](unsigned x) { return static_cast<int>(x & 65535u); };
    const auto high = [](unsigned x) { return static_cast<int>(x >> 16); };
    const auto channel = [](unsigned v) { return static_cast<int>(v & 127u)-63; };
    Component c{{low(run.x),low(run.y),high(run.x),high(run.y)},
                {channel(run.axis),channel(run.axis >> 8),channel(run.axis >> 16)},run.contrast};
    // X endpoints are transitions between pixels. The two coordinates
    // can coincide for an isolated edge that continues in another band.
    if (c.left < 1 || c.right < c.left || c.right >= width || c.left/128 != c.right/128 ||
        c.bottom <= c.top || c.bottom > height || c.top/4 != (c.bottom-1)/4 ||
        (run.axis == unmatched_axis ? c.contrast != 0 :
            (run.axis & 0xf0808080u) || c.contrast > 63 ||
            std::max({std::abs(c.axis[0]), std::abs(c.axis[1]), std::abs(c.axis[2])}) != 63))
        throw std::runtime_error("Invalid GPU text region.");
    if (run.axis != unmatched_axis) {
        const auto rows = run.axis >> 24;
        if (!rows || std::countr_zero(rows) != c.top%4 ||
            static_cast<int>(std::bit_width(rows)) != (c.bottom-1)%4+1)
            throw std::runtime_error("Invalid GPU text row mask.");
        c.occupied = rows >> (c.top%4);
    }
    return c;
}

class Groups {
public:
    explicit Groups(const std::vector<Component>& input) : boxes_(input), parent_(input.size()) {
        std::iota(parent_.begin(), parent_.end(), std::size_t{});
    }
    void join(std::size_t i, std::size_t j) {
        i = root(i);
        j = root(j);
        if (i != j) {
            parent_[j] = i;
            boxes_[i].include(boxes_[j]);
        }
    }
    [[nodiscard]] std::vector<Component> collect() const {
        std::vector<Component> result;
        for (std::size_t i=0; i<boxes_.size(); ++i)
            if (parent_[i] == i) result.push_back(boxes_[i]);
        return result;
    }
private:
    std::size_t root(std::size_t i) {
        while (parent_[i] != i) {
            parent_[i] = parent_[parent_[i]];
            i = parent_[i];
        }
        return i;
    }
    std::vector<Component> boxes_;
    std::vector<std::size_t> parent_;
};

std::vector<Component> components(std::vector<Component> sorted, int reach = 1) {
    // Atomic append order is arbitrary. Within a band, disjoint strips
    // allow a single forward sweep of the previous band.
    std::ranges::sort(sorted, {}, [](const auto& s) { return s.top/4*16384 + s.left; });
    Groups groups(sorted);
    const bool borders = reach > 1;
    std::size_t previous = 0;
    for (std::size_t first=0; first<sorted.size();) {
        auto from = previous, i = first;
        for (; i<sorted.size() && sorted[i].top/4 == sorted[first].top/4; ++i) {
            const auto& b = sorted[i];
            if (first != i) {
                const auto& a = sorted[i-1];
                if (a.right >= b.left) throw std::runtime_error("Overlapping GPU text strips.");
                // Restore a run cut at the workgroup boundary.
                if (a.right+(borders ? 4 : 3) >= b.left && (a.right+1 == b.left || a.parallel(b)))
                    groups.join(i,i-1);
            }
            while (from < first && sorted[from].right+reach < b.left) ++from;
            for (auto j=from; j<first && sorted[j].left <= b.right+reach; ++j)
                if (sorted[j].bottom >= b.top) groups.join(i,j);
        }
        previous = first;
        first = i;
    }
    return groups.collect();
}

bool same_line(const Component& a, const Component& b) {
    const int overlap = std::min(a.bottom,b.bottom)-std::max(a.top,b.top);
    const int gap = a.left-b.right;
    const auto small = std::min(a.height(),b.height()), large = std::max(a.height(),b.height());
    // A word space can be wider than the ink is tall. Only bridge it
    // between two long, aligned runs of very similar height. Keep the
    // shorter reach for isolated characters, icons and accents.
    const bool aligned = small >= 7 && 5*small >= 4*large && 5*overlap >= 4*small &&
                         std::min(a.width(),b.width()) >= 2*small;
    const int reach = (large*(aligned ? 12 : 9)+5)/10;
    if (gap > std::clamp(reach,2,64) || (gap >= 2 && !a.parallel(b))) return false;
    // Keep tall separators and small square icons apart from the type.
    if (large > 2*small && gap >= 2 && (small >= 4 || large >= 24) &&
        std::min(a.width(),b.width()) <= small/3) return false;
    if (small <= 9 && gap >= 3 && gap*2 >= small && large > small &&
        ((a.height() == large && a.width()*4 <= 5*large) ||
         (b.height() == large && b.width()*4 <= 5*large))) return false;
    // Detached accents can sit just above an overlapping stem.
    return 2*overlap >= small || (gap < 0 && overlap >= -std::max(1,large/3) && small <= large/2);
}

std::vector<Component> join_lines(std::vector<Component> parts) {
    // A highly textured page must not turn the small-component pass into
    // an unbounded host scan. Decline the entire proposal on either limit.
    if (parts.size() > 4096) return {};
    unsigned comparisons = 0;
    constexpr unsigned comparison_limit = 1'000'000;
    std::vector<std::size_t> open;
    std::vector<Bounds> wide_gaps;
    constexpr int max_passes = 8;
    for (int pass=0; pass<max_passes; ++pass) {
        std::ranges::sort(parts, {}, [](const auto& b) { return std::array{b.left,b.top,b.right,b.bottom}; });
        Groups lines(parts);
        open.clear();
        for (std::size_t i=0; i<parts.size(); ++i) {
            std::size_t keep = 0;
            for (auto j : open) {
                if (parts[j].right+64 < parts[i].left) continue;
                if (++comparisons > comparison_limit) return {};
                open[keep++] = j;
                const auto& a = parts[i];
                const auto& b = parts[j];
                if (!same_line(a,b)) continue;
                if (a.left-b.right > (9*std::max(a.height(),b.height())+5)/10) {
                    // A wide space repeated at the same horizontal
                    // position on separate lines may be a column gutter.
                    // Let ordinary detection preserve the reading order.
                    const Bounds gap{b.right,std::max(a.top,b.top),a.left,std::min(a.bottom,b.bottom)};
                    for (const auto& other : wide_gaps) {
                        if (++comparisons > comparison_limit) return {};
                        if (gap.top < other.bottom && other.top < gap.bottom) continue;
                        const int common = std::min(gap.right,other.right)-std::max(gap.left,other.left);
                        if (2*common >= std::min(gap.width(),other.width())) return {};
                    }
                    wide_gaps.push_back(gap);
                }
                lines.join(i,j);
            }
            open.resize(keep);
            open.push_back(i);
        }
        auto next = lines.collect();
        if (next.size() == parts.size()) break;
        if (pass+1 == max_passes) return {}; // no stable grouping within the work limit
        parts = std::move(next);
    }
    if (parts.size() > max_lines) return {};
    std::ranges::sort(parts, {}, [](const auto& b) { return std::array{b.top,b.left,b.right,b.bottom}; });
    return parts;
}

Line crop(Bounds b, int width, int height) {
    const float x = .35f * static_cast<float>(b.height());
    const float y = vertical_padding * static_cast<float>(b.height());
    return {b, std::max(0.f,static_cast<float>(b.left)-x), std::max(0.f,static_cast<float>(b.top)-y),
            std::min(static_cast<float>(width),static_cast<float>(b.right)+x),
            std::min(static_cast<float>(height),static_cast<float>(b.bottom)+y)};
}

// A thin horizontal divider consists of two widely separated transitions
// at the same height, with no other transitions between them. Require the
// latter even under the proposed crops. Two dashes must not look like one
// divider because their other ends were assigned to nearby text.
bool dividers(std::vector<Bounds>& ends, std::span<const Strip> runs, int width, int largest) {
    if (ends.size()%2 || ends.size()>128) return false;
    std::ranges::sort(ends, {}, [](const auto& b) { return std::array{b.top,b.bottom,b.left}; });
    for (std::size_t i=0; i<ends.size(); i+=2) {
        const auto& a = ends[i];
        const auto& b = ends[i+1];
        const int length = b.left-a.right;
        if (a.top != b.top || a.bottom != b.bottom || length < std::max({160,4*largest,40*a.height()}) ||
            length*16 < width)
            return false;
        for (const auto& run : runs) {
            if (static_cast<int>(run.y >> 16) <= a.top || static_cast<int>(run.y & 65535u) >= a.bottom)
                continue;
            if (static_cast<int>(run.x >> 16) > a.right && static_cast<int>(run.x & 65535u) < b.left)
                return false;
        }
    }
    return true;
}

// The opposite edge of a thick crossbar or curve can be outside the
// scan halo. Consider only a fragment narrow enough to veto the whole
// proposal on its own. Require an unambiguous neighbour and later prove
// the connecting ink and a parallel strip of background on the GPU.
bool connect_strokes(std::vector<Component>& groups, int width, std::vector<Stroke>& checks) {
    const auto narrow = [](const Component& a) {
        return a.height() >= 10 && a.height() <= 48 && a.width() >= 2 &&
               3*a.width() <= a.height() && a.contrast >= 10;
    };
    if (std::ranges::none_of(groups,narrow)) return true;
    Groups joined(groups);
    std::vector<bool> used(groups.size());
    for (std::size_t i=0; i<groups.size(); ++i) {
        const auto& a = groups[i];
        if (used[i] || !narrow(a)) continue;
        auto next = groups.size();
        Stroke stroke{};
        for (std::size_t j=0; j<groups.size(); ++j) {
            if (i == j) continue;
            const auto& b = groups[j];
            if (!a.parallel(b) || b.contrast < 10 || 4*a.contrast < 3*b.contrast ||
                4*b.contrast < 3*a.contrast) continue;
            const int dx = a.left-b.right, dy = b.top-a.bottom;
            const int lo = std::min(a.height(),b.height()), hi = std::max(a.height(),b.height());
            if (a.left == b.left && a.right == b.right && a.left >= 2 && a.width() >= 5 &&
                hi <= 2*lo && 3*b.width() <= lo && dy >= 1 && dy <= 8 && 2*dy <= lo &&
                b.bottom-a.top <= max_height) {
                // Two sections of the same vertical stem. Insist on
                // solid color two rows inside both pieces.
                stroke = {{a.left+1,a.bottom-2,a.right-1,b.top+2},
                          {a.left-2,a.bottom-2,a.left,b.top+2}};
            } else if (dx >= 2 && dx <= 12 && 2*dx <= a.height() &&
                       b.top+2 <= a.top && b.bottom-2 >= a.bottom &&
                       a.height() <= 32 && a.width() <= 6 &&
                       b.height() > 2*a.height() && b.height() <= 5*a.height() &&
                       b.width() >= 2*b.height() && a.right+2 <= width) {
                // The outer edge of a curve. The solid rectangle has
                // to reach into the ink on both sides of the gap.
                stroke = {{b.right-1,a.top+2,a.left+1,a.bottom-2},
                          {a.right,a.top+2,a.right+2,a.bottom-2}};
            } else continue;
            if (next != groups.size() || used[j]) return false;
            next = j;
        }
        if (next == groups.size()) continue;
        if (checks.size() == max_strokes) return false;
        used[i] = used[next] = true;
        joined.join(i,next);
        checks.push_back(stroke);
    }
    if (!checks.empty()) groups = join_lines(joined.collect());
    return true;
}

// A narrow gap between two pale panels has facing edges inside the
// scan halo. An ordinary text proposal must reject either edge because
// it exceeds max_height. Reclassify only the two continuous runs, with
// all corner pieces intact. A complete pixel check is still required.
bool separate_panels(std::vector<Component>& parts, std::vector<Component>& unmatched,
                     std::span<const Strip> runs, int width, int height, std::vector<Bounds>& gaps) {
    const auto side = [](const Component& b) {
        return b.height() > max_height && b.width() <= 10 && b.contrast && b.contrast < 10;
    };
    std::vector<Component> edges;
    for (const auto& p : parts) {
        if (!side(p)) continue;
        if (edges.size() == 2*max_gutters) return false;
        edges.push_back(p);
    }
    if (edges.empty()) return true;
    if (edges.size()%2) return false;
    std::ranges::sort(edges,{},[](const auto& e) { return std::array{e.top,e.bottom,e.left}; });
    for (std::size_t i=0; i<edges.size(); i+=2) {
        const auto& a = edges[i];
        const auto& b = edges[i+1];
        const int gap = b.left-a.right;
        if (a.top != b.top || a.bottom != b.bottom || gap < 5 || gap > 16 ||
            a.contrast != b.contrast || a.left < 32 || b.right > width-32) return false;
        for (int j=0; j<3; ++j)
            if (a.axis[j] != -b.axis[j]) return false;
        for (const auto& g : gaps) {
            if (a.bottom > g.top && a.top < g.bottom &&
                b.left+16 > g.left-16 && a.right-16 < g.right+16) return false;
        }
        int filled[2]{};
        for (const auto& run : runs) {
            const auto q = unpack(run,width,height);
            if (q.bottom <= a.top || q.top >= a.bottom || q.right < a.left || q.left > b.right) continue;
            if (q.left > a.right && q.right < b.left) return false;
            if (run.axis == unmatched_axis) continue;
            const int which = q.right <= a.right ? 0 : 1;
            const auto& edge = which == 0 ? a : b;
            if (q.left < edge.left || q.right > edge.right || q.top < edge.top || q.bottom > edge.bottom ||
                q.axis != edge.axis || q.contrast != edge.contrast) return false;
            if (q.bottom > edge.top+16 && q.top < edge.bottom-16) {
                if (q.height() != 4 || q.width() || q.left != (which == 0 ? a.right : b.left) ||
                    q.occupied.count() != 4) return false;
                filled[which] += 4;
            }
            unmatched.push_back(q);
        }
        if (filled[0] != filled[1] || filled[0] < a.height()-32) return false;
        gaps.push_back({a.right,a.top,b.left,a.bottom});
    }
    // A curved boundary can have both paired and unpaired transitions
    // at the same x in one four-row band. The shader emits those as
    // separate strips. Join them only when their y intervals touch and
    // one of them belongs to a gutter we will verify on the GPU.
    std::ranges::sort(unmatched, {}, [](const auto& e) {
        return std::array{e.top/4,e.left,e.right};
    });
    std::size_t count = 0;
    for (const auto& b : unmatched) {
        if (count) {
            auto& a = unmatched[count-1];
            if (a.top/4 == b.top/4 && a.right >= b.left) {
                if ((a.contrast == 0) == (b.contrast == 0) || a.right != b.left ||
                    (a.bottom != b.top && b.bottom != a.top)) return false;
                a.include(b);
                continue;
            }
        }
        unmatched[count++] = b;
    }
    unmatched.resize(count);
    std::erase_if(parts,side);
    return true;
}

// The reader distinguishes prose columns from aligned cells in part by
// three median line heights of whitespace. When the ink and the padded
// geometry are close to that threshold, prefer detector boxes. Otherwise
// a slightly different crop can reorder a page of correctly read words.
bool stable_columns(std::span<const Line> lines) {
    if (lines.size() < 6) return true;
    std::vector<Bounds> sorted;
    sorted.reserve(lines.size());
    for (const auto& q : lines) sorted.push_back(q.ink);
    std::ranges::sort(sorted,{},&Bounds::left);
    int last = 0, prior = 0;
    for (std::size_t i=0; i<sorted.size();) {
        const int start = sorted[i].left;
        int end = sorted[i].right;
        auto j = i+1;
        while (j < sorted.size() && sorted[j].left <= end) {
            end = std::max(end,sorted[j].right);
            ++j;
        }
        if (j-i >= 3) {
            const auto first = sorted.begin()+static_cast<std::ptrdiff_t>(i);
            const auto mid = first+static_cast<std::ptrdiff_t>((j-i)/2);
            std::nth_element(first,mid,sorted.begin()+static_cast<std::ptrdiff_t>(j),
                [](const auto& a,const auto& b) { return a.height() < b.height(); });
            const int h = std::max(prior,mid->height());
            const int gap = start-last;
            if (prior && gap >= 2*h && gap <= 5*h) return false;
            prior = mid->height();
        } else {
            prior = 0;
        }
        last = end;
        i = j;
    }
    return true;
}

// Allow more recognition work only for well-separated columns. Narrow
// gutters and repeated baselines make reading order ambiguous.
bool spaced_columns(std::span<const Bounds> sides, std::span<const Line> lines, int largest) {
    if (sides.size() < 4 || sides.size() > 16) return false;
    std::size_t assigned = 0;
    float previous = 0.f;
    for (std::size_t i=0; i<sides.size(); i+=2) {
        const auto& a = sides[i];
        const auto& b = sides[i+1];
        if (a.top != sides[0].top || a.bottom != sides[0].bottom) return false;
        const auto start = assigned;
        float edge = 0.f;
        for (const auto& q : lines) {
            if (q.left < static_cast<float>(a.right) || q.right > static_cast<float>(b.left) ||
                q.top < static_cast<float>(a.top) || q.bottom > static_cast<float>(a.bottom)) continue;
            if (i && q.left-previous < 6.f*static_cast<float>(largest)) return false;
            if (q.ink.width() < 4*q.ink.height()) return false;
            ++assigned;
            edge = std::max(edge,q.right);
        }
        if (assigned-start < 8) return false;
        previous = edge;
    }
    return assigned == lines.size();
}

// Each panel needs an outer side and at least two lines of its own.
// Ink must clear the checked margins, including the curved corners.
bool panel_bounds(std::span<Bounds> gaps, std::span<const Bounds> sides, int height,
                  std::span<const Line> lines) {
    for (auto& gap : gaps) {
        const Bounds* match = nullptr;
        for (std::size_t i=1; i+2<sides.size(); i+=2) {
            const auto& a = sides[i-1];
            const auto& b = sides[i];
            const auto& c = sides[i+1];
            const auto& d = sides[i+2];
            if (b.right != gap.left || c.left != gap.right || b.top > gap.top || b.bottom < gap.bottom ||
                b.top <= 0 || b.bottom >= height || gap.top-b.top > 16 || b.bottom-gap.bottom > 16 ||
                b.width() > 15 || c.width() > 15 || b.top != c.top || b.bottom != c.bottom) continue;
            unsigned left{}, right{};
            for (const auto& q : lines) {
                if (q.bottom <= b.top-1 || q.top >= b.bottom+1) continue;
                if (q.ink.right > gap.left-16 && q.ink.left < gap.right+16) return false;
                if (q.right >= gap.left && q.left <= gap.right) return false;
                if (q.top >= b.top && q.bottom <= b.bottom) {
                    left += q.left > a.right && q.right < b.left;
                    right += q.right < d.left && q.left > c.right;
                }
            }
            if (std::min(left,right) < 2 || match) return false;
            match = &b;
        }
        if (!match) return false;
        gap.top = match->top;
        gap.bottom = match->bottom;
    }
    return true;
}

} // namespace

Proposal propose(int width, int height, ScanCounts counts, std::span<const Strip> runs,
                 const Verify& verify) {
    if (width < 1 || height < 1 || width > 16384 || height > 16384 ||
        !counts.runs || counts.runs > max_runs || counts.runs != runs.size()) return {};
    const auto pixels = static_cast<unsigned>(width*height);
    if (counts.edges > pixels/6 || counts.strong < 32 || counts.strong > counts.edges ||
        counts.paired > counts.edges || 2*counts.paired < counts.edges) return {};
    std::vector<Component> strokes, unmatched;
    strokes.reserve(runs.size());
    for (const auto& run : runs) {
        auto& list = run.axis == unmatched_axis ? unmatched : strokes;
        list.push_back(unpack(run,width,height));
    }
    auto parts = components(std::move(strokes));
    std::vector<Bounds> gaps;
    if (verify && !separate_panels(parts,unmatched,runs,width,height,gaps)) return {};
    // A strong neighbour must not hide a separate faint label.
    if (std::ranges::any_of(parts,[](const Component& b) {
            return b.height() >= 5 && b.width() >= 3 && b.contrast < 10;
        })) return {};
    auto groups = join_lines(std::move(parts));
    std::vector<Stroke> checks;
    if (verify && !connect_strokes(groups,width,checks)) return {};
    Proposal result;
    int smallest = height, largest = 0;
    std::uint64_t area = 0;
    constexpr unsigned column_limit = 32 * 1024;
    unsigned columns = 0;
    std::vector<Bounds> marks;
    for (const auto& b : groups) {
        const int w = b.width(), h = b.height();
        if (h <= 4 && w <= 4) {
            marks.push_back(b);
            continue;
        }
        // No selective deletion of icons, edge fragments, tiny labels or
        // low-contrast regions. Any ambiguity requires normal detection.
        if (h < 7 || h > max_height || w*10 < h*4 || w > 96*h || b.contrast < 10 ||
            b.left <= 1 || b.right >= width-1 || b.top <= 1 || b.bottom >= height-1) return {};
        // A four-row band can straddle two closely spaced lines. A
        // blank row in the middle of a candidate vetoes that grouping.
        const int margin = (h*3+9)/10;
        for (int row=margin; row<h-margin; ++row)
            if (!b.occupied.test(static_cast<std::size_t>(row))) return {};
        smallest = std::min(smallest,h);
        largest = std::max(largest,h);
        area += static_cast<std::uint64_t>(w+h)*(h+4);
        result.lines.push_back(crop(b,width,height));
        // Do not speculate on a page that could pay for a long second
        // recognition pass after a veto. Count the unpadded content at
        // the recognizer's height, before windowing and batching.
        const auto& line = result.lines.back();
        columns += static_cast<unsigned>(std::ceil(48.f*(line.right-line.left)/(line.bottom-line.top)));
        if (columns > 2*column_limit) return {};
    }
    if (result.lines.empty() || area*2 > pixels || largest > 6*smallest) return {};
    const auto covered = [&](const Bounds& mark) {
        return std::ranges::any_of(result.lines, [&](const Line& q) {
            return static_cast<float>(mark.left) >= q.left && static_cast<float>(mark.right) <= q.right &&
                   static_cast<float>(mark.top) >= q.top && static_cast<float>(mark.bottom) <= q.bottom;
        });
    };
    if (!std::ranges::all_of(marks,covered)) return {};
    std::erase_if(unmatched,covered);
    // An isolated dash can be wider than the scan halo. Outside text,
    // require tall continuous boundaries or long, flat dividers. The
    // Tiny detector must still find no response there.
    std::vector<Bounds> ends, sides;
    // Rounded corners can move between bands. Keep that reach below
    // the narrowest gutter so the two facing edges remain distinct.
    int reach = 8;
    for (const auto& gap : gaps) reach = std::min(reach,gap.width()-1);
    for (const auto& edge : components(std::move(unmatched),reach)) {
        if (edge.height() >= std::max(64,2*largest) && edge.width()*5 <= edge.height()) {
            sides.push_back(edge);
            continue;
        }
        if (edge.height()>8 || edge.width()>3) return {};
        ends.push_back(edge);
    }
    if (!dividers(ends,runs,width,largest)) return {};
    // A single upright, or both sides of a thick I, do not establish
    // a panel. Require a matching side and substantial separation.
    if (sides.size()%2 || sides.size()>128) return {};
    std::ranges::sort(sides, {}, [](const auto& b) { return std::array{b.top,b.bottom,b.left}; });
    for (std::size_t i=0; i<sides.size(); i+=2) {
        const auto& a = sides[i];
        const auto& b = sides[i+1];
        if (a.top != b.top || a.bottom != b.bottom || b.left-a.right < std::max(64,3*largest))
            return {};
    }
    if (columns > column_limit && (!verify || !spaced_columns(sides,result.lines,largest))) return {};
    if ((!checks.empty() || !gaps.empty()) && !stable_columns(result.lines)) return {};
    if (!gaps.empty() && !panel_bounds(gaps,sides,height,result.lines)) return {};
    if ((!checks.empty() || !gaps.empty()) && !verify(checks,gaps)) return {};
    result.divisor = std::clamp(smallest/9,1,4);
    return result;
}

bool confirmed(const Proposal& proposal, std::span<const Evidence> votes) {
    if (proposal.lines.empty() || votes.size() != proposal.lines.size()+1 ||
        proposal.divisor < 1 || proposal.divisor > 4) return false;
    if (votes[0].count) throw std::runtime_error("Invalid AMD detector probabilities.");
    if (votes[0].peak) return false; // any above-threshold response outside the candidate regions
    for (std::size_t i=0; i<proposal.lines.size(); ++i) {
        const auto& v = votes[i+1];
        const auto& ink = proposal.lines[i].ink;
        const int width = (ink.width()+proposal.divisor-1)/proposal.divisor;
        if (v.peak > std::bit_cast<unsigned>(1.f) || v.occupied > 0xffffu ||
            v.left_count > v.count || v.right_count > v.count-v.left_count ||
            v.count > 960u*960*max_tiles || v.left_sum > v.left_count*max_offset ||
            v.right_sum > v.right_count*max_offset || v.reserved)
            throw std::runtime_error("Invalid AMD text evidence.");
        // A narrow label may have less than one detector pixel per
        // bin. Accept less horizontal spread only with a high peak and
        // multiple strong responses on each side of the centre.
        const int occupied = std::popcount(v.occupied);
        const bool narrow = width >= 3 && width < 16 && v.peak >= std::bit_cast<unsigned>(.95f) &&
                            v.left_count >= 2 && v.right_count >= 2 &&
                            occupied >= std::clamp(width/3,2,8) &&
                            (v.occupied & 0x003f) && (v.occupied & 0xfc00);
        if (!narrow && (v.peak < std::bit_cast<unsigned>(.5f) || !v.left_count || !v.right_count ||
                        occupied < std::clamp(width/2,3,10) ||
                        !(v.occupied & 15) || !(v.occupied & 0xf000))) return false;
        // Widely separated clusters may correspond to distinct labels.
        if (width >= 64)
            for (unsigned j=2; j<=10; ++j)
                if (!(v.occupied & (15u<<j))) return false;
        // A horizontal crop cannot substitute for a tilted baseline.
        const double left = static_cast<double>(v.left_sum)/v.left_count;
        const double right = static_cast<double>(v.right_sum)/v.right_count;
        if (std::abs(left-right) > .30*ink.height()) return false;
    }
    return true;
}

} // namespace okuread::amd::layout
