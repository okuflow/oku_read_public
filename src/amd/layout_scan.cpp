#include "layout_scan.hpp"

#include "line_scan_dxil.hpp"
#include "line_checks_dxil.hpp"
#include "line_evidence_dxil.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace okuread::amd::layout {

Scanner::Scanner(const directml::Context& context)
    : context_(context),
      scan_(context.create_compute_pipeline(directml::dxil::line_scan,2,3*sizeof(int))),
      check_(context.create_compute_pipeline(directml::dxil::line_checks,2,3*sizeof(unsigned))),
      observe_(context.create_compute_pipeline(directml::dxil::line_evidence,3,12*sizeof(int))) {}

Measurement Scanner::scan(const directml::Buffer& pixels, int width, int height) const {
    if (width < 1 || height < 1 || width > 16384 || height > 16384 ||
        pixels.size() < 4ULL*width*height) throw std::invalid_argument("Invalid text scan dimensions.");
    Measurement page;
    page.records = context_.create_storage_buffer(sizeof(ScanCounts)+max_runs*sizeof(Strip), true);
    ScanCounts counts{};
    page.records.upload(&counts,sizeof(counts));
    const std::array<const directml::Buffer*,2> buffers{&pixels,&page.records};
    const int pc[]{width,height,static_cast<int>(max_runs)};
    context_.dispatch_and_wait(scan_,buffers,pc,sizeof(pc),
                               static_cast<unsigned>((width+127)/128),static_cast<unsigned>((height+3)/4));
    page.records.download(&counts,sizeof(counts));
    if (counts.runs > max_runs) return page;
    page.marks.emplace();
    if (!counts.runs) return page;
    std::vector<Strip> runs(counts.runs);
    page.records.download(runs.data(),runs.size()*sizeof(Strip),sizeof(counts));
    const auto verify = [&](std::span<const Stroke> strokes, std::span<const Bounds> gaps) {
        struct Check { Bounds area, background; std::uint32_t accepted; };
        static_assert(sizeof(Check) == 36);
        if (strokes.size() > max_strokes || gaps.size() > max_gutters) return false;
        const auto bounded = [&](const Bounds& b) {
            return b.left >= 0 && b.top >= 0 && b.right <= width && b.bottom <= height &&
                   b.width() >= 1 && b.width() <= 32 && b.height() >= 1 && b.height() <= 32;
        };
        // The strip list is already on the host. Reuse its allocation
        // for these bounded regions, then for the detector evidence.
        std::vector<Check> tests;
        tests.reserve(strokes.size() + gaps.size());
        for (const auto& s : strokes) {
            if (!bounded(s.ink) || !bounded(s.background)) return false;
            tests.push_back({s.ink,s.background,0});
        }
        for (const auto& b : gaps) {
            if (b.left < 16 || b.right > width-16 || b.top < 1 || b.bottom >= height ||
                b.height() <= max_height || b.width() < 5 || b.width() > 16) return false;
            tests.push_back({b,{},0});
        }
        const auto bytes = tests.size()*sizeof(Check);
        if (!bytes || bytes > page.records.size()) return false;
        const unsigned params[]{static_cast<unsigned>(width),static_cast<unsigned>(height),
                                static_cast<unsigned>(strokes.size())};
        page.records.upload(tests.data(),bytes);
        context_.dispatch_and_wait(check_,buffers,params,sizeof(params),static_cast<unsigned>(tests.size()),1);
        page.records.download(tests.data(),bytes);
        return std::ranges::all_of(tests,[](const Check& t) { return t.accepted == 1; });
    };
    page.marks = marks(runs,width,height);
    page.proposal = propose(width,height,counts,runs,verify);
    const auto& lines = page.proposal.lines;
    if (lines.empty()) return page;

    // Retire the completed scan and use disjoint ranges of its allocation
    // for the readback prefix and the geometry input to the next dispatch.
    page.evidence.resize(lines.size()+1);
    const auto bytes = page.evidence.size()*sizeof(Evidence);
    static_assert((max_lines+1)*sizeof(Evidence) + max_lines*sizeof(Bounds) <= max_runs*sizeof(Strip));
    std::vector<Bounds> boxes;
    boxes.reserve(lines.size());
    for (const auto& line : lines) {
        const auto& b = line.ink;
        const int x = std::max(0,std::min(b.height()/4,b.height()*35/100-2));
        const int y = std::max(0,std::min(b.height()*15/100,b.height()*24/100-2));
        boxes.push_back({b.left-x,b.top-y,b.right+x,b.bottom+y});
    }
    page.records.upload(boxes.data(),boxes.size()*sizeof(Bounds),bytes);
    page.totals = context_.create_storage_buffer(bytes);
    return page;
}

bool Scanner::observe(Measurement& page, const directml::Buffer& map, int stride, int rows,
                      Bounds valid, Bounds interior) const {
    const auto lines = page.proposal.lines.size();
    const auto bytes = (lines+1)*sizeof(Evidence);
    const int divisor = page.proposal.divisor;
    if (stride < 32 || stride > 960 || stride%32 || rows < 32 || rows > 960 || rows%32 ||
        map.size() < sizeof(float)*stride*rows || valid.left < 0 || valid.top < 0 ||
        valid.right > 16384 || valid.bottom > 16384 || valid.width() > stride || valid.height() > rows ||
        valid.width() < 1 || valid.height() < 1 || divisor < 1 || divisor > 4 ||
        interior.left < valid.left || interior.top < valid.top ||
        interior.right > valid.right || interior.bottom > valid.bottom ||
        interior.right <= interior.left || interior.bottom <= interior.top ||
        !lines || lines > max_lines || page.totals.size() != bytes ||
        page.records.size() < bytes+lines*sizeof(Bounds) || page.tiles >= max_tiles)
        throw std::invalid_argument("Invalid AMD text measurement.");
    // Coordinates refer to the whole reduced screen. No tile can erase
    // evidence collected by an earlier one, including a negative vote.
    const int pc[]{stride,valid.width(),valid.height(),valid.left,valid.top,divisor,
                   static_cast<int>(lines),4*divisor,interior.left,interior.top,interior.right,interior.bottom};
    const auto* raw = reinterpret_cast<const std::uint8_t*>(pc);
    directml::Context::DispatchStep step{&observe_,{&map,&page.records,&page.totals},{raw,raw+sizeof(pc)},
        static_cast<unsigned>(stride/16),static_cast<unsigned>(rows/16),1,
        page.tiles ? nullptr : &page.totals,{0,bytes,0}};
    context_.dispatch_batch_and_wait(std::span(&step,1),std::span(&page.totals,1),&page.records);
    ++page.tiles;
    Evidence status{};
    page.records.download(&status,sizeof(status));
    if (status.count) throw std::runtime_error("Invalid AMD detector probabilities.");
    return !status.peak;
}

bool Scanner::finish(Measurement& page) const {
    if (!page.tiles || page.evidence.size() != page.proposal.lines.size()+1) return false;
    page.records.download(page.evidence.data(),page.evidence.size()*sizeof(Evidence));
    return confirmed(page.proposal,page.evidence);
}

} // namespace okuread::amd::layout
