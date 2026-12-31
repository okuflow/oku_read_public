// Pure geometry and decision tests. All intervals are in screen coordinates.
#include "amd/text_layout.hpp"
#include "amd/initial_case.hpp"
#include "amd/layout_reading.hpp"
#include "amd/tile_window.hpp"
#include "prototype/large_type.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <limits>
#include <random>
#include <source_location>
#include <stdexcept>

namespace {
using namespace okuread::amd::layout;
using Runs = std::vector<Strip>;

static_assert(sampling_width(1024,32.f,8) == 840);
static_assert(sampling_width(224,32.f,8) == 184);
static_assert(sampling_width(223,32.f,8) == 223);
static_assert(sampling_width(1025,64.f,8) == 1025);
static_assert(sampling_width(480,31.9f,8) == 480);
static_assert(sampling_width(480,32.f,7) == 480);

void check(bool value, std::source_location source = std::source_location::current()) {
    if (!value) {
        std::fprintf(stderr,"Line %u\n",static_cast<unsigned>(source.line()));
        throw std::runtime_error("Unexpected text layout decision.");
    }
}

Strip strip(unsigned left, unsigned top, unsigned right, unsigned bottom, unsigned strength = 48) {
    const unsigned rows = bottom > top && bottom-top <= 4 ? ((1u<<(bottom-top))-1) << (top%4) : 0;
    return {left | (right << 16),top | (bottom << 16),0x7e7e7eu | (rows<<24),strength};
}

Runs page(unsigned height = 20) {
    Runs runs;
    for (unsigned y=16; y<=160; y+=48) {
        for (unsigned i=0; i<height; i+=4) {
            // A single label that crosses the x=128 group boundary.
            const auto end = y+std::min(i+4,height);
            runs.push_back(strip(80,y+i,126,end));
            runs.push_back(strip(128,y+i,174,end));
        }
    }
    return runs;
}

Proposal test(const Runs& runs) {
    return propose(256,256,{static_cast<unsigned>(runs.size()),800,700,600},runs);
}

void grouping() {
    auto input = page();
    auto a = test(input);
    check(a.lines.size() == 4 && a.divisor == 2);
    std::ranges::reverse(input);
    auto b = test(input);
    check(b.lines.size() == 4 && b.divisor == 2);
    for (std::size_t i=0; i<a.lines.size(); ++i) {
        const auto& box = b.lines[i];
        check(box.ink.left == 80 && box.ink.right == 174 && box.ink.top == 16+static_cast<int>(i)*48);
        check(box.ink.height() == 20 && box.left == a.lines[i].left && box.bottom == a.lines[i].bottom);
    }
    // A detached mark must be covered by the actual padded crop.
    input.push_back(strip(75,21,76,22));
    check(test(input).lines.size() == 4);
    input.push_back(strip(24,17,25,18));
    check(test(input).lines.empty());
    check(test(page(7)).lines.size() == 4);
    check(test(page(6)).lines.empty());
    const auto spaced = [](unsigned width, unsigned gap, unsigned h) {
        Runs r;
        for (unsigned y=16; y<36; y+=4) {
            r.push_back(strip(56-width,y,56,y+4));
            if (y < 16+h) r.push_back(strip(56+gap,y,56+gap+width,y+4));
        }
        return test(r).lines.size();
    };
    check(spaced(40,24,20) == 1);
    check(spaced(40,25,20) == 2);
    check(spaced(19,24,20) == 2);
    check(spaced(40,24,12) == 2);
    // Repeated gaps between vertically aligned columns are ambiguous,
    // even if each individual space could plausibly separate two words.
    const auto columns = [](unsigned shift) {
        Runs r;
        for (unsigned row=0; row<2; ++row) {
            const auto x = shift*row;
            for (unsigned y=16; y<36; y+=4) {
                const auto top = y+row*32;
                r.push_back(strip(4+x,top,44+x,top+4));
                r.push_back(strip(68+x,top,108+x,top+4));
            }
        }
        return test(r);
    };
    check(columns(0).lines.empty());
    check(columns(12).lines.empty());
    check(columns(18).lines.size() == 2);
    input = page();
    input.resize(10);
    check(test(input).lines.size() == 1);
    // The first and last row are present but there is a two-row gap.
    input[4].axis &= 0x09ffffffu;
    input[5].axis &= 0x09ffffffu;
    check(test(input).lines.empty());
    input = page();
    for (unsigned y=16; y<28; y+=4) input.push_back(strip(65,y,71,y+4,4));
    check(test(input).lines.empty()); // a separate faint label next to dark ink

    auto unpaired = [](unsigned x, unsigned top) {
        auto run = strip(x,top,x,top+4,0);
        run.axis = unmatched_axis;
        return run;
    };
    input = page();
    input.push_back(unpaired(82,16));
    check(test(input).lines.size() == 4); // covered by the full crop
    input.push_back(unpaired(52,20));
    check(test(input).lines.empty());
    for (unsigned y=24; y<92; y+=4) input.push_back(unpaired(52,y));
    check(test(input).lines.empty()); // an isolated tall stroke
    auto upright = input;
    for (unsigned y=20; y<92; y+=4) upright.push_back(unpaired(73,y));
    check(test(upright).lines.empty()); // both sides of one wide stem
    for (unsigned y=20; y<92; y+=4) input.push_back(unpaired(235,y));
    check(test(input).lines.size() == 4); // paired sides of a panel
    input.push_back(unpaired(52,96)); // four-row break
    check(test(input).lines.empty());
    input = page();
    input.push_back(unpaired(14,200));
    input.push_back(unpaired(235,200));
    check(test(input).lines.size() == 4);
    input.push_back(unpaired(36,200));
    input.push_back(unpaired(213,200));
    check(test(input).lines.empty()); // two dashes are not a divider
    input = page();
    input.push_back(unpaired(14,16));
    input.push_back(unpaired(235,16));
    check(test(input).lines.empty()); // transitions hidden by proposed text

    input = page();
    for (auto& run : input) if ((run.y & 65535u) < 40) run.contrast = 5;
    check(test(input).lines.empty());
    input = page();
    input.push_back(strip(1,204,60,208));
    input.push_back(strip(1,208,60,212));
    input.push_back(strip(1,212,60,216));
    check(test(input).lines.empty());

    input = page();
    check(propose(256,256,{40,800,700,50},input).lines.empty());
    check(propose(256,256,{40,30000,700,600},input).lines.empty());
    check(propose(256,256,{40000,800,700,600},input).lines.empty());
    check(propose(256,256,{39,800,700,600},input).lines.empty());
    check(propose(0,256,{40,800,700,600},input).lines.empty());
    check(test({}).lines.empty());

    for (auto bad : {strip(75,8,130,12),strip(75,8,90,13),strip(75,9,90,8),
                     strip(10,8,11,12,99),strip(75,8,79,12,1),strip(75,8,79,12,2),
                     strip(75,8,79,12,3),strip(75,8,79,12,4)}) {
        if (bad.contrast == 1) bad.axis = 0x0f3f3f3f; // all three normalized components are zero
        if (bad.contrast == 2) bad.axis &= 0x00ffffffu;
        if (bad.contrast == 3) bad.axis &= 0x0effffffu;
        if (bad.contrast == 4) bad.axis &= 0x07ffffffu;
        auto corrupt = page();
        corrupt.push_back(bad);
        bool failed = false;
        try { (void)test(corrupt); } catch (const std::runtime_error&) { failed = true; }
        check(failed);
    }
}

void evidence() {
    const auto layout = test(page());
    const Evidence good{128,std::bit_cast<unsigned>(.9f),65535,40,380,40,400,0};
    std::vector<Evidence> votes(5,good);
    votes[0] = {};
    check(confirmed(layout,votes));
    check(!confirmed(layout,std::span(votes).first(4)));
    check(!confirmed({},{}));
    auto narrow = layout;
    auto& ink = narrow.lines[0].ink;
    ink.right = ink.left+24; // 12 detector pixels
    votes[1].peak = std::bit_cast<unsigned>(.95f);
    votes[1].occupied = 0x0b58;
    check(confirmed(narrow,votes));
    check(!confirmed(layout,votes));
    // A central high-confidence band is insufficient once there is a
    // detector pixel per bin, even when the screen was reduced fourfold.
    auto resolved = narrow;
    resolved.divisor = 4;
    auto& resolved_ink = resolved.lines[0].ink;
    votes[1].occupied = 0x0ff0;
    for (const int width : {16,24,30,31,32}) {
        resolved_ink.right = resolved_ink.left + width*4;
        check(!confirmed(resolved,votes));
    }
    votes[1].occupied = 0x0b58;
    votes[1].peak = std::bit_cast<unsigned>(.949f);
    check(!confirmed(narrow,votes));
    votes[1].peak = std::bit_cast<unsigned>(1.f);
    votes[1].occupied = 0x03f0;
    check(!confirmed(narrow,votes));
    votes[1].occupied = 0x0b58;
    votes[1].left_count = 1;
    votes[1].left_sum = 10;
    check(!confirmed(narrow,votes));
    votes[1] = good;
    // A single response outside every candidate invalidates the page.
    votes[0].peak = 1;
    check(!confirmed(layout,votes));
    votes[0] = {};
    for (const auto mask : {0x0fffu,0xfff0u,0xf001u}) {
        votes[1].occupied = mask;
        check(!confirmed(layout,votes));
    }
    votes[1] = good;
    votes[1].occupied = 0xfc3fu; // enough votes but a wide interior gap
    check(confirmed(layout,votes)); // 47 detector pixels, below the gap limit
    auto wider = layout;
    wider.divisor = 1;
    check(!confirmed(wider,votes));
    votes[1] = good;
    votes[1].left_count = 0;
    votes[1].left_sum = 0;
    check(!confirmed(layout,votes));
    votes[1] = good;
    votes[1].right_sum = 700;
    check(!confirmed(layout,votes));
    votes[1] = good;
    votes[1].peak = std::bit_cast<unsigned>(.49f);
    check(!confirmed(layout,votes));
    for (unsigned which : {0u,1u,2u,3u}) {
        votes[which] = which ? good : Evidence{};
        if (which == 3) votes[3].reserved = 42;
        else if (which == 2) votes[2].right_sum = 0xffffffffu;
        else if (which) votes[1].peak = 0x7fc00000u;
        else votes[0].count = 1;
        bool failed = false;
        try { (void)confirmed(layout,votes); } catch (const std::runtime_error&) { failed = true; }
        check(failed);
        votes[which] = which ? good : Evidence{};
    }
}

void reading_agreement() {
    using Token = Reading::Token;
    Reading::Quad view{};
    view.validWidth = 240;
    const std::array<Token,4> first{{{11,0,0,.92f},{2,1,1,.96f},{9,3,4,.98f},{1,5,6,.95f}}};
    auto other = first;
    other[1].first = 2;
    other[1].confidence = .99f;
    check(Reading::eligible(view,first,30) && Reading::eligible(view,other,30));
    check(Reading::same_labels(first,other));
    other[1].id = 3;
    check(!Reading::same_labels(first,other));
    check(!Reading::same_labels(first,std::span(other).first(3)));
    check(!Reading::same_labels({},{}));
    check(!Reading::eligible(view,first,4));
    check(!Reading::eligible(view,std::span(first).first(1),30));
    other[1].confidence = .5f;
    check(!Reading::eligible(view,other,30));
    other[1].confidence = std::numeric_limits<float>::quiet_NaN();
    check(!Reading::eligible(view,other,30));
    other[1].confidence = 1.1f;
    check(!Reading::eligible(view,other,30));
    view.ribbon.valid = true;
    check(!Reading::eligible(view,first,30));
    view.ribbon.valid = false;
    view.ribbon.unsupported = true;
    check(!Reading::eligible(view,first,30));
    view.ribbon.unsupported = false;
    view.encoding = static_cast<decltype(view.encoding)>(1);
    check(!Reading::eligible(view,first,30));
    check(Reading::retry_limit(3) == 2 && Reading::retry_limit(8) == 4);
    check(Reading::retry_limit(20) == 8 && Reading::retry_limit(128) == 16);
}

void native_first() {
    using okuread::prototype::gpu::Region;
    using okuread::prototype::large_type::NativeTrial;
    const auto ask = [](std::initializer_list<Region> regions) { return Reading::native_first(regions); };
    check(!ask({}));
    check(ask({{10,10,40,12}}) && ask({{10,10,5,4}}) && ask({{10,10,2,6}}) && ask({{10,10,200,64}}));
    // Specks, hairlines and oversized shapes give the trial nothing to judge.
    check(!ask({{10,10,1,30}}) && !ask({{10,10,4,5}}) && !ask({{10,10,90,3}}) && !ask({{10,10,90,65}}));
    check(ask({{10,10,90,65},{10,90,30,12}}));
    // Whatever this accepts, the trial must hold at least one label.
    for (int w=1; w<8; ++w) for (int h=1; h<67; ++h) {
        const Region r{4,4,w,h};
        check(Reading::native_first(std::span(&r,1)) == !NativeTrial(std::span(&r,1)).holds());
    }
}

void compressed_ending() {
    Reading::Quad view{};
    view.validWidth = 48;
    std::array<int,7> ids{1,2,3,4,5,0,5};
    std::array<float,7> scores{};
    std::array<float,7> spaces{};
    scores.back() = 1.f;
    const auto repeat = [&] {
        return Reading::repeated_tail(view,60,9,8,ids,scores,spaces);
    };
    check(repeat());
    check(Reading::repeated_tail(view,60,{},8,ids,scores,spaces));
    check(!Reading::repeated_tail(view,60,8,8,ids,scores,spaces));
    check(!Reading::repeated_tail(view,48,9,8,ids,scores,spaces));
    check(!Reading::repeated_tail(view,60,9,8,std::span(ids).first(6),scores,spaces));
    check(!Reading::repeated_tail(view,60,9,8,ids,std::span(scores).first(6),spaces));
    check(!Reading::repeated_tail(view,60,9,8,ids,scores,std::span(spaces).first(6)));
    ids[4] = 0;
    check(!repeat());
    ids[3] = 5;
    check(repeat());
    spaces[4] = .01f;
    check(!repeat()); // compaction would insert a space
    spaces[4] = 0;
    ids[5] = 5;
    check(!repeat()); // no separating blank
    ids[5] = 0;
    scores.back() = .96f;
    check(!repeat());
    scores.back() = std::numeric_limits<float>::quiet_NaN();
    check(!repeat());
    scores.back() = .99f;
    ids[3] = ids[6] = 7;
    check(!repeat()); // space class
    ids[3] = ids[6] = 5;
    check(repeat());
    view.validWidth = 47;
    check(!repeat());
    view.validWidth = 48;
    view.ribbon.unsupported = true;
    check(!repeat());
}

void initial_case() {
    using Token = InitialCase::Token;
    const std::vector<std::string> dictionary{"","i","\xc4\xb0","\xc4\xb1","k"," ","n"};
    InitialCase initials{dictionary};
    const std::array<Token,4> first{{{1},{4},{5},{6}}};
    auto second = first;
    second.front().id = 2;
    InitialCase::Quad q{};
    q.xy[0] = q.xy[6] = 10.f;
    q.xy[2] = q.xy[4] = 90.f;
    q.xy[1] = q.xy[3] = 3.f;
    q.xy[5] = q.xy[7] = 43.f;
    initials.observe(first);
    check(!initials.sample(first,q,50));
    initials.observe(second);
    const auto retry = initials.sample(first,q,50);
    check(retry && retry->xy[1]>q.xy[1] && retry->xy[5]<q.xy[5] && retry->validWidth==130);
    check(!initials.sample(second,q,50) && !initials.sample(first,q,43));
    check(initials.confirms(first,second) && !initials.confirms(second,first));
    second[2].id = 4;
    check(!initials.confirms(first,second));
    check(!initials.confirms(first,std::span(second).first(3)));
    InitialCase other{dictionary};
    other.observe(std::array<Token,1>{{{3}}});
    check(other.sample(first,q,50).has_value());
    q.xy[4] += 1;
    check(!initials.sample(first,q,50));
    q.xy[4] = q.xy[2] = 900.f;
    check(!initials.sample(first,q,50));
}

void leading_letters() {
    using Token = InitialCase::Token;
    const std::vector<std::string> dictionary{"","i","\xc4\xb0","\xc4\xb1","k"," ","n","\xc3\xa9","\xc3\x89","!","2"};
    const InitialCase initials{dictionary};
    const auto same_letter = [&](const std::string& a, const std::string& b) {
        return a==dictionary[7] && b==dictionary[8];
    };
    InitialCase::Quad q{};
    q.xy[0]=q.xy[6]=10.f; q.xy[2]=q.xy[4]=90.f;
    q.xy[1]=q.xy[3]=3.f; q.xy[5]=q.xy[7]=43.f;
    q.validWidth=96;
    std::vector<Token> first{{4,4,5,.95f},{1},{5},{6}};
    const auto view = initials.leading(first,q,50);
    check(view && view->validWidth==112 && view->xy[1]>3.f && view->xy[5]<43.f);
    check(view->xy[0]==10.f && view->xy[2]==90.f && q.validWidth==96 && q.xy[1]==3.f);
    check(!initials.leading(std::span(first).first(2),q,50));
    check(!initials.leading(first,q,43));
    for (int variant=0; variant<6; ++variant) {
        auto invalid = q;
        if (variant==0) invalid.validWidth=0;
        if (variant==1) invalid.validWidth=okuread::prototype::gpu::pack_width+1;
        if (variant==2) invalid.ribbon.valid=true;
        if (variant==3) invalid.ribbon.unsupported=true;
        if (variant==4) invalid.encoding=static_cast<okuread::prototype::gpu::QuadEncoding>(1);
        if (variant==5) invalid.xy[1]=invalid.xy[3]=0.f;
        check(!initials.leading(first,invalid,50));
    }

    // A missing first symbol requires four blank steps and two full
    // readings with a confident prefix and the exact original suffix.
    std::vector<Token> full{{6,1,2,.97f},{4},{1},{5},{6}};
    auto tight = full;
    const auto alphanumeric = [](std::string_view s) { return s=="n" || s=="2"; };
    const auto agrees = [&] {
        return initials.consensus({first,96},{full,96},{tight,112},same_letter,alphanumeric);
    };
    check(agrees());
    full.front().id=tight.front().id=9;
    check(!agrees());
    full.front().id=tight.front().id=10;
    check(agrees());
    full.front().id=tight.front().id=6;
    full.front().last=3;
    check(agrees());
    full.front().last=4;
    check(!agrees());
    full.front().last=2;
    tight.front().last=4;
    check(!agrees());
    // A step ending at 5/128 still fits in the first 4/96 of the crop.
    check(initials.consensus({first,96},{full,96},{tight,128},same_letter,alphanumeric));
    tight.front().last=2;
    check(!initials.consensus({first,96},{full,0},{tight,112},same_letter,alphanumeric));
    tight.front().first=0;
    check(agrees());
    tight.front().confidence=.969f;
    check(!agrees());
    tight=full;
    tight[3].id=1;
    check(!agrees());
    full[3].id=1;
    check(!agrees());
    full[3].id=tight[3].id=5;
    first.front().first=3;
    check(!agrees() && !initials.leading(first,q,50));
    first.front().first=4;
    full.front().id=tight.front().id=5;
    check(!agrees());
    tight.pop_back();
    check(!agrees());
    check(!initials.consensus({first,96},{},{},same_letter,alphanumeric));

    // Case changes never substitute an unrelated accented letter, change
    // the rest of the line or demote an already recognized capital İ.
    first.front()={7,1,2,.79f};
    check(initials.leading(first,q,50).has_value());
    full=tight=first;
    full.front()={8,1,2,.90f};
    tight.front()={8,2,3,.80f};
    check(agrees());
    first.front().confidence=.80f;
    check(!agrees());
    first.front().confidence=.79f;
    full.front().confidence=.89f;
    check(!agrees());
    full.front().confidence=.95f;
    tight.front().confidence=.799f;
    check(!agrees());
    tight.front().confidence=.95f;
    first.front().confidence=.90f;
    check(!agrees() && !initials.leading(first,q,50));
    first.front().confidence=.79f;
    full[2].id=tight[2].id=1;
    check(!agrees());
    full[2].id=tight[2].id=5;
    first.front().id=3;
    check(!agrees());
    first.front().id=2;
    check(!initials.leading(first,q,50));
    check(!initials.consensus({first,96},{full,96},{tight,112},
                              [](const auto&,const auto&) { return true; },alphanumeric));
}

// At the round corner a change from an unpaired edge to an opposite
// pair can occur at the same x within a single four-row band.
Runs panels(unsigned gap, bool mixed, bool ambiguous = false) {
    Runs lines;
    const auto wall = [](unsigned x, unsigned y, unsigned end) {
        return Strip{x|(x<<16),y|(end<<16),unmatched_axis,0};
    };
    for (unsigned y=12; y<300; y+=4) {
        lines.push_back(wall(16,y,y+4));
        lines.push_back(wall(496,y,y+4));
        const unsigned start = mixed && y == 12 ? y+1 : y;
        if (start != y) {
            lines.push_back(wall(236,y,start));
            lines.push_back(wall(236+gap,y,start));
        }
        auto left = strip(236,start,236,y+4,4);
        left.axis &= 0xff000000u; // opposite directions across the gap
        lines.push_back(left);
        lines.push_back(strip(236+gap,start,236+gap,y+4,4));
    }
    for (const unsigned y : {48u,124u,212u}) {
        for (unsigned i=y; i<y+20; i+=4) {
            lines.push_back(ambiguous ? strip(174,i,215,i+4) : strip(32,i,124,i+4));
            lines.push_back(ambiguous ? strip(278,i,326,i+4) : strip(300,i,382,i+4));
        }
    }
    return lines;
}

void second_look() {
    using okuread::prototype::gpu::Region;
    namespace large_type = okuread::prototype::large_type;
    constexpr okuread::Size page{2560,1440}, sheet{960,960};
    std::vector<Region> text;
    for (int i=0; i<100; ++i) text.push_back({20+250*(i%10),20+140*(i/10),60,8});
    const auto trial = [&](int labels, int missing, int width) {
        std::vector<Region> few(text.begin(),text.begin()+labels);
        few.front().width = width;
        large_type::NativeTrial result(few,page,sheet);
        for (int i=missing; i<labels; ++i) {
            const auto& r = few[static_cast<std::size_t>(i)];
            result.detected(static_cast<float>(r.x),static_cast<float>(r.y),
                            static_cast<float>(r.x+r.width),static_cast<float>(r.y+r.height));
        }
        return result;
    };
    // Few enough misses are read again in one sheet, even if they are most
    // of the page. More of them, or one without room, decide as before.
    check(trial(20,16,60).holds() && trial(100,16,60).holds() && !trial(100,17,60).holds());
    check(large_type::recheck_sheets(trial(20,16,60).missing(),page,sheet.width,sheet.height).size() == 1);
    check(trial(20,1,440).holds() && !trial(20,2,441).holds() && !trial(10,1,441).holds() && trial(20,0,900).holds());
    check(trial(20,16,60).holds_after({0,0,900,800},page) && !trial(100,30,60).holds_after({0,0,2560,800},page));
    // Neighbours join into one patch only while that patch has room.
    std::vector<Region> run;
    for (int i=0; i<12; ++i) run.push_back({100+64*i,300,60,8});
    const auto joined = large_type::NativeTrial(run,page,sheet).missing();
    check(joined.size() == 2 && joined[0].width == 380 && joined[1].width == 380);
    check(large_type::NativeTrial(run).missing().size() == 1);
}

void boundaries() {
    const auto scan = [](const Runs& input, const Verify& verify = {}) {
        const auto n = static_cast<unsigned>(input.size());
        return propose(512,320,{n,4*n,n,3*n},input,verify);
    };
    const auto decline = [](auto,auto) { return false; };
    for (auto gap : {5u,8u,9u,12u,16u}) {
        for (const bool mixed : {false,true}) {
            auto input = panels(gap,mixed);
            const auto confirm = [&](std::span<const Stroke> strokes, std::span<const Bounds> gaps) {
                check(strokes.empty() && gaps.size()==1);
                const auto& b = gaps.front();
                return b.left == 236 && b.width() == static_cast<int>(gap) && b.top == 12 && b.bottom == 300;
            };
            check(scan(input).lines.empty());
            check(scan(input,decline).lines.empty());
            check(scan(input,confirm).lines.size()==6);
            std::ranges::reverse(input);
            check(scan(input,confirm).lines.size()==6);
            // An independent mark in the interval cannot be discarded.
            input.push_back({238u|(238u<<16),144u|(146u<<16),unmatched_axis,0});
            check(scan(input,confirm).lines.empty());
        }
    }
    const auto allow = [](auto,auto) { return true; };
    check(scan(panels(4,false),allow).lines.empty());
    check(scan(panels(17,false),allow).lines.empty());
    // The ink gap is only about three line heights. Different boxes
    // could read across rows instead of down the adjacent columns.
    check(scan(panels(12,true,true),allow).lines.empty());
    auto missing = panels(12,false);
    std::erase_if(missing,[](const Strip& q) {
        return (q.x&65535u)==236 && (q.y&65535u)==128;
    });
    check(scan(missing,allow).lines.empty());
}

void curved_strokes() {
    Runs input;
    for (unsigned y=16; y<56; y+=4) input.push_back(strip(24,y,111,y+4));
    for (unsigned y=28; y<44; y+=4) input.push_back(strip(116,y,120,y+4));
    const auto run = [&](bool proof) {
        return propose(256,128,{static_cast<unsigned>(input.size()),100,80,65},input,
            [&](std::span<const Stroke> checks, std::span<const Bounds> gaps) {
                check(checks.size()==1 && gaps.empty());
                const auto& s = checks.front();
                check(s.ink.left==110 && s.ink.right==117 && s.ink.top==30 && s.ink.bottom==42);
                check(s.background.left==120 && s.background.right==122);
                return proof;
            });
    };
    check(test(input).lines.empty());
    check(run(false).lines.empty());
    const auto proposal = run(true);
    check(proposal.lines.size()==1 && proposal.lines.front().ink.right==120);
    // A large curved letter can have a shorter outside edge. It still
    // needs continuous ink across the gap, with clear paper beside it.
    Runs edge;
    for (unsigned y=16; y<96; y+=4) {
        edge.push_back(strip(24,y,127,y+4));
        edge.push_back(strip(128,y,226,y+4));
    }
    for (unsigned y=48; y<64; y+=4) edge.push_back(strip(234,y,237,y+4));
    const auto arc = [&](bool solid) {
        return propose(384,160,{static_cast<unsigned>(edge.size()),100,80,65},edge,
            [&](std::span<const Stroke> checks, std::span<const Bounds> gaps) {
                check(gaps.empty() && checks.size()==1);
                const auto& s = checks.front();
                check(s.ink.left==225 && s.ink.right==235 && s.ink.top==50 && s.ink.bottom==62);
                return solid;
            });
    };
    check(arc(false).lines.empty());
    check(arc(true).lines.size()==1);
    // Detached low-contrast marks still require ordinary detection.
    for (unsigned y=76; y<92; y+=4) input.push_back(strip(114,y,119,y+4,7));
    check(run(true).lines.empty());
}


void speculative_work() {
    Runs records;
    for (unsigned row=0; row<40; ++row) {
        const unsigned top = row*40+16;
        for (unsigned y=top; y<top+20; y+=4)
            for (unsigned x=128; x<640; x+=128)
                records.push_back(strip(x,y,x+127,y+4));
        if (row != 19 && row != 39) continue;
        const auto n = static_cast<unsigned>(records.size());
        auto layout = propose(1024,1800,{n,4*n,4*n,4*n},records);
        // Twenty long labels fit in the speculative recognition budget.
        // Forty can demand more than 32 full rows before any retries.
        if (row == 19) check(layout.lines.size() == 20);
        else check(layout.lines.empty());
    }
}

void tile_marks() {
    const std::vector<Strip> page{
        strip(40,8,60,12), strip(70,24,90,28), strip(100,33,110,36), // two blocks of text
        strip(130,8,130,12), {200u|(200u<<16),40u|(44u<<16),unmatched_axis,0}, // a thin bar, the side of a panel
        {250u|(255u<<16),41u|(44u<<16),unmatched_axis,0}, strip(0,60,9,64)};
    const auto found = marks(page,320,64);
    const auto same = [](std::span<const Bounds> a, std::initializer_list<Bounds> b) {
        return std::ranges::equal(a,b,[](const Bounds& p, const Bounds& q) {
            return p.left == q.left && p.top == q.top && p.right == q.right && p.bottom == q.bottom;
        });
    };
    check(same(found.strokes,{{39,8,91,28},{0,33,111,64}}));
    check(same(found.edges,{{39,8,91,28},{129,8,131,12},{0,33,111,64},{199,40,256,44}}));
    const auto none = marks({},320,64);
    check(none.edges.empty() && none.strokes.empty());
}

void tile_windows() {
    // Every content range stays inside its window with a full margin, or
    // with everything the tile has. The window never leaves the tile's own
    // tensor, starts on a whole detector cell and holds a supported size.
    constexpr std::array<std::array<int,2>,4> scales{{{1,1},{2,1},{1,2},{3,2}}};
    std::mt19937 random(70);
    const auto pick = [&](int low, int high) { return std::uniform_int_distribution<int>(low,high)(random); };
    for (int i=0; i<200'000; ++i) {
        const auto [scale,divisor] = scales[static_cast<std::size_t>(pick(0,3))];
        const int valid = pick(1,960), padded = std::min(960,(valid+31)/32*32 + 32*pick(0,3));
        const int origin = pick(0,3) ? pick(0,9000) : 0;
        // The source range includes a pixel on each side for the filter.
        const int from = std::max(0,origin*divisor/scale-1);
        const int to = ((origin+valid)*divisor+scale-1)/scale+1;
        const int first = pick(from,to-1), last = pick(first+1,to);
        const auto w = trim(origin,valid,padded,first,last,scale,divisor);
        check(w.start >= 0 && w.start%32 == 0 && w.padded >= 32 && w.padded%32 == 0 && w.start+w.padded <= padded);
        check(w.valid >= 1 && w.valid <= w.padded && w.start+w.valid <= valid);
        check(w.valid == w.padded || w.start+w.valid == valid); // real pixels before white
        const int margin = blank_margin;
        // The network samples clean blank cells beside every side it cut.
        check(!w.start || first*scale/divisor-origin-w.start >= margin);
        check(w.start+w.valid == valid || w.start+w.valid-((last*scale+divisor-1)/divisor-origin) >= margin);
        check((!w.start && w.valid == valid) || static_cast<unsigned>(w.padded) > blank_inset);
        check(w.start <= std::max(0,first*scale/divisor-origin-margin));
        check(w.start+w.valid >= std::min(valid,(last*scale+divisor-1)/divisor-origin+margin));
        // No more than one cell beyond the margin, or the least size.
        check(w.padded <= 64 || w.start+w.padded < (last*scale+divisor-1)/divisor-origin+margin+32+end_room);
        // A box near the end of the tile may reach past it where the tensor did.
        check((last*scale+divisor-1)/divisor-origin+margin < valid ||
              w.start+w.padded >= std::min(padded,valid+end_room));
        check(!w.start || w.start > first*scale/divisor-origin-margin-32);
    }
    const auto busy = trim(912,960,960,456,936,2,1);
    check(busy.start == 0 && busy.valid == 960 && busy.padded == 960);
    // Drop filler always, but blank pixels only for a clear saving.
    const auto small = whole(560,960);
    check(small.start == 0 && small.valid == 560 && small.padded == 576);
    check(whole(576,960).padded == 608 && whole(576,576).padded == 576 && whole(960,960).padded == 960);
    const Span full{0,960,960}, half{0,480,480}, most{0,736,736};
    check(worthwhile(half,full,full,full) && !worthwhile(most,full,full,full) && !worthwhile(half,small,small,small));
}
} // namespace

int main() {
    try {
        grouping();
        evidence();
        initial_case();
        reading_agreement();
        compressed_ending();
        native_first();
        leading_letters();
        second_look();
        boundaries();
        curved_strokes();
        speculative_work();
        tile_marks();
        tile_windows();
        std::puts("AMD layout grouping and validation passed.");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
