// Generated BGRA stripes and probability maps only. Exercise the same
// D3D12 buffers, shaders, fences and readback as the AMD worker.
#include "amd/engine.hpp"
#include "amd/layout_scan.hpp"
#include "ocr_kernels.hpp"
#include "word_ink_cases.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <vector>

namespace {
using namespace okuread;
using namespace amd::layout;
constexpr std::array<int,4> tops{19,66,115,165};

void check(bool value, std::source_location where = std::source_location::current()) {
    if (!value) {
        std::fprintf(stderr,"Line %u\n",static_cast<unsigned>(where.line()));
        throw std::runtime_error("Unexpected AMD layout scan result.");
    }
}

void check_workspace(amd::Session& session, const directml::Context& context) {
    // The end of a tensor may still contain data from a larger previous
    // call. Use two different sizes, neither a multiple of a heap page.
    constexpr std::size_t columns = 65'537;
    std::vector<unsigned> pattern(3*columns,0xfeed1234u);
    const auto tensor = [&](std::size_t words) {
        auto buffer = context.create_storage_buffer(words*sizeof(unsigned),false,true);
        buffer.upload(pattern.data(),buffer.size());
        return buffer;
    };
    session.begin_page();
    auto& scratch = session.program.scratch;
    scratch = session.runtime.allocate(columns*sizeof(unsigned));
    session.runtime.upload(scratch.data(),pattern.data(),scratch.size());
    session.end_page(true,{tensor(3*columns),tensor(columns)});
    check(session.reusable() && session.has_workspace() && scratch.size()==columns*sizeof(unsigned));
    auto cleared = session.take_cleared_tensors();
    check(cleared.input.size()==3*scratch.size() && cleared.output.size()==scratch.size());
    // Read synthetic zeros through D3D12 after the HIP completion fence.
    for (const auto* b : {&cleared.input,&cleared.output}) {
        std::vector<unsigned> words(b->size()/sizeof(unsigned),~0u);
        b->download(words.data(),b->size());
        check(std::ranges::all_of(words, [](auto x){ return x==0; }));
    }
    auto check_scratch = std::vector<unsigned>(columns,~0u);
    session.runtime.download(check_scratch.data(),scratch.data(),scratch.size());
    session.runtime.synchronize();
    check(std::ranges::all_of(check_scratch, [](auto x){ return x==0; }));
    session.begin_page();
    cleared.input.upload(pattern.data(),sizeof(unsigned));
    session.end_page(false,std::move(cleared));
    check(session.reusable() && !session.has_workspace());

    // A non-shared resource must fail closed. A cleanup error discards
    // both allocations and disqualifies even the following read.
    session.begin_page();
    scratch = session.runtime.allocate(4096);
    session.end_page(true,{tensor(columns),context.create_storage_buffer(4096)});
    check(!session.reusable() && !session.has_workspace());
    try { session.begin_page(); }
    catch (const amd::NoDeviceError&) { return; }
    throw std::runtime_error("Reused AMD workspace after a failed clear.");
}

void check_palettes(const directml::Context& context) {
    using namespace gpu_ocr;
    OcrKernels kernels(context);
    auto scratch = context.create_storage_buffer(4096, true);
    for (const bool retry : {false, true}) {
        const auto measure = [&](const std::vector<std::uint32_t>& image, int w, int h,
                                 std::span<const WordFrame> frames) {
            const auto bytes = image.size()*sizeof(std::uint32_t);
            auto surface = context.create_storage_buffer(bytes);
            surface.upload(image.data(), bytes);
            return kernels.measure_words(surface, w, h, frames, retry ? &scratch : nullptr, retry);
        };
        word_ink_cases(measure, [](bool ok, const std::string& message) {
            if (!ok) throw std::runtime_error(message);
        }, "AMD");
    }

    // The original 16 columns sample x=4k+2. Moving thin stems one
    // pixel should not make them disappear on an accepted layout.
    constexpr std::uint32_t paper = 0xfffafafau, ink = 0xff151515u;
    constexpr int w = 64, h = 20;
    std::vector<std::uint32_t> image(w*h, paper);
    auto surface = context.create_storage_buffer(image.size()*sizeof(std::uint32_t));
    const std::array<WordFrame,1> frame{{{0,0,w,0,0,h,w,h}}};
    const auto read = [&](bool retry, const directml::Buffer* reuse) {
        surface.upload(image.data(), image.size()*sizeof(std::uint32_t));
        const auto result = kernels.measure_words(surface,w,h,frame,reuse,retry);
        check(result.size()==1);
        return result[0];
    };
    const auto stems = [&](int phase, std::uint32_t left, std::uint32_t right) {
        std::ranges::fill(image,paper);
        for (int y=6; y<12; ++y)
            for (int x=phase; x<w; x+=4) image[y*w+x] = x<w/2 ? left : right;
    };
    for (int phase=0; phase<4; ++phase) {
        stems(phase,ink,ink);
        const auto ordinary = read(false,&scratch);
        check(ordinary.valid() == (phase==2));
        for (const bool reuse : {true,false}) {
            const auto found = read(true,reuse ? &scratch : nullptr);
            check(found.ink==(ink&0xffffffu) && found.paper==(paper&0xffffffu));
            check(found.rows[0]==0xfc0u && ink_rows(found,h)==std::array{6,12});
            if (ordinary.valid())
                check(ordinary.ink==found.ink && ordinary.paper==found.paper && ordinary.rows==found.rows);
        }
    }
    stems(0,ink,0xff558811u);
    check(!read(true,&scratch).valid()); // two different foregrounds
    stems(0,ink,paper);
    check(!read(true,&scratch).valid()); // only one side has a cluster
    stems(0,0xffe0e0e0u,0xffe0e0e0u);
    check(!read(true,&scratch).valid()); // insufficient contrast
    std::ranges::fill(image,paper);
    image[8*w+1]=image[8*w+2]=ink;
    check(!read(true,&scratch).valid()); // a speck

    // The parallel maximum must break ties by sample order, even when a
    // numerically larger color arrives from a different wave.
    constexpr std::uint32_t blue = 0xff1515fau, red = 0xfffa1515u;
    for (const auto first : {blue, red}) {
        std::ranges::fill(image,paper);
        for (int x=2; x<w; x+=4) {
            image[3*w+x]=first;
            image[16*w+x]=first==blue ? red : blue;
        }
        for (const bool retry : {false,true}) {
            const auto result = read(retry,&scratch);
            check(result.ink==(first&0xffffffu) && result.paper==(paper&0xffffffu));
            check(result.rows[0]==((1u<<3)|(1u<<16)));
        }
    }
}

// The generated images differ by one channel level in one pixel. This
// stays below the initial edge threshold and exercises the exact GPU
// proof before the independent detector can accept the proposal.
void check_boundaries(const directml::Context& context) {
    constexpr int w=512, h=320;
    constexpr unsigned paper=0xfffefefeu, wall=0xffeeeeeeu, ink=0xff303030u;
    std::vector<std::uint32_t> picture(w*h,wall);
    auto pixels = context.create_storage_buffer(picture.size()*sizeof(std::uint32_t));
    Scanner scanner(context);
    const auto scan = [&]() {
        pixels.upload(picture.data(),picture.size()*sizeof(std::uint32_t));
        return scanner.scan(pixels,w,h).proposal.lines.size();
    };
    for (int y=12; y<300; ++y) {
        const int inset = std::max(0,3-std::min(y-12,299-y));
        auto row = picture.begin()+y*w;
        std::fill(row+16+inset,row+236-inset,paper);
        std::fill(row+248+inset,row+496-inset,paper);
    }
    for (int y0 : {48,124,212})
        for (int y=y0; y<y0+20; ++y)
            for (int x=36; x<121; x+=4) {
                picture[y*w+x] = ink;
                picture[y*w+x+264] = ink;
            }
    check(scan()==6);
    picture[180*w+241] = wall-1;
    check(scan()==0);
    picture[180*w+241] = wall;
    picture[12*w+232] = paper-1;
    check(scan()==0);

    std::ranges::fill(picture,paper);
    for (int y=16; y<56; ++y) {
        for (int x=24; x<=104; x+=4) picture[y*w+x] = ink;
        int end = 111;
        if (y>=28 && y<44) end = 116+2*std::min({y-28,43-y,2});
        // Keep the ordinary stem three pixels wide, so only the curve
        // moves the far transition out of its connected strip.
        std::fill(picture.begin()+y*w+108,picture.begin()+y*w+end,ink);
    }
    check(scan()==1);
    picture[36*w+113] = ink+1;
    check(scan()==0);
    picture[36*w+113] = ink;
    picture[37*w+121] = paper-1;
    check(scan()==0);
}


void exercise(const directml::Context& context) {
    constexpr int width = 321, height = 237, stride = 352, rows = 256;
    Scanner scanner(context);
    std::vector<unsigned> image(width*height,0xffffffffu);
    auto pixels = context.create_storage_buffer(image.size()*sizeof(unsigned));
    const auto scan = [&] {
        pixels.upload(image.data(),image.size()*sizeof(unsigned));
        return scanner.scan(pixels,width,height);
    };
    check(scan().proposal.lines.empty());
    // Detection may leave out whatever lies outside the marks. They must
    // hold every step between two neighbors, whatever its shape and place.
    std::mt19937 random(71);
    const auto pick = [&](int low, int high) { return std::uniform_int_distribution<int>(low,high)(random); };
    for (int round=0; round<60; ++round) {
        std::ranges::fill(image,0xffffffffu);
        for (int n=pick(0,8); n; --n) {
            const bool row = pick(0,3) == 0, column = !row && pick(0,3) == 0;
            const int l = row ? 0 : pick(0,width-1), t = column ? 0 : pick(0,height-1);
            const int r = row ? width : std::min(width,l+pick(1,40)), b = column ? height : std::min(height,t+pick(1,12));
            const auto color = 0xffffffffu - static_cast<unsigned>(pick(0,20))*(pick(0,1) ? 0x020000u : 0x030303u);
            for (int y=t; y<b; ++y) std::fill_n(image.begin()+y*width+l,r-l,color);
        }
        const auto page = scan();
        check(page.marks.has_value());
        const auto inside = [&](std::span<const Bounds> boxes, const Bounds& b) {
            return std::ranges::any_of(boxes,[&](const Bounds& k) {
                return k.left <= b.left && k.top <= b.top && k.right >= b.right && k.bottom >= b.bottom;
            });
        };
        for (const auto& b : page.marks->edges) check(b.left >= 0 && b.top >= 0 && b.right <= width && b.bottom <= height);
        for (const auto& b : page.marks->strokes) check(inside(page.marks->edges,b));
        for (int y=0; y<height; ++y) for (int x=1; x<width; ++x) {
            const auto a = image[y*width+x-1], b = image[y*width+x];
            bool step = false;
            for (int k=0; k<24; k+=8) step |= std::abs(static_cast<int>(a>>k&255u)-static_cast<int>(b>>k&255u)) >= 2;
            check(!step || inside(page.marks->edges,{x-1,y,x+1,y+1}));
        }
    }
    std::ranges::fill(image,0xffffffffu);
    // Faint AA and high contrast sides on opposite sides of x=128.
    for (int top : tops)
        for (int y=top; y<top+16; ++y)
            for (int x=83; x<200; x+=4) {
                image[y*width+x] = 0xffeaf2feu;
                image[y*width+x+1] = 0xff243348u;
            }

    auto page = scan();
    check(page.proposal.divisor == 1 && page.proposal.lines.size() == tops.size());
    std::vector<float> probabilities(stride*rows);
    for (std::size_t i=0; i<tops.size(); ++i) {
        const auto ink = page.proposal.lines[i].ink;
        check(ink.top == tops[i] && ink.bottom == tops[i]+16 && ink.left == 83 && ink.right == 201);
        for (int y=tops[i]+4; y<tops[i]+12; ++y)
            std::fill_n(probabilities.begin()+y*stride+84,116,.99f);
    }
    auto map = context.create_storage_buffer(probabilities.size()*sizeof(float));
    const Bounds full{0,0,width,height};
    const auto observe = [&](Bounds area) {
        map.upload(probabilities.data(),probabilities.size()*sizeof(float));
        return scanner.observe(page,map,stride,rows,full,area);
    };
    check(!scanner.finish(page));
    check(observe({0,0,128,height}) && !scanner.finish(page));
    check(observe({128,0,width,height}) && scanner.finish(page));
    for (std::size_t i=1; i<page.evidence.size(); ++i) check(page.evidence[i].count == 116*8);
    probabilities[8] = .11f; // a response outside every line
    check(!observe({128,0,width,height})); // even the excluded overlap can veto
    probabilities[8] = 0.f;
    check(!observe(full) && !scanner.finish(page)); // the veto survives another tile
    page = scan();
    std::fill_n(probabilities.begin()+tops[2]*stride,16*stride,0.f);
    check(observe(full) && !scanner.finish(page));
    probabilities.back() = std::numeric_limits<float>::quiet_NaN();
    bool invalid = false;
    try { (void)observe(full); } catch (const std::runtime_error&) { invalid = true; }
    check(invalid);
    // The sides of a 22-pixel dash have no partner in the 16-pixel
    // horizontal halo. Even at low contrast it must veto the proposal.
    for (auto color : {0xff000000u,0xfffcfcfcu}) {
        for (int y=211; y<214; ++y) std::fill_n(image.begin()+y*width+117,22,color);
        check(scan().proposal.lines.empty());
    }
    for (int y=211; y<214; ++y) std::fill_n(image.begin()+y*width+117,22,0xffffffffu);
    for (int y=211; y<213; ++y) std::fill_n(image.begin()+y*width+20,270,0xffddddeeu);
    check(scan().proposal.lines.size() == tops.size()); // flat divider
    for (int y=211; y<213; ++y) std::fill_n(image.begin()+y*width+20,270,0xffffffffu);
    for (int y=6; y<226; ++y) std::fill_n(image.begin()+y*width+232,24,0xff000000u);
    check(scan().proposal.lines.empty()); // upright outside the labels
    // A tall background panel with flat sides still permits a proposal.
    for (int y=6; y<226; ++y) std::fill_n(image.begin()+y*width+232,72,0xffeeeeeeu);
    check(scan().proposal.lines.size() == tops.size());
    for (int y=210; y<223; ++y)
        for (int x=23; x<93; x+=5) image[y*width+x] = 0xfff8f8f8u;
    check(scan().proposal.lines.empty()); // faint label
    // Alternating (17,-51,0) and (15,-50,5) transitions have exactly
    // the threshold cosine. Reversing their order must not split or
    // duplicate strips due to float rounding in the run head or tail.
    std::ranges::fill(image,0xff808080u);
    for (int y=16; y<36; ++y)
        for (int x=24; x<104; x+=4)
            image[y*width+x] = x%8 ? 0xff8f4e85u : 0xff914d80u;
    page = scan();
    check(page.proposal.lines.size() == 1 && page.proposal.lines[0].ink.left == 24 &&
          page.proposal.lines[0].ink.right == 101);
    // The gap can lie entirely inside one four-row band. Either keep
    // both lines or defer to normal detection, never propose one line.
    for (int top=12; top<16; ++top) {
        std::ranges::fill(image,0xffffffffu);
        for (int y=top; y<top+18; ++y)
            if (y < top+8 || y >= top+10)
                for (int x=43; x<160; x+=4) image[y*width+x] = 0xff000000u;
        page = scan();
        const auto& lines = page.proposal.lines;
        check(lines.empty() || (lines.size() == 2 && lines[0].ink.height() == 8 && lines[1].ink.height() == 8));
        if (top == 12) check(lines.size() == 2);
    }
    for (int y=0; y<height; ++y)
        for (int x=0; x<width; ++x)
            image[y*width+x] = x & 1 ? 0xff00aa00u : 0xffee0055u;
    check(scan().proposal.lines.empty()); // heavily textured page
    std::puts("AMD full-resolution scan, coverage and veto checks passed.");
}
} // namespace

int main() {
    bool qualified = false;
    try {
        // Reopening after GPU eviction keeps the selected system DLL but
        // must destroy the original stream and program. Run the complete
        // interop and kernel checks a second time through that library.
        okuread::amd::Runtime::Library driver;
        std::weak_ptr<const void> state;
        std::uint64_t luid{};
        {
            auto first = okuread::amd::Session::probe();
            qualified = true;
            const auto& runtime = first.selected().runtime;
            luid = runtime.info().luid;
            driver = runtime.driver_library();
            state = runtime.lifetime();
            check(driver && !state.expired());
        }
        check(state.expired());
        auto selected = okuread::amd::Session::probe(driver);
        check(selected.selected().runtime.driver_library() == driver);
        check(selected.selected().runtime.info().luid == luid);
        const auto context = selected.make_context();
        okuread::amd::Session session(selected,context);
        check_palettes(context);
        check_boundaries(context);
        exercise(context);
        check_workspace(session,context);
        return 0;
    } catch (const okuread::amd::NoDeviceError& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return qualified ? 1 : 77;
    } catch (const okuread::directml::NoDeviceError& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return qualified ? 1 : 77;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
