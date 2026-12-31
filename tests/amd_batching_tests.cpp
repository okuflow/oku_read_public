// Pure host tests of HIP launch geometry and recognition batch policy.
#include "amd/batching.hpp"
#include "amd/kernel_abi.hpp"
#include "amd/padding.hpp"
#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
using namespace okuread::amd;

void check(bool value) {
    if (!value) throw std::runtime_error("Invalid AMD launch or batch plan.");
}

void test_byte_projection() {
    const Parameters p{4,3,23,160,3,23,256,1,1,1,1,Activation::relu,0};
    for (const unsigned channels : {64u,96u,127u,128u,144u,160u,384u,2048u,2080u}) {
        for (const unsigned outputs : {64u,127u,128u,192u,256u,2048u,2176u}) {
            auto shape = p;
            shape.c = channels;
            shape.oc = outputs;
            const bool expect = (channels == 128 || channels == 160 || channels == 384 || channels == 2048) &&
                                (outputs == 128 || outputs == 256 || outputs == 2048);
            check(byte_projection(shape) == expect);
            if (expect) check((channels+12)*outputs <= 2*channels*outputs);
        }
    }
    for (auto field : {&Parameters::kh,&Parameters::kw,&Parameters::sy,&Parameters::sx,
                       &Parameters::h,&Parameters::w,&Parameters::oh,&Parameters::ow}) {
        auto invalid = p;
        ++(invalid.*field);
        check(!byte_projection(invalid));
    }
}

void test_packed_stem() {
    for (const Parameters shape : {Parameters{2,5,13,48,5,13,24,2,2,1,1,Activation::relu,0},
                                    Parameters{1,5,13,24,5,13,48,2,2,1,1,Activation::relu,0},
                                    Parameters{2,10,22,96,5,11,48,3,3,2,2,Activation::relu,0}}) {
        check(packed_stem_shape(shape));
        auto invalid = shape;
        invalid.activation = Activation::none;
        check(!packed_stem_shape(invalid));
        invalid = shape;
        ++invalid.sy;
        check(!packed_stem_shape(invalid));
        const auto rows = packed_stem_rows(shape.oc);
        check(rows*shape.oc == 128*4*6);
        check(packed_stem_bytes(shape.oc) == 2*12*(rows+4+shape.oc)*sizeof(float));
        check(packed_stem_bytes(shape.oc) <= attention_bytes(128,192));
    }
}

void test_horizontal_halos() {
    for (const auto side : {3u,5u,7u}) {
        for (unsigned w=64; w<=1024; w+=8) {
            const Parameters p{2,3,w,32,3,w,32,side,side,1,1,Activation::relu,0};
            check(horizontal_strip(p));
            const unsigned halo = side-1;
            // Simulate every eight-pixel lane group at row and image
            // boundaries. Check its last tap and the independent mapping
            // back to the source pixel for every intermediate shift.
            for (unsigned start=0; start<p.n*p.h*w; start+=spatial_rows) {
                const auto x0 = start%w;
                const auto count = spatial_rows + (1+(x0+spatial_rows-1)/w)*halo;
                check(count <= spatial_pitch);
                for (unsigned q=0; q<spatial_rows; q+=8) {
                    const auto origin = q + (x0+q)/w*halo;
                    check(origin+7+halo < count);
                    for (unsigned dx=0; dx<side; ++dx) {
                        for (unsigned lane=0; lane<8; ++lane) {
                            const auto pos = x0+origin+lane+dx;
                            check(pos/(w+halo) == (x0+q+lane)/w);
                            check(pos%(w+halo) == (x0+q+lane)%w+dx);
                        }
                    }
                }
            }
        }
    }
    for (unsigned invalid : {1u,32u,63u,65u,121u})
        check(!horizontal_strip({2,3,invalid,32,3,invalid,32,3,3,1,1,Activation::relu,0}));
    check(!horizontal_strip({1,1,64,32,1,64,32,3,3,1,1,Activation::relu,0}));
    check(!horizontal_strip({1,3,64,32,3,64,32,9,9,1,1,Activation::relu,0}));
    check(!horizontal_strip({1,3,64,32,3,64,64,3,3,1,1,Activation::relu,0}));
    check(spatial_bytes <= attention_bytes(128,192));
}

void test_projection_grid() {
    for (unsigned h=8; h<=240; h+=8) {
        for (unsigned w=8; w<=240; w+=8) {
            for (unsigned n : {1u,2u}) {
                const unsigned pixels = n*h*w;
                unsigned groups = 0, entries = 0;
                for (unsigned scale : {8u,4u,2u}) {
                    const unsigned count = n*(h/scale)*(w/scale);
                    groups += (count+63)/64;
                    entries += count;
                }
                check(projection_groups(pixels) == groups);
                check(pyramid_entries(pixels) == entries);
                check(projection_bytes(pixels) == entries*9*64*sizeof(float));
                check(pyramid_groups(pixels)*64 == pixels);
            }
        }
    }
    check(pyramid_bytes <= attention_bytes(128,192));
}

void test_spatial_strips() {
    for (unsigned stride : {1u, 2u}) {
        // Simulate the cache of each lane pair. A wrapped pair must
        // fetch a fresh pixel. Stride two skips the cache at the center.
        std::array<int,64> saved{};
        for (unsigned tap=0; tap<9; ++tap) {
            std::array<bool,64> seen{};
            for (unsigned q=0; q<64; ++q) {
                const auto window = spatial_window(stride,tap%3,q);
                const auto x = window.destination;
                check(x < 64 && !seen[x]);
                seen[x] = true;
                const int pixel = int(tap/3*256 + x*stride + tap%3)-1;
                if (window.reuse) {
                    if (window.refresh) saved[q] = pixel;
                    check(saved[q] == pixel);
                } else check(stride == 2 && tap%3 == 1);
            }
        }
        for (unsigned width=2; width<=480; width+=2) {
            const Parameters p{2,6*stride,width*stride,256/stride,6,width,64,3,3,stride,stride,
                               Activation::none,0};
            for (unsigned m=0; m<=12*width; m+=64) {
                const bool same_row = m/width == (m+63)/width;
                check(spatial_strip(p,m,0) == (m < 12*width && same_row));
                check(!spatial_strip(p,m,64));
            }
        }
    }
}

// Check the kernel's lane mapping against the two hardware register
// layouts. Trace every output back to its left row and right column,
// including the replicated half-wave on RDNA 3.
template<unsigned elements>
void test_matrix_lanes() {
    std::array<bool,64*64> written{};
    for (unsigned wave=0; wave<4; ++wave) {
        const auto lane = [wave](unsigned i) { return MatrixLane<elements>{32*wave+i}; };
        for (unsigned i=0; i<32; ++i) {
            const auto dst = lane(i);
            for (unsigned r=0; r<16; ++r) {
                const unsigned row = dst.row_base()+dst.output_row(r);
                for (unsigned panel=0; panel<2; ++panel) {
                    const unsigned col = dst.column()+16*panel;
                    check(row < 64 && col < 64 && !written[64*row+col]);
                    written[64*row+col] = true;
                    const unsigned m = elements == 16 ? (r%8)*2+i/16 : (i/16)*8+r%8;
                    for (unsigned half=0; half<2; ++half) {
                        const auto left = lane(half*16+m), right = lane(half*16+i%16);
                        check(left.row_base()+left.input_row(r/8) == row);
                        check(right.column()+16*panel == col);
                        const unsigned k = elements == 16 ? 0 : half*8;
                        check(left.input_offset() == k && right.input_offset() == k);
                    }
                }
            }
        }
    }
    for (bool pixel : written) check(pixel);
}

void test_dense_grid() {
    for (unsigned rows=1; rows<=4096; ++rows) {
        for (auto channels : {16u, 48u, 64u, 80u, 112u, 128u, 768u}) {
            const auto dot = dense_grid(true, rows, channels, 192);
            const auto matrix = dense_grid(false, rows, channels, 192);
            check(matrix.x == 3 && matrix.y == (rows+63)/64 && matrix.bytes == 0);
            check(dot.x == 3 && dot.bytes <= attention_bytes(128, 192));
            unsigned next = 0;
            for (unsigned i=0; i<dot.y; ++i) {
                const auto tall = tall_tiles(rows, channels);
                if (i < tall) {
                    check(i*128 == next && next+128 <= rows && channels >= 64 && dot.bytes >= 12544);
                    next += 128;
                } else {
                    check(64*(i+tall) == next && next < rows);
                    next += 64;
                }
            }
            check(next == (rows+63)/64*64);
            for (auto columns : {128u, 256u, 384u, 512u}) {
                const auto panel = dense_grid(true, rows, channels, columns);
                const auto wmma = dense_grid(false, rows, channels, columns);
                check(wmma.x*64 == columns && wmma.y == (rows+63)/64 && wmma.bytes == 0);
                if (rows%64 == 0 && channels >= 128) {
                    check(panel.x*128 == columns && panel.y*64 == rows && panel.bytes == 12544);
                } else {
                    check(panel.x*64 == columns && panel.y == dot.y && panel.bytes == dot.bytes);
                }
            }
            if (rows%64 == 0) {
                const auto wide = dense_grid(true, rows, channels, 96);
                check(wide.x == 1 && wide.y*64 == rows && wide.bytes == 10496);
            }
        }
    }
    check(attention_bytes(128, 120) == 11808 && attention_bytes(128, 192) == 16928);
    check(attention_bytes(127, 120) == 1024 && attention_bytes(128, 128) == 1024);
}

void test_widths() {
    for (unsigned column = 1; column <= padding::full; ++column) {
        const unsigned width = padding::input_width(column);
        check(padding::supported(width));
        check(width == padding::full || width >= column + padding::margin);
        check(padding::readout_width(width) >= column);
        check(padding::input_width(column - 1) <= width);
    }
    for (unsigned width = padding::minimum; width < padding::full; width += padding::alignment) {
        for (unsigned stride : {4u, 8u}) {
            const unsigned edge = stride == 4 ? padding::gate_edge : padding::pool_edge;
            const unsigned total = padding::full / stride, kept = width / stride;
            for (unsigned i = 0; i < total; ++i) {
                const unsigned source = padding::source(i, kept, total, edge);
                check(source < kept);
                if (i < kept - edge) check(source == i);
                else if (i >= total - edge) check(kept - source == total - i);
                else check(source == kept - edge - 1);
            }
        }
    }
}

struct Row {
    unsigned id;
    int width;
};

// Independent exhaustive enumeration of every contiguous partition.
unsigned minimum(const std::vector<Row>& rows, unsigned index, unsigned batch, unsigned launch) {
    if (index == rows.size()) return 0;
    unsigned best = std::numeric_limits<unsigned>::max();
    for (unsigned i = 1; i <= batch && index+i <= rows.size(); ++i)
        best = std::min(best, launch + i*static_cast<unsigned>(rows[index].width) +
                              minimum(rows,index+i,batch,launch));
    return best;
}

void test_groups() {
    constexpr std::array widths{1024, 992, 736, 704, 384, 352, 256, 192};
    for (unsigned mask = 0; mask < (1u << widths.size()); ++mask) {
        std::vector<Row> original;
        for (unsigned i = 0; i < widths.size(); ++i)
            if (mask & (1u << i)) original.push_back({i,widths[i]});
        for (unsigned batch : {1u, 4u}) {
            for (unsigned launch : {0u, 128u, 384u}) {
                auto rows = original;
                group_widths(rows,batch,launch);
                check(rows.size() == original.size());
                unsigned cost = 0, in_group = 0;
                for (unsigned i = 0; i < rows.size(); ++i) {
                    const auto& row = rows[i];
                    check(row.id == original[i].id && row.width >= original[i].width);
                    if (!i || in_group == batch || row.width != rows[i-1].width) {
                        cost += launch;
                        in_group = 0;
                    }
                    cost += static_cast<unsigned>(row.width);
                    ++in_group;
                }
                check(cost == minimum(original,0,batch,launch));
            }
        }
    }
}
} // namespace

int main() {
    try {
        test_widths();
        test_spatial_strips();
        test_horizontal_halos();
        test_byte_projection();
        test_packed_stem();
        test_projection_grid();
        test_matrix_lanes<16>();
        test_matrix_lanes<8>();
        test_dense_grid();
        test_groups();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
}
