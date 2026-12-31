// Standalone, generated model inputs only. No capture or window creation.
// Read one NCHW FP32 tensor from stdin. Return FP32 model output on stdout.
#include "amd/network.hpp"
#include "amd/objects.hpp"
#include "amd/graph.hpp"
#include <okuread/ocr/install_paths.hpp>
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <io.h>

namespace {
using namespace okuread::amd;

int number(std::string_view arg) {
    int result{};
    const auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result < 1)
        throw std::invalid_argument("Expected a positive integer.");
    return result;
}

void run(int argc, char** argv) {
    bool graph_mode{}, restore_padding{}, compact{}, int8{};
    while (argc > 5) {
        const auto option = std::string_view(argv[argc-1]);
        if (option == "--graph" && !graph_mode) graph_mode = true;
        else if (option == "--restore-padding" && !restore_padding) restore_padding = true;
        else if (option == "--scores" && !compact) compact = true;
        else if (option == "--int8" && !int8) int8 = true;
        else break;
        --argc;
    }
    if (argc < 5 || argc > 6)
        throw std::invalid_argument("Usage: oku_read_amd_inference det|det_tiny|rec|rec_small N H W "
                                    "[repeats] [--restore-padding] [--scores] [--int8] [--graph]");
    const auto& recipe = recipe_for(argv[1]);
    if (compact && recipe.detector) throw std::invalid_argument("Only recognizers have class scores.");
    const int repeats = argc == 6 ? number(argv[5]) : 1;
    if (repeats > 1000) throw std::invalid_argument("Too many repetitions.");
    const auto file = okuread::installation::module_directory() / "models/amd" /
                      (std::string(recipe.name) + ".bin");
    Runtime runtime(compiled_targets(), 0);
    Program program(runtime, int8 ? ProjectionMath::prefer_int8 : ProjectionMath::standard);
    program.verify();
    program.launches = program.int8_projections = 0;
    Network net(program, recipe, file);
    net.prepare(number(argv[2]), number(argv[3]), number(argv[4]), restore_padding);
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("Binary pipe unavailable.");
    constexpr std::size_t guard = 256;
    std::vector<float> input(net.input_bytes()/sizeof(float));
    const auto bytes = net.output_bytes(compact);
    std::vector<float> output(bytes/sizeof(float)+2*guard, -7.0f);
    if (std::fread(input.data(), 1, net.input_bytes(), stdin) != net.input_bytes())
        throw std::runtime_error("Incomplete input tensor.");
    auto src = runtime.allocate(net.input_bytes());
    auto dst = runtime.allocate(output.size()*sizeof(float));
    runtime.upload(src.data(), input.data(), net.input_bytes());
    runtime.upload(dst.data(), output.data(), output.size()*sizeof(float));
    program.scratch = runtime.allocate(net.arena_bytes());
    auto start = runtime.event(), done = runtime.event();
    std::fprintf(stderr, "device=%s arch=%s hip=%d arena=%zu\n", runtime.info().name.c_str(),
                 runtime.info().architecture.c_str(), runtime.info().runtime_version, net.arena_bytes());
    const auto& info = runtime.info();
    std::fprintf(stderr, "ordinal=%d luid=%llu pci=%s driver=%d wave=%d shared=%zu verified=1\n",
                 info.ordinal, static_cast<unsigned long long>(info.luid), info.pci_bus_id.c_str(),
                 info.driver_version, info.warp_size, info.shared_bytes_per_block);
    Graph graph;
    auto* result = static_cast<float*>(dst.data()) + guard;
    if (graph_mode) {
        runtime.synchronize();
        const auto before = std::chrono::steady_clock::now();
        const auto expected = recipe.detector ? recipe.steps.size() - 1 : recipe.steps.size() + 1;
        if (!graph.capture(runtime, [&] { net.run(src.data(), result, nullptr, compact); }, expected))
            throw std::runtime_error("HIP graph unavailable: " + graph.reason());
        program.launches = 0; // Recording does not execute any kernels.
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - before;
        std::fprintf(stderr, "graph_nodes=%zu capture_ms=%.5f\n", graph.node_count(), elapsed.count());
    }
    for (int i=0; i<repeats; ++i) {
        runtime.record(start);
        if (graph_mode) {
            graph.launch(runtime);
            program.launches += graph.node_count();
        } else {
            net.run(src.data(), result, nullptr, compact);
        }
        runtime.record(done);
        const float ms = runtime.elapsed_ms(start, done);
        std::fprintf(stderr, "iteration=%d ms=%.5f\n", i, ms);
    }
    if (!graph_mode && GetEnvironmentVariableW(L"OKUREAD_AMD_PROFILE", nullptr, 0)) {
        std::vector<TracePoint> trace;
        trace.reserve(128);
        runtime.record(start);
        net.run(src.data(), result, &trace, compact);
        runtime.synchronize();
        const auto* previous = &start;
        for (const auto& event : trace) {
            const auto p = event.shape;
            std::fprintf(stderr, "layer=%s h=%u w=%u c=%u oc=%u kh=%u kw=%u ms=%.5f\n",
                         event.name, p.h, p.w, p.c, p.oc, p.kh, p.kw,
                         runtime.elapsed_ms(*previous, event.completed));
            previous = &event.completed;
        }
    }
    runtime.download(output.data(), dst.data(), output.size()*sizeof(float));
    runtime.synchronize();
    const auto changed = [](float x) { return x != -7.0f; };
    if (std::any_of(output.begin(), output.begin()+guard, changed) ||
        std::any_of(output.end()-guard, output.end(), changed))
        throw std::runtime_error("Overwritten output guard.");
    for (std::size_t i=0; i<bytes/sizeof(float); ++i) {
        float& value = output[guard+i];
        if (compact && i%3 == 0) {
            // Keep the fixture pipe uniformly FP32. The actual worker
            // consumes the integer ID directly from the ClassScore.
            const auto id = std::bit_cast<unsigned>(value);
            if (id >= 18710) throw std::runtime_error("Invalid class index.");
            value = static_cast<float>(id);
        } else if (!(value >= 0.f && value <= 1.00001f)) {
            throw std::runtime_error("Invalid output probabilities.");
        }
    }
    if (int8) std::fprintf(stderr, "int8_projections=%llu\n", static_cast<unsigned long long>(program.int8_projections));
    std::fprintf(stderr, "launches=%llu guards=clean\n", static_cast<unsigned long long>(program.launches));
    if (std::fwrite(output.data()+guard, 1, bytes, stdout) != bytes ||
        std::fflush(stdout) != 0)
        throw std::runtime_error("Incomplete output tensor.");
}
} // namespace

int main(int argc, char** argv) {
    try {
        run(argc, argv);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "AMD inference failed: %s\n", e.what());
        return 1;
    }
}
