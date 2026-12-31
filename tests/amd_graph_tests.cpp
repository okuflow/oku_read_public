// Opt-in headless HIP graph probe. Uses the same trusted amd_hip_vector.c
// object as amd_hip_runtime_tests. This is a dispatch test, not an OCR timing.
#include "amd/graph.hpp"
#include "amd_test_object.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace okuread::amd;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

double ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

double percentile(std::vector<double> samples, std::size_t percent) {
    std::sort(samples.begin(), samples.end());
    if (percent == 50 && samples.size() % 2 == 0)
        return (samples.at(samples.size() / 2 - 1) + samples.at(samples.size() / 2)) / 2;
    return samples.at((samples.size() * percent + 99) / 100 - 1);
}

bool probe(Runtime& rt, unsigned count) {
    constexpr unsigned passes = 64, pairs = 20, warmups = 4;
    const unsigned blocks = (count + 255) / 256;
    const auto bytes = blocks * 256 * sizeof(unsigned);
    const auto function = rt.kernel("verify_vector");
    auto host = rt.allocate_host(bytes);
    auto* data = static_cast<unsigned*>(host.data());
    auto a = rt.allocate(bytes), b = rt.allocate(bytes);
    Buffer inputs[]{rt.allocate(bytes), rt.allocate(bytes)};
    Buffer outputs[]{rt.allocate(bytes), rt.allocate(bytes)};
    auto first = rt.event(), last = rt.event();
    auto enqueue = [&](void* in, void* out, unsigned step) {
        void* args[]{&in, &out, &count, &step};
        rt.launch(function, {blocks}, {256}, args);
    };
    // Only persistent workspace addresses are present in the captured body.
    auto body = [&] {
        for (unsigned pass = 0; pass < passes; pass += 2) {
            enqueue(a.data(), b.data(), pass);
            enqueue(b.data(), a.data(), pass + 1);
        }
    };

    rt.zero(a.data(), bytes);
    rt.zero(b.data(), bytes);
    rt.synchronize();
    Graph graph;
    const auto start = Clock::now();
    const bool available = graph.capture(rt, body, passes);
    const auto capture_ms = ms(start, Clock::now());
    std::cout << "count=" << count << " nodes=" << graph.node_count() << " setup_ms=" << capture_ms
              << " available=" << available << " reason=" << graph.reason() << std::endl;
    require(graph.ready() == available, "Inconsistent graph state.");
    rt.download(data, a.data(), bytes);
    rt.synchronize();
    require(std::all_of(data, data + blocks * 256, [](unsigned x) { return x == 0; }),
            "Capture executed kernels unexpectedly.");

    // Generate new values and rotate both the input and output addresses.
    // Measure the two boundary dispatches, body and synchronization only.
    auto run = [&](unsigned sample, bool replay, bool timed_events) {
        const auto slot = sample % 2;
        const unsigned before = 251u + 127u * sample, after = 1031u + 13u * sample;
        const auto value = [=](unsigned i) { return 11213u * sample + 117u * i; };
        for (unsigned i = 0; i < count; ++i) data[i] = value(i);
        rt.upload(inputs[slot].data(), data, count * sizeof(unsigned));
        rt.zero(outputs[slot].data(), bytes);
        rt.synchronize();
        const auto begin = Clock::now();
        if (timed_events) rt.record(first);
        enqueue(inputs[slot].data(), a.data(), before);
        if (replay) graph.launch(rt);
        else body();
        enqueue(a.data(), outputs[slot].data(), after);
        if (timed_events) rt.record(last);
        const auto issued = Clock::now();
        rt.synchronize();
        const auto end = Clock::now();
        if (timed_events) {
            std::cout << "timer_check replay=" << replay << " wall_ms=" << ms(begin, end)
                      << " hip_event_ms=" << rt.elapsed_ms(first, last) << '\n';
        }
        rt.download(data, outputs[slot].data(), bytes);
        rt.synchronize();
        for (unsigned i = 0; i < count; ++i) {
            const auto step = [i](unsigned in, unsigned pass) { return (in ^ (pass + i)) * 31u + 7u; };
            auto expected = step(value(i), before);
            for (unsigned pass = 0; pass < passes; ++pass) expected = step(expected, pass);
            if (data[i] != step(expected, after))
                throw std::runtime_error("Incorrect HIP output at value " + std::to_string(i) +
                                         " sample " + std::to_string(sample));
        }
        for (unsigned i = count; i < blocks * 256; ++i) require(data[i] == 0, "Guard changed.");
        return std::array{ms(begin, issued), ms(begin, end)};
    };

    if (!available) {
        run(1, false, false);
        // Capture also declines an incorrect node count and other recording
        // errors. Only a missing API or a documented unsupported status skips.
        const auto& reason = graph.reason();
        if (reason != "The installed HIP driver lacks the graph API." &&
            !reason.contains("(HIP 801)") && !reason.contains("(HIP 801,") &&
            !reason.contains("(HIP 900)") && !reason.contains("(HIP 900,"))
            throw std::runtime_error("Unexpected HIP graph decline: " + reason);
        std::cout << "PASS direct fallback, HIP graph unavailable.\n";
        return false;
    }
    for (unsigned i = 0; i < warmups; ++i) {
        run(i, false, i == warmups - 1);
        run(i, true, i == warmups - 1);
    }
    std::vector<double> wall[2], submission[2];
    for (unsigned pair = 0; pair < pairs; ++pair) {
        for (unsigned pos = 0; pos < 2; ++pos) {
            const unsigned path = (pair + pos) % 2;
            const auto [submit, total] = run(pair + warmups, path != 0, false);
            wall[path].push_back(total);
            submission[path].push_back(submit);
            std::cout << "pair=" << pair << " replay=" << path << " submit_ms=" << submit
                      << " wall_ms=" << total << '\n';
        }
    }
    for (unsigned path = 0; path < 2; ++path) {
        std::cout << "PASS count=" << count << " replay=" << path << " samples=" << wall[path].size()
                  << " median_ms=" << percentile(wall[path], 50) << " p95_ms=" << percentile(wall[path], 95)
                  << " median_submit_ms=" << percentile(submission[path], 50) << std::endl;
    }
    graph.reset();
    require(!graph.ready(), "Graph retained after reset.");

    // A cancelled callback must leave the original stream usable.
    struct Cancelled {};
    bool cancelled{};
    try {
        (void)graph.capture(rt, [&] {
            enqueue(a.data(), b.data(), 0);
            throw Cancelled{};
        });
    } catch (const Cancelled&) {
        cancelled = true;
    }
    require(cancelled && !graph.ready(), "Graph recording swallowed cancellation.");
    bool propagated{};
    try {
        (void)graph.capture(rt, [&] {
            enqueue(a.data(), b.data(), 0);
            throw HipError("Synthetic recording error");
        });
    } catch (const HipError& error) {
        propagated = std::string_view(error.what()) == "Synthetic recording error";
    }
    require(propagated && !graph.ready(), "Graph recording swallowed a kernel error.");
    require(!graph.capture(rt, body, passes + 1) && !graph.ready() && !graph.reason().empty(),
            "Graph accepted an unexpected node count.");
    run(pairs + warmups, false, false);
    return true;
}

int validate(Runtime& rt, std::span<const std::byte> code) {
    rt.load_module(code);
    std::cout << "device=" << rt.info().name << " isa=" << rt.info().target_id
              << " hip=" << rt.info().runtime_version << std::endl;
    if (!probe(rt, 4099)) return test::unavailable("HIP graph capture unavailable.");
    require(probe(rt, 262147), "Graph capture stopped working after successful replay.");
    std::cout << "PASS graph replay and recovery.\n";
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return okuread::amd::test::run(argc, argv, validate);
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
