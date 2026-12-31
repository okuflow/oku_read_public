// Read document accuracy and timing of the portable pipeline (DirectML, AMD
// HIP, Vulkan or CPU). Speaks the ORA1/ORS2 protocol of ocr_accuracy_main.cpp, so
// the same images, scoring and paired drivers serve every backend. Pixels
// arrive on a pipe. Nothing is captured, shown or written to disk.
#include "accuracy_pipe.hpp"
#include "ocr_pipeline.hpp"
#ifdef OKUREAD_BENCH_GPU_METRICS
#include "d3d12_metrics.hpp"
#endif
#if defined(OKUREAD_USE_CPU) || defined(OKUREAD_USE_AMD)
#include "../../src/cpu/model_pins.hpp"
#elif defined(OKUREAD_USE_D3D12)
#include "../../src/directml/model_pins.hpp"
#else
#include "../../src/vulkan/model_pins.hpp"
#endif
#include "snapshot_native.hpp"
#include "snapshot_wire.hpp"
#include "worker_snapshot_wire.hpp"
#include <okuread/ocr/install_paths.hpp>
#include <algorithm>
#include <bit>
#include <cstdio>
#include <format>
#include <string>

namespace okuread::bench
{
namespace
{
using gpu_ocr::OcrPageResult;
using gpu_ocr::OcrPipeline;

// Medium detector, Medium recognizer, Tiny detector, Small recognizer.
// Zeros stand for a model that this build does not load.
using Identities = std::array<std::string, 4>;

gpu_ocr::OcrPipelineConfig configuration(Identities &models)
{
    const auto root = installation::module_directory() / "models";
    gpu_ocr::OcrPipelineConfig config;
    models.fill(std::string(64, '0'));
#ifdef OKUREAD_BATCHED_INFERENCE
#ifdef OKUREAD_USE_CPU
    using namespace okuread::cpu;
    config.detector = root / "det/medium/inference.onnx";
    config.recognizer = root / "rec/medium/inference.onnx";
    config.small_recognizer = root / "rec/small/inference.onnx";
    config.tiny_detector = root / "det/tiny/inference.onnx";
#elif defined(OKUREAD_USE_AMD)
    using namespace okuread::cpu;
    config.detector = root / "amd/det.bin";
    config.recognizer = root / "amd/rec.bin";
    config.small_recognizer = root / "amd/rec_small.bin";
    config.tiny_detector = root / "amd/det_tiny.bin";
#else
    using namespace okuread::directml;
    config.detector = root / "directml/det.onnx";
    config.recognizer = root / "directml/rec.onnx";
    config.small_recognizer = root / "directml/rec-small.onnx";
    config.tiny_detector = root / "directml/det-tiny.onnx";
#endif
#ifdef OKUREAD_USE_D3D12
    // The setting that the app sends to its worker, to measure small budgets.
    if (char mib[8]{}; GetEnvironmentVariableA("OKUREAD_BENCH_BUDGET_MIB", mib, sizeof(mib)))
        config.budget_mib = std::stoul(mib);
#endif
    models[0] = kDetectorPin;
    models[1] = kRecognizerPin;
    models[2] = kTinyDetectorPin;
    models[3] = kSmallRecognizerPin;
#else
    load_ncnn_manifest(root / "ncnn/manifest.json", "det/medium", "rec/medium", config, vulkan::kManifestSha256, "rec/small", "det/tiny");
    models[0] = config.det_bin_sha256;
    models[1] = config.rec_bin_sha256;
    models[2] = config.tiny_detector.bin_sha256;
    models[3] = config.small_recognizer.bin_sha256;
#endif
    config.dictionary = root / "rec/medium/dictionary.bin";
    return config;
}

// What the worker does after a read. False means it would unload the models.
bool retain([[maybe_unused]] OcrPipeline &pipeline)
{
#ifdef OKUREAD_USE_D3D12
    return pipeline.trim_to_budget();
#else
    return true;
#endif
}

struct Reading
{
    text_string document;
    Size recognized{}, uncertain{}, words{}, lines{}, curved{};
};

// The worker's packet and the app's decoder, so the score covers what the
// reader sees rather than the pipeline's own word list.
Reading read_document(const OcrPageResult &page, int width, int height, Size index)
{
    const std::vector<prototype::WorkerSnapshotPage> pages{{{0, 0, width, height}, page.words}};
    const auto packet = prototype::encode_worker_snapshot_payload({1, index + 1}, pages, {});
    prototype::ipc::Reader reader{packet.bytes};
    const auto encoded = native_decode::encode_app_stdout(native_decode::decode_snapshot(reader));
    if (encoded.code) throw std::runtime_error("Document exceeds bound");
    auto update = native_app::native_snapshot(encoded.bytes);
    Reading result{std::move(update.document.value()), update.recognized, update.uncertain,
                   update.document_words, update.document_lines};
    result.curved = static_cast<Size>(std::ranges::count_if(page.words, [](const auto &w) { return w.from_curve; }));
    return result;
}

double ms(std::uint64_t ns) { return static_cast<double>(ns) / 1e6; }

int run(int argc, char **argv)
{
    Size repeats{};
    if (argc != 5 || !pipe_only() || std::string_view(argv[1]) != "extra" || std::string_view(argv[2]) != "fp16" ||
        !parse_repeats(argv[3], repeats) || std::string_view(argv[4]) != "default") return 2;
    unsigned stage = 10;
    try
    {
        const auto count = read_count(0x3141524f); // ORA1
        const auto start = Clock::now();
        Identities models;
        OcrPipeline pipeline(configuration(models));
        const auto setup_ns = elapsed_ns(start);
#ifndef OKUREAD_USE_CPU
        // Compare the actual inference devices, including on hybrid PCs. The
        // adapter LUID distinguishes two cards of the same make and model.
        const auto &gpu = pipeline.context().device_info();
#ifdef OKUREAD_USE_D3D12
        const auto luid = gpu.adapter_luid;
#else
        const auto luid = std::bit_cast<LUID>(gpu.adapter_luid);
#endif
#ifdef OKUREAD_USE_AMD
        pipeline.measure_hip();
        const auto &hip = pipeline.hip_session().runtime.info();
        std::string name = gpu.name;
        for (char &c : name) if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 32) c = ' ';
        std::fprintf(stderr, "{\"backend\":\"hip\",\"arch\":\"%s\",\"device\":\"%s\",\"fallback\":false,"
                     "\"hip_runtime\":%d,\"driver\":%d,\"adapter_luid\":[%lu,%ld],\"vendor_id\":%u,\"device_id\":%u}\n",
                     hip.architecture.c_str(), name.c_str(), hip.runtime_version, hip.driver_version,
                     luid.LowPart, luid.HighPart, gpu.vendor_id, gpu.device_id);
#else
        std::fprintf(stderr, "{\"adapter_luid\":[%lu,%ld],\"vendor_id\":%u,\"device_id\":%u}\n",
                     luid.LowPart, luid.HighPart, gpu.vendor_id, gpu.device_id);
#endif
#endif
        const std::array<Size, 2> header{0x3253524f, count}; // ORS2
        write_pipe(header.data(), sizeof(header));
        for (const auto &sha : models) write_pipe(sha.data(), 64);
        constexpr std::array<std::uint8_t, 4> fp16{2, 2, 2, 2};
        write_pipe(fp16.data(), sizeof(fp16));
        write_pipe(&repeats, sizeof(repeats));
        write_pipe(&setup_ns, sizeof(setup_ns));

        std::uint64_t remaining = 128ULL << 20;
        std::vector<Latency> samples;
        std::array<std::array<std::uint64_t, 2>, 4> inputs{}; // tiles and recognizer rows, in header order
        for (Size i = 0; i < count; ++i)
        {
            stage = 20 + i;
            const auto image = read_image(remaining);
            const int width = static_cast<int>(image.width), height = static_cast<int>(image.height);
            const auto pixels = pipeline.context().create_storage_buffer(image.pixels.size());
            pixels.upload(image.pixels.data(), image.pixels.size());
#ifdef OKUREAD_USE_D3D12
            pipeline.context().wait_idle(); // the upload is not part of a read
#endif
            // The first read compiles graphs for new shapes. Its document is
            // scored and its time goes to stderr. Only later reads are samples.
            Reading first;
            Latency cold{};
            OcrPageResult page;
            std::array<int, 4> per_model{};
            Size different{};
            bool retained = true;
#ifdef OKUREAD_BENCH_GPU_METRICS
            AdapterMetrics metrics(luid);
#endif
            for (Size read = 0; read <= repeats; ++read)
            {
#ifdef OKUREAD_BENCH_GPU_METRICS
                if (read == 1) metrics.begin_warm();
#endif
                auto &sample = read ? samples.emplace_back() : cold;
                const auto begin = Clock::now();
                page = pipeline.analyze_buffer(pixels, width, height);
                sample[0] = elapsed_ns(begin);
                auto reading = read_document(page, width, height, i);
                retained = retain(pipeline) && retained;
                sample[1] = elapsed_ns(begin);
                int medium = page.detector_calls;
#ifdef OKUREAD_USE_AMD
                medium -= page.tiny_tiles; // Only HIP includes proposals in worker telemetry.
#endif
                per_model = {medium, page.recognizer_calls - page.small_rows,
                             page.tiny_tiles, page.small_rows};
                for (std::size_t m = 0; m < per_model.size(); ++m) inputs[m][0] += per_model[m];
                if (!read) first = std::move(reading);
                else different += reading.document != first.document;
            }
            std::string extra;
#ifdef OKUREAD_BENCH_GPU_METRICS
            extra = metrics.finish();
#endif
            extra += std::format(",\"model_inputs\":[{},{},{},{}]",
                                 per_model[0], per_model[1], per_model[2], per_model[3]);
#ifdef OKUREAD_USE_AMD
            extra += std::format(",\"hip_kernels\":{},\"gpu_ms\":{:.3f}",
                                 pipeline.hip_session().program.launches, pipeline.hip_session().gpu_ms);
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
            extra += std::format(",\"layout\":\"{}\",\"uniform_tiles_skipped\":{}",
                                 amd::layout::route_name(page.layout),page.uniform_tiles_skipped);
#endif
#endif
            const std::array<Size, 7> record{i, first.recognized, first.uncertain, first.words, first.lines,
                                             first.curved, static_cast<Size>(first.document.size())};
            write_pipe(record.data(), sizeof(record));
            write_pipe(first.document.data(), record.back() * 2);
            const auto &t = page.timing;
            std::uint64_t resident{};
#ifdef OKUREAD_USE_D3D12
            resident = pipeline.context().resident_bytes() >> 20;
#endif
            std::fprintf(stderr, "{\"page\":%u,\"width\":%d,\"height\":%d,\"cold_ms\":%.2f,\"tiles\":%d,\"crops\":%d,"
                "\"tile_batches\":%d,\"crop_batches\":%d,\"last_ms\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f],"
                "\"resident_mib\":%llu,\"retained\":%s,\"different_repeats\":%u,\"cold_document_ms\":%.2f%s}\n",
                i, width, height, ms(cold[0]), per_model[0]+per_model[2], page.recognizer_calls, page.detector_batches,
                page.recognizer_batches, t.det_pre_ms, t.det_infer_ms, t.det_post_ms, t.rec_pre_ms, t.rec_infer_ms,
                t.rec_post_ms, t.total_ms, static_cast<unsigned long long>(resident), retained ? "true" : "false",
                different, ms(cold[1]), extra.c_str());
        }
        write_pipe(samples.data(), static_cast<DWORD>(samples.size() * sizeof(Latency)));
        write_pipe("RUN1", 4);
        write_pipe(inputs.data(), sizeof(inputs));
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "error: %s\n", error.what());
        return static_cast<int>(stage);
    }
}
} // namespace
} // namespace okuread::bench

int main(int argc, char **argv) { return okuread::bench::run(argc, argv); }
