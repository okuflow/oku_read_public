// Experimental Windows ML Runtime backend for generated OCR fixtures only.
// All model bytes are checked before import. No provider catalog, file cache,
// CPU fallback, desktop capture or transfers of the recognition tensors.
#include "winml_cgc_engine.hpp"
#include "model_pins.hpp"
#include <okuread/ocr/artifacts.hpp>
#include <okuread/ocr/verified_file.hpp>
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <wrl/implements.h>
#include <winml/runtime/WinMLRuntime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = 620;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

namespace okuread::bench {
namespace {

using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;
constexpr std::size_t kLimit = 512ULL << 20;
constexpr int kClasses = 18710;

struct Pin {
    std::string_view source;
    const char* name;
    const char* adapted;
    bool detector;
};

// Deterministic serialization of the four graphs in winml_cgc.py.
constexpr Pin models[] = {
    {directml::kDetectorPin, "det", "28e3533bcd775a80aef95aa178e5ce3454279236237cef165987ec8eea21243e", true},
    {directml::kTinyDetectorPin, "det-tiny", "75f0513a303dc3036e57d2361ed4e5329564ed52eb4a13f46dd011d449976180", true},
    {directml::kRecognizerPin, "rec", "a1da573470ae8c7444a7b6ea5a8e6b55150feaa25468289085dd773998037ca6", false},
    {directml::kSmallRecognizerPin, "rec-small", "7e3c1d964c8d0f7c1edff3c8d4ebd023080c8bf00b2ac2836f75cf183100b24f", false},
};

void check(HRESULT result, const char* operation) {
    if (SUCCEEDED(result)) return;
    char message[160];
    std::snprintf(message, sizeof(message), "Windows ML %s failed (0x%08lX)", operation, static_cast<unsigned long>(result));
    throw std::runtime_error(message);
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Apartment {
    Apartment() { check(CoInitializeEx(nullptr, COINIT_MULTITHREADED), "COM apartment"); }
    ~Apartment() { CoUninitialize(); }
    Apartment(const Apartment&) = delete;
    Apartment& operator=(const Apartment&) = delete;
};

// These models have inline weights. Never fetch or emit external resources.
class Artifact final : public Microsoft::WRL::RuntimeClass<
                           Microsoft::WRL::RuntimeClassFlags<Microsoft::WRL::ClassicCom>, IWinMLCompileOutputSink> {
public:
    std::vector<BYTE> bytes;
    HRESULT STDMETHODCALLTYPE WriteArtifactBytes(const BYTE* data, UINT64 count) noexcept override {
        if (!data || count > kLimit - bytes.size()) return E_INVALIDARG;
        try {
            bytes.insert(bytes.end(), data, data + count);
            return S_OK;
        } catch (...) {
            return E_OUTOFMEMORY;
        }
    }
    HRESULT STDMETHODCALLTYPE BeginResource(const CHAR*, const WINML_RESOURCE_DESCRIPTOR*) noexcept override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE WriteResourceBytes(const CHAR*, const BYTE*, UINT64) noexcept override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE EndResource(const CHAR*) noexcept override { return E_NOTIMPL; }
};

struct Shape {
    int batch, height, width;
    bool operator==(const Shape&) const = default;
};

// A single generated page can be run twice in fresh processes. Only the
// parent benchmark holds these mappings between rounds. The second process
// checks a private copy against the first compiler's digest before loading it.
constexpr std::size_t kSlotBytes = 96ULL << 20;

std::string option(const std::string& key) {
    char value[160]{};
    const DWORD size = GetEnvironmentVariableA(("OKUREAD_BENCH_WINML_" + key).c_str(), value, sizeof(value));
    if (size >= sizeof(value)) throw std::invalid_argument("Invalid Windows ML benchmark option");
    return {value, size};
}

void transfer(const std::string& slot, std::vector<BYTE>& bytes, bool load) {
    if (bytes.empty() || bytes.size() > kSlotBytes) throw std::invalid_argument("Invalid Windows ML program size");
    const DWORD access = load ? FILE_MAP_READ : FILE_MAP_WRITE;
    const HANDLE mapping = OpenFileMappingA(access, FALSE, slot.c_str());
    if (!mapping) throw std::runtime_error("Cannot open Windows ML program memory");
    void* view = MapViewOfFile(mapping, access, 0, 0, bytes.size());
    CloseHandle(mapping);
    if (!view) throw std::runtime_error("Cannot map Windows ML program memory");
    if (load) std::memcpy(bytes.data(), view, bytes.size());
    else std::memcpy(view, bytes.data(), bytes.size());
    UnmapViewOfFile(view);
}

struct Program {
    ComPtr<Artifact> artifact;
    double compile_ms{}, transfer_ms{};
    std::string digest;
};

struct Graph {
    Shape shape{};
    Clock::time_point last_use{};
    Program program;
    // The stage can retain its bound tensors. Release their backing
    // resources only after the stage and the pipeline have gone away.
    ComPtr<ID3D12Resource> input_buffer, output_buffer;
    ComPtr<IWinMLModel> model;
    ComPtr<IWinMLStage> stage;
    ComPtr<IWinMLStageExecutionDiagnostics> diagnostics;
    ComPtr<IWinMLTensor> input, output;
    ComPtr<IWinMLPipeline> pipeline;
    ComPtr<IWinMLPipelineExecution> execution;
    ComPtr<IWinMLFence> completion;
    bool has_run{};
    double load_ms{};

    void finish() {
        if (!completion) return;
        check(completion->Wait(INFINITE), "previous submission");
        completion.Reset();
    }

    void submit(ID3D12CommandQueue* queue) {
        check(execution->Submit(nullptr, &completion), "submit");
        try {
            ComPtr<IUnknown> native;
            ComPtr<ID3D12Fence> fence;
            UINT64 value{};
            check(completion->GetD3D12Fence(&native), "completion fence");
            check(native.As(&fence), "D3D12 fence");
            check(completion->GetCompletionValue(&value), "completion value");
            // Following OCR commands consume these outputs on the same queue.
            check(queue->Wait(fence.Get(), value), "GPU wait");
        } catch (...) {
            finish();
            throw;
        }
    }
};

ComPtr<IWinMLTensor> bind_buffer(IWinMLRawTensorFactory* factory, ID3D12Resource* buffer, std::span<const UINT64> dims) {
    UINT64 bytes = sizeof(float);
    for (const auto dim : dims) bytes *= dim;
    const auto desc = buffer->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < bytes ||
        !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
        throw std::invalid_argument("Invalid CGC tensor buffer");
    const WINML_TENSOR_DESC tensor{WINML_TENSOR_DATA_TYPE_FLOAT32, static_cast<UINT32>(dims.size()), dims.data()};
    const WINML_BUFFER_BINDING binding{buffer, 0, bytes};
    ComPtr<IWinMLTensor> value;
    check(factory->CreateTensorFromBuffer(&tensor, &binding, &value), "tensor binding");
    return value;
}

void report_placement(const Graph& graph, const char* name, LUID expected, double first_ms) {
    auto& diag = *graph.diagnostics.Get();
    WINML_STAGE_PLACEMENT_COVERAGE coverage{};
    WINML_STAGE_WORK_UNIT unit{};
    UINT32 count{};
    check(diag.GetPlacementCoverage(&coverage), "coverage");
    check(diag.GetWorkUnit(&unit), "work unit");
    check(diag.GetWorkShareCount(&count), "work shares");
    if (coverage != WINML_STAGE_PLACEMENT_COVERAGE_FULL || unit != WINML_STAGE_WORK_UNIT_COMPILED_SUBGRAPH || !count)
        throw std::runtime_error("CGC could not account for all compiled subgraphs");
    for (UINT32 i = 0; i < count; ++i) {
        ComPtr<IWinMLStageWorkShare> share;
        check(diag.GetWorkShare(i, &share), "work share");
        WINML_EXECUTION_TARGET_KIND kind{};
        WINML_STAGE_WORK_IMPLEMENTATION implementation{};
        LUID adapter{};
        BOOL identified{};
        UINT32 units{};
        check(share->GetDeviceKind(&kind), "device kind");
        check(share->GetAdapterLuid(&identified, &adapter), "adapter");
        check(share->GetImplementation(&implementation), "implementation");
        check(share->GetUnitCount(&units), "subgraph count");
        if (kind != WINML_EXECUTION_TARGET_KIND_GPU || !identified || adapter.LowPart != expected.LowPart ||
            adapter.HighPart != expected.HighPart || implementation == WINML_STAGE_WORK_IMPLEMENTATION_CPU ||
            implementation == WINML_STAGE_WORK_IMPLEMENTATION_UNKNOWN || !units)
            throw std::runtime_error("CGC placement is not verified on OkuRead's GPU");
        std::fprintf(stderr, "{\"cgc\":\"%s\",\"shape\":[%d,%d,%d],\"implementation\":%u,"
                             "\"subgraphs\":%u,\"first_ms\":%.2f}\n",
                     name, graph.shape.batch, graph.shape.height, graph.shape.width,
                     static_cast<unsigned>(implementation), units, first_ms);
    }
}

} // namespace

struct CgcEngine::Impl {
    Apartment apartment;
    const Pin* pin{};
    WINML_COMPILED_MODEL_FORM form{WINML_COMPILED_MODEL_FORM_DEVICE_TARGETED};
    LUID adapter{};
    ComPtr<IWinMLRuntime> runtime;
    ComPtr<IWinMLExecutionTarget> target;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<IWinMLRawTensorFactory> factory;
    std::vector<std::byte> source;
    ComPtr<IWinMLModel> onnx;
    std::list<Graph> graphs;
    bool first{};
    std::string slot;
    bool reuse{};

    std::string program_key(Shape shape) const {
        return std::string{pin->name} + "_" + std::to_string(shape.batch) + "_" +
               std::to_string(shape.height) + "_" + std::to_string(shape.width);
    }

    Program lower(Shape shape) const {
        const auto start = Clock::now();
        auto artifact = Microsoft::WRL::Make<Artifact>();
        if (!artifact) throw std::bad_alloc{};
        if (reuse) {
            const auto key = program_key(shape);
            const auto expected = option("PIN_" + key);
            const auto size = std::stoul(option("BYTES_" + key));
            if (!size || size > kSlotBytes) throw std::invalid_argument("Invalid Windows ML program length");
            artifact->bytes.resize(size);
            transfer(slot, artifact->bytes, true);
            const auto digest = hex_digest(sha256(std::as_bytes(std::span(artifact->bytes))));
            if (digest != expected) throw directml::ModelVerificationError("Unexpected compiled CGC program");
            return {std::move(artifact), 0.0, elapsed(start), digest};
        }
        ComPtr<IWinMLModelCompiler> compiler;
        ComPtr<IWinMLModelCompileOptions> options;
        check(target.As(&compiler), "GPU compiler");
        check(compiler->CreateCompileOptions(&options), "compile options");
        BOOL supported{};
        check(compiler->IsCompiledModelFormSupported(form, &supported), "compiled form support");
        if (!supported) throw std::runtime_error("Windows ML compiled form unsupported");
        check(options->SetCompiledModelForm(form), "compiled form");
        ComPtr<IWinMLOnnxSymbolicDimensionOverrides> dimensions;
        check(options.As(&dimensions), "symbolic dimensions");
        check(dimensions->SetOverride(L"DynamicDimension.0", shape.batch), "batch override");
        check(dimensions->SetOverride(L"DynamicDimension.1", pin->detector ? shape.height : shape.width),
              "first spatial override");
        if (pin->detector)
            check(dimensions->SetOverride(L"DynamicDimension.2", shape.width), "width override");

        check(compiler->CompileToSinkWithOptions(onnx.Get(), artifact.Get(), options.Get()), "compile");
        Program program{std::move(artifact), elapsed(start), 0.0, {}};
        if (!slot.empty()) {
            const auto copy = Clock::now();
            auto& bytes = program.artifact->bytes;
            program.digest = hex_digest(sha256(std::as_bytes(std::span(bytes))));
            transfer(slot, bytes, false);
            program.transfer_ms = elapsed(copy);
        }
        return program;
    }

    Graph compile(Shape shape) {
        Graph graph;
        graph.shape = shape;
        graph.program = lower(shape);
        const auto start = Clock::now();
        const auto& bytes = graph.program.artifact->bytes;
        check(runtime->LoadModelFromBuffer(bytes.data(), bytes.size(), nullptr, &graph.model), "artifact load");
        ComPtr<IWinMLPipelineBuilder> builder;
        check(runtime->CreatePipelineBuilder(&builder), "builder");
        check(builder->AddModelStage(graph.model.Get(), target.Get(), L"OCR", &graph.stage), "model stage");
        ComPtr<IWinMLCallerBoundStageOptions> bindings;
        check(graph.stage.As(&bindings), "device bindings");
        check(bindings->SetAllTensorsCallerBound(TRUE), "caller-owned tensors");
        check(graph.stage.As(&graph.diagnostics), "diagnostics");
        check(graph.diagnostics->SetExecutionDiagnosticsEnabled(TRUE), "enable diagnostics");
        check(builder->Build(&graph.pipeline), "build");
        if (queue) check(graph.pipeline.As(&graph.execution), "queue submission");
        graph.load_ms = elapsed(start);
        return graph;
    }

    // Emit the description next to its placement even if several models
    // finished compiling on different threads before the first run.
    void report_program(const Graph& graph) const {
        const auto shape = graph.shape;
        const auto& program = graph.program;
        std::fprintf(stderr, "{\"cgc\":\"%s\",\"shape\":[%d,%d,%d],\"form\":\"%s\",\"bytes\":%zu,"
                             "\"compile_ms\":%.2f,\"load_ms\":%.2f,\"transfer_ms\":%.2f,"
                             "\"program_sha256\":\"%s\",\"reused\":%s}\n",
                     pin->name, shape.batch, shape.height, shape.width,
                     form == WINML_COMPILED_MODEL_FORM_DURABLE ? "durable" : "device",
                     program.artifact->bytes.size(), program.compile_ms, graph.load_ms, program.transfer_ms,
                     program.digest.c_str(), reuse ? "true" : "false");
    }
};

CgcEngine::CgcEngine(ID3D12Device* device, ID3D12CommandQueue* queue, const std::filesystem::path& path,
                     std::string_view source_pin, bool detector) : impl_(std::make_unique<Impl>()) {
    auto& engine = *impl_;
    wchar_t form[16]{};
    const auto length = GetEnvironmentVariableW(L"OKUREAD_BENCH_WINML_FORM", form, 16);
    if (length >= 16) throw std::invalid_argument("Unknown Windows ML program form");
    if (std::wstring_view(form) == L"durable")
        engine.form = WINML_COMPILED_MODEL_FORM_DURABLE;
    else if (length && std::wstring_view(form) != L"device")
        throw std::invalid_argument("Unknown Windows ML program form");
    for (const auto& pin : models)
        if (pin.source == source_pin && pin.detector == detector) engine.pin = &pin;
    if (!engine.pin || read_verified(path, kLimit).digest != parse_digest(std::string(source_pin)))
        throw directml::ModelVerificationError("Unexpected CGC source model");
    auto file = read_verified(path.parent_path().parent_path() / "cgc" / path.filename(), kLimit);
    if (file.digest != parse_digest(engine.pin->adapted))
        throw directml::ModelVerificationError("Unexpected adapted CGC graph");
    const auto prefix = option("SHARED");
    if (!prefix.empty()) {
        constexpr std::string_view head = "Local\\OkuRead.CGC.";
        if (!prefix.starts_with(head) || prefix.size() != head.size() + 32 ||
            prefix.find_first_not_of("0123456789abcdef", head.size()) != std::string::npos)
            throw std::invalid_argument("Invalid Windows ML shared program name");
        engine.slot = prefix + engine.pin->name;
        engine.reuse = option("REUSE") == "1";
    }
    check(WinMLCreateRuntime(IID_PPV_ARGS(&engine.runtime)), "create runtime");
    check(engine.runtime->CreateExecutionTargetFromD3D12(device, queue, &engine.target), "GPU target");
    engine.adapter = device->GetAdapterLuid();
    if (!GetEnvironmentVariableW(L"OKUREAD_BENCH_WINML_SYNC", nullptr, 0)) {
        ComPtr<IWinMLD3D12ExecutionTarget> gpu;
        ComPtr<IUnknown> native, actual, requested;
        check(engine.target.As(&gpu), "D3D12 execution target");
        check(gpu->GetCommandQueue(&native), "command queue");
        check(native.As(&actual), "runtime queue identity");
        check(queue->QueryInterface(IID_PPV_ARGS(&requested)), "queue identity");
        if (actual != requested) throw std::runtime_error("Windows ML used a different command queue");
        engine.queue = queue;
    }
    check(engine.target.As(&engine.factory), "tensor factory");
    // Reloading needs the verified program only. Check both ONNX files
    // above, then release their bytes without importing a second model.
    if (!engine.reuse) {
        engine.source = std::move(file.bytes);
        check(engine.runtime->LoadModelFromBuffer(reinterpret_cast<const BYTE*>(engine.source.data()),
                                                 engine.source.size(), nullptr, &engine.onnx), "ONNX import");
    }
}

CgcEngine::~CgcEngine() = default;

std::future<void> CgcEngine::prepare_early(int batch, int height, int width) {
    if (!impl_->graphs.empty()) return {};
    // Use a shape-specific pin from the previous run when reloading.
    // Only recognizer shapes are known before detection on a fresh compile.
    if (impl_->reuse) {
        if (option("PIN_" + impl_->program_key({batch, height, width})).empty()) return {};
    } else if (impl_->pin->detector) {
        return {};
    }
    // Each engine owns its runtime, compiler, execution target and pipeline.
    return std::async(std::launch::async, [this, batch, height, width] {
        const Apartment apartment;
        prepare(batch, height, width);
    });
}

void CgcEngine::prepare(int batch, int height, int width) {
    const Shape wanted{batch, height, width};
    const auto side = [](int n) { return n >= 32 && n <= 960 && n % 32 == 0; };
    const bool valid = impl_->pin->detector
        ? batch >= 1 && batch <= directml::Engine::max_detector_batch && side(height) && side(width)
        : batch >= 1 && batch <= directml::Engine::max_recognizer_batch && height == 48 && width == 1024;
    if (!valid) throw std::invalid_argument("Unexpected CGC input dimensions");
    auto& graphs = impl_->graphs;
    auto found = std::find_if(graphs.begin(), graphs.end(), [&](const Graph& g) { return g.shape == wanted; });
    if (found != graphs.end()) {
        graphs.splice(graphs.begin(), graphs, found);
    } else {
        if (graphs.size() >= 4) graphs.pop_back();
        graphs.push_front(impl_->compile(wanted));
    }
    graphs.front().last_use = Clock::now();
}

void CgcEngine::run(ID3D12Resource* input, ID3D12Resource* output, int batch, int height, int width) {
    auto& engine = *impl_;
    if (!input || !output || input == output || engine.graphs.empty() ||
        engine.graphs.front().shape != Shape{batch, height, width})
        throw std::invalid_argument("Missing CGC buffers or prepared shape");
    auto& g = engine.graphs.front();
    const auto start = Clock::now();
    // A pipeline may have only one submission in flight. Wait for its
    // previous use before rebinding or resubmitting it. The intervening
    // reduction and next input have already been queued by the reader.
    g.finish();
    if (!g.has_run) engine.report_program(g);
    if (g.input_buffer.Get() != input || g.output_buffer.Get() != output) {
        const auto b = static_cast<UINT64>(batch), h = static_cast<UINT64>(height), w = static_cast<UINT64>(width);
        g.input = bind_buffer(engine.factory.Get(), input, std::array<UINT64, 4>{b, 3, h, w});
        g.output = engine.pin->detector
            ? bind_buffer(engine.factory.Get(), output, std::array<UINT64, 4>{b, 1, h, w})
            : bind_buffer(engine.factory.Get(), output, std::array<UINT64, 3>{b, w / 8, kClasses});
        check(g.stage->BindInput(0, g.input.Get()), "input");
        check(g.stage->BindOutput(0, g.output.Get()), "output");
        g.input_buffer = input;
        g.output_buffer = output;
    }
    engine.first = !g.has_run;
    // The first synchronous call supplies complete placement diagnostics.
    if (engine.first || !g.execution)
        check(g.pipeline->Run(), "inference");
    else
        g.submit(engine.queue.Get());
    if (engine.first) report_placement(g, engine.pin->name, engine.adapter, elapsed(start));
    g.has_run = true;
}

bool CgcEngine::first_run() const noexcept { return impl_->first; }

bool CgcEngine::evict_oldest(std::span<CgcEngine* const> engines) noexcept {
    std::list<Graph>* oldest{};
    for (auto* engine : engines) {
        auto& graphs = engine->impl_->graphs;
        if (graphs.size() > 1 && (!oldest || graphs.back().last_use < oldest->back().last_use)) oldest = &graphs;
    }
    if (oldest) oldest->pop_back();
    return oldest != nullptr;
}

} // namespace okuread::bench
