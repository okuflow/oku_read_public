#include "ocr_pipeline.hpp"
#ifdef OKUREAD_USE_AMD
#include "../amd/batching.hpp"
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
#include "../amd/initial_case.hpp"
#include "../amd/layout_reading.hpp"
#include "../prototype/reading_confidence.hpp"
#endif
#endif
#if defined(OKUREAD_USE_CPU) || defined(OKUREAD_USE_AMD)
#include "../cpu/model_pins.hpp"
#elif defined(OKUREAD_BATCHED_INFERENCE)
#include "../directml/model_pins.hpp"
#include <future>
#include <thread>
#endif
#include "appearance.hpp"
#include "candidate_merge.hpp"
#include "character_kind.hpp"
#include "large_type.hpp"
#include "recognition_schedule.hpp"
#include "recognition_trials.hpp"
#include "recognition_words.hpp"
#include <okuread/display/geometry.hpp>
#include <okuread/ocr/artifacts.hpp>
#include <okuread/ocr/verified_file.hpp>
#include <okuread/prototype/orientation.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cctype>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#ifdef _WIN32
#include <windows.h>
#endif

namespace okuread::gpu_ocr {
using namespace backend;
namespace {

#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
bool alphanumeric_initial(const std::string& s) {
    if (s.empty() || s.size()>3) return false;
    wchar_t ch{};
    WORD type{};
    return MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),static_cast<int>(s.size()),&ch,1)==1 &&
           GetStringTypeW(CT_CTYPE1,&ch,1,&type) && (type & (C1_ALPHA|C1_DIGIT))!=0;
}

// An ordinal match is only a check on two alternative model readings.
// Never rewrite a token or depend on the user's locale.
bool same_letter(const std::string& a, const std::string& b) {
    if (a.size()<2 || b.size()<2 || a.size()>4 || b.size()>4) return false;
    wchar_t x[2]{}, y[2]{};
    const int n = MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,a.data(),static_cast<int>(a.size()),x,2);
    const int m = MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,b.data(),static_cast<int>(b.size()),y,2);
    return n>0 && n==m && CompareStringOrdinal(x,n,y,m,TRUE)==CSTR_EQUAL;
}
#endif

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

#ifndef OKUREAD_BATCHED_INFERENCE
bool is_valid_sha256_hex(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (unsigned char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

// Strict recursive-descent JSON parser for manifest.json: enforces syntax,
// rejects duplicate object keys, trailing data, and type mismatches.
struct JsonValue {
    using Object = std::map<std::string, JsonValue>;
    using Array = std::vector<JsonValue>;
    std::variant<std::nullptr_t, bool, std::uint64_t, std::string, Array, Object> data{nullptr};
};

class StrictJsonParser {
public:
    explicit StrictJsonParser(std::string_view input) : s_(input) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) throw std::runtime_error("Trailing data in manifest JSON.");
        return v;
    }

private:
    static constexpr int kMaxDepth = 16;

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of manifest JSON.");
        return s_[pos_];
    }

    JsonValue parse_value(int depth) {
        if (depth > kMaxDepth) throw std::runtime_error("Manifest JSON exceeds nesting limit.");
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return JsonValue{parse_string()};
        if (c == 't' && s_.substr(pos_, 4) == "true") { pos_ += 4; return JsonValue{true}; }
        if (c == 'f' && s_.substr(pos_, 5) == "false") { pos_ += 5; return JsonValue{false}; }
        if (c == 'n' && s_.substr(pos_, 4) == "null") { pos_ += 4; return JsonValue{nullptr}; }
        if (c >= '0' && c <= '9') return JsonValue{parse_uint64()};
        throw std::runtime_error("Unsupported token in manifest JSON.");
    }

    JsonValue parse_object(int depth) {
        ++pos_; // '{'
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return JsonValue{std::move(obj)}; }
        for (;;) {
            skip_ws();
            if (peek() != '"') throw std::runtime_error("Expected string key in manifest JSON object.");
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("Expected ':' in manifest JSON object.");
            ++pos_;
            JsonValue val = parse_value(depth);
            if (!obj.emplace(std::move(key), std::move(val)).second) {
                throw std::runtime_error("Duplicate key in manifest JSON object.");
            }
            skip_ws();
            const char sep = peek();
            if (sep == '}') { ++pos_; break; }
            if (sep != ',') throw std::runtime_error("Expected ',' or '}' in manifest JSON object.");
            ++pos_;
        }
        return JsonValue{std::move(obj)};
    }

    JsonValue parse_array(int depth) {
        ++pos_; // '['
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return JsonValue{std::move(arr)}; }
        for (;;) {
            arr.push_back(parse_value(depth));
            skip_ws();
            const char sep = peek();
            if (sep == ']') { ++pos_; break; }
            if (sep != ',') throw std::runtime_error("Expected ',' or ']' in manifest JSON array.");
            ++pos_;
        }
        return JsonValue{std::move(arr)};
    }

    std::string parse_string() {
        ++pos_; // '"'
        std::string out;
        while (pos_ < s_.size()) {
            const unsigned char ch = static_cast<unsigned char>(s_[pos_++]);
            if (ch == '"') return out;
            if (ch < 0x20) throw std::runtime_error("Control character in manifest JSON string.");
            if (ch == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("Unterminated escape in manifest JSON string.");
                const char esc = s_[pos_++];
                switch (esc) {
                case '"': case '\\': case '/': out.push_back(esc); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: throw std::runtime_error("Unsupported escape in manifest JSON string.");
                }
            } else {
                out.push_back(static_cast<char>(ch));
            }
        }
        throw std::runtime_error("Unterminated string in manifest JSON.");
    }

    std::uint64_t parse_uint64() {
        const std::size_t start = pos_;
        if (s_[pos_] == '0' && pos_ + 1 < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_ + 1]))) {
            throw std::runtime_error("Leading zero in manifest JSON integer.");
        }
        std::uint64_t value = 0;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            const std::uint64_t d = static_cast<std::uint64_t>(s_[pos_++] - '0');
            if (value > (std::numeric_limits<std::uint64_t>::max() - d) / 10) {
                throw std::runtime_error("Integer overflow in manifest JSON.");
            }
            value = value * 10 + d;
        }
        if (pos_ == start) throw std::runtime_error("Expected integer in manifest JSON.");
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            throw std::runtime_error("Non-integer number in manifest JSON.");
        }
        return value;
    }

    std::string_view s_;
    std::size_t pos_{0};
};

struct ManifestEntry {
    std::string param_sha256;
    std::string bin_sha256;
    std::uint64_t param_bytes{};
    std::uint64_t bin_bytes{};
};

ManifestEntry extract_manifest_entry(const JsonValue::Object& root, std::string_view key) {
    const auto it = root.find(std::string(key));
    if (it == root.end() || !std::holds_alternative<JsonValue::Object>(it->second.data)) {
        throw std::runtime_error("Model manifest is missing object entry: " + std::string(key));
    }
    const auto& obj = std::get<JsonValue::Object>(it->second.data);
    auto get_str = [&](const char* name) -> std::string {
        const auto fit = obj.find(name);
        if (fit == obj.end() || !std::holds_alternative<std::string>(fit->second.data)) {
            throw std::runtime_error(std::string("Manifest entry missing string field: ") + name);
        }
        return std::get<std::string>(fit->second.data);
    };
    auto get_u64 = [&](const char* name) -> std::uint64_t {
        const auto fit = obj.find(name);
        if (fit == obj.end() || !std::holds_alternative<std::uint64_t>(fit->second.data)) {
            throw std::runtime_error(std::string("Manifest entry missing integer field: ") + name);
        }
        return std::get<std::uint64_t>(fit->second.data);
    };
    ManifestEntry entry;
    entry.param_sha256 = get_str("param_sha256");
    entry.bin_sha256 = get_str("bin_sha256");
    entry.param_bytes = get_u64("param_bytes");
    entry.bin_bytes = get_u64("bin_bytes");
    if (!is_valid_sha256_hex(entry.param_sha256) || !is_valid_sha256_hex(entry.bin_sha256) ||
        entry.param_bytes == 0 || entry.bin_bytes == 0) {
        throw std::runtime_error("Manifest entry has invalid digest or byte count: " + std::string(key));
    }
    return entry;
}

// An absent optional model needs no pin.
bool pinned(const NcnnModelFiles& files) noexcept {
    return files.param.empty() || (is_valid_sha256_hex(files.param_sha256) && is_valid_sha256_hex(files.bin_sha256));
}

void validate_model_pins(const OcrPipelineConfig& config) {
    if (!config.allow_unpinned_models) {
        if (!is_valid_sha256_hex(config.det_param_sha256) ||
            !is_valid_sha256_hex(config.det_bin_sha256) ||
            !is_valid_sha256_hex(config.rec_param_sha256) ||
            !is_valid_sha256_hex(config.rec_bin_sha256) ||
            !pinned(config.small_recognizer) || !pinned(config.tiny_detector) ||
            !is_valid_sha256_hex(config.dictionary_sha256)) {
            throw std::invalid_argument(
                "Model and dictionary SHA-256 digests are required (supply a manifest or explicit digests, "
                "or opt in with allow_unpinned_models for development).");
        }
    }
}

#endif
prototype::gpu::Quad to_shared_quad(const DetectQuad& src) noexcept {
    prototype::gpu::Quad q{};
    std::copy(src.xy.begin(), src.xy.end(), q.xy);
    q.score = src.score;
    q.validWidth = src.valid_width;
    q.componentRoot = src.component_root;
    return q;
}

DetectQuad to_device_quad(const prototype::gpu::Quad& src) noexcept {
    DetectQuad q{};
    std::copy(std::begin(src.xy), std::end(src.xy), q.xy.begin());
    q.score = src.score;
    q.valid_width = src.validWidth;
    q.component_root = src.componentRoot;
    q.stack_cells = prototype::gpu::StackCells(src);
    return q;
}

bool quad_overlaps_privacy(const prototype::gpu::Quad& q, std::span<const prototype::gpu::Region> privacy) noexcept {
    const auto box = prototype::bounds(q.xy);
    return std::any_of(privacy.begin(), privacy.end(), [&](const auto& mask) {
        return box.right > static_cast<float>(mask.x) && box.bottom > static_cast<float>(mask.y) &&
               box.left < static_cast<float>(mask.x + mask.width) && box.top < static_cast<float>(mask.y + mask.height);
    });
}

// Sort merged candidates deterministically using a strict total order on
// (top, left, index) and assign each distinct candidate its own 1-based line ID.
struct OrderedCandidate {
    prototype::Candidate candidate;
    unsigned line{};
    prototype::Box box{};
    float ox{}, oy{}, ux{1.0f}, uy{0.0f};
};

std::vector<OrderedCandidate> order_candidates_into_lines(const std::vector<prototype::Candidate>& merged) {
    struct Item {
        std::size_t index;
        prototype::Box box;
    };
    std::vector<Item> items;
    items.reserve(merged.size());
    for (std::size_t i = 0; i < merged.size(); ++i) {
        items.push_back({i, prototype::bounds(merged[i].quad.xy)});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.box.top != b.box.top) return a.box.top < b.box.top;
        if (a.box.left != b.box.left) return a.box.left < b.box.left;
        return a.index < b.index;
    });

    std::vector<OrderedCandidate> out;
    out.reserve(merged.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& q = merged[items[i].index].quad;
        const float w = std::max(1.0f, prototype::width(q));
        const float ux = (q.xy[2] - q.xy[0]) / w;
        const float uy = (q.xy[3] - q.xy[1]) / w;
        out.push_back({merged[items[i].index], static_cast<unsigned>(i + 1), items[i].box,
                       q.xy[0], q.xy[1], ux, uy});
    }
    return out;
}

bool touches_neighbor_candidate(const prototype::Box& wb, unsigned own_line,
                                std::span<const OrderedCandidate> ordered) noexcept {
    constexpr float margin = 4.0f;
    for (const auto& other : ordered) {
        if (other.line == own_line) continue;
        if (wb.right + margin >= other.box.left && other.box.right + margin >= wb.left &&
            wb.bottom + margin >= other.box.top && other.box.bottom + margin >= wb.top) {
            return true;
        }
    }
    return false;
}

std::string format_plain_reading_text(std::span<const prototype::Word> words) {
    std::string out;
    unsigned current_line = 0;
    bool has_line = false;
    for (const auto& w : words) {
        if (w.text.empty()) continue;
        if (has_line) {
            out.push_back(w.line != current_line ? '\n' : ' ');
        }
        out += w.text;
        current_line = w.line;
        has_line = true;
    }
    return out;
}

// Bounds of one submission. Batches are also limited by Pacer.
constexpr std::size_t kMaxDetectorBatch = 8;
constexpr std::size_t kMaxRecognizerBatch = 16;
constexpr double kSubmissionTargetMs = 150.0;
// CTC output is [width/8, 18710] floats per crop: 9.6 MB at width 1024.
constexpr std::uint64_t kMaxProbabilityBytes = 64ULL * 1024 * 1024;
#ifndef OKUREAD_BATCHED_INFERENCE
constexpr std::size_t kSlotAlignment = 256;

constexpr std::size_t align_slot(std::size_t bytes) noexcept {
    return (bytes + kSlotAlignment - 1) / kSlotAlignment * kSlotAlignment;
}

std::uint64_t handle_bits(const Buffer& buffer) noexcept {
    static_assert(sizeof(VkBuffer) == sizeof(std::uint64_t), "OkuRead's Vulkan backend is 64-bit only.");
    return reinterpret_cast<std::uint64_t>(buffer.handle());
}

#endif
// Input width of a row whose labels end at this column. DirectML compiles a
// graph for every shape, which costs more than blank columns.
int row_width([[maybe_unused]] int columns) noexcept {
#ifdef OKUREAD_USE_AMD
    static_assert(amd::padding::full == prototype::gpu::pack_width);
    return static_cast<int>(amd::padding::input_width(static_cast<unsigned>(columns)));
#elif defined(OKUREAD_USE_D3D12)
    return prototype::gpu::pack_width;
#else
    return columns <= 256 ? 256 : columns <= 512 ? 512 : prototype::gpu::pack_width;
#endif
}

// The tiles of one pass over a page, and the least size of their detector
// tensors. White fills the rest of a tile.
struct TileGrid {
    std::vector<AxisTile> columns, rows;
    Size tensor;
};

// Every detector shape on DirectML needs a compiled graph with several hundred
// MiB. native_tiles may widen a tile by 32 pixels to end it between two labels,
// or use more and smaller ones, so give them all one size there. A new page
// then never waits for another graph.
Size detector_tensor([[maybe_unused]] Size page) {
#ifdef OKUREAD_USE_D3D12
    const auto side = [](int length) {
        const auto tiles = tile_axis(length);
        return tiles.size() < 2 ? tiles.front().padded : std::min(960, tiles.front().padded + 32);
    };
    return {side(page.width), side(page.height)};
#else
    return {};
#endif
}

// Tiles of a page at double scale. A large screen on DirectML reuses the graph
// for its own scale, with more tiles if they must be smaller.
TileGrid double_scale(Size page) {
    const Size enlarged{page.width * 2, page.height * 2};
#ifdef OKUREAD_USE_D3D12
    if (tile_axis(page.width).size() > 1 && tile_axis(page.height).size() > 1) {
        const auto tensor = detector_tensor(page);
        const auto tiles = [](int length, int side) {
            return tile_axis(length, (length - 48 + side - 49) / (side - 48));
        };
        return {tiles(enlarged.width, tensor.width), tiles(enlarged.height, tensor.height), tensor};
    }
#endif
    return {tile_axis(enlarged.width), tile_axis(enlarged.height), {}};
}

#ifdef OKUREAD_USE_D3D12
// Rows of a recognizer call. Fewer rows run in the graph for four too: blank
// rows cost less than compiling and keeping another graph.
constexpr int kRecognizerRows = 4;
constexpr int kMaxCallsPerReadback = 4;
static_assert(kRecognizerRows * kMaxCallsPerReadback <= kMaxRecognizerBatch);

#if !defined(OKUREAD_BENCH_WINML_CGC) && !defined(OKUREAD_USE_AMD)
template <class Prepare>
std::future<void> prepare_on_thread(Prepare prepare) {
    return std::async(std::launch::async, [prepare] {
        struct Apartment {
            Apartment() {
                if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED)))
                    throw std::runtime_error("Cannot initialize the DirectML preparation thread.");
            }
            ~Apartment() { CoUninitialize(); }
        } apartment;
        prepare();
    });
}
#endif
#endif

// Grow-only scratch for one page. Freed with the page, so no pixels or
// tensors of a finished snapshot stay allocated.
void ensure(const Context& ctx, Buffer& buffer, std::size_t bytes) {
    if (buffer.valid() && buffer.size() >= bytes) return;
    buffer = Buffer{};
#ifdef OKUREAD_USE_AMD
    buffer = ctx.create_storage_buffer(bytes, false, true);
#else
    buffer = ctx.create_storage_buffer(bytes);
#endif
}

void throw_if_cancelled(const std::function<bool()>& cancelled) {
    if (cancelled && cancelled()) throw OcrCancelled();
}

#ifndef OKUREAD_BATCHED_INFERENCE
ContextOptions context_options(const OcrPipelineConfig& config, const NcnnRuntime* runtime) {
    ContextOptions options;
    options.preference = config.inference_backend == InferenceBackend::vulkan_cpu
        ? DevicePreference::cpu_only : config.vulkan_preference;
    if (runtime) {
        const auto& h = runtime->handles();
        options.borrowed.instance = static_cast<VkInstance>(h.instance);
        options.borrowed.physical = static_cast<VkPhysicalDevice>(h.physical);
        options.borrowed.device = static_cast<VkDevice>(h.device);
        options.borrowed.queue = static_cast<VkQueue>(h.queue);
        options.borrowed.queue_family = h.queue_family;
    }
    return options;
}

// The ncnn CPU backend needs no shared device: its tensors live in CPU memory.
std::shared_ptr<NcnnRuntime> create_runtime(const OcrPipelineConfig& config) {
    if (config.inference_backend == InferenceBackend::cpu) return nullptr;
    const ContextOptions options = context_options(config, nullptr);
    auto runtime = std::make_shared<NcnnRuntime>(
        [&options](void* instance, std::span<void* const> candidates) -> void* {
            std::vector<VkPhysicalDevice> devices;
            devices.reserve(candidates.size());
            for (void* candidate : candidates) devices.push_back(static_cast<VkPhysicalDevice>(candidate));
            return Context::select_physical_device(static_cast<VkInstance>(instance), devices, options);
        });
    if (runtime->is_cpu() != (config.inference_backend == InferenceBackend::vulkan_cpu)) {
        throw NoDeviceError("No matching Vulkan device available for ncnn inference.");
    }
    return runtime;
}

std::unique_ptr<InferenceEngine> load_extra(const NcnnModelFiles& files, const OcrPipelineConfig& config,
                                            const std::shared_ptr<NcnnRuntime>& runtime) {
    if (files.param.empty()) return nullptr;
    return std::make_unique<InferenceEngine>(files.param, files.bin, vulkan::NcEngineOptions{
        config.inference_backend, config.fp16, config.cpu_threads, files.param_sha256, files.bin_sha256,
        files.param_bytes, files.bin_bytes, runtime});
}

std::uint64_t max_storage_range(const Context& ctx) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(ctx.physical_device(), &properties);
    return properties.limits.maxStorageBufferRange;
}

#endif
} // namespace

bool OcrPipeline::Pacer::allows(double units) const noexcept {
    // Unknown speed: one item, whose timing sizes the next submission.
    return ms_per_unit > 0.0 && units * ms_per_unit <= kSubmissionTargetMs;
}

void OcrPipeline::Pacer::observe([[maybe_unused]] const InferenceEngine& model, double units, double ms) noexcept {
#ifdef OKUREAD_BENCH_WINML_CGC
    if (model.first_run()) return; // includes CGC driver compilation
#endif
    const double current = ms / std::max(units, 1.0);
    // Fixed costs inflate small batches, so accept faster readings at once.
    ms_per_unit = ms_per_unit <= 0.0 || current < ms_per_unit ? current : 0.5 * (ms_per_unit + current);
}

#ifdef OKUREAD_USE_CPU
OcrPipeline::OcrPipeline(const OcrPipelineConfig& config)
    : max_buffer_range_(1ULL << 30), ctx_(config.threads), kernels_(ctx_),
      detector_(ctx_, config.detector, cpu::kDetectorPin, true),
      recognizer_(ctx_, config.recognizer, cpu::kRecognizerPin, false),
      small_recognizer_(std::make_unique<Engine>(ctx_, config.small_recognizer, cpu::kSmallRecognizerPin, false)),
      tiny_detector_(std::make_unique<Engine>(ctx_, config.tiny_detector, cpu::kTinyDetectorPin, true)),
      dictionary_(load_verified_dictionary(config.dictionary)) {}
#elif defined(OKUREAD_USE_D3D12)
#ifdef OKUREAD_USE_AMD
namespace {
// Many pages never need the Medium models. Upload them with their first use.
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
constexpr auto medium_upload = amd::Upload::on_prepare;
#else
constexpr auto medium_upload = amd::Upload::immediate;
#endif
} // namespace

OcrPipeline::ModelReads::ModelReads(const OcrPipelineConfig& config)
    : ModelReads(config, std::launch::async | std::launch::deferred) {}

OcrPipeline::ModelReads::ModelReads(const OcrPipelineConfig& config, std::launch recognizer_policy) {
    const auto load = [](const std::filesystem::path& file, std::string_view digest, bool detect) {
        return amd::VerifiedWeights(amd::recipe_by_source(digest, detect), file);
    };
    // On a fresh worker the device has already been checked. Overlap the
    // largest file with detector setup, then read smaller files on demand.
    recognizer = std::async(recognizer_policy, load, config.recognizer, cpu::kRecognizerPin, false);
    detector = std::async(std::launch::deferred, load, config.detector, cpu::kDetectorPin, true);
    small = std::async(std::launch::deferred, load, config.small_recognizer, cpu::kSmallRecognizerPin, false);
    tiny = std::async(std::launch::deferred, load, config.tiny_detector, cpu::kTinyDetectorPin, true);
}

std::future<OcrPipeline::ModelReads> OcrPipeline::ModelReads::during_probe(const OcrPipelineConfig& config) {
    // After eviction, probe and verify in parallel. Deferred futures run
    // on the waiting thread, limiting file work to one extra thread even
    // if the driver is also doing asynchronous device discovery.
    return std::async([config] {
        ModelReads reads(config, std::launch::deferred);
        reads.detector.wait();
        reads.recognizer.wait();
        reads.small.wait();
        reads.tiny.wait();
        return reads;
    });
}

OcrPipeline::OcrPipeline(const OcrPipelineConfig& config, amd::Selection checked)
    : OcrPipeline(config, std::move(checked), ModelReads(config)) {}

OcrPipeline::OcrPipeline(const OcrPipelineConfig& config, amd::Selection checked, ModelReads reads)
    : budget_mib_(config.budget_mib), max_buffer_range_(1ULL << 30),
      selection_(std::move(checked)), ctx_(selection_.make_context()),
      kernels_(ctx_), hip_(selection_, ctx_),
      detector_(hip_, reads.detector.get(), medium_upload),
      recognizer_(hip_, reads.recognizer.get(), medium_upload),
      small_recognizer_(std::make_unique<InferenceEngine>(hip_, reads.small.get())),
      tiny_detector_(std::make_unique<InferenceEngine>(hip_, reads.tiny.get())),
      dictionary_(load_verified_dictionary(config.dictionary)) {}
#else
OcrPipeline::OcrPipeline(const OcrPipelineConfig& config)
    : budget_mib_(config.budget_mib), max_buffer_range_(1ULL << 30), ctx_(InferenceEngine::supports_fp16), kernels_(ctx_),
      detector_(ctx_.device(), ctx_.queue(), config.detector, kDetectorPin, true),
      recognizer_(ctx_.device(), ctx_.queue(), config.recognizer, kRecognizerPin, false),
      small_recognizer_(std::make_unique<InferenceEngine>(ctx_.device(), ctx_.queue(), config.small_recognizer,
                                                           kSmallRecognizerPin, false)),
      tiny_detector_(std::make_unique<InferenceEngine>(ctx_.device(), ctx_.queue(), config.tiny_detector,
                                                        kTinyDetectorPin, true)),
      dictionary_(load_verified_dictionary(config.dictionary)) {}
#endif

void OcrPipeline::prepare_screen(int width, int height) {
    // Compile what an ordinary page of this screen needs. Other detector
    // shapes and larger batches wait for a page that asks for them.
    const auto tiles = tile_screen({width, height}, 2);
    const bool use_tiny = tiles.size() >= 4;
    const auto& scaled = tiles.front().scaled;
    const Size tensor = use_tiny ? detector_tensor({width, height}) : Size{scaled.width, scaled.height};
    const int rows = InferenceEngine::batch_size(kRecognizerRows, false, budget_mib_);
    constexpr int width_px = prototype::gpu::pack_width;
    const auto tiny = [&] {
        if (use_tiny) {
            const auto native = tile_screen({width, height}, 1).front().scaled;
            tiny_detector_->prepare(1, native.height, native.width);
        }
    };
    const auto detector = [&] { detector_.prepare(1, tensor.height, tensor.width); };
    const auto recognizer = [&] { recognizer_.prepare(rows, 48, width_px); };
    const auto small = [&] { small_recognizer_->prepare(rows, 48, width_px); };

#if !defined(OKUREAD_BENCH_WINML_CGC) && !defined(OKUREAD_USE_AMD)
    // Only overlap compilation on the first preload. Every task has a
    // separate DML device, session and graph cache. Nothing calls Run.
    if (!detector_.has_graphs() && !ctx_.device_info().unified_memory &&
        std::thread::hardware_concurrency() >= 4 &&
        InferenceEngine::batch_size(kRecognizerRows, false, ctx_.batch_budget(budget_mib_)) == kRecognizerRows) {
        try {
            auto rec = prepare_on_thread(recognizer);
            auto compact = prepare_on_thread(small);
            std::future<void> proposal;
            if (use_tiny) proposal = prepare_on_thread(tiny);
            detector();
            if (proposal.valid()) proposal.get();
            rec.get();
            compact.get();
            return;
        } catch (const std::exception&) {
            // Destruction of the futures joins every task. If thread creation
            // or concurrent compilation failed, retry serially, reusing any
            // completed graphs. A serial failure goes to the normal fallback.
        }
    }
#endif
    tiny();
    detector();
    recognizer();
    small();
    (void)word_kernels_.get();
}

bool OcrPipeline::trim_to_budget() noexcept {
    const auto limit = std::uint64_t{budget_mib_} << 20;
#ifdef OKUREAD_USE_AMD
    if (!hip_.reusable()) return false;
    auto used = ctx_.resident_bytes();
    if (hip_.has_workspace() && (!used || used > limit || ctx_.batch_budget(budget_mib_) < 1536)) {
        hip_.discard_workspace();
        used = ctx_.resident_bytes();
    }
    return used && used <= limit;
#else
    do {
        const auto used = ctx_.resident_bytes();
        if (used && used <= limit) return true;
    } while (InferenceEngine::evict_oldest(std::array{&detector_, &recognizer_, small_recognizer_.get(), tiny_detector_.get()}));
    return false;
#endif
}

#else
void load_ncnn_manifest(const std::filesystem::path& manifest_path,
                        std::string_view det_key,
                        std::string_view rec_key,
                        OcrPipelineConfig& config,
                        std::string_view expected_manifest_sha256,
                        std::string_view small_rec_key,
                        std::string_view tiny_det_key) {
    constexpr std::uint64_t kMaxManifestBytes = 1024ULL * 1024ULL;
    const auto file = read_verified(manifest_path, kMaxManifestBytes);
    if (!expected_manifest_sha256.empty()) {
        if (!is_valid_sha256_hex(expected_manifest_sha256) ||
            hex_digest(file.digest) != expected_manifest_sha256) {
            throw std::runtime_error("Verified ncnn manifest SHA-256 mismatch.");
        }
    }
    const std::string_view text(reinterpret_cast<const char*>(file.bytes.data()), file.bytes.size());
    StrictJsonParser parser(text);
    const JsonValue root_val = parser.parse();
    if (!std::holds_alternative<JsonValue::Object>(root_val.data)) {
        throw std::runtime_error("Model manifest root must be a JSON object.");
    }
    const auto& root = std::get<JsonValue::Object>(root_val.data);
    const auto det = extract_manifest_entry(root, det_key);
    const auto rec = extract_manifest_entry(root, rec_key);
    const auto base = manifest_path.parent_path();
    if (config.det_param.empty()) config.det_param = base / det_key / "model.ncnn.param";
    if (config.det_bin.empty()) config.det_bin = base / det_key / "model.ncnn.bin";
    if (config.rec_param.empty()) config.rec_param = base / rec_key / "model.ncnn.param";
    if (config.rec_bin.empty()) config.rec_bin = base / rec_key / "model.ncnn.bin";
    config.det_param_sha256 = det.param_sha256;
    config.det_bin_sha256 = det.bin_sha256;
    config.det_param_bytes = det.param_bytes;
    config.det_bin_bytes = det.bin_bytes;
    config.rec_param_sha256 = rec.param_sha256;
    config.rec_bin_sha256 = rec.bin_sha256;
    config.rec_param_bytes = rec.param_bytes;
    config.rec_bin_bytes = rec.bin_bytes;
    const auto extra = [&](std::string_view key, NcnnModelFiles& files) {
        if (key.empty()) return;
        const auto entry = extract_manifest_entry(root, key);
        files = {base / key / "model.ncnn.param", base / key / "model.ncnn.bin",
                 entry.param_sha256, entry.bin_sha256, entry.param_bytes, entry.bin_bytes};
    };
    extra(small_rec_key, config.small_recognizer);
    extra(tiny_det_key, config.tiny_detector);
}

OcrPipeline::OcrPipeline(const OcrPipelineConfig& config)
    : runtime_([&] { validate_model_pins(config); return create_runtime(config); }()),
      ctx_(context_options(config, runtime_.get())),
      kernels_(ctx_),
      detector_(config.det_param, config.det_bin,
                {config.inference_backend, config.fp16, config.cpu_threads,
                 config.det_param_sha256, config.det_bin_sha256,
                 config.det_param_bytes, config.det_bin_bytes, runtime_}),
      recognizer_(config.rec_param, config.rec_bin,
                  {config.inference_backend, config.fp16, config.cpu_threads,
                   config.rec_param_sha256, config.rec_bin_sha256,
                   config.rec_param_bytes, config.rec_bin_bytes, runtime_}),
      small_recognizer_(load_extra(config.small_recognizer, config, runtime_)),
      tiny_detector_(load_extra(config.tiny_detector, config, runtime_)),
      dictionary_(load_verified_dictionary(config.dictionary, config.dictionary_sha256)) {
    max_buffer_range_ = max_storage_range(ctx_);
}

#endif
// Everything one analyze call shares between its stages.
struct OcrPipeline::Page {
    const Buffer& pixels;
    int width{};
    int height{};
    int scale{};
    bool normalize_labels{};
    const std::function<bool()>& cancelled;
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    const PrivacyBuffer& privacy;
#else
    PrivacyBuffer privacy;
#endif
    std::vector<prototype::gpu::Region> masks;
    std::vector<prototype::Candidate> candidates;
    std::vector<prototype::gpu::Quad> lines; // reading direction, per Word::line
    OcrPageResult result;
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    std::optional<amd::layout::Marks> marks{};
#endif
#ifdef OKUREAD_USE_D3D12
    RecognitionBuffers reusable{};
#endif
    [[nodiscard]] bool simple_layout() const noexcept {
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        return result.layout == amd::layout::Route::accepted;
#else
        return false;
#endif
    }
};

namespace {

void check_page(int width, int height, int scale, std::uint64_t max_range) {
    if (width < 1 || height < 1 || width > 16384 || height > 16384 || (scale != 1 && scale != 2)) {
        throw std::invalid_argument("Invalid GPU OCR image dimensions or scale.");
    }
    if (static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * 4u > max_range) {
        throw std::runtime_error("The screen is larger than this GPU's storage buffer limit.");
    }
}

} // namespace

OcrPageResult OcrPipeline::analyze_bgra(std::span<const std::uint8_t> bgra_pixels,
                                        int width, int height,
                                        std::span<const Rect> privacy,
                                        int scale,
                                        bool normalize_labels,
                                        const std::function<bool()>& cancelled) const {
    const auto t_total = std::chrono::steady_clock::now();
    check_page(width, height, scale, max_buffer_range_);
    const std::size_t expected_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u;
    if (bgra_pixels.size() < expected_bytes) {
        throw std::invalid_argument("BGRA pixel buffer is smaller than width*height*4.");
    }
    std::lock_guard lock(mutex_);
    throw_if_cancelled(cancelled);
    const auto t_upload = std::chrono::steady_clock::now();
    Buffer pixels = ctx_.create_storage_buffer(expected_bytes);
    pixels.upload(bgra_pixels.data(), expected_bytes);
    const double upload_ms = elapsed_ms(t_upload);

    auto result = analyze_locked(pixels, width, height, privacy, scale, normalize_labels, cancelled);
    result.timing.upload_ms = upload_ms;
    result.timing.total_ms = elapsed_ms(t_total);
    return result;
}

OcrPageResult OcrPipeline::analyze_buffer(const Buffer& bgra_pixels,
                                          int width, int height,
                                          std::span<const Rect> privacy,
                                          int scale,
                                          bool normalize_labels,
                                          const std::function<bool()>& cancelled) const {
    const auto t_total = std::chrono::steady_clock::now();
    check_page(width, height, scale, max_buffer_range_);
    if (!bgra_pixels.valid() || bgra_pixels.owner() != &ctx_) {
        throw std::invalid_argument("The BGRA buffer does not belong to this pipeline's GPU.");
    }
    if (bgra_pixels.size() < static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * 4u) {
        throw std::invalid_argument("BGRA pixel buffer is smaller than width*height*4.");
    }
    std::lock_guard lock(mutex_);
    auto result = analyze_locked(bgra_pixels, width, height, privacy, scale, normalize_labels, cancelled);
    result.timing.total_ms = elapsed_ms(t_total);
    return result;
}

OcrPageResult OcrPipeline::analyze_locked(const Buffer& pixels, int width, int height,
                                          std::span<const Rect> privacy, int scale,
                                          bool normalize_labels,
                                          const std::function<bool()>& cancelled) const {
#ifdef OKUREAD_USE_AMD
    struct ReleaseScratch {
        amd::Session& session;
        bool reuse{};
        amd::Session::TensorBuffers tensors{};
        ~ReleaseScratch() { session.end_page(reuse, std::move(tensors)); }
    } release{hip_};
#endif
    throw_if_cancelled(cancelled);
#ifdef OKUREAD_USE_AMD
    hip_.begin_page();
#elif !defined(OKUREAD_BATCHED_INFERENCE)
    // Pools may be reused within a page. Release their blocks on success,
    // cancellation and exceptions before the worker measures model residency.
    struct ReleaseScratch {
        InferenceEngine& detector;
        InferenceEngine& recognizer;
        const std::unique_ptr<InferenceEngine>& small;
        const std::unique_ptr<InferenceEngine>& tiny;
        ~ReleaseScratch() {
            detector.release_scratch();
            recognizer.release_scratch();
            if (small) small->release_scratch();
            if (tiny) tiny->release_scratch();
        }
    } release{detector_, recognizer_, small_recognizer_, tiny_detector_};
#endif
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    const auto masks = privacy.empty() ? PrivacyBuffer{} : kernels_.upload_privacy(privacy);
    Page page{pixels, width, height, scale, normalize_labels, cancelled,
              privacy.empty() ? no_masks_ : masks, {}, {}, {}, {}};
#else
    Page page{pixels, width, height, scale, normalize_labels, cancelled,
              kernels_.upload_privacy(privacy), {}, {}, {}, {}};
#endif
    page.masks.reserve(privacy.size());
    for (const auto& r : privacy) {
        page.masks.push_back({r.x, r.y, r.width, r.height});
    }
#ifdef OKUREAD_BENCH_WINML_CGC
    // On a fresh compile only the recognizer shapes are known. Keep the
    // entire cost in the first read, even for a page that yields no text.
    const int rows = InferenceEngine::batch_size(kRecognizerRows, false, ctx_.batch_budget(budget_mib_));
    auto medium = recognizer_.prepare_early(rows, 48, prototype::gpu::pack_width);
    auto small_model = small_recognizer_->prepare_early(rows, 48, prototype::gpu::pack_width);
#endif
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    page.result.layout = try_layout(page);
    if (page.simple_layout()) {
        recognize(page);
        throw_if_cancelled(cancelled);
        if (!page.simple_layout() || page.result.words.empty()) {
            // Never combine partial readings with the ordinary detector's
            // output. Keep all the work in the counters and elapsed time.
            page.result.layout = amd::layout::Route::uncertain;
            page.candidates.clear();
            page.result.words.clear();
            page.result.reading_text.clear();
            page.reusable = {};
        }
    }
#endif
    if (!page.simple_layout()) {
        detect(page);
#ifdef OKUREAD_BENCH_WINML_CGC
        if (small_model.valid()) small_model.get();
        if (medium.valid()) medium.get();
#endif
        recognize(page);
    }
    throw_if_cancelled(cancelled);
    measure_words(page);
#ifdef OKUREAD_USE_AMD
    // Keep a cleared allocation only under the same headroom as a full
    // recognition batch. Exceptions and cancellations take the discard path.
    throw_if_cancelled(cancelled);
    release.reuse = ctx_.batch_budget(budget_mib_) >= 1536;
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    if (release.reuse && page.simple_layout())
        release.tensors = {std::move(page.reusable.input),std::move(page.reusable.probs)};
#endif
#endif
    return std::move(page.result);
}

void OcrPipeline::measure_words(Page& page) const {
    const auto start = std::chrono::steady_clock::now();
    auto& words = page.result.words;
    // Where no search finds a word's exact ink, take its color and height from
    // a simple vote. This never confers replacement or flat-paper authority.
    // No sample may come from a protected pixel, so skip a word within a pixel
    // of a mask.
    const auto approximate = [&](std::span<prototype::Word* const> unfitted) {
        std::vector<WordFrame> frames;
        std::vector<prototype::Word*> selected;
        for (auto* word : unfitted) {
            if (word->needs_verification || word->from_curve || frames.size() == 65535) continue;
            const auto b = prototype::bounds(word->quad.data());
            if (std::ranges::any_of(page.masks, [&](const auto& mask) {
                    return b.right + 1 > static_cast<float>(mask.x) && b.bottom + 1 > static_cast<float>(mask.y) &&
                           b.left - 1 < static_cast<float>(mask.x + mask.width) && b.top - 1 < static_cast<float>(mask.y + mask.height);
                })) continue;
            const auto frame = word_frame(word->quad);
            if (!frame.valid()) continue;
            frames.push_back(frame);
            selected.push_back(word);
        }
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        const auto* retired = page.simple_layout() ? &page.reusable.scratch.packed : nullptr;
        const auto inks = kernels_.measure_words(page.pixels, page.width, page.height, frames, retired, page.simple_layout());
#else
        const auto inks = kernels_.measure_words(page.pixels, page.width, page.height, frames);
#endif
        for (std::size_t i = 0; i < inks.size(); ++i) {
            if (!inks[i].valid()) continue;
            fit_height(selected[i]->quad, ink_rows(inks[i], frames[i].rows), frames[i].rows);
            auto& dst = selected[i]->colors;
            if (dst.valid == 1) continue;
            for (int c = 0; c < 3; ++c) {
                dst.foreground[c] = (inks[i].ink >> (16 - c * 8)) & 255u;
                dst.background[c] = (inks[i].paper >> (16 - c * 8)) & 255u;
            }
            dst.valid = 1;
        }
    };
    const auto read = words.size();
    measure_appearance(word_kernels_.get(),
                       {{&page.pixels, page.width, page.height, &page.privacy}, page.lines, page.masks,
                        [&] { throw_if_cancelled(page.cancelled); }, approximate}, words);
    if (words.size() != read) page.result.reading_text = format_plain_reading_text(words);
    page.result.timing.ink_ms += elapsed_ms(start);
}

// One detector input: a tile of the page at scale / divisor, or a sheet with
// close-up patches of single labels.
struct OcrPipeline::Tile {
    prototype::gpu::Region roi;
    int scale{1}, divisor{1};
    int out_w{}, out_h{};
    int depth{};
    std::vector<prototype::large_type::Recheck> patches;
    // Results, in pixels of the tile.
    std::vector<DetectQuad> quads;
    std::vector<Rect> regions;
    std::optional<std::array<std::size_t, 2>> split; // overflow: read these instead, in order
    // The part of the tile that its tensor covers, when that is less than all.
    std::optional<Rect> window;

    [[nodiscard]] Rect tensor() const noexcept { return window.value_or(Rect{0, 0, out_w, out_h}); }
};

// Runs count tiles of one batch, then hands their maps to post while the
// shared buffers still hold them. Returns how many tiles it read: tiles of one
// shape only on some backends, and never more than the pace of this GPU allows.
std::size_t OcrPipeline::read_tiles(Page& page, InferenceEngine& model, Pacer& pace, DetectorBuffers& buffers,
                                    std::span<Tile> tiles,
                                    const std::function<void(std::span<const DetectPostJob>)>& post) const {
    auto& timing = page.result.timing;
    std::size_t count = 0;
    double units = 0.0;
    while (count < tiles.size() && count < kMaxDetectorBatch) {
        const auto tensor = tiles[count].tensor();
#ifdef OKUREAD_BATCHED_INFERENCE
        if (tensor.height != tiles[0].tensor().height || tensor.width != tiles[0].tensor().width) break;
#endif
        const double next = units + static_cast<double>(tensor.width) * tensor.height;
        if (count > 0 && !pace.allows(next)) break;
        units = next;
        ++count;
    }

    throw_if_cancelled(page.cancelled);
    const auto t_pre = std::chrono::steady_clock::now();
#ifdef OKUREAD_BATCHED_INFERENCE
    count = InferenceEngine::batch_size(static_cast<int>(count), true, ctx_.batch_budget(budget_mib_));
    const int w = tiles[0].tensor().width, h = tiles[0].tensor().height;
    const std::size_t map_bytes = sizeof(float) * static_cast<std::size_t>(w) * h;
    units = static_cast<double>(count) * w * h;
    // Compile outside the pacing sample. The page timer still includes
    // cold compilation, but it must not throttle later GPU submissions.
    model.prepare(static_cast<int>(count), h, w);
    throw_if_cancelled(page.cancelled);
    const auto capacity = std::max(count * map_bytes, buffers.scratch.reserve_pixels * sizeof(float));
#ifdef OKUREAD_USE_DIRECTML
    if (!buffers.inputs[0].valid() && count == 1 && buffers.scratch.reserve_pixels &&
        !ctx_.device_info().unified_memory) {
        kernels_.reserve_detector(buffers.inputs[0], buffers.maps[0], buffers.scratch, capacity);
    }
#endif
    ensure(ctx_, buffers.inputs[0], 3 * capacity);
    ensure(ctx_, buffers.maps[0], capacity);
#endif
    std::vector<DetectInput> dispatches, inputs;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& tile = tiles[i];
        const auto tensor = tile.tensor();
        DetectInput whole{{tile.roi.x + tensor.x, tile.roi.y + tensor.y,
                           std::min(tile.roi.width - tensor.x, tensor.width),
                           std::min(tile.roi.height - tensor.y, tensor.height)},
                          tile.scale, tile.divisor, tensor.width, tensor.height};
#ifdef OKUREAD_BATCHED_INFERENCE
        whole.out_tensor = &buffers.inputs[0];
        whole.tensor_offset = i * 3 * map_bytes;
#else
        ensure(ctx_, buffers.inputs[i], static_cast<std::size_t>(3) * tensor.width * tensor.height * sizeof(float));
        whole.out_tensor = &buffers.inputs[i];
#endif
        inputs.push_back(whole);
        if (tile.patches.empty()) {
            dispatches.push_back(whole);
            continue;
        }
        whole.outside = DetectInput::Outside::clear;
        dispatches.push_back(whole);
        for (const auto& patch : tile.patches) {
            const auto& from = patch.source;
            auto part = whole;
            part.roi = {from.x * tile.scale, from.y * tile.scale, from.width * tile.scale, from.height * tile.scale};
            part.out_w = patch.sheet.width;
            part.out_h = patch.sheet.height;
            part.tensor_w = tensor.width;
            part.tensor_h = tensor.height;
            part.x = patch.sheet.x;
            part.y = patch.sheet.y;
            part.outside = DetectInput::Outside::edge;
            dispatches.push_back(part);
        }
    }
    InferenceBatch batch;
    kernels_.normalize_detect_batch(page.pixels, page.width, page.height, page.privacy, dispatches, &batch);
    timing.det_pre_ms += elapsed_ms(t_pre);

    throw_if_cancelled(page.cancelled);
    const auto t_inf = std::chrono::steady_clock::now();
    std::vector<DetectPostJob> jobs(count);
#ifdef OKUREAD_BATCHED_INFERENCE
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    amd::Margins cut{};
    if (const auto& tile = tiles[0]; tile.window && tile.patches.empty()) {
        const auto& part = *tile.window;
        const auto after = [](int side, int end) { return static_cast<unsigned>(std::max(0, side - end)); };
        cut = {static_cast<unsigned>(part.x), static_cast<unsigned>(part.y),
               after(tile.roi.width, part.x + part.width), after(tile.roi.height, part.y + part.height),
               0, 0};
        if (cut.left | cut.right) cut.column = amd::layout::blank_inset;
        if (cut.top | cut.bottom) cut.row = amd::layout::blank_inset;
    }
    model.run(buffers.inputs[0].handle(), buffers.maps[0].handle(), static_cast<int>(count), h, w, 0, cut);
#else
    model.run(buffers.inputs[0].handle(), buffers.maps[0].handle(), static_cast<int>(count), h, w);
#endif
    for (std::size_t i = 0; i < count; ++i)
        jobs[i] = {&buffers.maps[0], w, h, w, h, i * map_bytes};
#else
    const GpuOutputSink sink = [&](std::size_t i, int h, int w) -> GpuTensor {
        const std::size_t bytes = align_slot(static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * sizeof(float));
        ensure(ctx_, buffers.maps[i], bytes);
        jobs[i] = {&buffers.maps[i], w, h, inputs[i].out_w, inputs[i].out_h};
        return {handle_bits(buffers.maps[i]), 0, bytes};
    };
    if (runtime_) {
        std::vector<GpuInput> graphs;
        for (const auto& d : inputs) {
            graphs.push_back({{handle_bits(*d.out_tensor), 0, static_cast<std::size_t>(d.out_tensor->size())}, d.out_h, d.out_w});
        }
        model.run_detector_gpu(graphs, sink);
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            const auto& d = inputs[i];
            std::vector<float> host(static_cast<std::size_t>(3) * d.out_w * d.out_h);
            d.out_tensor->download(host.data(), host.size() * sizeof(float));
            const DetectorOutput out = model.run_detector(host, d.out_h, d.out_w);
            (void)sink(i, out.height, out.width);
            buffers.maps[i].upload(out.map.data(), out.map.size() * sizeof(float));
        }
    }
#endif
    timing.det_infer_ms += elapsed_ms(t_inf);
    ++page.result.detector_batches;
    if (&model == tiny_detector_.get()) {
        page.result.tiny_tiles += static_cast<int>(count);
#ifdef OKUREAD_USE_AMD
        page.result.detector_calls += static_cast<int>(count);
#endif
    }

    throw_if_cancelled(page.cancelled);
    const auto t_post = std::chrono::steady_clock::now();
    post(jobs);
    batch.readback_complete();
    // Pace from submission through the actual readback fence, excluding
    // graph compilation. Individual stage timings are CPU intervals.
    pace.observe(model, units, elapsed_ms(t_inf));
    timing.det_post_ms += elapsed_ms(t_post);
    return count;
}

#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
amd::layout::Route OcrPipeline::try_layout(Page& page) const {
    using amd::layout::Route;
    // Take the cleared buffers up front, so even an early decline
    // releases both before the standard detector allocates its grid.
    auto storage = hip_.take_cleared_tensors();
    // The scan has no binding for a privacy mask. Even a single exclusion
    // requires the existing masked normalization path. Honor native-scale
    // requests and the same budget check as a full recognition group.
    if (!page.masks.empty() || page.scale != 2 || !tiny_detector_ || !small_recognizer_ ||
        ctx_.batch_budget(budget_mib_) < 1536) return Route::standard;
    throw_if_cancelled(page.cancelled);
    auto& timing = page.result.timing;
    const auto start = std::chrono::steady_clock::now();
    auto scan = scanner_.scan(page.pixels,page.width,page.height);
    page.marks = std::move(scan.marks);
    const auto& lines = scan.proposal.lines;
    const int divisor = scan.proposal.divisor;
    const prototype::gpu::DetectorRegion grid{{},1,divisor};
    const auto columns = tile_axis(grid.extent(page.width));
    const auto rows = tile_axis(grid.extent(page.height));
    timing.det_pre_ms += elapsed_ms(start);
    throw_if_cancelled(page.cancelled);
    if (lines.empty() || columns.size()*rows.size() > amd::layout::max_tiles) return Route::complex;

    // Cover the whole monitor. An independent full-resolution scan sets
    // the scale and supplies the line geometry, never the reduced map.
    // Split each overlap halfway between the two tile edges so that each
    // response has exactly one owner for centroid and support calculations.
    const auto split = [](std::span<const AxisTile> axis, std::size_t index) {
        if (!index) return 0;
        const int end = axis[index-1].origin + axis[index-1].valid;
        return index == axis.size() ? end : (end + axis[index].origin)/2;
    };
    DetectorBuffers buffers;
    buffers.inputs[0] = std::move(storage.input);
    buffers.maps[0] = std::move(storage.output);
    for (std::size_t j=0; j<rows.size(); ++j) {
        const auto& y = rows[j];
        for (std::size_t i=0; i<columns.size(); ++i) {
            const auto& x = columns[i];
            Tile tile{{x.origin,y.origin,x.valid,y.valid},1,divisor,x.padded,y.padded};
            bool covered = false;
            (void)read_tiles(
                page,*tiny_detector_,tiny_pace_,buffers,std::span(&tile,1),
                [&](std::span<const DetectPostJob> maps) {
                    if (maps.size() != 1 || maps[0].map_offset || !maps[0].prob_map)
                        throw std::logic_error("Unexpected AMD detector map.");
                    covered = scanner_.observe(scan,*maps[0].prob_map,maps[0].map_w,maps[0].map_h,
                        {x.origin,y.origin,x.origin+x.valid,y.origin+y.valid},
                        {split(columns,i),split(rows,j),split(columns,i+1),split(rows,j+1)});
                });
            if (!covered) return Route::disagreement;
        }
    }
    throw_if_cancelled(page.cancelled);
    const auto post = std::chrono::steady_clock::now();
    const bool accepted = scanner_.finish(scan);
    timing.det_post_ms += elapsed_ms(post);
    if (!accepted) return Route::disagreement;
    page.result.detector_tiles = static_cast<int>(scan.tiles);
    for (std::size_t i=0; i<lines.size(); ++i) {
        const auto& b = lines[i];
        prototype::Candidate candidate{};
        auto& q = candidate.quad;
        const float xy[]{b.left,b.top,b.right,b.top,b.right,b.bottom,b.left,b.bottom};
        std::ranges::copy(xy,q.xy);
        q.score = std::bit_cast<float>(scan.evidence[i+1].peak);
        q.validWidth = static_cast<int>(std::ceil(48.f*(b.right-b.left)/(b.bottom-b.top)));
        page.candidates.push_back(candidate);
    }
    page.reusable.input = std::move(buffers.inputs[0]);
    page.reusable.probs = std::move(buffers.maps[0]);
    page.reusable.scratch.packed = std::move(scan.records);
    return Route::accepted;
}

// HIP runs any tensor size. Read only the part of each tile with content,
// with a margin, and drop a tile without any. A tile itself keeps its place
// and size for merging, seams and the judgement of a trial.
int OcrPipeline::trim_tiles(Page& page, std::deque<Tile>& tiles,
                            const std::vector<amd::layout::Bounds>* content) const {
    const auto start = std::chrono::steady_clock::now();
    using amd::layout::Bounds;
    // The part of a tile with content, in source pixels. The bilinear filter
    // reaches one pixel further.
    const auto find = [&](const Tile& t) {
        const auto low = [&](int v) { return std::max(0,v*t.divisor/t.scale-1); };
        const auto high = [&](int v, int most) { return std::min(most,(v*t.divisor+t.scale-1)/t.scale+1); };
        const Bounds b{low(t.roi.x),low(t.roi.y),high(t.roi.x+t.roi.width,page.width),
                       high(t.roi.y+t.roi.height,page.height)};
        if (!content) return b;
        Bounds c{b.right,b.bottom,b.left,b.top};
        for (const auto& r : *content) {
            if (r.left >= b.right || r.top >= b.bottom || r.right <= b.left || r.bottom <= b.top) continue;
            c = {std::min(c.left,std::max(r.left,b.left)),std::min(c.top,std::max(r.top,b.top)),
                 std::max(c.right,std::min(r.right,b.right)),std::max(c.bottom,std::min(r.bottom,b.bottom))};
        }
        return c;
    };
    std::size_t kept = 0;
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        auto& t = tiles[i];
        const auto c = find(t);
        if (c.right <= c.left) {
            // Keep at least one evaluation.
            if (kept || i+1 < tiles.size()) continue;
            t.window = Rect{0,0,std::min(64,t.out_w),std::min(64,t.out_h)};
        } else {
            const auto full_x = amd::layout::whole(t.roi.width,t.out_w), full_y = amd::layout::whole(t.roi.height,t.out_h);
            auto x = amd::layout::trim(t.roi.x,t.roi.width,t.out_w,c.left,c.right,t.scale,t.divisor);
            auto y = amd::layout::trim(t.roi.y,t.roi.height,t.out_h,c.top,c.bottom,t.scale,t.divisor);
            if (!amd::layout::worthwhile(x,y,full_x,full_y)) { x = full_x; y = full_y; }
            t.window = Rect{x.start,y.start,x.padded,y.padded};
        }
        if (kept != i) tiles[kept] = std::move(tiles[i]);
        ++kept;
    }
    const auto blank = static_cast<int>(tiles.size()-kept);
    tiles.erase(tiles.begin()+static_cast<std::ptrdiff_t>(kept),tiles.end());
    page.result.timing.det_pre_ms += elapsed_ms(start);
    return blank;
}
#endif

// Where the Tiny detector sees text, in source pixels. Empty when it cannot
// tell: the caller then reads the page at double scale.
std::vector<prototype::gpu::Region> OcrPipeline::propose(Page& page, DetectorBuffers& buffers, int divisor) const {
    constexpr float threshold = 0.1f;
    constexpr int capacity = 8192;
    std::deque<Tile> grid;
    const prototype::gpu::DetectorRegion view{{}, 1, divisor};
    for (const auto& tile : tile_screen({view.extent(page.width), view.extent(page.height)}, 1)) {
        grid.push_back({{tile.valid.x, tile.valid.y, tile.valid.width, tile.valid.height},
                        1, divisor, tile.scaled.width, tile.scaled.height});
    }
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    (void)trim_tiles(page, grid, page.marks && divisor == 1 ? &page.marks->edges : nullptr);
#endif
    std::vector<Tile> tiles(std::make_move_iterator(grid.begin()), std::make_move_iterator(grid.end()));
    std::vector<prototype::gpu::Region> found;
    for (std::size_t first = 0; first < tiles.size();) {
        bool usable = true;
        first += read_tiles(page, *tiny_detector_, tiny_pace_, buffers, std::span(tiles).subspan(first),
            [&](std::span<const DetectPostJob> maps) {
                std::vector<DetectPostJob> jobs(maps.begin(), maps.end());
                for (std::size_t i = 0; i < jobs.size(); ++i) {
                    const auto& tile = tiles[first + i];
                    const auto tensor = tile.tensor();
                    usable = usable && jobs[i].map_w == tensor.width && jobs[i].map_h == tensor.height;
                    jobs[i].source_w = std::min(tile.roi.width - tensor.x, tensor.width);
                    jobs[i].source_h = std::min(tile.roi.height - tensor.y, tensor.height);
                }
                if (!usable) return;
                const auto parts = kernels_.propose_batch(jobs, threshold, capacity, &buffers.scratch);
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    usable = usable && !parts[i].overflow && !parts[i].invalid_probability;
                    const auto& roi = tiles[first + i].roi;
                    const auto tensor = tiles[first + i].tensor();
                    for (const auto& r : parts[i].boxes)
                        found.push_back({roi.x + tensor.x + r.x, roi.y + tensor.y + r.y, r.width, r.height});
                }
            });
        if (!usable || found.size() > capacity) return {};
    }
    if (divisor > 1) for (auto& r : found) {
        const int x = r.x * divisor, y = r.y * divisor;
        r = {x, y, std::min(page.width, x + r.width * divisor) - x, std::min(page.height, y + r.height * divisor) - y};
    }
    // The GPU emits regions in no fixed order.
    std::ranges::sort(found, {}, [](const auto& r) { return std::array{r.y, r.x, r.height, r.width}; });
    return found;
}

// Detects all tiles, reading a tile with too many lines in two halves. New
// tiles are appended. False: labels that Tiny found are missing at this scale,
// so the page needs a larger one.
bool OcrPipeline::read_layout(Page& page, DetectorBuffers& buffers, std::deque<Tile>& tiles,
                              prototype::large_type::NativeTrial* trial) const {
    const Size size{page.width, page.height};
    for (std::size_t first = 0; first < tiles.size();) {
        // Pages that fail the trial nearly always show it in their first tile.
        const std::size_t limit = trial && first == 0 ? 1 : kMaxDetectorBatch;
        std::vector<Tile> batch;
        for (std::size_t i = first; i < tiles.size() && batch.size() < limit; ++i) batch.push_back(std::move(tiles[i]));
        std::vector<DetectPostResult> found;
        const auto count = read_tiles(page, detector_, detector_pace_, buffers, batch,
            [&](std::span<const DetectPostJob> maps) {
                found = kernels_.detect_post_batch(maps, prototype::gpu::detection_capacity, &buffers.scratch);
            });
        for (std::size_t i = 0; i < batch.size(); ++i) tiles[first + i] = std::move(batch[i]);
        page.result.detector_calls += static_cast<int>(count);

        for (std::size_t i = 0; i < count; ++i) {
            auto& tile = tiles[first + i];
            if (found[i].status.invalid_probability != 0) {
                throw std::runtime_error("Detector produced non-finite or out-of-range probabilities.");
            }
            if (found[i].status.eligible <= prototype::gpu::detection_capacity) {
                tile.quads = std::move(found[i].quads);
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
                const auto tensor = tile.tensor();
                for (auto& q : tile.quads)
                    for (int k = 0; k < 8; k += 2) {
                        q.xy[k] += static_cast<float>(tensor.x);
                        q.xy[k + 1] += static_cast<float>(tensor.y);
                    }
#endif
                if (!trial || !tile.patches.empty()) continue;
                const float shrink = static_cast<float>(tile.divisor) / static_cast<float>(tile.scale);
                for (const auto& q : tile.quads) {
                    const auto box = prototype::bounds(q.xy.data());
                    const auto x = static_cast<float>(tile.roi.x), y = static_cast<float>(tile.roi.y);
                    trial->detected((box.left + x) * shrink, (box.top + y) * shrink,
                                    (box.right + x) * shrink, (box.bottom + y) * shrink);
                }
                if (!trial->holds_after(prototype::large_type::source_box({tile.roi, tile.scale, tile.divisor}), size)) return false;
                continue;
            }
            tile.split = std::array<std::size_t, 2>{tiles.size(), tiles.size() + 1};
            if (!tile.patches.empty()) {
                // Optional patches: read them in two halves, or keep what the page had.
                if (tile.patches.size() < 2) { tile.split.reset(); continue; }
                const auto middle = tile.patches.begin() + static_cast<std::ptrdiff_t>(tile.patches.size() / 2);
                Tile left = tile, right = tile;
                left.split.reset(); right.split.reset();
                left.patches.assign(tile.patches.begin(), middle);
                right.patches.assign(middle, tile.patches.end());
                tiles.push_back(std::move(left));
                tiles.push_back(std::move(right));
                continue;
            }
            // Capacity overflow recovery matching Windows pipeline_detect.cpp.
            if (tile.depth >= 6 || (tile.roi.width <= 96 && tile.roi.height <= 96)) {
                throw std::length_error("Text density exceeds safe capacity; coverage is incomplete.");
            }
            const bool horizontal = tile.roi.width >= tile.roi.height;
            const int extent = horizontal ? tile.roi.width : tile.roi.height;
            const int half = (extent + 48 + 1) / 2;
            auto left = tile.roi;
            auto right = tile.roi;
            if (horizontal) {
                left.width = right.width = half;
                right.x += extent - half;
            } else {
                left.height = right.height = half;
                right.y += extent - half;
            }
            for (const auto& part : {left, right}) {
#if defined(OKUREAD_USE_D3D12) && !defined(OKUREAD_USE_AMD)
                const int pw = tile.out_w, ph = tile.out_h; // the graph is ready
#else
                const int pw = std::max(32, ((part.width + 31) / 32) * 32);
                const int ph = std::max(32, ((part.height + 31) / 32) * 32);
#endif
                tiles.push_back({part, tile.scale, tile.divisor, pw, ph, tile.depth + 1});
            }
        }
        first += count;
    }
    return !trial || trial->holds();
}

void OcrPipeline::detect(Page& page) const {
    namespace large_type = prototype::large_type;
    const Size size{page.width, page.height};
    DetectorBuffers buffers;
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    // Without Tiny, only an empty margin is sure to have no text.
    const std::vector<amd::layout::Bounds>* content = page.marks ? &page.marks->edges : nullptr;
#endif
    TileGrid regular{tile_axis(size.width * page.scale), tile_axis(size.height * page.scale), {}};
    // Most pages read as well at their own scale, with a quarter of the
    // pixels. Tiny shows where to expect text, so a page where that does not
    // hold is noticed and read at double scale instead. Same policy as with
    // TensorRT (pipeline_detect.cpp).
    std::vector<prototype::gpu::Region> components;
    std::optional<large_type::NativeGrid> native;
    if (tiny_detector_ && page.scale == 2 && regular.columns.size() * regular.rows.size() >= 4) {
        regular = double_scale(size);
#ifdef OKUREAD_USE_D3D12
        // The smaller image can have the larger tile if it uses fewer
        // rows or columns. Reserve space for either native layout without
        // changing the model's input or running another detection.
#ifdef OKUREAD_BENCH_WINML_CGC
        std::future<void> prepared;
#endif
        if (InferenceEngine::batch_size(kRecognizerRows, false, ctx_.batch_budget(budget_mib_)) == kRecognizerRows) {
            for (const bool shrunk : {false, true}) {
                const large_type::NativeGrid layout{.shrunk = shrunk};
                const prototype::gpu::DetectorRegion grid{{}, layout.scale(), layout.divisor()};
                const Size tensor = detector_tensor({grid.extent(size.width), grid.extent(size.height)});
                const auto area = static_cast<std::uint32_t>(tensor.width * tensor.height);
                buffers.scratch.reserve_pixels = std::max(buffers.scratch.reserve_pixels, area);
#ifdef OKUREAD_BENCH_WINML_CGC
                // Reload a known detector in parallel with the Tiny model.
                // The trial below still determines which shape actually runs.
                if (!prepared.valid()) prepared = detector_.prepare_early(1, tensor.height, tensor.width);
#endif
            }
        }
#endif
        components = propose(page, buffers);
#ifdef OKUREAD_BENCH_WINML_CGC
        if (prepared.valid()) prepared.get();
#endif
        native = large_type::trial_grid(components, size);
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        if (page.marks && !components.empty()) {
            // Drawings can be left out too. The scan sees no strokes in very
            // large letters, and Tiny sees those only on a small copy.
            auto& text = page.marks->strokes;
            const auto add = [&](const prototype::gpu::Region& r) { text.push_back({r.x, r.y, r.x + r.width, r.y + r.height}); };
            for (const auto& r : components) add(r);
            for (const auto& r : propose(page, buffers, 4)) if (r.height > 48) add(r);
            content = &text;
        }
        if (!native && page.masks.empty() && page.result.layout != amd::layout::Route::standard &&
            amd::layout::Reading::native_first(components)) native = large_type::NativeGrid{};
#endif
    }

    std::deque<Tile> tiles; // stable references while splits are appended
    std::size_t roots = 0;
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    // HIP runs any tensor size. Give long labels the most room.
    constexpr Size sheet{960, 960};
#endif
    for (;;) {
        tiles.clear();
        std::optional<large_type::NativeTrial> trial;
        auto layout = regular;
        prototype::gpu::DetectorRegion grid{{}, page.scale, 1};
        if (native) {
            grid = {{}, native->scale(), native->divisor()};
            const Size scaled{grid.extent(size.width), grid.extent(size.height)};
            auto [columns, rows] = large_type::native_tiles(large_type::detector_boxes(components, grid), scaled);
            layout = {std::move(columns), std::move(rows), detector_tensor(scaled)};
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
            trial.emplace(components, size, sheet);
#else
            trial.emplace(components);
#endif
        }
        for (const auto& y : layout.rows)
            for (const auto& x : layout.columns)
                tiles.push_back({{x.origin, y.origin, x.valid, y.valid}, grid.scale, grid.divisor,
                                 std::max(layout.tensor.width, x.padded),
                                 std::max(layout.tensor.height, y.padded)});
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        page.result.uniform_tiles_skipped += trim_tiles(page,tiles,content);
#else
        const Size sheet{tiles.front().out_w, tiles.front().out_h};
#endif
        roots = tiles.size();
        page.result.detector_tiles = static_cast<int>(roots);
        if (read_layout(page, buffers, tiles, trial ? &*trial : nullptr)) {
            if (!trial) break;
            // Read the few labels without a detection once more, close up.
            std::deque<Tile> sheets;
            for (auto& patches : large_type::recheck_sheets(trial->missing(), size, sheet.width, sheet.height))
                sheets.push_back({{0, 0, sheet.width, sheet.height}, 2, 1, sheet.width, sheet.height, 0,
                                  std::move(patches)});
            if (sheets.empty()) break;
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
            for (auto& tile : sheets) {
                Rect used{};
                for (const auto& patch : tile.patches) {
                    used.width = std::max(used.width, patch.sheet.x + patch.sheet.width);
                    used.height = std::max(used.height, patch.sheet.y + patch.sheet.height);
                }
                tile.window = used;
            }
#endif
            (void)read_layout(page, buffers, sheets, nullptr);
            for (auto& tile : sheets) {
                tile.split.reset(); // the halves follow in this list
                tiles.push_back(std::move(tile));
            }
            break;
        }
        // Large type can still hold at the page's own scale.
        native = native->shrunk ? large_type::trial_grid(components, size, false) : std::nullopt;
    }

    // Merging depends on order: visit tiles in layout order with each split
    // tile replaced by its parts, exactly as one-at-a-time detection would.
    prototype::Index merge_index;
    std::deque<std::size_t> pending(roots);
    std::iota(pending.begin(), pending.end(), std::size_t{0});
    for (std::size_t i = roots; i < tiles.size(); ++i)
        if (!tiles[i].patches.empty()) pending.push_back(i);
    while (!pending.empty()) {
        const auto& tile = tiles[pending.front()];
        pending.pop_front();
        if (tile.split) {
            pending.insert(pending.begin(), tile.split->begin(), tile.split->end());
            continue;
        }
        const float qs = static_cast<float>(tile.scale) / static_cast<float>(tile.divisor);
        for (const auto& device_quad : tile.quads) {
            prototype::gpu::Quad q = to_shared_quad(device_quad);
            prototype::TileObservationProvenance prov;
            float dx = static_cast<float>(tile.roi.x), dy = static_cast<float>(tile.roi.y);
            if (tile.patches.empty()) {
                prov = prototype::tile_edge_provenance(q, tile.roi, page.width, page.height, tile.scale, tile.divisor);
                if (!prov.in_valid_roi) continue;
            } else {
                // A patch owns only what is centred on its own label.
                const auto box = prototype::bounds(q.xy);
                const float cx = (box.left + box.right) / 2, cy = (box.top + box.bottom) / 2;
                const auto within = [](const prototype::gpu::Region& r, float x, float y) {
                    return x >= static_cast<float>(r.x) && y >= static_cast<float>(r.y) &&
                           x < static_cast<float>(r.x + r.width) && y < static_cast<float>(r.y + r.height);
                };
                const auto patch = std::ranges::find_if(tile.patches, [&](const auto& p) {
                    return within(p.sheet, cx, cy) &&
                           within(p.core, (cx - static_cast<float>(p.sheet.x)) / qs + static_cast<float>(p.source.x),
                                  (cy - static_cast<float>(p.sheet.y)) / qs + static_cast<float>(p.source.y));
                });
                if (patch == tile.patches.end()) continue;
                dx = qs * static_cast<float>(patch->source.x) - static_cast<float>(patch->sheet.x);
                dy = qs * static_cast<float>(patch->source.y) - static_cast<float>(patch->sheet.y);
            }
            for (int k = 0; k < 4; ++k) {
                q.xy[2 * k]     = std::clamp((q.xy[2 * k] + dx) / qs, 0.0f, static_cast<float>(page.width));
                q.xy[2 * k + 1] = std::clamp((q.xy[2 * k + 1] + dy) / qs, 0.0f, static_cast<float>(page.height));
            }
            const float qw = prototype::width(q);
            const float qh = prototype::height(q);
            if (qw < 2.0f || qh < 2.0f) continue;
            q.validWidth = std::max(1, static_cast<int>(std::ceil(48.0f * qw / std::max(qh, 1.0f))));
            if (quad_overlaps_privacy(q, page.masks)) continue;

            prototype::Candidate cand{};
            cand.quad = q;
            cand.edge = prov.edge;
            cand.clipped = prov.clipped;
            cand.cut = prov.cut;
            cand.tile_ends = prov.tile_ends;
            prototype::collect(page.candidates, merge_index, cand, /*join_seam_pieces=*/true);
        }
    }
#ifdef OKUREAD_USE_D3D12
    // All detector readbacks are complete. The recognizer overwrites
    // these allocations, and frees them before the next page. Keep the
    // smaller one-row path from holding a large component array.
    if (!page.candidates.empty() &&
        InferenceEngine::batch_size(kRecognizerRows, false, ctx_.batch_budget(budget_mib_)) == kRecognizerRows) {
        page.reusable.input = std::move(buffers.inputs[0]);
#ifdef OKUREAD_USE_AMD
        page.reusable.probs = std::move(buffers.maps[0]);
#else
        page.reusable.probs = std::move(buffers.scratch.components);
#endif
        if (!buffers.scratch.quads.empty())
            page.reusable.scratch.packed = std::move(buffers.scratch.quads[0]);
    }
#endif
}

#ifdef OKUREAD_USE_D3D12
OcrPipeline::RecognizedRows OcrPipeline::read_recognition_group(
    Page& page, InferenceEngine& model, Pacer& pace, const QuadBuffer& quads,
    RecognitionBuffers& buffers, std::size_t begin, std::size_t remaining, int width) const {
#ifdef OKUREAD_USE_AMD
    const int steps = static_cast<int>(amd::padding::readout_width(static_cast<unsigned>(width)) / 8);
#else
    const int steps = width / 8;
#endif
    const int classes = static_cast<int>(dictionary_.size());
#ifndef OKUREAD_USE_AMD
    const auto stride = static_cast<std::size_t>(steps) * classes;
#endif

    // A slow or unmeasured device gets one call. Otherwise keep the same
    // four-row graph and reuse its tensors in queue order. A partial last
    // call still costs a full batch when estimating the time to the fence.
    int batch = InferenceEngine::batch_size(kRecognizerRows, false, ctx_.batch_budget(budget_mib_));
    if (pace.known() && !pace.allows(static_cast<double>(batch) * width)) batch = 1;
    int calls = 1;
    while (batch == kRecognizerRows && calls < kMaxCallsPerReadback &&
           static_cast<std::size_t>(calls * batch) < remaining &&
           pace.allows(static_cast<double>((calls + 1) * batch) * width)) {
        ++calls;
    }
    const auto count = std::min(static_cast<std::size_t>(calls * batch), remaining);
    throw_if_cancelled(page.cancelled);
#ifdef OKUREAD_USE_AMD
    // HIP uses runtime shapes, so a partial group needs no dummy rows.
    batch = std::min(batch, static_cast<int>(count));
#endif
    model.prepare(batch, 48, width);
    throw_if_cancelled(page.cancelled);

    auto& timing = page.result.timing;
    const auto before_buffers = std::chrono::steady_clock::now();
    ensure(ctx_, buffers.input, static_cast<std::size_t>(batch) * 3 * 48 * width * sizeof(float));
#ifdef OKUREAD_USE_AMD
    const auto score_count = count * static_cast<std::size_t>(steps);
    ensure(ctx_, buffers.probs, score_count * sizeof(amd::ClassScore));
    InferenceBatch pending;
#else
    ensure(ctx_, buffers.probs, static_cast<std::size_t>(batch) * stride * sizeof(float));
    ArgmaxReadback group(buffers.scratch, static_cast<int>(count), steps, classes);
    auto& pending = group.pending;
#endif
    timing.rec_pre_ms += elapsed_ms(before_buffers);
    ArgmaxResult scores;
    const auto start = std::chrono::steady_clock::now();
    for (int first = 0; first < static_cast<int>(count); first += batch) {
        const int active = std::min(batch, static_cast<int>(count) - first);
        throw_if_cancelled(page.cancelled);
        const auto t_pre = std::chrono::steady_clock::now();
        kernels_.rectify_batch(page.pixels, page.width, page.height, page.privacy, quads,
                               static_cast<int>(begin) + first, active, width,
                               page.normalize_labels, buffers.input, &pending);
        timing.rec_pre_ms += elapsed_ms(t_pre);

        throw_if_cancelled(page.cancelled);
        const auto t_inf = std::chrono::steady_clock::now();
#ifdef OKUREAD_USE_AMD
        model.run(buffers.input.handle(), buffers.probs.handle(), active, 48, width,
                  static_cast<std::size_t>(first) * steps * sizeof(amd::ClassScore));
#else
        model.run(buffers.input.handle(), buffers.probs.handle(), batch, 48, width);
#endif
        if (&model == small_recognizer_.get()) page.result.small_rows += active;
        timing.rec_infer_ms += elapsed_ms(t_inf);
        page.result.recognizer_calls += active;
        ++page.result.recognizer_batches;

        throw_if_cancelled(page.cancelled);
        const auto t_post = std::chrono::steady_clock::now();
#ifdef OKUREAD_USE_AMD
        if (first + active == static_cast<int>(count)) {
            // HIP already reduced all classes on the GPU. Read only the
            // winning class, its posterior and the space posterior.
            std::vector<amd::ClassScore> rows(score_count);
            const auto bytes = rows.size() * sizeof(amd::ClassScore);
            const auto& target = buffers.scratch.packed;
            if (page.simple_layout() && target.valid() && target.size() >= bytes) {
                // The scan has finished. Reuse its mapped allocation for
                // compact class records until this page is destroyed.
                ctx_.copy_buffer(buffers.probs.handle(), target.handle(), bytes);
                target.download(rows.data(), bytes);
            } else buffers.probs.download(rows.data(), bytes);
            pending.readback_complete();
            scores.ids.reserve(score_count);
            scores.scores.reserve(score_count);
            scores.space_scores.reserve(score_count);
            for (const auto& s : rows) {
                if (s.id >= static_cast<unsigned>(classes) ||
                    !(s.probability >= 0.f && s.probability <= 1.00001f && s.space >= 0.f && s.space <= 1.00001f))
                    throw std::runtime_error("AMD OCR produced invalid class scores.");
                scores.ids.push_back(static_cast<int>(s.id));
                scores.scores.push_back(s.probability);
                scores.space_scores.push_back(s.space);
            }
        }
#else
        scores = kernels_.append_argmax(group, buffers.probs, active, stride);
#endif
        timing.rec_post_ms += elapsed_ms(t_post);
    }
#ifdef OKUREAD_USE_AMD
    pace.observe(model, static_cast<double>(count) * width, elapsed_ms(start));
#else
    pace.observe(model, static_cast<double>(calls * batch) * width, elapsed_ms(start));
#endif
    return {count, steps, classes, std::move(scores)};
}
#endif

void OcrPipeline::recognize(Page& page) const {
    auto& timing = page.result.timing;
    const auto ordered = order_candidates_into_lines(page.candidates);
    // Keep per-line axis basis for sorting words along their own baseline.
    std::vector<OrderedCandidate> line_meta = ordered;
    page.lines.clear();
    for (const auto& line : ordered) page.lines.push_back(line.candidate.quad);

    std::vector<prototype::Word> raw_words;
    prototype::Index word_index;

    // One label and, after read_crops, its decoded tokens.
    struct Crop {
        prototype::gpu::Quad quad; // gives every word its place on screen
        prototype::gpu::Quad view; // what the recognizer sees, often a little tighter
        bool repeat{};             // an earlier crop, read in another direction
        int steps{};               // recognizer steps that belong to this label
        float weakest_blank{1.0f};
        std::vector<prototype::gpu::Token> tokens;
        bool unsure_space{};       // a dropped space scored well
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        bool confirmed{};
#endif
    };
    std::vector<Crop> crops;
    const auto add_crop = [&](const prototype::gpu::Quad& quad, bool repeat = false) {
        crops.push_back({quad, quad, repeat, 0, 1.0f, {}});
        return crops.size() - 1;
    };

#ifdef OKUREAD_USE_D3D12
    RecognitionBuffers recognition = std::move(page.reusable);
#else
    Buffer input_buf, probs_buf;
    ArgmaxScratch argmax_scratch;
#endif
    const WordSpaces word_spaces{dictionary_, character_kind};
    // One input row: a single label or several with gaps between them.
    struct Row {
        std::size_t first{}, count{}; // records of its labels
        int width{};
    };
    // Reads the planned rows and stores the tokens of every label in them.
    // Call slots index into order, and order into crops.
    const auto read_rows = [&](InferenceEngine& model, Pacer& pace, std::span<const std::size_t> order,
                               std::span<const prototype::RecognizerCall> calls) {
        std::vector<Row> rows;
        for (const auto& call : calls) {
            for (int r = 0; r < call.layout.rows; ++r) {
                const int first = call.layout.rowFirst[r], last = call.layout.rowFirst[r + 1];
                const auto& end = call.layout.slot[last - 1];
                rows.push_back({call.first + static_cast<std::size_t>(first), static_cast<std::size_t>(last - first),
                                row_width(end.offset + end.width)});
            }
        }
        if (rows.empty()) return;
#ifdef OKUREAD_USE_AMD
        // Start with the widest tensors, allowing narrower groups to reuse
        // the same shared allocations without a new D3D12 import.
        std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.width > b.width; });
        const int batch = InferenceEngine::batch_size(kRecognizerRows, false, ctx_.batch_budget(budget_mib_));
        if (!pace.known() || pace.allows(static_cast<double>(batch) * rows.front().width))
            amd::group_widths(rows, static_cast<std::size_t>(batch), &model == &recognizer_ ? 128u : 384u);
#else
        std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.width < b.width; });
#endif
        std::vector<DetectQuad> device_quads;
        std::vector<std::size_t> sources;
        for (const auto& call : calls) {
            for (int s = 0; s < call.layout.slots; ++s) {
                const auto& slot = call.layout.slot[s];
                sources.push_back(order[static_cast<std::size_t>(slot.crop)]);
                device_quads.push_back(to_device_quad(crops[sources.back()].view));
                device_quads.back().column = slot.offset;
            }
        }
        for (std::size_t r = 0; r < rows.size(); ++r) {
            device_quads[r].row_first = static_cast<int>(rows[r].first);
            device_quads[r].row_slots = static_cast<int>(rows[r].count);
        }
        throw_if_cancelled(page.cancelled);
        const auto t_quads = std::chrono::steady_clock::now();
        const QuadBuffer quads = kernels_.upload_quads(device_quads);
        timing.rec_pre_ms += elapsed_ms(t_quads);

        for (std::size_t begin = 0; begin < rows.size();) {
#ifdef OKUREAD_USE_D3D12
            const int row_w = rows[begin].width;
            std::size_t remaining = rows.size() - begin;
#ifdef OKUREAD_USE_AMD
            // Only the neutral tail is compressed. Keep rows of the same
            // input width together so a batch cannot shorten any label.
            remaining = 1;
            while (remaining < kRecognizerRows * kMaxCallsPerReadback && begin + remaining < rows.size() &&
                   rows[begin+remaining].width == row_w) ++remaining;
#endif
            const auto [count, steps, classes, best] =
                read_recognition_group(page, model, pace, quads, recognition, begin, remaining, row_w);
            const auto t_post = std::chrono::steady_clock::now();
#else
            const int row_w = rows[begin].width;
            const std::uint64_t probability_bytes =
                static_cast<std::uint64_t>(row_w / 8) * dictionary_.size() * sizeof(float);
            const std::size_t limit = std::clamp<std::size_t>(
                static_cast<std::size_t>(std::min(kMaxProbabilityBytes, max_buffer_range_) / probability_bytes),
                1, kMaxRecognizerBatch);
            std::size_t count = 1;
            while (count < limit && begin + count < rows.size() && rows[begin + count].width == row_w &&
                   pace.allows(static_cast<double>(count + 1) * row_w)) {
                ++count;
            }
            int batch_rows = static_cast<int>(count);
#ifdef OKUREAD_USE_CPU
            batch_rows = Engine::batch_size(batch_rows, false, 0);
            count = static_cast<std::size_t>(batch_rows);
#endif

            throw_if_cancelled(page.cancelled);
#ifdef OKUREAD_BATCHED_INFERENCE
            model.prepare(batch_rows, 48, row_w);
            throw_if_cancelled(page.cancelled);
#endif
            const auto t_pre = std::chrono::steady_clock::now();
            const std::size_t row_elems = static_cast<std::size_t>(3) * 48 * static_cast<std::size_t>(row_w);
            const std::size_t row_bytes = row_elems * sizeof(float); // 576 * row_w: slot-aligned
            ensure(ctx_, input_buf, static_cast<std::size_t>(batch_rows) * row_bytes);
            InferenceBatch batch;
            kernels_.rectify_batch(page.pixels, page.width, page.height, page.privacy, quads,
                                   static_cast<int>(begin), static_cast<int>(count), row_w,
                                   page.normalize_labels, input_buf, &batch);
            timing.rec_pre_ms += elapsed_ms(t_pre);

            throw_if_cancelled(page.cancelled);
            const auto t_inf = std::chrono::steady_clock::now();
#ifdef OKUREAD_BATCHED_INFERENCE
            constexpr bool logits = false;
            const int steps = row_w / 8;
            const int classes = static_cast<int>(dictionary_.size());
            const auto slot_bytes = static_cast<std::size_t>(steps) * classes * sizeof(float);
            ensure(ctx_, probs_buf, static_cast<std::size_t>(batch_rows) * slot_bytes);
            model.run(input_buf.handle(), probs_buf.handle(), batch_rows, 48, row_w);
#else
            const bool logits = model.returns_logits();
            int steps = 0, classes = 0;
            std::size_t slot_bytes = 0;
            const GpuOutputSink sink = [&](std::size_t i, int h, int w) -> GpuTensor {
                if (i == 0) {
                    if (w != static_cast<int>(dictionary_.size())) {
                        throw std::runtime_error("Recognizer output class count does not match verified dictionary.");
                    }
                    steps = h;
                    classes = w;
                    slot_bytes = align_slot(static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * sizeof(float));
                    if (count * slot_bytes > max_buffer_range_) {
                        throw std::runtime_error("Recognizer output exceeds this GPU's storage buffer limit.");
                    }
                    ensure(ctx_, probs_buf, count * slot_bytes);
                } else if (h != steps || w != classes) {
                    throw std::runtime_error("Recognizer output shape changed within a batch.");
                }
                return {handle_bits(probs_buf), i * slot_bytes, slot_bytes};
            };
            if (runtime_) {
                std::vector<GpuInput> graphs;
                graphs.reserve(count);
                for (std::size_t i = 0; i < count; ++i) {
                    graphs.push_back({{handle_bits(input_buf), i * row_bytes, row_bytes}, 48, row_w});
                }
                model.run_recognizer_gpu(graphs, sink);
            } else {
                std::vector<float> host(count * row_elems);
                input_buf.download(host.data(), host.size() * sizeof(float));
                for (std::size_t i = 0; i < count; ++i) {
                    const RecognizerOutput out =
                        model.run_recognizer(std::span<const float>(host).subspan(i * row_elems, row_elems), row_w);
                    const GpuTensor slot = sink(i, out.steps, out.classes);
                    probs_buf.upload(out.probs.data(), out.probs.size() * sizeof(float), slot.offset);
                }
            }
            if (steps != row_w / 8) throw std::runtime_error("Recognizer output has an unexpected step count.");
#endif
            const double inference_ms = elapsed_ms(t_inf);
            timing.rec_infer_ms += inference_ms;
            page.result.recognizer_calls += static_cast<int>(count);
            if (&model == small_recognizer_.get()) page.result.small_rows += static_cast<int>(count);
            ++page.result.recognizer_batches;

            throw_if_cancelled(page.cancelled);
            const auto t_post = std::chrono::steady_clock::now();
            const ArgmaxResult best = kernels_.decode_argmax(probs_buf, static_cast<int>(count), steps, classes,
                                                             slot_bytes / sizeof(float), &argmax_scratch, logits);
            batch.readback_complete();
            pace.observe(model, static_cast<double>(batch_rows) * row_w, elapsed_ms(t_inf));
#endif
            for (std::size_t i = 0; i < count; ++i) {
                const auto& row = rows[begin + i];
                for (std::size_t s = row.first; s < row.first + row.count; ++s) {
                    auto& crop = crops[sources[s]];
                    // Columns are multiples of eight, one step each. Decode
                    // just the steps that this label can reach.
                    const int column = device_quads[s].column / 8;
                    crop.steps = std::min(steps - column, prototype::packed_crop_width(crop.view.validWidth) / 8 +
                                                          (crop.view.validWidth % 8 != 0));
                    const auto from = i * static_cast<std::size_t>(steps) + static_cast<std::size_t>(column);
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
                    if (page.simple_layout() && !crop.repeat && crop.view.validWidth < crop.quad.validWidth &&
                        column + crop.steps < steps) {
                        std::optional<int> next;
                        if (s+1 < row.first+row.count) next = device_quads[s+1].column/8-column;
                        const auto available = static_cast<std::size_t>(steps-column);
                        if (amd::layout::Reading::repeated_tail(crop.view,crop.quad.validWidth,next,classes,
                                std::span<const int>(best.ids).subspan(from,available),
                                std::span<const float>(best.scores).subspan(from,available),
                                std::span<const float>(best.space_scores).subspan(from,available)))
                            ++crop.steps;
                    }
#endif
                    const auto length = static_cast<std::size_t>(crop.steps);
                    const auto compact = OcrKernels::compact_tokens(
                        crop.steps, classes,
                        std::span<const int>(best.ids).subspan(from, length),
                        std::span<const float>(best.scores).subspan(from, length),
                        std::span<const float>(best.space_scores).subspan(from, length),
                        crop.steps * 8, crop.steps * 8, /*recover_spaces=*/true);
                    if (!compact.valid) {
                        throw std::runtime_error("OCR recognizer produced non-finite probabilities.");
                    }
                    crop.weakest_blank = compact.weakest_blank;
                    crop.tokens.clear();
                    crop.tokens.reserve(compact.tokens.size());
                    for (const auto& t : compact.tokens) {
                        crop.tokens.push_back({t.id, t.first, t.last, t.confidence});
                    }
                    crop.unsure_space = word_spaces.filter(crop.tokens, std::span<const int>(best.ids).subspan(from, length));
                }
            }
            timing.rec_post_ms += elapsed_ms(t_post);
            begin += count;
        }
    };
    const auto decode = [&](std::size_t index, unsigned line, prototype::WindowCuts* cuts_out) {
        const auto t_post = std::chrono::steady_clock::now();
        const auto& crop = crops[index];
        auto words = prototype::decode_recognition_words(
            crop.quad, crop.tokens, crop.steps, dictionary_, line, cuts_out);
        timing.rec_post_ms += elapsed_ms(t_post);
        return words;
    };
    // Whether the Small model's reading needs a second one by Medium. Same
    // evidence as the TensorRT worker, with a stricter mean confidence: one
    // more row costs little here, and it restores some very small text.
    const auto doubtful = [&](std::size_t index) {
        const auto& crop = crops[index];
        const auto n = static_cast<int>(crop.tokens.size());
        if (crop.repeat && n < 2) return false; // one letter in another direction decides nothing
        if (n == 0) return crop.view.validWidth < prototype::blank_veto_min_width ||
                           crop.weakest_blank < prototype::blank_veto_threshold;
        if (crop.unsure_space) return true;
        prototype::WindowCuts cuts;
        const auto words = decode(index, 0, &cuts);
        float minimum = 1.0f, mean = 0.0f;
        for (const auto& token : crop.tokens) {
            minimum = std::min(minimum, token.confidence);
            mean += token.confidence / static_cast<float>(n);
        }
        return cuts.weak || minimum < 0.5f || mean < 0.97f ||
               static_cast<float>(n) * 48.0f / static_cast<float>(std::max(1, crop.view.validWidth)) < 0.12f ||
               std::any_of(words.begin(), words.end(), [](const prototype::Word& w) {
                   return w.confidence < minimum_reading_confidence; });
    };
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    const auto eligible_reading = [&](std::size_t i) {
        const auto& crop = crops[i];
        if (crop.repeat || !amd::layout::Reading::eligible(crop.view,crop.tokens,crop.steps)) return false;
        prototype::WindowCuts cuts;
        const auto words = decode(i,0,&cuts);
        return !cuts.weak && !words.empty() && std::ranges::all_of(words, [](const prototype::Word& word) {
            return verified_reading(word.confidence,word.needs_verification);
        });
    };
#endif
    // Reads crops[first..]. Normally only text up to 48 pixels goes to
    // Small first. A verified horizontal layout also permits taller labels.
    // A direction trial needs Medium confirmation, so it goes there at once.
    const auto read_crops = [&](std::size_t first, bool trial) {
        std::vector<prototype::gpu::Quad> run;
        for (std::size_t i = first; i < crops.size(); ++i) run.push_back(crops[i].quad);
        const bool squares = small_recognizer_ && prototype::square_label_group(run);
        std::vector<std::size_t> small, medium;
        for (std::size_t i = first; i < crops.size(); ++i) {
            auto& crop = crops[i];
            if (small_recognizer_) {
                if (squares && prototype::square_label(crop.quad)) crop.view = prototype::sample_square_label(crop.quad, false);
                else prototype::sample_short_label(crop.view);
            }
            const bool easy = small_recognizer_ && !trial &&
                              (page.simple_layout() || prototype::small_recognition_crop(crop.quad));
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
            if (easy && page.simple_layout() && !squares && !crop.repeat &&
                prototype::gpu::WholeWindow(crop.view) && !crop.view.ribbon.valid && !crop.view.ribbon.unsupported)
                crop.view.validWidth = amd::layout::sampling_width(
                    crop.view.validWidth, prototype::height(crop.view), run.size());
#endif
            (easy ? small : medium).push_back(i);
        }
#ifdef OKUREAD_USE_D3D12
        // Medium reads this few in one call, so a call to Small first saves
        // nothing.
        if (!squares && small.size() + medium.size() <= std::size_t{kRecognizerRows}) {
            medium.insert(medium.begin(), small.begin(), small.end());
            small.clear();
        }
#endif
        std::vector<int> widths;
        const auto measure = [&](std::span<const std::size_t> order) {
            widths.clear();
            for (const auto i : order) widths.push_back(crops[i].view.validWidth);
        };
        const auto plan = [&](int gap, int row_columns, std::size_t alone) {
            return prototype::plan_recognizer_calls(widths, 0, widths.size(), true, gap, prototype::gpu::recognition_batch,
                                                    prototype::gpu::pack_width, 0, row_columns, alone);
        };
        std::vector<std::pair<std::size_t, char>> glyphs; // lone square labels that Small read with doubt
        const std::size_t direct = medium.size();
        if (!small.empty()) {
            measure(small);
            const bool dense = small.size() >= prototype::dense_run_minimum;
            const auto labels = prototype::label_packing(widths);
            read_rows(*small_recognizer_, small_pace_, small,
                      plan(labels.columns ? labels.gap : prototype::PackPolicy::regular_gap,
                           labels.columns ? labels.columns : prototype::gpu::pack_width,
                           dense || labels.columns || page.simple_layout() ? std::dynamic_extent : 0));
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
            if (page.simple_layout()) {
                // At one token per step CTC may have run out of room.
                // Restore the original geometry for any second reading.
                std::vector<std::size_t> restore;
                for (const auto i : small) {
                    auto& crop = crops[i];
                    if (crop.view.validWidth >= crop.quad.validWidth) continue;
                    if (static_cast<int>(crop.tokens.size()) < crop.steps && !doubtful(i)) continue;
                    crop.view = crop.quad;
                    restore.push_back(i);
                }
                if (!restore.empty()) {
                    measure(restore);
                    read_rows(*small_recognizer_, small_pace_, restore,
                              plan(prototype::PackPolicy::regular_gap, prototype::gpu::pack_width, std::dynamic_extent));
                }
            }
#endif
            for (const auto i : small) {
                if (!doubtful(i)) continue;
                medium.push_back(i);
                if (!squares || !prototype::square_label(crops[i].quad)) continue;
                const auto words = decode(i, 0, nullptr);
                if (words.size() == 1 && words[0].text.size() == 1 && words[0].confidence < minimum_reading_confidence)
                    glyphs.emplace_back(i, words[0].text[0]);
                crops[i].view = prototype::sample_square_label(crops[i].quad, true);
            }
        }
        if (medium.empty()) return;
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        // Numerous doubtful crops usually mean the layout itself is
        // wrong. Re-detect before paying for two full recognition passes.
        if (!trial && page.simple_layout() && medium.size()-direct > amd::layout::Reading::retry_limit(small.size())) {
            page.result.layout = amd::layout::Route::uncertain;
            return;
        }
#endif
        // Narrow second readings share rows. The rest keep a row each: a
        // neighbour can cost a long line a letter.
        const auto shares = [&](std::size_t i) {
            const auto& q = crops[i].view;
            return q.validWidth > 0 && q.validWidth <= 320 && prototype::gpu::WholeWindow(q);
        };
        std::rotate(medium.begin(), medium.begin() + static_cast<std::ptrdiff_t>(direct), medium.end());
        const auto retried = medium.end() - static_cast<std::ptrdiff_t>(direct);
        const auto alone = std::stable_partition(medium.begin(), retried, shares);
        std::stable_sort(medium.begin(), alone, [&](std::size_t a, std::size_t b) {
            return crops[a].view.validWidth < crops[b].view.validWidth; });
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        // Keep eligible Small tokens only until Medium has finished
        // reading that same window. Direct readings have no first vote.
        std::vector<std::pair<std::size_t,std::vector<prototype::gpu::Token>>> first_readings;
        if (!trial && page.simple_layout() && !squares) {
            for (auto it=medium.begin(); it!=retried; ++it)
                if (eligible_reading(*it)) first_readings.emplace_back(*it,std::move(crops[*it].tokens));
        }
#endif
        measure(medium);
        read_rows(recognizer_, recognizer_pace_, medium,
                  plan(48, prototype::gpu::pack_width, static_cast<std::size_t>(alone - medium.begin())));
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
        for (const auto& [i, tokens] : first_readings) {
            auto& crop = crops[i];
            crop.confirmed = amd::layout::Reading::same_labels(tokens,crop.tokens) && eligible_reading(i);
        }
#endif
        for (const auto& [i, glyph] : glyphs) {
            if (prototype::conflicting_glyph(glyph, decode(i, 0, nullptr))) crops[i].tokens.clear();
        }
    };

    // Read every window and its other possible directions together. Only the
    // trials below need the first words.
    std::vector<std::size_t> lines;  // index into ordered, per window
    std::vector<std::size_t> turned; // window, per repeated crop
    std::vector<prototype::gpu::Quad> frames; // reading direction of each window
    for (std::size_t oi = 0; oi < ordered.size(); ++oi) {
        for (const auto& quad : prototype::windows(ordered[oi].candidate.quad)) {
            lines.push_back(oi);
            // A lone upright letter shares its box shape with a turned label.
            frames.push_back(prototype::lone_glyph_frame(quad).value_or(quad));
            add_crop(frames.back());
        }
    }
    const std::size_t windows = lines.size();
    for (std::size_t oi = 0, i = 0; oi < ordered.size(); ++oi) {
        for (const auto& quad : prototype::windows(ordered[oi].candidate.quad)) {
            const auto also_read = [&](const prototype::gpu::Quad& frame) {
                turned.push_back(i);
                add_crop(frame, true);
            };
            if (prototype::lone_glyph_frame(quad)) also_read(quad);
            if (const auto opposite = prototype::opposite_vertical(quad)) also_read(*opposite);
            ++i;
        }
    }
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    const bool checking_layout = page.simple_layout();
#endif
    read_crops(0, false);
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    if (checking_layout && !page.simple_layout()) return;
    if (page.simple_layout()) {
        // Medium has already retried low-confidence Small readings. A
        // second failure can indicate a bad crop, including a merged line.
        amd::layout::InitialCase initials{dictionary_};
        for (std::size_t i=0; i<windows; ++i) {
            if (crops[i].tokens.empty() || (!crops[i].confirmed && doubtful(i))) {
                page.result.layout = amd::layout::Route::uncertain;
                return;
            }
            initials.observe(crops[i].tokens);
        }
        // A shared row can bias a label's first letter. Only accept a
        // replacement from Medium with all other symbols confirmed.
        const auto recheck = [&](bool leading) {
            const auto original = crops.size();
            std::vector<std::size_t> order, sources;
            std::vector<int> widths;
            for (std::size_t i=0; i<windows && order.size()<initials.limit; ++i) {
                const auto quad = crops[i].quad;
                const auto view = leading ? initials.leading(crops[i].tokens,quad,page.height)
                                          : initials.sample(crops[i].tokens,quad,page.height);
                if (!view) continue;
                sources.push_back(i);
                if (leading) {
                    order.push_back(add_crop(quad));
                    widths.push_back(quad.validWidth);
                }
                order.push_back(add_crop(quad));
                crops.back().view = *view;
                widths.push_back(view->validWidth);
            }
            if (order.empty()) return;
            const auto plan = prototype::plan_recognizer_calls(widths,0,widths.size(),true,48,
                prototype::gpu::recognition_batch,prototype::gpu::pack_width,0,prototype::gpu::pack_width,0);
            read_rows(recognizer_,recognizer_pace_,order,plan);
            for (std::size_t j=0; j<sources.size(); ++j) {
                auto& first = crops[sources[j]];
                if (leading) {
                    const auto full = order[2*j], tight = order[2*j+1];
                    if (!initials.consensus({first.tokens,first.view.validWidth},
                                            {crops[full].tokens,crops[full].view.validWidth},
                                            {crops[tight].tokens,crops[tight].view.validWidth},
                                            same_letter,alphanumeric_initial)) continue;
                    const auto trusted = !doubtful(full) ? full : tight;
                    if (trusted==full || !doubtful(tight)) first = std::move(crops[trusted]);
                } else {
                    auto& retry = crops[order[j]];
                    if (initials.confirms(first.tokens,retry.tokens) && !doubtful(order[j])) first = std::move(retry);
                }
            }
            crops.resize(original);
        };
        if (initials.distinct) recheck(false);
        if (turned.empty()) recheck(true);
    }
#endif

    std::vector<std::vector<prototype::Word>> readings(windows);
    std::vector<prototype::WindowCuts> cuts(windows);
    std::vector<char> redirected(windows); // read better in another direction
    const auto adopt = [&](std::size_t i, const prototype::gpu::Quad& quad) {
        frames[i] = quad;
        const float w = std::max(1.0f, prototype::width(quad));
        auto& line = line_meta[lines[i]];
        line.ox = quad.xy[0];
        line.oy = quad.xy[1];
        line.ux = (quad.xy[2] - quad.xy[0]) / w;
        line.uy = (quad.xy[3] - quad.xy[1]) / w;
        page.lines[lines[i]] = quad;
    };
    for (std::size_t i = 0; i < windows; ++i) readings[i] = decode(i, ordered[lines[i]].line, &cuts[i]);
    for (const auto i : turned) adopt(i, frames[i]);
    prototype::RecognitionTrials::Hints column_hints;
    for (std::size_t k = 0; k < turned.size(); ++k) {
        const std::size_t i = turned[k];
        const auto& frame = crops[windows + k].quad;
        auto words = decode(windows + k, ordered[lines[i]].line, nullptr);
        // Even a reading that is too weak to use can break a tie between two
        // strong samples of a column of upright letters.
        if (prototype::stack_frame(frames[i])) {
            const auto& top_down = frame.xy[3] > frame.xy[1] ? words : readings[i];
            if (auto hint = prototype::stack_hint(top_down); hint.size() >= prototype::trial_policy::minimum_cells)
                column_hints.emplace(i, std::move(hint));
        }
        const bool upright = orientation::near_horizontal_right(frames[i].xy);
        if (!(upright ? prototype::prefer_turned(readings[i], words) : prototype::prefer_opposite_vertical(readings[i], words))) continue;
        readings[i] = std::move(words);
        adopt(i, frame);
        redirected[i] = 1;
    }

    // Letter-spaced capitals, stacked columns, upside-down lines and long
    // captions can get one more reading, on the same evidence as with TensorRT.
    auto trials = prototype::RecognitionTrials::prepare(frames, readings, column_hints, frames.size() + 256,
        [&](std::size_t i) {
            const auto& candidate = ordered[lines[i]].candidate;
            return !candidate.clipped && candidate.cut == 0;
        });
    if (!trials.samples().empty()) {
        const std::size_t extra = crops.size();
        for (const auto& sample : trials.samples()) add_crop(sample.frame);
        read_crops(extra, true);
        for (std::size_t k = 0; k < trials.samples().size(); ++k)
            trials.record(k, decode(extra + k, ordered[lines[trials.samples()[k].source]].line, nullptr));
        trials.apply(readings, [&](const prototype::Word& w) { return prototype::overlaps_privacy(w, page.masks); },
            [&](std::size_t i, const prototype::gpu::Quad& frame) {
                adopt(i, frame);
                redirected[i] = 1;
            });
    }

    for (std::size_t next = 0; next < windows;) {
        const std::size_t oi = lines[next];
        const auto& entry = ordered[oi];
        std::vector<prototype::gpu::Quad> win_quads;
        std::vector<prototype::WindowCuts> win_cuts;
        std::vector<unsigned> win_parents;

        const bool from_cut_candidate = entry.candidate.clipped || entry.candidate.cut != 0;

        for (; next < windows && lines[next] == oi; ++next) {
            auto& words = readings[next];
            const auto& active_quad = frames[next];

            // Guard against publishing steep-rotated or upside-down gibberish as verified.
            // Count ASCII letters, digits, AND non-ASCII UTF-8 codepoints (so valid
            // vertical numbers, Cyrillic, Turkish, and CJK are never penalized).
            const float aw = std::max(1.0f, prototype::width(active_quad));
            const float active_ux = (active_quad.xy[2] - active_quad.xy[0]) / aw;
            const bool steep_or_inverted = active_ux < 0.866f; // > 30 deg from upright L-to-R
            bool weak_rotated_line = false;
            if (steep_or_inverted && !redirected[next]) {
                double conf_sum = 0.0;
                std::size_t glyphs = 0;
                for (const auto& w : words) {
                    if (w.needs_verification || w.confidence < prototype::trial_policy::directional_word) {
                        weak_rotated_line = true;
                        break;
                    }
                    for (unsigned char c : w.text) {
                        if ((c & 0xC0u) == 0x80u) continue; // UTF-8 continuation byte
                        if (c >= 0x80u || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                            ++glyphs;
                            conf_sum += w.confidence;
                        }
                    }
                }
                if (glyphs < 2 || (conf_sum / static_cast<double>(glyphs)) < prototype::trial_policy::directional_mean) {
                    weak_rotated_line = true;
                }
            }

            auto accept_word = [&](prototype::Word&& w) {
                if (weak_rotated_line) {
                    w.needs_verification = true;
                }
                // Guard against unpruned tile-seam stray letters (until seam-window
                // re-detection is ported): mark a standalone narrow 1-2 char word
                // from a cut candidate that touches another line as needing
                // verification, without penalizing genuine short words ("is", "at")
                // inside a multi-word line.
                const bool standalone_seam_sliver =
                    from_cut_candidate && words.size() == 1 &&
                    prototype::width(active_quad) <= 2.0f * prototype::height(active_quad);
                if (standalone_seam_sliver && w.text.size() <= 2 &&
                    touches_neighbor_candidate(prototype::bounds(w.quad.data()), entry.line, ordered)) {
                    w.needs_verification = true;
                }
                if (!prototype::overlaps_privacy(w, page.masks)) {
                    prototype::collect_word(raw_words, word_index, std::move(w));
                }
            };

            // Insert any recovered cut word BEFORE the window's other words
            // so collect_word ordering matches Windows pipeline_recognize.cpp.
            win_quads.push_back(crops[next].quad);
            win_cuts.push_back(std::move(cuts[next]));
            win_parents.push_back(entry.line);
            if (win_quads.size() >= 2) {
                if (auto recovered = prototype::recover_cut_word(win_quads, win_cuts, win_parents, dictionary_)) {
                    accept_word(std::move(*recovered));
                }
            }
            for (auto& w : words) {
                accept_word(std::move(w));
            }
        }
    }

    // Drop any tombstoned fragments and sort deterministically by line ID, then
    // along each line's own reading axis (matching Windows pipeline_appearance.cpp).
    page.result.words.reserve(raw_words.size());
    for (auto& w : raw_words) {
        if (!w.text.empty()) page.result.words.push_back(std::move(w));
    }
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    if (page.simple_layout()) {
        // Decoding, alternate readings and duplicate suppression can
        // remove every word in a line even after a confident token pass.
        std::vector<bool> seen(ordered.size());
        for (const auto& word : page.result.words) {
            if (!word.line || word.line > seen.size() || word.needs_verification) {
                page.result.layout = amd::layout::Route::uncertain;
                return;
            }
            seen[word.line-1] = true;
        }
        if (std::ranges::find(seen,false) != seen.end()) {
            page.result.layout = amd::layout::Route::uncertain;
            return;
        }
    }
#endif
    auto along_line = [&](const prototype::Word& w) -> float {
        if (w.line >= 1 && w.line <= line_meta.size()) {
            const auto& m = line_meta[w.line - 1];
            const float cx = 0.25f * (w.quad[0] + w.quad[2] + w.quad[4] + w.quad[6]);
            const float cy = 0.25f * (w.quad[1] + w.quad[3] + w.quad[5] + w.quad[7]);
            return (cx - m.ox) * m.ux + (cy - m.oy) * m.uy;
        }
        return prototype::bounds(w.quad.data()).left;
    };
    std::stable_sort(page.result.words.begin(), page.result.words.end(), [&](const prototype::Word& a, const prototype::Word& b) {
        if (a.line != b.line) return a.line < b.line;
        return along_line(a) < along_line(b);
    });

    page.result.reading_text = format_plain_reading_text(page.result.words);
#ifdef OKUREAD_AMD_ADAPTIVE_LAYOUT
    if (page.simple_layout()) {
        page.reusable.input = std::move(recognition.input);
        page.reusable.probs = std::move(recognition.probs);
        page.reusable.scratch.packed = std::move(recognition.scratch.packed);
    }
#endif
}

} // namespace okuread::gpu_ocr
