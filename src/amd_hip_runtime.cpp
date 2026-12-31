#include "okuread/amd_hip_runtime.hpp"
#include "okuread/amd_driver_files.hpp"
#include "amd/gpu_drain.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

namespace okuread::amd {
namespace {

// ABI of hipGetDevicePropertiesR0600 on Windows x64, from HIP 6 and 7
// hip_runtime_api.h. Use ONLY that versioned export with this layout.
// hipDeviceGetAttribute no longer exposes the GCN architecture name.
struct Properties {
    char name[256];
    std::byte uuid[16];
    std::uint64_t luid;
    std::byte node_and_padding[8];
    std::size_t total_bytes, shared_bytes;
    int registers, warp_size;
    std::size_t pitch;
    int threads, block[3], grid[3];
    std::byte unused1[40];
    int compute_units;
    std::byte unused2[768];
    char arch[256];
    std::byte unused3[56];
};
static_assert(sizeof(Properties) == 1472 && offsetof(Properties, luid) == 272 &&
              offsetof(Properties, total_bytes) == 288 && offsetof(Properties, warp_size) == 308 &&
              offsetof(Properties, threads) == 320 && offsetof(Properties, compute_units) == 388 &&
              offsetof(Properties, arch) == 1160);

} // namespace

struct Runtime::Driver {
    HMODULE handle{};
    int major;

    explicit Driver(DriverFile file) : major(file.major) {
        // Use the display driver's runtime even on machines with a developer SDK.
        handle = LoadLibraryExW(file.name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!handle) {
            const auto error = GetLastError();
            throw NoDeviceError("AMD HIP driver unavailable in System32 (Windows error " +
                                std::to_string(error) + ").");
        }
    }
    ~Driver() { FreeLibrary(handle); }
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    template<class Function> Function require(const char* name) const {
        const auto address = GetProcAddress(handle, name);
        if (!address) throw NoDeviceError(std::string("AMD HIP driver lacks ") + name + ".");
        return std::bit_cast<Function>(address);
    }
};

namespace {
template<std::size_t N>
std::string_view text(const char (&value)[N]) {
    const auto end = std::find(value, value + N, '\0');
    if (end == value + N) return {};
    return {value, static_cast<std::size_t>(end - value)};
}

// LLVM ELF EF_AMDGPU_MACH_AMDGCN_* values are not consecutive within a
// family. Never substitute a similar GPU or use an architecture override.
struct Target {
    std::string_view name;
    unsigned char machine;
};
constexpr Target targets[]{
    {"gfx1030", 0x36}, {"gfx1031", 0x37}, {"gfx1032", 0x38}, {"gfx1033", 0x39},
    {"gfx1034", 0x3e}, {"gfx1035", 0x3d}, {"gfx1036", 0x45},
    {"gfx1100", 0x41}, {"gfx1101", 0x46}, {"gfx1102", 0x47}, {"gfx1103", 0x44},
    {"gfx1150", 0x43}, {"gfx1151", 0x4a}, {"gfx1152", 0x55}, {"gfx1153", 0x58},
    {"gfx1200", 0x48}, {"gfx1201", 0x4e},
};

bool includes(std::span<const std::string_view> names, std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}
} // namespace

std::span<const std::string_view> supported_architectures() noexcept {
    static constexpr auto names = [] {
        std::array<std::string_view, std::size(targets)> result{};
        for (std::size_t i = 0; i < result.size(); ++i) result[i] = targets[i].name;
        return result;
    }();
    return names;
}

std::string_view code_architecture(std::span<const std::byte> bytes) noexcept {
    // hipModuleLoadData takes a pointer without a length. Check the ELF64
    // AMD HSA v5 header and the final section table emitted by ld.lld.
    constexpr unsigned char prefix[]{0x7f, 'E', 'L', 'F', 2, 1, 1, 64, 3};
    if (bytes.size() < 64 || std::memcmp(bytes.data(), prefix, sizeof prefix) != 0) return {};
    const auto field = [&](std::size_t offset) {
        std::uint16_t value;
        std::memcpy(&value, bytes.data() + offset, sizeof value);
        return value;
    };
    std::uint64_t table;
    std::memcpy(&table, bytes.data() + 40, sizeof table);
    if (field(16) != 3 || field(18) != 224 || field(52) != 64 || field(58) != 64 || !field(60) ||
        table < 64 || table > bytes.size() || bytes.size() - table != 64u * field(60)) return {};
    // These objects are compiled for concrete targets, without feature flags.
    if (bytes[49] != std::byte{} || field(50) != 0) return {};
    for (const auto& target : targets)
        if (bytes[48] == std::byte{target.machine}) return target.name;
    return {};
}

struct Runtime::State {
    Library driver;
    // Public HIP C API. Stream, event, module and function handles are opaque.
    const char* (WINAPI* hipGetErrorString)(int) =
        driver->require<decltype(hipGetErrorString)>("hipGetErrorString");
#define OKUREAD_HIP(name, ...) int (WINAPI* name)(__VA_ARGS__) = driver->require<decltype(name)>(#name)
    OKUREAD_HIP(hipInit, unsigned);
    OKUREAD_HIP(hipRuntimeGetVersion, int*);
    OKUREAD_HIP(hipDriverGetVersion, int*);
    OKUREAD_HIP(hipGetDeviceCount, int*);
    OKUREAD_HIP(hipGetDevicePropertiesR0600, Properties*, int);
    OKUREAD_HIP(hipDeviceGetPCIBusId, char*, int, int);
    OKUREAD_HIP(hipGetDevice, int*);
    OKUREAD_HIP(hipSetDevice, int);
    OKUREAD_HIP(hipMemGetInfo, std::size_t*, std::size_t*);
    OKUREAD_HIP(hipStreamCreateWithFlags, void**, unsigned);
    OKUREAD_HIP(hipStreamSynchronize, void*);
    OKUREAD_HIP(hipStreamDestroy, void*);
    OKUREAD_HIP(hipModuleLoadData, void**, const void*);
    OKUREAD_HIP(hipModuleUnload, void*);
    OKUREAD_HIP(hipModuleGetFunction, void**, void*, const char*);
    OKUREAD_HIP(hipModuleLaunchKernel, void*, unsigned, unsigned, unsigned, unsigned, unsigned,
                unsigned, unsigned, void*, void**, void**);
    OKUREAD_HIP(hipMalloc, void**, std::size_t);
    OKUREAD_HIP(hipFree, void*);
    OKUREAD_HIP(hipHostMalloc, void**, std::size_t, unsigned);
    OKUREAD_HIP(hipHostFree, void*);
    OKUREAD_HIP(hipMemcpyAsync, void*, const void*, std::size_t, int, void*);
    OKUREAD_HIP(hipMemsetAsync, void*, int, std::size_t, void*);
    OKUREAD_HIP(hipEventCreate, void**);
    OKUREAD_HIP(hipEventDestroy, void*);
    OKUREAD_HIP(hipEventRecord, void*, void*);
    OKUREAD_HIP(hipEventSynchronize, void*);
    OKUREAD_HIP(hipEventElapsedTime, float*, void*, void*);
#undef OKUREAD_HIP

    DeviceInfo info;
    Properties props{};
    void* stream{};
    void* module{};
    std::vector<std::byte> code;

    explicit State(Library loaded) : driver(std::move(loaded)) {}
    int drain() const noexcept {
        const auto receipt = detail::stream_receipt([&] { return hipStreamSynchronize(stream); });
        if (!receipt) detail::gpu_fault();
        return *receipt;
    }
    // A final D3D resource release can drop the last reference on another
    // worker thread. Preserve that thread's current device across cleanup.
    template<class Action> void cleanup(Action action) const noexcept {
        int previous{-1};
        if (hipGetDevice(&previous)) previous = -1;
        if (previous != info.ordinal && hipSetDevice(info.ordinal)) detail::gpu_fault();
        action();
        if (previous >= 0 && previous != info.ordinal) hipSetDevice(previous);
    }
    ~State() {
        if (!stream) return;
        cleanup([&] {
            drain();
            if (module) hipModuleUnload(module);
            hipStreamDestroy(stream);
        });
    }

    void select(int ordinal, std::span<const std::string_view> compiled, std::uint64_t required_luid) {
        int count{};
        startup(hipInit(0), "hipInit");
        startup(hipRuntimeGetVersion(&info.runtime_version), "hipRuntimeGetVersion");
        startup(hipDriverGetVersion(&info.driver_version), "hipDriverGetVersion");
        startup(hipGetDeviceCount(&count), "hipGetDeviceCount");
        if (count <= 0 || ordinal >= count) throw NoDeviceError("Requested AMD HIP device unavailable.");
        std::string detected;
        for (int i = 0; i < count; ++i) {
            if (ordinal != -1 && ordinal != i) continue;
            Properties p{};
            const auto status = hipGetDevicePropertiesR0600(&p, i);
            if (status) {
                if (ordinal == i || count == 1) startup(status, "hipGetDevicePropertiesR0600");
                continue;
            }
            const auto id = text(p.arch);
            const auto arch = id.substr(0, id.find(':'));
            detected += " " + std::string(text(p.name)) + " (" + std::string(id) + ")";
            if (!includes(supported_architectures(), arch) || !includes(compiled, arch) ||
                (required_luid && required_luid != p.luid) || text(p.name).empty() ||
                p.compute_units <= 0 || p.total_bytes == 0 || p.shared_bytes == 0 ||
                (p.warp_size != 32 && p.warp_size != 64) || p.threads < 256 || p.block[0] < 256)
                continue;
            char pci[64]{};
            startup(hipDeviceGetPCIBusId(pci, sizeof pci, i), "hipDeviceGetPCIBusId");
            info.ordinal = i;
            info.name = text(p.name);
            info.architecture = arch;
            info.target_id = id;
            info.pci_bus_id = text(pci);
            info.luid = p.luid;
            info.total_bytes = p.total_bytes;
            info.shared_bytes_per_block = p.shared_bytes;
            info.compute_units = p.compute_units;
            info.warp_size = p.warp_size;
            info.max_threads_per_block = p.threads;
            props = p;
            startup(hipSetDevice(i), "hipSetDevice");
            constexpr unsigned non_blocking = 1;
            // A failed creation leaves the output unspecified. Do not attempt
            // to drain or destroy that handle on an ordinary startup decline.
            void* created{};
            startup(hipStreamCreateWithFlags(&created, non_blocking), "hipStreamCreateWithFlags");
            if (!created) throw NoDeviceError("AMD HIP did not return a stream.");
            stream = created;
            return;
        }
        throw NoDeviceError("No AMD HIP device matches the available code and adapter." + detected);
    }

    std::string failure(int status, const char* operation) const {
        const char* message = hipGetErrorString(status);
        return std::string(operation) + " failed (HIP " + std::to_string(status) + ", " +
               (message ? message : "unknown error") + ").";
    }
    void startup(int status, const char* operation) const {
        if (status) throw NoDeviceError(failure(status, operation));
    }
};

Runtime::Runtime(int ordinal) : Runtime(ordinal, supported_architectures()) {}
Runtime::Runtime(std::span<const std::string_view> compiled_targets, std::uint64_t required_luid)
    : Runtime(-1, compiled_targets, required_luid) {}
Runtime::Runtime(int ordinal, std::span<const std::string_view> compiled_targets,
                 std::uint64_t required_luid, Access access, Library library) {
    if (ordinal < -1) throw std::invalid_argument("Invalid HIP device ordinal.");
    if (access == Access::shared_d3d12 && !required_luid)
        throw NoDeviceError("D3D12 interoperability requires a nonzero adapter LUID.");
    if (GetEnvironmentVariableW(L"HSA_OVERRIDE_GFX_VERSION", nullptr, 0))
        throw NoDeviceError("AMD HIP architecture override is unsupported.");
    if (std::none_of(compiled_targets.begin(), compiled_targets.end(), [](auto name) {
            return includes(supported_architectures(), name);
        })) throw NoDeviceError("No supported AMD HIP code objects available.");
    std::string reasons;
    for (const auto file : system_drivers) {
        // A live worker must revalidate with the original library. Avoid
        // reloading either the selected driver or a previously declined one.
        if (library && library->major != file.major) continue;
        try {
            auto candidate = std::make_shared<State>(library ? library : std::make_shared<Driver>(file));
            // Resolve interop requirements before committing to this driver.
            // A compute-only runtime must not hide a usable older driver.
            if (access == Access::shared_d3d12) {
                for (auto name : {"hipImportExternalMemory", "hipExternalMemoryGetMappedBuffer",
                                  "hipDestroyExternalMemory"})
                    (void)candidate->driver->require<FARPROC>(name);
            }
            candidate->select(ordinal, compiled_targets, required_luid);
            state_ = std::move(candidate);
            return;
        } catch (const NoDeviceError& error) {
            reasons += " HIP " + std::to_string(file.major) + " " + error.what();
        }
    }
    throw NoDeviceError("AMD driver selection failed." + reasons);
}

Runtime::~Runtime() = default;
const DeviceInfo& Runtime::info() const noexcept { return state_->info; }
Runtime::Library Runtime::driver_library() const noexcept { return state_->driver; }
void* Runtime::native_stream() const noexcept { return state_->stream; }
void* Runtime::symbol(const char* name) const noexcept {
    return name ? std::bit_cast<void*>(GetProcAddress(state_->driver->handle, name)) : nullptr;
}
void Runtime::check(int status, const char* operation) const {
    if (status) throw HipError(state_->failure(status, operation));
}
void Runtime::activate() const { check(state_->hipSetDevice(info().ordinal), "hipSetDevice"); }
std::size_t Runtime::free_bytes() const {
    std::size_t available{}, total{};
    check(state_->hipMemGetInfo(&available, &total), "hipMemGetInfo");
    return available;
}

void Runtime::load_module(std::span<const std::byte> trusted_hsaco) {
    if (state_->module) throw std::logic_error("AMD HIP module is already loaded.");
    if (code_architecture(trusted_hsaco) != info().architecture)
        throw std::invalid_argument("Expected a " + info().architecture + " HSA v5 code object.");
    state_->code.assign(trusted_hsaco.begin(), trusted_hsaco.end());
    void* module{};
    check(state_->hipModuleLoadData(&module, state_->code.data()), "hipModuleLoadData");
    if (!module) throw HipError("HIP returned no module.");
    state_->module = module;
}

Kernel Runtime::kernel(const char* name) const {
    if (!state_->module || !name || !*name) throw std::invalid_argument("Missing HIP module or kernel name.");
    Kernel function{};
    check(state_->hipModuleGetFunction(&function, state_->module, name), "hipModuleGetFunction");
    if (!function) throw HipError(std::string("HIP returned no kernel for ") + name + ".");
    return function;
}

void Runtime::launch(Kernel function, Dim3 grid, Dim3 block, void** args, unsigned shared_bytes) const {
    const auto& p = state_->props;
    const auto valid = [&](unsigned groups, unsigned threads, unsigned axis) {
        return groups && threads && p.grid[axis] > 0 && p.block[axis] > 0 &&
               groups <= static_cast<unsigned>(p.grid[axis]) && threads <= static_cast<unsigned>(p.block[axis]) &&
               groups <= std::numeric_limits<unsigned>::max() / threads;
    };
    if (!function || !state_->module || !valid(grid.x, block.x, 0) || !valid(grid.y, block.y, 1) ||
        !valid(grid.z, block.z, 2) || shared_bytes > p.shared_bytes ||
        static_cast<std::uint64_t>(block.x) * block.y * block.z > static_cast<unsigned>(p.threads))
        throw std::invalid_argument("Invalid AMD HIP kernel launch.");
    check(state_->hipModuleLaunchKernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                        shared_bytes, state_->stream, args, nullptr), "hipModuleLaunchKernel");
}

int detail::allocation_status(int status) {
    constexpr int hip_error_out_of_memory = 2;
    if (status == hip_error_out_of_memory) throw std::bad_alloc{};
    return status;
}

Buffer Runtime::allocate_impl(std::size_t bytes, bool host) const {
    if (!bytes) throw std::invalid_argument("Empty HIP allocation.");
    void* ptr{};
    const int status = host ? state_->hipHostMalloc(&ptr, bytes, 0) : state_->hipMalloc(&ptr, bytes);
    check(detail::allocation_status(status), host ? "hipHostMalloc" : "hipMalloc");
    if (!ptr) throw std::bad_alloc();
    Buffer result;
    result.ptr_.reset(ptr, [state = state_, host](void* memory) noexcept {
        state->cleanup([&] {
            // An exception may release a transfer buffer before the caller's next
            // fence. Drain this stream first, also for page-locked host memory.
            state->drain();
            if (host) state->hipHostFree(memory);
            else state->hipFree(memory);
        });
    });
    result.size_ = bytes;
    return result;
}

Buffer Runtime::allocate(std::size_t bytes) const { return allocate_impl(bytes, false); }
Buffer Runtime::allocate_host(std::size_t bytes) const { return allocate_impl(bytes, true); }

void Runtime::transfer(void* dst, const void* src, std::size_t bytes, int kind) const {
    if (!bytes) return;
    if (!dst || !src) throw std::invalid_argument("Missing HIP copy buffer.");
    const int status = state_->hipMemcpyAsync(dst, src, bytes, kind, state_->stream);
    // A failed transfer may be the first report of a prior asynchronous
    // fault. The caller's host memory can disappear as soon as we throw.
    if (status) state_->drain();
    check(status, "hipMemcpyAsync");
}

void Runtime::upload(void* dst, const void* src, std::size_t bytes) const { transfer(dst, src, bytes, 1); }
void Runtime::download(void* dst, const void* src, std::size_t bytes) const { transfer(dst, src, bytes, 2); }
void Runtime::copy(void* dst, const void* src, std::size_t bytes) const { transfer(dst, src, bytes, 3); }
void Runtime::zero(void* dst, std::size_t bytes) const {
    if (!bytes) return;
    if (!dst) throw std::invalid_argument("Missing HIP zero-fill buffer.");
    check(state_->hipMemsetAsync(dst, 0, bytes, state_->stream), "hipMemsetAsync");
}

void Runtime::synchronize() const {
    check(state_->drain(), "hipStreamSynchronize");
}

Event Runtime::event() const {
    void* handle{};
    check(state_->hipEventCreate(&handle), "hipEventCreate");
    if (!handle) throw HipError("HIP returned no event.");
    Event result;
    result.handle_.reset(handle, [state = state_](void* event) noexcept {
        state->cleanup([&] { state->hipEventDestroy(event); });
    });
    result.owner_ = state_.get();
    return result;
}

void* Runtime::event_handle(const Event& event) const {
    if (!event.handle_ || event.owner_ != state_.get()) throw std::invalid_argument("Invalid HIP event.");
    return event.handle_.get();
}

void Runtime::record(const Event& event) const {
    check(state_->hipEventRecord(event_handle(event), state_->stream), "hipEventRecord");
}

float Runtime::elapsed_ms(const Event& start, const Event& end) const {
    const auto first = event_handle(start), last = event_handle(end);
    check(state_->hipEventSynchronize(last), "hipEventSynchronize");
    float ms{};
    check(state_->hipEventElapsedTime(&ms, first, last), "hipEventElapsedTime");
    return ms;
}

} // namespace okuread::amd
