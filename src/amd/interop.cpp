#include "interop.hpp"
#include "d3d_drain.hpp"
#include <okuread/amd_hip_runtime.hpp>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <bit>
#include <cstdio>
#include <string>
#include <utility>

namespace okuread::amd {
namespace {
using Microsoft::WRL::ComPtr;

// Win64 layouts from HIP's hip_runtime_api.h. The win32 union has two
// pointers. Names and all reserved fields must be null or zero.
struct MemoryHandle {
    int type{5}; // hipExternalMemoryHandleTypeD3D12Resource
    HANDLE handle{};
    const void* name{};
    std::uint64_t bytes{};
    unsigned flags{1}; // hipExternalMemoryDedicated (committed resource)
    unsigned reserved[16]{};
};
struct MemoryRegion {
    std::uint64_t offset{}, bytes{};
    unsigned flags{}, reserved[16]{};
};
static_assert(sizeof(MemoryHandle) == 104 && offsetof(MemoryHandle, handle) == 8 &&
              offsetof(MemoryHandle, bytes) == 24 && offsetof(MemoryHandle, flags) == 32);
static_assert(sizeof(MemoryRegion) == 88 && offsetof(MemoryRegion, flags) == 16);

template<class Fn>
Fn required(const Runtime& runtime, const char* name) {
    void* address = runtime.symbol(name);
    if (!address) throw NoDeviceError(std::string("AMD HIP interop requires ") + name + ".");
    return std::bit_cast<Fn>(address);
}

struct Api {
    int (WINAPI* import_memory)(void**, const MemoryHandle*);
    int (WINAPI* map)(void**, void*, const MemoryRegion*);
    int (WINAPI* release)(void*);
    int (WINAPI* destroy)(void*);
    int (WINAPI* get_device)(int*);
    int (WINAPI* set_device)(int);

    explicit Api(const Runtime& rt)
        : import_memory(required<decltype(import_memory)>(rt, "hipImportExternalMemory")),
          map(required<decltype(map)>(rt, "hipExternalMemoryGetMappedBuffer")),
          release(required<decltype(release)>(rt, "hipFree")),
          destroy(required<decltype(destroy)>(rt, "hipDestroyExternalMemory")),
          get_device(required<decltype(get_device)>(rt, "hipGetDevice")),
          set_device(required<decltype(set_device)>(rt, "hipSetDevice")) {}
};

void check(HRESULT result, const char* operation) {
    if (FAILED(result)) {
        char code[16];
        std::snprintf(code, sizeof(code), "0x%08lX", static_cast<unsigned long>(result));
        throw std::runtime_error(std::string("AMD D3D12 ") + operation + " failed (" + code + ").");
    }
}

struct Handle {
    HANDLE value{};
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { if (value) CloseHandle(value); }
};

bool belongs_to(ID3D12DeviceChild* child, ID3D12Device* device) {
    ComPtr<ID3D12Device> owner;
    return child && SUCCEEDED(child->GetDevice(IID_PPV_ARGS(&owner))) && owner.Get() == device;
}

// The D3D resource owns its mapping. No reverse reference, address-based
// cache or page-long retention of released tensors. The HIP DLL stays loaded
// even if the resources outlive the model that imported them.
constexpr GUID mapping_key{0xb669e34d, 0xa05a, 0x4c40, {0x9f, 0xe1, 0x56, 0xc5, 0x1e, 0xcf, 0x37, 0x9c}};
class Mapping final : public IUnknown {
public:
    Mapping(const Runtime& rt, const Api& api)
        : lifetime_(rt.lifetime()), api_(api), ordinal_(rt.info().ordinal) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (iid != __uuidof(IUnknown) && iid != mapping_key) return E_NOINTERFACE;
        *out = this;
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const auto count = --refs_;
        if (!count) delete this;
        return count;
    }

    void open(const Runtime& rt, ID3D12Device* device, ID3D12Resource* resource) {
        const auto desc = resource->GetDesc();
        D3D12_HEAP_PROPERTIES heap{};
        D3D12_HEAP_FLAGS flags{};
        check(resource->GetHeapProperties(&heap, &flags), "GetHeapProperties");
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
            !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
            heap.Type != D3D12_HEAP_TYPE_DEFAULT || !(flags & D3D12_HEAP_FLAG_SHARED) ||
            (flags & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER))
            throw std::invalid_argument("AMD interop requires a shared, device-local UAV buffer.");
        const auto allocation = device->GetResourceAllocationInfo(0, 1, &desc);
        if (!desc.Width || allocation.SizeInBytes < desc.Width || allocation.SizeInBytes == UINT64_MAX)
            throw std::invalid_argument("AMD interop tensor has invalid allocation size.");
        Handle shared;
        check(device->CreateSharedHandle(resource, nullptr, GENERIC_ALL, nullptr, &shared.value),
              "CreateSharedHandle");
        MemoryHandle handle{};
        handle.handle = shared.value;
        handle.bytes = allocation.SizeInBytes;
        // Outputs are undefined on failure. Publish only successful imports
        // so the destructor never tries to release an invalid result.
        void* external{};
        rt.check(api_.import_memory(&external, &handle), "hipImportExternalMemory(D3D12Resource)");
        if (!external) throw std::runtime_error("HIP returned a null D3D12 import.");
        external_ = external;
        MemoryRegion region{};
        region.bytes = desc.Width;
        void* mapped{};
        rt.check(api_.map(&mapped, external_, &region), "hipExternalMemoryGetMappedBuffer");
        if (!mapped) throw std::runtime_error("HIP returned a null D3D12 mapping.");
        address_ = mapped;
    }

    void* address(const Runtime& rt, const Api& api) const {
        // A detector tensor can later serve a recognizer with a different
        // stream, but the ordinal and loaded HIP runtime must still match.
        if (rt.info().ordinal != ordinal_ || api.import_memory != api_.import_memory)
            throw std::runtime_error("D3D12 tensor belongs to a different HIP runtime.");
        return address_;
    }

private:
    ~Mapping() {
        if (!external_) return;
        // HIP retains a separate reference for the mapped device pointer.
        // The final COM release need not run on the original worker thread.
        int last = -1;
        if (api_.get_device(&last)) last = -1;
        if (last != ordinal_ && api_.set_device(ordinal_)) detail::gpu_fault();
        if (address_) api_.release(address_);
        api_.destroy(external_);
        if (last != ordinal_ && last >= 0) api_.set_device(last);
    }
    std::atomic<ULONG> refs_{1};
    std::shared_ptr<const void> lifetime_;
    Api api_;
    int ordinal_;
    void *external_{}, *address_{};
};
} // namespace

struct Interop::Impl {
    Runtime& rt;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    Api api;
    ComPtr<ID3D12Fence> fence;
    Handle event;
    std::uint64_t serial{};
    bool active{};

    Impl(Runtime& runtime, ID3D12Device* d, ID3D12CommandQueue* q)
        : rt(runtime), device(d), queue(q), api(rt) {
        if (!Interop::matches(rt, d) || !belongs_to(q, d) || q->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT)
            throw NoDeviceError("No matching AMD HIP and Direct3D 12 device and queue.");
        rt.activate();
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        event.value = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event.value) check(HRESULT_FROM_WIN32(GetLastError()), "CreateEvent");

        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = 4096;
        desc.Height = desc.SampleDesc.Count = 1;
        desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> probe;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON,
                                               nullptr, IID_PPV_ARGS(&probe)), "shared resource probe");
        (void)map(probe.Get());
    }

    void* map(ID3D12Resource* resource) {
        if (!belongs_to(resource, device.Get())) throw std::invalid_argument("Missing or foreign D3D12 tensor.");
        ComPtr<IUnknown> data;
        UINT bytes = sizeof(IUnknown*);
        const auto hr = resource->GetPrivateData(mapping_key, &bytes, data.GetAddressOf());
        ComPtr<Mapping> mapping;
        if (hr == DXGI_ERROR_NOT_FOUND) {
            mapping.Attach(new Mapping(rt, api));
            mapping->open(rt, device.Get(), resource);
            check(resource->SetPrivateDataInterface(mapping_key, mapping.Get()), "cache HIP mapping");
        } else {
            check(hr, "get cached HIP mapping");
            if (!data || bytes != sizeof(IUnknown*)) throw std::runtime_error("Invalid cached HIP mapping.");
            check(data->QueryInterface(mapping_key, reinterpret_cast<void**>(mapping.GetAddressOf())),
                  "identify HIP mapping");
        }
        return mapping->address(rt, api);
    }

    void wait_for_queue() try {
        check(queue->Signal(fence.Get(), ++serial), "signal input fence");
        if (fence->GetCompletedValue() < serial) {
            check(fence->SetEventOnCompletion(serial, event.value), "set input fence event");
            if (WaitForSingleObject(event.value, 10'000) != WAIT_OBJECT_0)
                throw std::runtime_error("Direct3D 12 input fence timed out before HIP acquired tensors.");
        }
        const auto completed = fence->GetCompletedValue();
        if (completed == UINT64_MAX || completed < serial)
            throw std::runtime_error("Direct3D 12 input fence failed before HIP acquired tensors.");
    } catch (...) {
        // A late event cannot be reused. Before unwinding the caller's D3D
        // resources, prove even a failed Signal or event registration safe.
        active = true;
        detail::drain_or_exit(queue.Get(),fence.Get(),serial);
        throw;
    }
};

bool Interop::matches(const Runtime& runtime, ID3D12Device* device) noexcept {
    return device && runtime.info().luid && device->GetNodeCount() == 1 &&
           runtime.info().luid == std::bit_cast<std::uint64_t>(device->GetAdapterLuid());
}

Interop::Interop(Runtime& rt, ID3D12Device* device, ID3D12CommandQueue* queue)
try : impl_(std::make_unique<Impl>(rt, device, queue)) {}
catch (const std::runtime_error& e) { throw NoDeviceError(e.what()); }
catch (const std::invalid_argument& e) { throw NoDeviceError(e.what()); }

Interop::~Interop() = default;

Interop::Tensors::Tensors(Interop& owner, ID3D12Resource* input, ID3D12Resource* output)
    : bridge_(&owner), source_(input), target_(output) {
    auto& impl = *owner.impl_;
    if (impl.active) throw std::logic_error("Overlapping AMD interop operations.");
    // Acquisition can throw before we hold any COM references. Prove the
    // producer has finished before validation, import or partial cleanup.
    impl.wait_for_queue();
    if (input == output) throw std::invalid_argument("AMD tensors require distinct D3D12 resources.");
    impl.rt.activate();
    input_ = impl.map(source_);
    output_ = impl.map(target_);
    impl.active = true;
    source_->AddRef();
    target_->AddRef();
}

Interop::Tensors::~Tensors() {
    if (bridge_) {
        try {
            finish();
        } catch (...) {
            // Runtime::synchronize only throws after a verified drain. Keep
            // the bridge poisoned, but release the now-idle resources.
        }
    }
    source_->Release();
    target_->Release();
}

void Interop::Tensors::finish() {
    // Detach first. After a failure the destructor must not synchronize
    // again and clear the poisoned state of the bridge.
    auto* bridge = std::exchange(bridge_, nullptr);
    if (!bridge) return;
    input_ = output_ = nullptr;
    auto& impl = *bridge->impl_;
    impl.rt.synchronize();
    impl.active = false;
}

Interop::Tensors Interop::acquire(ID3D12Resource* input, ID3D12Resource* output) {
    return Tensors(*this, input, output);
}

} // namespace okuread::amd
