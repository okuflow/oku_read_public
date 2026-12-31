// Generated integer tensors only. No window, capture, ORT or display input.
// The vector object is built from amd_hip_vector.c for this adapter.
#include "../src/amd/interop.hpp"
#include "amd_test_object.hpp"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <bit>
#include <chrono>
#include <iostream>
#include <string>

namespace {
using Microsoft::WRL::ComPtr;
using namespace okuread::amd;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr))
        throw std::runtime_error(std::string(operation) + " failed (HRESULT " + std::to_string(hr) + ").");
}

template<class Action>
void rejects(Action action) {
    try {
        action();
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("Invalid AMD interop request accepted.");
}

ComPtr<ID3D12Device> find_device(const Runtime& rt) {
    ComPtr<IDXGIFactory1> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        const auto hr = factory->EnumAdapters1(i, &adapter);
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        check(hr, "EnumAdapters1");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc), "GetDesc1");
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || desc.VendorId != 0x1002) continue;
        const auto luid = std::bit_cast<std::uint64_t>(desc.AdapterLuid);
        std::cout << "AMD DXGI vendor=" << std::hex << desc.VendorId << " device=" << desc.DeviceId
                  << std::dec << " luid=" << luid << " hip_luid=" << rt.info().luid
                  << " arch=" << rt.info().architecture << std::endl;
        if (!luid || luid != rt.info().luid) continue;
        ComPtr<ID3D12Device> device;
        const auto created = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
        if (created == DXGI_ERROR_UNSUPPORTED) continue;
        check(created, "D3D12CreateDevice");
        if (device->GetNodeCount() != 1) continue;
        require(Interop::matches(rt, device.Get()), "Failed to match the HIP adapter.");
        return device;
    }
    return {};
}

ComPtr<ID3D12Resource> buffer(ID3D12Device* device, std::size_t bytes, D3D12_HEAP_TYPE type, bool share = false) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.SampleDesc.Count = 1;
    desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    const auto flags = share ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE;
    auto state = D3D12_RESOURCE_STATE_COMMON;
    if (type == D3D12_HEAP_TYPE_DEFAULT) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (type == D3D12_HEAP_TYPE_UPLOAD) state = D3D12_RESOURCE_STATE_GENERIC_READ;
    if (type == D3D12_HEAP_TYPE_READBACK) state = D3D12_RESOURCE_STATE_COPY_DEST;
    ComPtr<ID3D12Resource> resource;
    check(device->CreateCommittedResource(&heap, flags, &desc, state, nullptr, IID_PPV_ARGS(&resource)),
          "CreateCommittedResource");
    return resource;
}

struct Copies {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;

    Copies(ID3D12Device* device, ID3D12Resource* dst, ID3D12Resource* src, ID3D12Resource* second = nullptr) {
        constexpr auto type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocator)), "CreateCommandAllocator");
        check(device->CreateCommandList(0, type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)),
              "CreateCommandList");
        // Buffers promote from COMMON and decay when the submission ends.
        list->CopyBufferRegion(dst, 0, src, 0, src->GetDesc().Width);
        if (second) list->CopyBufferRegion(second, 0, src, 0, src->GetDesc().Width);
        check(list->Close(), "Close");
    }
    void submit(ID3D12CommandQueue* queue) const {
        ID3D12CommandList* lists[]{list.Get()};
        queue->ExecuteCommandLists(1, lists);
    }
};

void check_page_release(Runtime& rt, Interop& bridge, ID3D12Device* device, ID3D12CommandQueue* queue) {
    // Mimic a detector passing its buffers to a recognizer, then replacing
    // them on the next page. The cache belongs only to the actual resources.
    for (const auto bytes : {4096u, 1048592u, 65536u, 1048592u}) {
        auto a = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, true);
        auto b = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, true);
        std::weak_ptr<const void> owner;
        void* mapped{};
        {
            Runtime detector(rt.info().ordinal);
            owner = detector.lifetime();
            Interop temporary(detector, device, queue);
            auto tensors = temporary.acquire(a.Get(), b.Get());
            mapped = tensors.input();
            detector.zero(tensors.output(), bytes);
            tensors.finish();
        }
        require(!owner.expired(), "A mapped tensor lost its HIP driver.");
        {
            auto tensors = bridge.acquire(a.Get(), b.Get());
            require(tensors.input() == mapped, "A reused page lost its HIP mapping.");
            rt.copy(tensors.input(), tensors.output(), bytes);
            tensors.finish();
        }
        a.Reset();
        require(!owner.expired(), "The second tensor lost its HIP driver.");
        b.Reset();
        require(owner.expired(), "A retired page still owns the HIP runtime.");
    }
}

int validate(Runtime& rt, std::span<const std::byte> code) {
    rt.load_module(code);
    const auto kernel = rt.kernel("verify_vector");
    const auto device = find_device(rt);
    if (!device) return test::unavailable("No compatible D3D12 device matches the HIP LUID.");
    for (const auto* name : {"hipImportExternalMemory", "hipExternalMemoryGetMappedBuffer", "hipDestroyExternalMemory"})
        if (!rt.symbol(name)) return test::unavailable(std::string("Driver missing ") + name);
    require(!Interop::matches(rt, nullptr), "Matched a null device.");
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    std::optional<Interop> interop;
    try {
        interop.emplace(rt, device.Get(), queue.Get());
    } catch (const NoDeviceError& error) {
        // Only an unsupported import during the initial capability probe may skip.
        if (std::string_view(error.what()).contains("(HIP 801,")) return test::unavailable(error.what());
        throw;
    }
    auto& bridge = *interop;
    std::cout << "D3D12Resource import probe passed" << std::endl;
    check_page_release(rt, bridge, device.Get(), queue.Get());
    std::cout << "Changing pages and cross-stream lifetime passed" << std::endl;

    // Non-64 KiB buffer size with unmodified guard words on the last block.
    unsigned count = 256 * 1024 + 3;
    const unsigned extent = count + 253;
    const auto bytes = extent * sizeof(unsigned);
    auto upload = buffer(device.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD);
    auto readback = buffer(device.Get(), bytes, D3D12_HEAP_TYPE_READBACK);
    auto a = buffer(device.Get(), bytes, D3D12_HEAP_TYPE_DEFAULT, true);
    auto b = buffer(device.Get(), bytes, D3D12_HEAP_TYPE_DEFAULT, true);
    auto other = buffer(device.Get(), bytes, D3D12_HEAP_TYPE_DEFAULT);
    rejects([&] { (void)bridge.acquire(a.Get(), a.Get()); });
    rejects([&] { (void)bridge.acquire(nullptr, a.Get()); });
    rejects([&] { (void)bridge.acquire(other.Get(), b.Get()); });
    rejects([&] { (void)bridge.acquire(upload.Get(), b.Get()); });

    const auto start_value = [](unsigned i) { return 0xf4251d01u + i * 271u; };
    void* data{};
    D3D12_RANGE none{};
    check(upload->Map(0, &none, &data), "Map(upload)");
    for (unsigned i = 0; i < extent; ++i) static_cast<unsigned*>(data)[i] = start_value(i);
    upload->Unmap(0, nullptr);

    constexpr unsigned passes = 64;
    Copies initial(device.Get(), a.Get(), upload.Get(), b.Get());
    Copies copying(device.Get(), a.Get(), b.Get());
    Copies final_copy(device.Get(), readback.Get(), a.Get());
    initial.submit(queue.Get());
    void *first_in{}, *first_out{};
    const auto begin = std::chrono::steady_clock::now();
    for (unsigned pass = 0; pass < passes; ++pass) {
        {
            auto tensors = bridge.acquire(a.Get(), b.Get());
            if (!pass) {
                first_in = tensors.input();
                first_out = tensors.output();
                require(first_in && first_out && first_in != first_out, "Invalid imported tensors.");
                rejects([&] { (void)bridge.acquire(a.Get(), b.Get()); });
            }
            void* in = tensors.input();
            void* out = tensors.output();
            require(in == first_in && out == first_out, "HIP mapping was not reused.");
            void* args[]{&in, &out, &count, &pass};
            rt.launch(kernel, {extent / 256}, {256}, args);
            // Exercise the early-exit drain as well as normal finish.
            if (pass != 1) tensors.finish();
        }
        copying.submit(queue.Get());
    }
    final_copy.submit(queue.Get());
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    check(queue->Signal(fence.Get(), 1), "Signal");
    check(fence->SetEventOnCompletion(1, nullptr), "wait for readback");
    require(fence->GetCompletedValue() == 1, "Device removed during interop test.");
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin);
    check(readback->Map(0, nullptr, &data), "Map(readback)");
    const auto* values = static_cast<const unsigned*>(data);
    for (unsigned i = 0; i < extent; ++i) {
        unsigned expected = start_value(i);
        if (i < count)
            for (unsigned pass = 0; pass < passes; ++pass) expected = (expected ^ (pass + i)) * 31u + 7u;
        if (values[i] != expected) throw std::runtime_error("Wrong D3D12 result at " + std::to_string(i));
    }
    readback->Unmap(0, &none);
    std::cout << "PASS D3D12-HIP-D3D12 launches=" << passes << " values=" << count
              << " guards=" << extent - count << " host_ms=" << elapsed.count() << std::endl;
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return okuread::amd::test::run(argc, argv, validate);
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
