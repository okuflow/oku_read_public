#pragma once
#include "read_failure.hpp"
#if defined(OKUREAD_HAS_AMD_WORKER) && OKUREAD_HAS_AMD_WORKER == 1
#include <okuread/amd_driver_files.hpp>
#endif
#include <array>
#include <string_view>

namespace okuread::prototype::accelerator {
// Every backend is a separate ORP3 process. The app, decoder and other
// workers never acquire its driver, SDK or inference-library dependencies.
// The first four worker IDs are also stored settings and availability bits.
// Automatic selects AMD HIP. It has no button of its own in Settings.
enum class Backend : unsigned { unknown, tensorrt, directml, vulkan, cpu, amd };
struct Build {
    bool tensorrt{}, directml{}, vulkan{}, cpu{}, amd{};
};
struct Worker {
    Backend backend;
    bool Build::* enabled;
    std::wstring_view executable;
    std::wstring_view system_driver; // Empty when the worker probes its own runtime.
    std::wstring_view diagnostic;
    WorkflowFailure missing_device;
    bool wake_hints;
    constexpr bool selectable() const noexcept { return backend!=Backend::amd; }
};
inline constexpr Worker tensor{Backend::tensorrt,&Build::tensorrt,L"oku_read_worker.exe",L"nvcuda.dll",
                               L"CUDA, TensorRT",WorkflowFailure::nvidia_gpu,true};
// The worker loads the installed HIP runtime and validates the adapter.
inline constexpr Worker hip{Backend::amd,&Build::amd,L"oku_read_amd_worker.exe",L"d3d12.dll",
                            L"D3D12, AMD HIP",WorkflowFailure::monitor_gpu,false};
inline constexpr Worker portable{Backend::directml,&Build::directml,L"oku_read_directml_worker.exe",L"d3d12.dll",
                                 L"D3D12, DirectML",WorkflowFailure::monitor_gpu,false};
inline constexpr Worker vk{Backend::vulkan,&Build::vulkan,L"oku_read_vulkan_worker.exe",L"vulkan-1.dll",
                           L"Vulkan, ncnn",WorkflowFailure::monitor_gpu,false};
inline constexpr Worker host{Backend::cpu,&Build::cpu,L"oku_read_cpu_worker.exe",L"",
                             L"CPU, ONNX Runtime",WorkflowFailure::ocr_worker,false};
#if defined(OKUREAD_HAS_AMD_WORKER) && OKUREAD_HAS_AMD_WORKER == 1
inline constexpr bool has_amd = true;
inline constexpr std::array priority{&tensor,&hip,&portable,&vk,&host};
#else
inline constexpr bool has_amd = false;
inline constexpr std::array priority{&tensor,&portable,&vk,&host};
#endif
constexpr unsigned mask(Backend backend) noexcept { return 1u << static_cast<unsigned>(backend); }

// State belongs to the broker thread, and affects only a future startup.
// An explicit change of engine starts with a fresh selection.
struct AmdAvailability {
    std::optional<std::uint64_t> decline_epoch;
    bool faulted{}, failed_once{};
    constexpr bool eligible(std::uint64_t epoch) const noexcept {
        return !faulted && decline_epoch != epoch;
    }
    constexpr void read_outcome(std::optional<WorkflowFailure> failure) noexcept {
        // Give the full model one fresh worker after a reported failure.
        // A hang or hard fault should never consume another read budget.
        const bool failed = failure == WorkflowFailure::monitor_gpu || failure == WorkflowFailure::ocr_worker;
        if ((failed_once && failed) || failure == WorkflowFailure::timed_out || failure == WorkflowFailure::gpu_fault)
            faulted = true;
        failed_once = failed;
    }
};

template<class Present>
constexpr bool drivers_present(const Worker& candidate, Present present) {
    if(!candidate.system_driver.empty() && !present(candidate.system_driver))return false;
#if defined(OKUREAD_HAS_AMD_WORKER) && OKUREAD_HAS_AMD_WORKER == 1
    if(candidate.backend==Backend::amd){
        for(const auto file:amd::system_drivers)if(present(file.name))return true;
        return false;
    }
#endif
    return true;
}


constexpr std::wstring_view diagnostic(Backend backend) noexcept {
    for(const auto* worker:priority)if(worker->backend==backend)return worker->diagnostic;
    return {};
}

inline constexpr Build compiled{
#ifdef OKUREAD_DIRECTML_ONLY
    false,
#else
    true,
#endif
#ifdef OKUREAD_HAS_DIRECTML_WORKER
    true,
#else
    false,
#endif
#ifdef OKUREAD_HAS_VULKAN_WORKER
    true,
#else
    false,
#endif
#ifdef OKUREAD_HAS_CPU_WORKER
    true,
#else
    false,
#endif
    has_amd
};

// Development fixtures belong to their own worker and must never select
// a live capture backend, even when their process fails to start.
constexpr auto candidates(Build build, bool fixture, unsigned preferred=0) noexcept {
    auto result=priority;
    for(auto& worker:result)
        if(fixture ? worker!=&tensor : !(build.*worker->enabled))worker=nullptr;
    // A preference only changes the first attempt. A stale choice (for
    // example after a driver removal) keeps the remaining automatic order.
    if (!fixture && preferred) {
        for (std::size_t i=1; i<result.size(); ++i) {
            if (!result[i] || !result[i]->selectable() || static_cast<unsigned>(result[i]->backend)!=preferred) continue;
            const auto* first=result[i];
            for (; i; --i) result[i]=result[i-1];
            result[0]=first;
            break;
        }
    }
    return result;
}

// A backend may explicitly decline *before* readiness. A failed read,
// a cancellation, a damaged model or a timeout must never restart capture.
inline constexpr unsigned unavailable = 78;
constexpr WorkflowFailure unavailable_failure(Build build) noexcept {
    auto failure=WorkflowFailure::monitor_gpu;
    for(const auto* worker:candidates(build,false))if(worker)failure=worker->missing_device;
    return failure;
}
constexpr bool declined(const Worker& worker, unsigned exit_code) noexcept {
    return exit_code==unavailable || (worker.backend==Backend::tensorrt &&
        (exit_code==worker_exit_dll_not_found || exit_code==worker_exit_entry_point_not_found));
}
inline std::optional<WorkflowFailure> exit_failure(const Worker& worker, unsigned code) noexcept {
    if (worker.backend!=Backend::tensorrt &&
        (code==worker_exit_dll_not_found || code==worker_exit_entry_point_not_found))
        return WorkflowFailure::files;
    return failure_from_worker_exit(code);
}
constexpr bool unsupported_cuda(std::string_view error) noexcept {
    return error==worker_message::no_nvidia_gpu || error==worker_message::monitor_interop;
}
}
