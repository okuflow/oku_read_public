#pragma once
// Window-free benchmark telemetry. DXGI counts process allocations on this
// adapter. PDH reports the busiest GPU engine of this process over the
// page's entire run and, separately, the repeated reads after the first.
#include <windows.h>
#include <dxgi1_6.h>
#include <pdh.h>
#include <wrl/client.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <format>
#include <string>
#include <thread>
#include <vector>

namespace okuread::bench {

class AdapterMetrics {
public:
    explicit AdapterMetrics(LUID id) {
        Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
            (void)factory->EnumAdapterByLuid(id, IID_PPV_ARGS(&adapter_));
        // A translated Windows installation may have no GPU counter set.
        prefix_ = std::format(L"pid_{}_luid_0x{:08X}_0x{:08X}_", GetCurrentProcessId(),
                              static_cast<unsigned>(id.HighPart), id.LowPart);
        all_.begin();
        if (adapter_) {
            sampler_ = std::jthread([this](std::stop_token stop) {
                do {
                    sample();
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                } while (!stop.stop_requested());
            });
        }
    }

    void begin_warm() { warm_.begin(); }

    // Return additional members for the page JSON record. Omit unavailable
    // counters instead of treating a missing measurement as zero.
    std::string finish() {
        if (sampler_.joinable()) sampler_.request_stop();
        const auto warm = utilization(warm_);
        const auto busy = utilization(all_);
        if (sampler_.joinable()) sampler_.join();
        std::string result;
        if (adapter_ && sample()) {
            result = std::format(",\"local_mib\":{:.2f},\"nonlocal_mib\":{:.2f},\"peak_mib\":{:.2f},"
                                 "\"peak_local_mib\":{:.2f},\"peak_nonlocal_mib\":{:.2f}",
                                 local_, nonlocal_, peak_, peak_local_, peak_nonlocal_);
        }
        if (busy >= 0) result += std::format(",\"gpu_busy_percent\":{:.2f}", busy);
        if (warm >= 0) result += std::format(",\"warm_gpu_busy_percent\":{:.2f}", warm);
        return result;
    }

private:
    struct Interval {
        PDH_HQUERY query{};
        PDH_HCOUNTER counter{};
        bool ready{};
        Interval() = default;
        Interval(const Interval&) = delete;
        Interval& operator=(const Interval&) = delete;
        ~Interval() { if (query) PdhCloseQuery(query); }

        void begin() {
            if (!query && PdhOpenQueryW(nullptr, 0, &query) == ERROR_SUCCESS &&
                PdhAddEnglishCounterW(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &counter) == ERROR_SUCCESS)
                ready = PdhCollectQueryData(query) == ERROR_SUCCESS;
        }
    };

    double utilization(const Interval& interval) const {
        if (!interval.ready || PdhCollectQueryData(interval.query) != ERROR_SUCCESS) return -1;
        DWORD bytes{}, count{};
        (void)PdhGetFormattedCounterArrayW(interval.counter, PDH_FMT_DOUBLE, &bytes, &count, nullptr);
        if (bytes == 0 || bytes > 16*1024*1024) return -1;
        std::vector<std::byte> storage(bytes);
        auto* data = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(storage.data());
        if (PdhGetFormattedCounterArrayW(interval.counter, PDH_FMT_DOUBLE, &bytes, &count, data) != ERROR_SUCCESS) return -1;
        double result = -1;
        for (DWORD i=0; i<count; ++i) {
            const auto& value = data[i].FmtValue;
            if (data[i].szName && _wcsnicmp(data[i].szName, prefix_.c_str(), prefix_.size()) == 0 &&
                value.CStatus <= 1 && value.doubleValue >= 0 && value.doubleValue <= 100)
                result = std::max(result, value.doubleValue);
        }
        return result;
    }

    bool sample() {
        DXGI_QUERY_VIDEO_MEMORY_INFO local{}, remote{};
        if (FAILED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
            FAILED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &remote))) return false;
        local_ = static_cast<double>(local.CurrentUsage) / (1u<<20);
        nonlocal_ = static_cast<double>(remote.CurrentUsage) / (1u<<20);
        peak_ = std::max(peak_, local_ + nonlocal_);
        peak_local_ = std::max(peak_local_, local_);
        peak_nonlocal_ = std::max(peak_nonlocal_, nonlocal_);
        return true;
    }

    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter_;
    std::wstring prefix_;
    Interval all_, warm_;
    double local_{}, nonlocal_{}, peak_{}, peak_local_{}, peak_nonlocal_{};
    std::jthread sampler_;
};

} // namespace okuread::bench
