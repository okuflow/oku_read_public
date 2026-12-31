#pragma once

#include "../gpu/queue_receipt.hpp"
#include <optional>

namespace okuread::amd::detail {

using gpu_fence::gpu_fault;
using gpu_fence::queue_receipt;

// A wait may report an earlier asynchronous error. Require an independent
// successful wait before propagating that original error to the caller.
template<class Wait>
[[nodiscard]] std::optional<int> stream_receipt(Wait wait) noexcept {
    const int status = wait();
    if (status && wait()) return std::nullopt;
    return status;
}

} // namespace okuread::amd::detail
