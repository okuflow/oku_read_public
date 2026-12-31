#pragma once

#include <array>

namespace okuread::amd {

// The broker only checks for these names in System32. Loading the library
// and checking its ABI, device and interop are the worker's responsibility.
struct DriverFile {
    int major;
    const wchar_t* name;
};
inline constexpr std::array system_drivers{
    DriverFile{7, L"amdhip64_7.dll"},
    DriverFile{6, L"amdhip64_6.dll"},
};

} // namespace okuread::amd
