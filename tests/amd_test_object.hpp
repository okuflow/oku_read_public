#pragma once

#include "okuread/amd_hip_runtime.hpp"
#ifdef OKUREAD_AMD_EMBEDDED_TEST_OBJECTS
#include "amd/objects.hpp"
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <array>
#include <fstream>
#include <iostream>
#include <optional>
#include <vector>

namespace okuread::amd::test {

// Share the worker protocol's opt-in strict hardware check.
inline int unavailable(std::string_view reason) {
    if (GetEnvironmentVariableW(L"OKUREAD_DIRECTML_REQUIRE_EXECUTION", nullptr, 0))
        throw std::runtime_error("AMD execution required: " + std::string(reason));
    std::cout << "SKIP " << reason << '\n';
    return 77;
}

inline std::vector<std::byte> read_object(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::streamoff>(file.tellg());
    if (size <= 64 || size >= 1024 * 1024) throw std::runtime_error("Missing or invalid HIP test object.");
    std::vector<std::byte> code(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size)) throw std::runtime_error("HIP object read failed.");
    return code;
}

template<class Probe>
int run(int argc, [[maybe_unused]] char** argv, Probe probe) {
#ifdef OKUREAD_AMD_EMBEDDED_TEST_OBJECTS
    if (argc != 1) throw std::invalid_argument("This build uses embedded test objects only.");
    const auto targets = compiled_targets();
    if (targets.empty()) throw std::runtime_error("Missing AMD test objects.");
    for (auto target : targets)
        if (target.empty() || code_architecture(code_object(target)) != target)
            throw std::runtime_error("Invalid embedded AMD test object.");
#else
    // Standalone developer builds accept a trusted local verify_vector.hsaco.
    if (argc != 2) throw std::invalid_argument("Supply verify_vector.hsaco.");
    const auto code = read_object(argv[1]);
    const std::array targets{code_architecture(code)};
    if (targets.front().empty()) throw std::runtime_error("Unsupported AMD HIP test object.");
#endif
    std::optional<Runtime> rt;
    try {
        rt.emplace(targets, 0);
    } catch (const NoDeviceError& error) {
        return unavailable(error.what());
    }
    // A runtime decline after initial selection is a test failure.
#ifdef OKUREAD_AMD_EMBEDDED_TEST_OBJECTS
    const auto code = code_object(rt->info().architecture);
#endif
    return probe(*rt, std::span<const std::byte>(code));
}

} // namespace okuread::amd::test
