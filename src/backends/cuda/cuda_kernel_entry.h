#pragma once

#include <cstdint>
#include <cstdio>

#include <luisa/core/stl/string.h>

namespace luisa::compute::cuda {

// Unique CUDA entry point name for a compute DSL kernel.
//
// Before this helper every DSL kernel was compiled as `kernel_main`, so ncu -k
// filtering, nsys kernel sums and NVTX ranges could not tell two kernels in one
// process apart. The symbol now carries the same 64-bit kernel hash used by the
// Vulkan/DX shader caches plus a sanitized `ShaderOption::name` (when present):
//
//     luisa_kernel_<sanitized-name>_<hash16>
//     luisa_kernel_<hash16>
//
// The sanitized prefix is for human readability only; the hash suffix keeps the
// name deterministic and collision-free. This header is dependency-light so the
// host-only unit test can include it without the CUDA backend or a driver.
inline constexpr size_t cuda_kernel_entry_name_max_prefix = 48u;

[[nodiscard]] inline luisa::string make_cuda_kernel_entry_name(
    uint64_t kernel_hash, luisa::string_view option_name = {}) noexcept {
    luisa::string result{"luisa_kernel_"};
    if (!option_name.empty()) {
        luisa::string sanitized;
        sanitized.reserve(option_name.size() < cuda_kernel_entry_name_max_prefix ?
                              option_name.size() :
                              cuda_kernel_entry_name_max_prefix);
        for (auto c : option_name) {
            if (sanitized.size() >= cuda_kernel_entry_name_max_prefix) { break; }
            auto keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_';
            auto ch = keep ? c : '_';
            if (ch == '_' && (sanitized.empty() ||
                              sanitized.back() == '_')) {
                continue;
            }
            sanitized.push_back(ch);
        }
        while (!sanitized.empty() && sanitized.back() == '_') {
            sanitized.pop_back();
        }
        if (!sanitized.empty()) {
            result.append(sanitized);
            result.push_back('_');
        }
    }
    char suffix[32]{};
    std::snprintf(suffix, sizeof(suffix), "%016llx",
                  static_cast<unsigned long long>(kernel_hash));
    result.append(suffix);
    return result;
}

}// namespace luisa::compute::cuda