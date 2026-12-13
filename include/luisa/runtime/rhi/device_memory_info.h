#pragma once

#include <bit>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <luisa/core/stl/string.h>

namespace luisa::compute {

// A best-effort snapshot for the device bound to DeviceInterface. All byte
// counts are unsigned. Missing fields are unknown, including on older plugins.
// A reported zero is meaningful. Querying does not reserve memory or drain a stream.
struct DeviceMemoryInfo {
    static constexpr luisa::string_view query_name = "memory_info.v1";

    // Runtime capacity and available space. For Vulkan these refer to one
    // usable heap of each kind, never a sum of aliased memory types.
    std::optional<uint64_t> total_bytes;
    std::optional<uint64_t> free_bytes;
    std::optional<uint64_t> nonlocal_free_bytes;
    // Process budgets and current charges. A budget may fall below usage.
    std::optional<uint64_t> local_budget_bytes;
    std::optional<uint64_t> local_usage_bytes;
    std::optional<uint64_t> nonlocal_budget_bytes;
    std::optional<uint64_t> nonlocal_usage_bytes;
    // Upper bound from available host RAM, commit and address space.
    std::optional<uint64_t> system_available_bytes;
    std::optional<uint64_t> blas_allocation_alignment_bytes;
    std::optional<uint64_t> adapter_luid;
    std::optional<uint64_t> discrete_host_mapping; // 0 or 1

private:
    struct Field {
        std::string_view key;
        std::optional<uint64_t> DeviceMemoryInfo::*member;
    };
    static constexpr Field fields[] = {
        {"total_bytes", &DeviceMemoryInfo::total_bytes},
        {"free_bytes", &DeviceMemoryInfo::free_bytes},
        {"nonlocal_free_bytes", &DeviceMemoryInfo::nonlocal_free_bytes},
        {"local_budget_bytes", &DeviceMemoryInfo::local_budget_bytes},
        {"local_usage_bytes", &DeviceMemoryInfo::local_usage_bytes},
        {"nonlocal_budget_bytes", &DeviceMemoryInfo::nonlocal_budget_bytes},
        {"nonlocal_usage_bytes", &DeviceMemoryInfo::nonlocal_usage_bytes},
        {"system_available_bytes", &DeviceMemoryInfo::system_available_bytes},
        {"blas_allocation_alignment_bytes", &DeviceMemoryInfo::blas_allocation_alignment_bytes},
        {"adapter_luid", &DeviceMemoryInfo::adapter_luid},
        {"discrete_host_mapping", &DeviceMemoryInfo::discrete_host_mapping}};

public:
    // The query key selects the schema version. New optional fields can be
    // appended to v1. Only the existing query string crosses the plugin boundary.
    [[nodiscard]] luisa::string encode() const noexcept {
        luisa::string text;
        for (auto field : fields) {
            if (auto value = this->*field.member) {
                char digits[20];
                auto end = std::to_chars(digits, digits + sizeof(digits), *value).ptr;
                if (!text.empty()) { text.push_back(' '); }
                text.append(field.key.data(), field.key.size());
                text.push_back('=');
                text.append(digits, static_cast<size_t>(end - digits));
            }
        }
        return text;
    }

    [[nodiscard]] static std::optional<DeviceMemoryInfo> decode(std::string_view text) noexcept {
        DeviceMemoryInfo result;
        bool known = false;
        while (!text.empty()) {
            auto space = text.find(' ');
            auto pair = text.substr(0, space);
            auto separator = pair.find('=');
            if (separator == 0u || separator == std::string_view::npos) { return {}; }
            auto key = pair.substr(0, separator);
            auto digits = pair.substr(separator + 1u);
            uint64_t value{};
            auto end = digits.data() + digits.size();
            auto parsed = std::from_chars(digits.data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end) { return {}; }
            for (auto field : fields) {
                if (field.key == key) {
                    auto &dst = result.*field.member;
                    if (dst.has_value()) { return {}; }
                    dst = value;
                    known = true;
                    break;
                }
            }
            if (space == std::string_view::npos) { break; }
            text.remove_prefix(space + 1u);
        }
        if (!known || result.discrete_host_mapping.value_or(0u) > 1u ||
            (result.blas_allocation_alignment_bytes &&
             !std::has_single_bit(*result.blas_allocation_alignment_bytes)) ||
            (result.total_bytes && result.free_bytes && *result.free_bytes > *result.total_bytes)) { return {}; }
        return result;
    }
};

}// namespace luisa::compute
