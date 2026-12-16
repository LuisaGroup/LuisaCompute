#pragma once

#include <charconv>
#include <cstdint>
#include <string_view>
#include <luisa/core/stl/string.h>

namespace luisa::compute::detail {

// The versioned query name selects the schema. The wire format is shared
// by numeric queries so a plugin can add optional fields independently.
inline void append_query_field(luisa::string &text, std::string_view key, uint64_t value) noexcept {
    char digits[20];
    auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    if (!text.empty()) { text.push_back(' '); }
    text.append(key.data(), key.size());
    text.push_back('=');
    text.append(digits, static_cast<size_t>(end - digits));
}

template<typename F>
[[nodiscard]] inline bool parse_query_fields(std::string_view text, F &&consume) noexcept {
    while (!text.empty()) {
        auto space = text.find(' ');
        auto pair = text.substr(0, space);
        auto separator = pair.find('=');
        if (separator == 0u || separator == std::string_view::npos) { return false; }
        auto key = pair.substr(0, separator);
        auto digits = pair.substr(separator + 1u);
        uint64_t value{};
        auto end = digits.data() + digits.size();
        auto parsed = std::from_chars(digits.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !consume(key, value)) { return false; }
        if (space == std::string_view::npos) { break; }
        text.remove_prefix(space + 1u);
    }
    return true;
}

}// namespace luisa::compute::detail
