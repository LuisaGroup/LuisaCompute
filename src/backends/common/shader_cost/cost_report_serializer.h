#pragma once

#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/vstl/string_builder.h>

#include "shader_cost_types.h"

namespace lc::cost {

class CostReportJsonWriter final {
    vstd::StringBuilder _sb;
    bool _need_comma[32]{};
    bool _in_object[32]{};
    uint32_t _depth{0u};
    bool _expect_value{false};

    void _indent() noexcept;
    void _before_value() noexcept;
    void _raw(luisa::string_view text) noexcept;
    void _raw_char(char c) noexcept;
    void _write_quoted(luisa::string_view s) noexcept;

public:
    CostReportJsonWriter() noexcept { _sb.reserve(16384u); }

    void write_escaped(luisa::string_view s) noexcept;
    void key(luisa::string_view k) noexcept;
    void value(luisa::string_view s) noexcept;
    void value(const char *s) noexcept { value(luisa::string_view{s == nullptr ? "" : s}); }
    void value(bool b) noexcept;
    void value(int64_t v) noexcept;
    void value(uint64_t v) noexcept;
    void value(int32_t v) noexcept { value(static_cast<int64_t>(v)); }
    void value(uint32_t v) noexcept { value(static_cast<uint64_t>(v)); }
    void value(double v) noexcept;
    void value_null() noexcept;
    void begin_object() noexcept;
    void end_object() noexcept;
    void begin_array() noexcept;
    void end_array() noexcept;

    [[nodiscard]] vstd::string_view view() const noexcept { return _sb.view(); }
    [[nodiscard]] vstd::StringBuilder take() && noexcept { return std::move(_sb); }
};

[[nodiscard]] vstd::StringBuilder serialize_kernel_stats_report(
    const KernelStatsReport &report) noexcept;

[[nodiscard]] bool write_raster_stats_report_to_file(const KernelStatsReport &vertex, const KernelStatsReport &fragment, luisa::string_view path) noexcept;

[[nodiscard]] bool write_kernel_stats_report_to_file(
    const KernelStatsReport &report,
    luisa::string_view stats_file_path) noexcept;

}// namespace lc::cost
