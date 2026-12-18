#pragma once

#include <luisa/runtime/rhi/device_query_fields.h>
#include <cstdint>
#include <optional>
#include <string_view>
#include <luisa/core/stl/string.h>

namespace luisa::compute {

// Static execution properties. Queries use the existing DeviceInterface ABI.
// Absence is conservative: no optional optimization or shortened lifetime.
struct DeviceExecutionInfo {
    static constexpr luisa::string_view query_name = "execution_info.v1";
    enum struct Model : uint8_t { UNKNOWN, SCALAR_CPU, VECTOR_CPU, GPU };
    Model model{Model::UNKNOWN};
    // Immutable procedural BLASes own their traversal data after build.
    bool independent_procedural_bounds{};
    // Number of bytes in one native instance update, or 0 if unknown.
    uint32_t instance_update_stride{};
    // The device accepts a separate driver pipeline optimization setting.
    bool driver_pipeline_optimization{};

    // Timeline labels/markers and batched copy commands are optional.
    bool timeline_active{};
    bool batch_copy_cmd{};
    // Separate capability: accepting a list-end timeline signal is independent
    // of the way a backend submits buffer-to-texture regions.
    bool stream_signal_event_cmd{};

private:
    struct Flag {
        std::string_view key;
        bool DeviceExecutionInfo::*member;
    };
    static constexpr Flag flags[] = {
        {"independent_procedural_bounds", &DeviceExecutionInfo::independent_procedural_bounds},
        {"driver_pipeline_optimization", &DeviceExecutionInfo::driver_pipeline_optimization},
        {"timeline_active", &DeviceExecutionInfo::timeline_active},
        {"batch_copy_cmd", &DeviceExecutionInfo::batch_copy_cmd},
        {"stream_signal_event_cmd", &DeviceExecutionInfo::stream_signal_event_cmd}};

public:
    [[nodiscard]] luisa::string encode() const noexcept {
        luisa::string text;
        detail::append_query_field(text, "model", static_cast<uint32_t>(model));
        detail::append_query_field(text, "instance_update_stride", instance_update_stride);
        for (auto field : flags) { detail::append_query_field(text, field.key, this->*field.member); }
        return text;
    }

    [[nodiscard]] static std::optional<DeviceExecutionInfo> decode(std::string_view text) noexcept {
        DeviceExecutionInfo info;
        unsigned seen = 0u;
        auto valid = detail::parse_query_fields(text, [&](std::string_view key, uint64_t value) noexcept {
            unsigned bit = 1u;
            if (key == "model") {
                if (value > static_cast<uint32_t>(Model::GPU)) { return false; }
                info.model = static_cast<Model>(value);
            } else if (key == "instance_update_stride") {
                if (value > UINT32_MAX) { return false; }
                info.instance_update_stride = static_cast<uint32_t>(value);
                bit = 2u;
            } else {
                bit = 4u;
                for (auto field : flags) {
                    if (key == field.key) {
                        if (value > 1u || (seen & bit)) { return false; }
                        info.*field.member = value != 0u;
                        seen |= bit;
                        break;
                    }
                    bit <<= 1u;
                }
                return true;
            }
            if (seen & bit) { return false; }
            seen |= bit;
            return true;
        });
        if (!valid || !(seen & 1u)) { return {}; }
        return info;
    }
};

}// namespace luisa::compute
