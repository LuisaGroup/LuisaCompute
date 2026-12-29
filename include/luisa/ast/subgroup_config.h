#pragma once

#include <cstdint>

namespace luisa::compute {

enum class SubgroupSizeMode : uint8_t {
    Auto = 0u,
    Required = 1u,
    Hint = 2u,
};

struct SubgroupConfig {
    SubgroupSizeMode mode{SubgroupSizeMode::Auto};
    uint8_t min_lanes{0u};
    uint8_t max_lanes{0u};
    uint8_t preferred_lanes{0u};
    bool require_full_subgroups{false};
    [[nodiscard]] constexpr bool operator==(const SubgroupConfig &) const noexcept = default;
    [[nodiscard]] constexpr bool is_range() const noexcept { return max_lanes > min_lanes; }
    [[nodiscard]] constexpr bool has_size_request() const noexcept {
        return mode != SubgroupSizeMode::Auto && (min_lanes != 0u || max_lanes != 0u || preferred_lanes != 0u);
    }
    [[nodiscard]] constexpr uint8_t single_lane_count() const noexcept {
        if (mode == SubgroupSizeMode::Auto || min_lanes == 0u) { return 0u; }
        if (max_lanes == 0u || max_lanes == min_lanes) { return min_lanes; }
        return 0u;
    }
};

[[nodiscard]] constexpr bool is_valid_subgroup_lane_count(uint8_t lanes) noexcept {
    return lanes == 0u || lanes == 1u || lanes == 2u ||
           (lanes >= 4u && lanes <= 128u &&
            (static_cast<uint32_t>(lanes) & (static_cast<uint32_t>(lanes) - 1u)) == 0u);
}

[[nodiscard]] constexpr bool is_valid_subgroup_config(const SubgroupConfig &config) noexcept {
    if (static_cast<uint8_t>(config.mode) > static_cast<uint8_t>(SubgroupSizeMode::Hint)) {
        return false;
    }
    if (!is_valid_subgroup_lane_count(config.min_lanes) ||
        !is_valid_subgroup_lane_count(config.max_lanes) ||
        !is_valid_subgroup_lane_count(config.preferred_lanes)) {
        return false;
    }
    if (config.min_lanes != 0u && config.max_lanes != 0u &&
        config.min_lanes > config.max_lanes) {
        return false;
    }
    if (config.preferred_lanes != 0u) {
        if (config.min_lanes != 0u && config.preferred_lanes < config.min_lanes) {
            return false;
        }
        if (config.max_lanes != 0u && config.preferred_lanes > config.max_lanes) {
            return false;
        }
    }
    return true;
}

}// namespace luisa::compute
