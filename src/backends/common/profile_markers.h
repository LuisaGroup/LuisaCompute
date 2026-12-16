#pragma once

#include <atomic>
#include <cstdint>
#include <luisa/core/platform.h>

namespace luisa::compute::detail {

// Process-wide marker gate for profiler-visible names/labels (PIX events on DX,
// VK_EXT_debug_utils labels/names on Vulkan, NVTX ranges on CUDA).
//
// Markers are opt-in so regular execution does no allocation, locking, or
// driver call while profiling is disabled:
// LUISA_PROFILE_MARKERS unset -> off (zero-overhead regular path)
// LUISA_PROFILE_MARKERS=0/false/off/OFF  -> disabled
// LUISA_PROFILE_MARKERS=1/true/on/ON -> enabled
//
// An active DebugCapture scope forces markers on for its lifetime. The
// environment is read once and cached; the disabled hot path is one predicted
// branch on a relaxed atomic load.
enum class ProfileMarkerMode : uint8_t {
    DEFAULT,
    ON,
    OFF,
};

[[nodiscard]] inline ProfileMarkerMode profile_marker_mode() noexcept {
    static const auto mode = [] {
        auto value = luisa::get_environment_variable("LUISA_PROFILE_MARKERS");
        if (!value.has_value() || value->empty()) {
            return ProfileMarkerMode::DEFAULT;
        }
        auto flag = luisa::string_view{*value};
        if (flag == "0" || flag == "false" || flag == "FALSE" ||
            flag == "off" || flag == "OFF") {
            return ProfileMarkerMode::OFF;
        }
        if (flag == "1" || flag == "true" || flag == "TRUE" ||
            flag == "on" || flag == "ON") {
            return ProfileMarkerMode::ON;
        }
        return ProfileMarkerMode::DEFAULT;
    }();
    return mode;
}

// Capture scopes force profiler markers on for their lifetime even when the
// environment variable explicitly disabled them (profiling plan A2/A4).
namespace profile_marker_detail {
[[nodiscard]] inline std::atomic<uint32_t> &force_depth() noexcept {
    static std::atomic<uint32_t> depth{0u};
    return depth;
}
}// namespace profile_marker_detail

// RAII guard held by a backend capture scope. References are counted so nested
// scopes keep markers on until the outermost scope is destroyed.
struct ProfileMarkerForce {
    ProfileMarkerForce() noexcept {
        profile_marker_detail::force_depth().fetch_add(1u, std::memory_order_relaxed);
    }
    ~ProfileMarkerForce() noexcept {
        profile_marker_detail::force_depth().fetch_sub(1u, std::memory_order_acq_rel);
    }
    ProfileMarkerForce(const ProfileMarkerForce &) = delete;
    ProfileMarkerForce &operator=(const ProfileMarkerForce &) = delete;
};

// Resolves the gate. `default_enabled` lets a caller opt into markers when the
// variable is unset, but every runtime hot path uses the zero-overhead `false`
// default so a normal (non-profiled) run skips all marker work.
[[nodiscard]] inline bool profile_markers_enabled(bool default_enabled = false) noexcept {
    if (profile_marker_detail::force_depth().load(std::memory_order_relaxed) != 0u) [[unlikely]] {
        return true;
    }
    switch (profile_marker_mode()) {
        case ProfileMarkerMode::ON: return true;
        case ProfileMarkerMode::OFF: return false;
        case ProfileMarkerMode::DEFAULT: break;
    }
    return default_enabled;
}

}// namespace luisa::compute::detail
