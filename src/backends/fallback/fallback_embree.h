#pragma once

#include "fallback_embree_packet_support.h"

#if LUISA_COMPUTE_FALLBACK_EMBREE_VERSION == 3
#include <embree3/rtcore.h>
#else
#include <embree4/rtcore.h>
#endif

#include <cstdlib>

#include <luisa/runtime/rhi/resource.h>

namespace luisa::compute::fallback {

// Spatial splits keep BLAS build costs predictable for the packet ray query
// kernels; LUISA_FALLBACK_MESH_SBVH=0 restores plain binned SAH builds.
[[nodiscard]] inline bool fallback_mesh_sbvh_enabled() noexcept {
    if (const char *env = std::getenv("LUISA_FALLBACK_MESH_SBVH");
        env != nullptr && env[0] != '\0') {
        return env[0] != '0';
    }
    return true;
}

[[nodiscard]] inline auto fallback_embree_native_ray_packet_support(
    RTCDevice device) noexcept {
    return FallbackEmbreeNativeRayPacketSupport{
        .w4 = rtcGetDeviceProperty(
                  device,
                  RTC_DEVICE_PROPERTY_NATIVE_RAY4_SUPPORTED) != 0,
        .w8 = rtcGetDeviceProperty(
                  device,
                  RTC_DEVICE_PROPERTY_NATIVE_RAY8_SUPPORTED) != 0,
        .w16 = rtcGetDeviceProperty(
                   device,
                   RTC_DEVICE_PROPERTY_NATIVE_RAY16_SUPPORTED) != 0,
    };
}

inline void fallback_geometry_enable_argument_filter(
    RTCGeometry geometry) noexcept {
#if LUISA_COMPUTE_FALLBACK_EMBREE_VERSION != 3
    rtcSetGeometryEnableFilterFunctionFromArguments(geometry, true);
#else
    static_cast<void>(geometry);
#endif
}

[[nodiscard]] inline RTCBuildQuality fallback_triangle_geometry_build_quality(
    const AccelOption &option) noexcept {
    if (option.allow_update) { return RTC_BUILD_QUALITY_LOW; }
    if (option.hint == AccelOption::UsageHint::FAST_TRACE &&
        !option.motion && fallback_mesh_sbvh_enabled()) {
        return RTC_BUILD_QUALITY_HIGH;
    }
    return RTC_BUILD_QUALITY_MEDIUM;
}

inline void fallback_accel_set_flags(
    RTCScene scene, const AccelOption &option) noexcept {
    auto flags = static_cast<unsigned>(RTC_SCENE_FLAG_ROBUST);
#if LUISA_COMPUTE_FALLBACK_EMBREE_VERSION == 3
    flags |= RTC_SCENE_FLAG_CONTEXT_FILTER_FUNCTION;
#else
    flags |= RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS;
#endif
    if (option.allow_compaction) { flags |= RTC_SCENE_FLAG_COMPACT; }
    if (option.allow_update) { flags |= RTC_SCENE_FLAG_DYNAMIC; }
    rtcSetSceneFlags(scene, static_cast<RTCSceneFlags>(flags));
    if (option.allow_update) {
        rtcSetSceneBuildQuality(scene, RTC_BUILD_QUALITY_LOW);
        return;
    }
    rtcSetSceneBuildQuality(
        scene,
        option.hint == AccelOption::UsageHint::FAST_TRACE ?
            RTC_BUILD_QUALITY_HIGH :
            RTC_BUILD_QUALITY_MEDIUM);
}

}// namespace luisa::compute::fallback
