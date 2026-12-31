#pragma once

#include <cstdint>

#include <luisa/ast/op.h>
#include <luisa/core/stl/string.h>

namespace lc::vk::detail {

// Native XIR-to-SPIR-V is the normal Vulkan user-compute path. These are the
// explicitly unsupported AST features that still require the compatibility
// HLSL path; internal Vulkan builtins are outside this routing contract.
// The numbering is a persisted contract (a reason bit may be encoded in a
// shader-artifact decision), so bits are never renumbered: 1u << 2u was free and
// is taken by FALLBACK_RTX.
enum class UserComputeHlslFallbackReason : uint32_t {
    NATIVE_INCLUDE = 1u << 0u,
    PRINTING = 1u << 1u,
    FALLBACK_RTX = 1u << 2u,
    ASYNC_COPY = 1u << 3u,
    MOTION_BLUR = 1u << 4u,
    ACCEL_SIZE = 1u << 5u,
    BFLOAT16 = 1u << 6u,
    RAY_QUERY_CLUSTER_ID = 1u << 7u,
};

using UserComputeHlslFallbackReasonMask = uint32_t;

struct UserComputeCodegenRequirements {
    bool native_include{};
    bool printing{};
    bool async_copy{};
    bool motion_blur{};
    // The kernel queries `accel.size()` (CallOp::ACCEL_SIZE): the native
    // XIR-to-SPIR-V route has no such instruction, so the kernel takes the
    // compatibility HLSL route, where the query reads a host-injected
    // validation slot (one `uint32` per validation resource in the argument
    // block trailer, see `Shader::validation_count()`).
    bool accel_size{};
    // The device answers ray tracing with the software fallback
    // (`VulkanDeviceConfigExt::use_fallback_rtx()` or a physical device without
    // hardware ray tracing) *and* this kernel traces rays. The traversal of a
    // fallback acceleration structure lives in the shared HLSL text
    // (src/backends/common/hlsl/builtin/fallback_rtx_header.bytes), which only
    // the compatibility HLSL-to-SPIR-V route compiles: the native XIR-to-SPIR-V
    // route can only emit the hardware OpRayQuery/trace operations.
    bool fallback_rtx{};
      // The native XIR-to-SPIR-V route lowers BF16 through the native
      // VK_KHR_shader_bfloat16 type when available, or through the exact
      // software (Int16) representation otherwise. The field is kept for
      // persisted route compatibility and tests, but no longer routes a BF16
      // kernel to HLSL by itself.
      bool bfloat16{};
    // The kernel reads the cluster ID of a ray-query intersection
    // (CallOp::RAY_QUERY_CLUSTER_ID): the read is
    // OpRayQueryGetIntersectionClusterIdNV
    // (SPV_NV_cluster_acceleration_structure), which the native XIR-to-SPIR-V
    // route does not emit.  The compatibility HLSL route lowers the operation to
    // the accessor declared in
    // src/backends/common/hlsl/builtin/hlsl_header.bytes.
    bool ray_query_cluster_id{};
};

struct UserComputeCodegenRoute {
    UserComputeHlslFallbackReasonMask hlsl_fallback_reasons{};

    [[nodiscard]] constexpr bool uses_native_xir_spirv() const noexcept {
        return hlsl_fallback_reasons == 0u;
    }

    [[nodiscard]] constexpr bool requires_hlsl_fallback() const noexcept {
        return !uses_native_xir_spirv();
    }

    [[nodiscard]] constexpr bool contains(
        UserComputeHlslFallbackReason reason) const noexcept {
        return (hlsl_fallback_reasons & static_cast<uint32_t>(reason)) != 0u;
    }
};

enum class RequiredNativeXirSpirvStatus : uint8_t {
    SATISFIED,
    NATIVE_CODEGEN_UNAVAILABLE,
    HLSL_FALLBACK_REQUIRED,
};

struct RequiredNativeXirSpirvPlan {
    RequiredNativeXirSpirvStatus status{
        RequiredNativeXirSpirvStatus::SATISFIED};

    [[nodiscard]] constexpr bool satisfied() const noexcept {
        return status == RequiredNativeXirSpirvStatus::SATISFIED;
    }
};

[[nodiscard]] constexpr RequiredNativeXirSpirvPlan
plan_required_native_xir_spirv(
    bool required, bool native_codegen_compiled,
    UserComputeCodegenRoute route = {}) noexcept {
    if (!required) { return {}; }
    if (!native_codegen_compiled) {
        return {.status =
                    RequiredNativeXirSpirvStatus::NATIVE_CODEGEN_UNAVAILABLE};
    }
    if (route.requires_hlsl_fallback()) {
        return {.status =
                    RequiredNativeXirSpirvStatus::HLSL_FALLBACK_REQUIRED};
    }
    return {};
}

[[nodiscard]] constexpr UserComputeCodegenRoute
plan_user_compute_codegen_route(
    UserComputeCodegenRequirements requirements) noexcept {
    auto reasons = UserComputeHlslFallbackReasonMask{};
    auto add = [&](bool enabled,
                   UserComputeHlslFallbackReason reason) constexpr noexcept {
        if (enabled) { reasons |= static_cast<uint32_t>(reason); }
    };
    add(requirements.native_include,
        UserComputeHlslFallbackReason::NATIVE_INCLUDE);
    // PRINTING is implemented by native XIR-to-SPIR-V with the same record ABI
    // as the compatibility path. Keep its persisted reason bit for old artifact
    // decisions, but never route a new print-only kernel away from native code.
    add(requirements.fallback_rtx,
        UserComputeHlslFallbackReason::FALLBACK_RTX);
    add(requirements.async_copy,
        UserComputeHlslFallbackReason::ASYNC_COPY);
    add(requirements.motion_blur,
        UserComputeHlslFallbackReason::MOTION_BLUR);
      // ACCEL_SIZE reads the native instance-buffer runtime-array length.
      // BF16 is lowered natively (native VK_KHR_shader_bfloat16 or exact Int16
      // software fallback), so the persisted BFLOAT16 reason bit stays in the
      // enum for old artifacts but is no longer emitted for new kernels.
      add(requirements.ray_query_cluster_id,
        UserComputeHlslFallbackReason::RAY_QUERY_CLUSTER_ID);
    return {.hlsl_fallback_reasons = reasons};
}

[[nodiscard]] constexpr luisa::string_view
user_compute_hlsl_fallback_reason_name(
    UserComputeHlslFallbackReason reason) noexcept {
    using namespace std::string_view_literals;
    switch (reason) {
        case UserComputeHlslFallbackReason::NATIVE_INCLUDE:
            return "native include"sv;
        case UserComputeHlslFallbackReason::PRINTING:
            return "printing"sv;
        case UserComputeHlslFallbackReason::FALLBACK_RTX:
            return "software (fallback) ray tracing"sv;
        case UserComputeHlslFallbackReason::ASYNC_COPY:
            return "async copy"sv;
        case UserComputeHlslFallbackReason::MOTION_BLUR:
            return "motion blur"sv;
        case UserComputeHlslFallbackReason::ACCEL_SIZE:
            return "accel size"sv;
        case UserComputeHlslFallbackReason::BFLOAT16:
            return "software BF16 (device has no shaderBFloat16Type)"sv;
        case UserComputeHlslFallbackReason::RAY_QUERY_CLUSTER_ID:
            return "ray-query cluster ID"sv;
    }
    return "unknown"sv;
}

}// namespace lc::vk::detail
