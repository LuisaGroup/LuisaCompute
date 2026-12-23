#pragma once

#include <cstdint>

#include <luisa/core/stl/string.h>

namespace lc::vk::detail {

inline constexpr auto kCooperativeVectorExtensionNV = "VK_NV_cooperative_vector";
inline constexpr auto kCooperativeVectorExtensionEXT = "VK_EXT_cooperative_vector";

// VK_NV_cooperative_vector and VK_EXT_cooperative_vector are distinct Vulkan
// features with distinct SPIR-V capabilities and instruction encodings. The
// backend selects at most one of them for a logical device.
enum class CooperativeVectorExtension : uint8_t {
    Disabled,
    NV,
    EXT,
};

[[nodiscard]] constexpr const char *
cooperative_vector_extension_name(CooperativeVectorExtension extension) noexcept {
    switch (extension) {
        case CooperativeVectorExtension::Disabled: return nullptr;
        case CooperativeVectorExtension::NV: return kCooperativeVectorExtensionNV;
        case CooperativeVectorExtension::EXT: return kCooperativeVectorExtensionEXT;
    }
    return nullptr;
}

// Raw physical-device and prerequisite inputs to the cooperative-vector
// negotiation. Every field is a physical fact or a negotiation decision already
// made by the registry, so the planner itself is a pure constexpr function and
// can be unit-tested on the host without a Vulkan device.
struct CooperativeVectorPlanInput {
    // An imported logical device cannot attest its enabled feature chain or
    // extension list, so nothing may be inferred for it.
    bool is_imported_device{false};

    // VK_NV_cooperative_vector physical support. `nv_extension_supported`,
    // `nv_feature_supported` (VkPhysicalDeviceCooperativeVectorFeaturesNV::
    // cooperativeVector) and `nv_compute_stage_supported` (compute bit in the
    // properties' supported stage mask) must all hold.
    bool nv_extension_supported{false};
    bool nv_feature_supported{false};
    bool nv_compute_stage_supported{false};

    // VK_EXT_cooperative_vector physical support. Same three independent facts.
    bool ext_extension_supported{false};
    bool ext_feature_supported{false};
    bool ext_compute_stage_supported{false};

    // Shared SPIR-V prerequisites:
    //  - vulkanMemoryModel + vulkanMemoryModelDeviceScope, required by both the
    //    NV and EXT cooperative-vector memory operations;
    //  - VK_EXT_shader_replicated_composites, used for splat construction.
    bool vulkan_memory_model_supported{false};
    bool replicated_composites_enabled{false};

    // VK_EXT_shader_long_vector enabled on the logical device. Needed only for
    // EXT cooperative vectors with more than four components; core
    // OpTypeVector covers 2..4 components without it.
    bool shader_long_vector_enabled{false};

    // VK_EXT_cooperative_vector training support
    // (VkPhysicalDeviceCooperativeVectorFeaturesEXT::cooperativeVectorTraining).
    bool ext_training_supported{false};
    // VkPhysicalDeviceCooperativeVectorPropertiesEXT::maxCooperativeVectorComponents.
    uint32_t ext_max_components{0u};
};

struct CooperativeVectorPlan {
    CooperativeVectorExtension selected_extension{CooperativeVectorExtension::Disabled};

    bool nv_physical_support{false};
    bool nv_enabled{false};

    bool ext_physical_support{false};
    bool ext_enabled{false};
    bool ext_training_enabled{false};
    bool ext_long_vector_enabled{false};
    uint32_t ext_max_components{0u};

    [[nodiscard]] constexpr const char *selected_extension_name() const noexcept {
        return cooperative_vector_extension_name(selected_extension);
    }
    [[nodiscard]] constexpr bool any_enabled() const noexcept {
        return nv_enabled || ext_enabled;
    }
};

// Deterministic cooperative-vector negotiation:
//
//  1. An imported logical device never enables or claims support for either
//     extension; every answer is cleared.
//  2. NV is usable iff the extension, its feature bit, compute-stage support,
//     the Vulkan memory model and replicated composites are all available.
//  3. EXT is usable under the same rule with its own physical-support facts.
//  4. When both are usable, NV wins deterministically. This preserves the
//     existing behavior on NVIDIA devices (full NV opcode coverage, and the
//     HLSL vk_linalg path which still targets SPV_NV_cooperative_vector), and
//     selects EXT only where NV is unavailable.
//  5. EXT training/long-vector answers are gated by EXT actually being
//     selected; `ext_max_components` reports the driver limit only when the
//     extension is physically usable.
[[nodiscard]] constexpr CooperativeVectorPlan plan_cooperative_vector(
    CooperativeVectorPlanInput input) noexcept {
    if (input.is_imported_device) {
        return CooperativeVectorPlan{};
    }

    CooperativeVectorPlan plan{};
    plan.nv_physical_support =
        input.nv_extension_supported && input.nv_feature_supported &&
        input.nv_compute_stage_supported;
    plan.ext_physical_support =
        input.ext_extension_supported && input.ext_feature_supported &&
        input.ext_compute_stage_supported;

    const auto prerequisites =
        input.vulkan_memory_model_supported &&
        input.replicated_composites_enabled;
    const auto nv_usable = plan.nv_physical_support && prerequisites;
    const auto ext_usable = plan.ext_physical_support && prerequisites;

    if (nv_usable) {
        plan.selected_extension = CooperativeVectorExtension::NV;
        plan.nv_enabled = true;
    } else if (ext_usable) {
        plan.selected_extension = CooperativeVectorExtension::EXT;
        plan.ext_enabled = true;
    }

    plan.ext_training_enabled =
        plan.ext_enabled && input.ext_training_supported;
    plan.ext_long_vector_enabled =
        plan.ext_enabled && input.shader_long_vector_enabled;
    plan.ext_max_components =
        plan.ext_physical_support ? input.ext_max_components : 0u;
    return plan;
}

struct CooperativeNameAnswer {
    bool known{false};
    bool supported{false};
    bool enabled{false};
    bool active{false};
};

struct CooperativeNameQuery {
    // nullptr when no cooperative-matrix extension is enabled.
    const char *matrix_extension{nullptr};
    bool matrix_workgroup_scope{false};
    bool vector_nv_physical_support{false};
    bool vector_nv_enabled{false};
    bool vector_ext_physical_support{false};
    bool vector_ext_enabled{false};
};

// Answers the per-name VulkanExtensionStatusExt queries for the cooperative
// families that are negotiated outside the optional-extension registry.
[[nodiscard]] constexpr CooperativeNameAnswer cooperative_name_answer(
    luisa::string_view name, CooperativeNameQuery query) noexcept {
    CooperativeNameAnswer answer{.known = true};
    if (name == luisa::string_view{"VK_NV_cooperative_vector"}) {
        answer.supported = query.vector_nv_physical_support;
        answer.enabled = query.vector_nv_enabled;
        // The SPIR-V target feature is enabled exactly when the extension is,
        // so the codegen does route cooperative-vector operations to it.
        answer.active = query.vector_nv_enabled;
        return answer;
    }
    if (name == luisa::string_view{"VK_EXT_cooperative_vector"}) {
        answer.supported = query.vector_ext_physical_support;
        answer.enabled = query.vector_ext_enabled;
        // Consistent with the NV spelling: the extension is selected only when
        // native codegen is wired to the matching target feature.
        answer.active = query.vector_ext_enabled;
        return answer;
    }
    if (name == luisa::string_view{"VK_NV_cooperative_matrix"}) {
        answer.supported = query.matrix_extension != nullptr &&
                           luisa::string_view{query.matrix_extension} ==
                               luisa::string_view{"VK_NV_cooperative_matrix"};
        answer.enabled = answer.supported;
        return answer;
    }
    if (name == luisa::string_view{"VK_KHR_cooperative_matrix"}) {
        // The KHR spelling is also what carries the NV2 workgroup-scope feature.
        answer.supported = query.matrix_extension != nullptr;
        answer.enabled = answer.supported;
        return answer;
    }
    if (name == luisa::string_view{"VK_NV_cooperative_matrix2"}) {
        answer.supported = query.matrix_extension != nullptr &&
                           query.matrix_workgroup_scope;
        answer.enabled = answer.supported;
        return answer;
    }
    answer.known = false;
    return answer;
}

}// namespace lc::vk::detail
