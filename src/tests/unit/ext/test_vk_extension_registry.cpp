// Test for the Vulkan backend's optional extension negotiation.
// This test covers:
// - name/alias resolution of every optional extension the backend knows
// - the supported/requested/enabled matrix produced by
//   OptionalExtensionRegistry (unsupported, switched off, usable)
// - the feature-structure probe chain (only exposed extensions are chained)
// - the logical-device feature chain (only enabled extensions are chained)
// - imported logical devices never assume an optional extension
// - prerequisites (present extensions need the swapchain extension,
//   pipeline-library group handles need VK_KHR_pipeline_library -
//   VUID-vkCreateDevice-ppEnabledExtensionNames-01387)

#include "ut/ut.hpp"

#include "vk_extension_registry.h"

#include <luisa/backends/ext/vk_config_ext.h>

#include <cstdio>
#include <cstring>
#include <luisa/core/logging.h>

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace lc::vk::detail;

namespace vk_extension_registry_test_detail {

using luisa::compute::VulkanDeviceConfigExt;

// Requests every optional extension.
class AllEnabledConfig final : public VulkanDeviceConfigExt {
public:
    // Frame boundary is opt-in by default (profiling plan A3); this config
    // still asks for every optional extension including it.
    [[nodiscard]] bool enable_frame_boundary() const noexcept override { return true; }
};

// Refuses every optional extension.
class AllDisabledConfig final : public VulkanDeviceConfigExt {
public:
#define LC_TEST_DISABLE(Name)                                     \
    [[nodiscard]] bool Name() const noexcept override {            \
        return false;                                             \
    }
    LC_TEST_DISABLE(enable_descriptor_heap)
    LC_TEST_DISABLE(enable_descriptor_update_template)
  LC_TEST_DISABLE(enable_push_descriptor)
    LC_TEST_DISABLE(enable_device_address_commands)
    LC_TEST_DISABLE(enable_unified_image_layouts)
    LC_TEST_DISABLE(enable_copy_memory_indirect)
    LC_TEST_DISABLE(enable_memory_decompression)
    LC_TEST_DISABLE(enable_zero_initialize_device_memory)
    LC_TEST_DISABLE(enable_internally_synchronized_queues)
    LC_TEST_DISABLE(enable_extended_flags)
    LC_TEST_DISABLE(enable_image_tiling_control)
    LC_TEST_DISABLE(enable_present_id2)
    LC_TEST_DISABLE(enable_present_wait2)
    LC_TEST_DISABLE(enable_present_mode_fifo_latest_ready)
    LC_TEST_DISABLE(enable_surface_maintenance1)
    LC_TEST_DISABLE(enable_swapchain_maintenance1)
    LC_TEST_DISABLE(enable_present_timing)
    LC_TEST_DISABLE(enable_multisampled_render_to_swapchain)
          LC_TEST_DISABLE(enable_shader_fma)
      LC_TEST_DISABLE(enable_shader_bfloat16)
    LC_TEST_DISABLE(enable_shader_64bit_indexing)
    LC_TEST_DISABLE(enable_shader_uniform_buffer_unsized_array)
    LC_TEST_DISABLE(enable_shader_long_vector)
    LC_TEST_DISABLE(enable_shader_subgroup_partitioned)
    LC_TEST_DISABLE(enable_shader_split_barrier)
    LC_TEST_DISABLE(enable_shader_ocp_microscaling_types)
    LC_TEST_DISABLE(enable_shader_constant_data)
    LC_TEST_DISABLE(enable_shader_abort)
    LC_TEST_DISABLE(enable_shader_expect_assume)
    LC_TEST_DISABLE(enable_frame_boundary)
    LC_TEST_DISABLE(enable_ray_tracing_invocation_reorder)
    LC_TEST_DISABLE(enable_opacity_micromap)
    LC_TEST_DISABLE(enable_custom_resolve)
    LC_TEST_DISABLE(enable_fragment_density_map_offset)
    LC_TEST_DISABLE(enable_primitive_restart_index)
    LC_TEST_DISABLE(enable_texture_compression_astc_3d)
    LC_TEST_DISABLE(enable_pipeline_library_group_handles)
    LC_TEST_DISABLE(enable_external_memory_metal)
    LC_TEST_DISABLE(enable_depth_clamp_zero_one)
    LC_TEST_DISABLE(enable_maintenance8)
    LC_TEST_DISABLE(enable_maintenance9)
    LC_TEST_DISABLE(enable_maintenance10)
    LC_TEST_DISABLE(enable_maintenance11)
    LC_TEST_DISABLE(enable_maintenance12)
    LC_TEST_DISABLE(enable_robustness2)
    LC_TEST_DISABLE(enable_tensor_arm)
    LC_TEST_DISABLE(enable_data_graph_arm)
    LC_TEST_DISABLE(enable_tile_shading_qcom)
    LC_TEST_DISABLE(enable_tile_memory_heap_qcom)
    LC_TEST_DISABLE(enable_partitioned_acceleration_structure)
    LC_TEST_DISABLE(enable_ray_tracing_linear_swept_spheres)
    LC_TEST_DISABLE(enable_dense_geometry_format)
#undef LC_TEST_DISABLE
};

// Enables only the descriptor-update-template switch on top of the defaults.
// That switch is off by default (the template path measured slower on this
// driver, plan P2.2), so the promotion tests below have to ask for it.
class TemplateEnabledConfig final : public VulkanDeviceConfigExt {
public:
    [[nodiscard]] bool enable_descriptor_update_template() const noexcept override {
        return true;
    }
};

// Refuses one extension and keeps the rest enabled, mirroring a user that
// disables a single optimization.
class SelectiveConfig final : public VulkanDeviceConfigExt {
public:
    [[nodiscard]] bool enable_maintenance8() const noexcept override { return false; }
};

[[nodiscard]] luisa::vector<luisa::string> names(
    std::initializer_list<const char *> values) {
    luisa::vector<luisa::string> result;
    for (auto value : values) { result.emplace_back(value); }
    return result;
}

// Walks a VkBaseOutStructure chain and returns the node with `type`, or null.
[[nodiscard]] void *find_feature(void *chain, VkStructureType type) noexcept {
    for (auto node = static_cast<VkBaseOutStructure *>(chain);
         node != nullptr; node = node->pNext) {
        if (node->sType == type) { return node; }
    }
    return nullptr;
}

  [[nodiscard]] bool declares_extension(const OptionalExtensionRegistry &registry,
                                        const char *name) {
      for (auto const &declared : registry.enabled_extension_names()) {
          if (luisa::string_view{declared} == name) { return true; }
      }
      return false;
  }

  [[nodiscard]] size_t chain_length(void *chain) noexcept {
    auto count = size_t{0u};
    for (auto node = static_cast<VkBaseOutStructure *>(chain);
         node != nullptr; node = node->pNext) {
        ++count;
    }
    return count;
}

// VK_KHR_surface_maintenance1 is an *instance* extension, so a test that names
// it must pass it through the instance list; every other optional extension is a
// device extension. This helper splits the names so the individual cases stay
// readable.
void select_names(OptionalExtensionRegistry &registry,
                  const luisa::vector<luisa::string> &names,
                  const VulkanDeviceConfigExt &config,
                  bool imported_device = false,
                  uint32_t device_api_version = 0u,
                  uint32_t validation_layer_version = ~0u) {
    luisa::vector<luisa::string> device_names;
    luisa::vector<luisa::string> instance_names;
    for (auto const &name : names) {
        if (name.find("surface_maintenance1") != luisa::string::npos) {
            instance_names.emplace_back(name);
        } else {
            device_names.emplace_back(name);
        }
    }
    registry.select(luisa::span<const luisa::string>{device_names},
                    luisa::span<const luisa::string>{instance_names},
                    &config, imported_device, device_api_version,
                    validation_layer_version);
}

// Mirrors the epilogue of Device::_init_device for the
// VK_KHR_pipeline_library_group_handles prerequisite: the prerequisite name is
// enabled only when the group-handle extension was actually requested *and* the
// physical device exposes VK_KHR_pipeline_library (it has no feature structure,
// so the name alone is the contract). Every name the backend already decided to
// enable is then registered with the registry, which is what makes it visible
// to the descriptor's `requires_extension` check.
void note_device_enabled_extensions(
    OptionalExtensionRegistry &registry,
    const luisa::vector<luisa::string> &device_extensions,
    const luisa::vector<luisa::string> &already_enabled = {}) {
    auto exposes = [&device_extensions](const char *name) {
        for (auto const &extension : device_extensions) {
            if (extension == name) { return true; }
        }
        return false;
    };
    luisa::vector<luisa::string> enabled = already_enabled;
    if (registry.requested(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES) &&
        exposes(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME)) {
        enabled.emplace_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    for (auto const &name : enabled) { registry.note_enabled_extension(name); }
}

}// namespace vk_extension_registry_test_detail

using namespace vk_extension_registry_test_detail;

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "vk_optional_extension_name_round_trip"_test = [] {
        expect(luisa::string_view{optional_extension_name(OptionalExtension::PRESENT_ID2)} ==
               "VK_KHR_present_id2");
        expect(optional_extension_from_name("VK_KHR_present_id2") ==
               OptionalExtension::PRESENT_ID2);
        // Aliases resolve to the same identifier.
        expect(optional_extension_from_name("VK_EXT_present_mode_fifo_latest_ready") ==
               OptionalExtension::PRESENT_MODE_FIFO_LATEST_READY);
        expect(optional_extension_from_name("VK_EXT_surface_maintenance1") ==
               OptionalExtension::SURFACE_MAINTENANCE1);
        expect(optional_extension_from_name("VK_NV_ray_tracing_invocation_reorder") ==
               OptionalExtension::RAY_TRACING_INVOCATION_REORDER);
        expect(optional_extension_from_name("VK_EXT_robustness2") ==
               OptionalExtension::ROBUSTNESS2);
        expect(optional_extension_from_name("VK_this_is_not_an_extension") ==
               OptionalExtension::COUNT);
        expect(optional_extension_from_name("") == OptionalExtension::COUNT);
        // Every identifier must be reachable by its own name.
        // Keep the registry alive: `states()` returns a view into it.
        OptionalExtensionRegistry all;
        for (auto const &state : all.states()) {
            expect(state.id != OptionalExtension::COUNT);
            expect(optional_extension_from_name(optional_extension_name(state.id)) ==
                   state.id);
        }
    };

    "vk_optional_extension_frame_boundary_descriptor"_test = [] {
        expect(luisa::string_view{optional_extension_name(OptionalExtension::FRAME_BOUNDARY)} ==
               "VK_EXT_frame_boundary");
        expect(optional_extension_from_name("VK_EXT_frame_boundary") ==
               OptionalExtension::FRAME_BOUNDARY);
        auto supported = names({"VK_EXT_frame_boundary"});
        AllEnabledConfig config;
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        auto probe = find_feature(
            registry.feature_query_chain(),
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAME_BOUNDARY_FEATURES_EXT);
        expect(probe != nullptr)
            << "a requested, supported frame-boundary extension must be probed";
        expect(!registry.enabled(OptionalExtension::FRAME_BOUNDARY))
            << "the probe starts with the feature bit clear";
        static_cast<VkPhysicalDeviceFrameBoundaryFeaturesEXT *>(probe)->frameBoundary = VK_TRUE;
        registry.resolve();
        expect(registry.enabled(OptionalExtension::FRAME_BOUNDARY));
        auto chain = registry.device_feature_chain(nullptr);
        expect(find_feature(chain,
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAME_BOUNDARY_FEATURES_EXT) == probe);
        // Default config keeps the extension off and never probes it.
        SelectiveConfig default_config;
        OptionalExtensionRegistry off;
        select_names(off, supported, default_config, false);
        expect(!off.requested(OptionalExtension::FRAME_BOUNDARY))
            << "frame boundary is opt-in by default";
        expect(off.feature_query_chain() == nullptr);
        // Unsupported device: disabled, request path unchanged.
        OptionalExtensionRegistry unsupported;
        select_names(unsupported, {}, config, false);
        expect(!unsupported.supported(OptionalExtension::FRAME_BOUNDARY));
        expect(!unsupported.enabled(OptionalExtension::FRAME_BOUNDARY));
    };
    "vk_optional_extension_no_support_enables_nothing"_test = [] {
        AllEnabledConfig config;
        OptionalExtensionRegistry registry;
        select_names(registry, {}, config, false);
        expect(registry.feature_query_chain() == nullptr);
        registry.resolve();
        expect(registry.enabled_extension_names().empty());
        for (auto const &state : registry.states()) {
            expect(!state.supported_by_device);
            expect(!state.requested_by_config);
            expect(!state.enabled);
        }
        expect(registry.status_string().empty())
            << "an empty negotiation must not produce log lines";
    };

    "vk_optional_extension_config_switch_disables_supported_extension"_test = [] {
        AllDisabledConfig config;
        auto supported = names({"VK_KHR_maintenance8"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        registry.resolve();
        expect(registry.supported(OptionalExtension::MAINTENANCE8));
        expect(!registry.requested(OptionalExtension::MAINTENANCE8));
        expect(!registry.enabled(OptionalExtension::MAINTENANCE8));
        expect(registry.enabled_extension_names().empty());
        // A switched-off extension must not be probed either: its feature
        // structure would otherwise reach the driver for nothing.
        expect(registry.feature_query_chain() == nullptr);
    };

    "vk_optional_extension_single_switch_does_not_affect_others"_test = [] {
        SelectiveConfig config;
        auto supported = names({"VK_KHR_maintenance8", "VK_KHR_surface_maintenance1"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        // A swapchain must exist for the instance-level surface maintenance
        // extension, and maintenance8's feature bit must be reported.
        registry.note_enabled_extension("VK_KHR_swapchain");
        expect(find_feature(registry.feature_query_chain(),
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR) == nullptr)
            << "a switched-off extension must not be probed at all";
        registry.resolve();
        expect(!registry.enabled(OptionalExtension::MAINTENANCE8))
            << "one switched-off extension must not affect the others";
        expect(registry.enabled(OptionalExtension::SURFACE_MAINTENANCE1))
            << "extension without a feature structure is enabled by name alone";
        // An instance-level extension is never part of the device extension list.
        for (auto name : registry.enabled_extension_names()) {
            expect(luisa::string_view{name} != "VK_KHR_surface_maintenance1");
            expect(luisa::string_view{name} != "VK_EXT_surface_maintenance1");
        }
    };

    "vk_optional_extension_alias_spelling_is_kept"_test = [] {
        AllEnabledConfig config;
        auto supported = names({"VK_EXT_surface_maintenance1"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        registry.note_enabled_extension("VK_KHR_swapchain");
        registry.resolve();
        auto const &state = registry.state(OptionalExtension::SURFACE_MAINTENANCE1);
        expect(luisa::string_view{state.name} == "VK_EXT_surface_maintenance1")
            << "the spelling the instance exposes must be the one enabled";
        expect(state.enabled);
        // Instance-level extensions go to vkCreateInstance, never to
        // VkDeviceCreateInfo: passing one to vkCreateDevice is an error.
        expect(registry.enabled_extension_names().empty());
    };

    "vk_optional_extension_feature_bit_decides_enablement"_test = [] {
        AllEnabledConfig config;
        auto supported = names({"VK_KHR_maintenance8"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        auto probe = find_feature(registry.feature_query_chain(),
                                  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR);
        expect(probe != nullptr) << "a requested, supported extension is probed";
        // Simulate a driver that exposes the name but reports the feature off.
        registry.resolve();
        expect(!registry.enabled(OptionalExtension::MAINTENANCE8));
        expect(registry.device_feature_chain(nullptr) == nullptr)
            << "a rejected extension must not extend the device chain";
        // Simulate the feature being available.
        static_cast<VkPhysicalDeviceMaintenance8FeaturesKHR *>(probe)->maintenance8 = VK_TRUE;
        registry.resolve();
        expect(registry.enabled(OptionalExtension::MAINTENANCE8));
        auto chain = registry.device_feature_chain(nullptr);
        expect(find_feature(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR) == probe);
        expect(static_cast<VkPhysicalDeviceMaintenance8FeaturesKHR *>(probe)->maintenance8 == VK_TRUE)
            << "the enabled feature bit is what reaches vkCreateDevice";
    };

    "vk_optional_extension_chain_only_carries_enabled_extensions"_test = [] {
        AllEnabledConfig config;
        auto supported = names({"VK_KHR_maintenance8",
                                "VK_KHR_shader_fma",
                                "VK_KHR_surface_maintenance1"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        // Only the two entries that own a feature structure are probed; the
        // featureless one is enabled by name.
        expect(chain_length(registry.feature_query_chain()) == 2u);
        auto maintenance = find_feature(registry.feature_query_chain(),
                                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR);
        auto fma = find_feature(registry.feature_query_chain(),
                                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR);
        expect(maintenance != nullptr);
        expect(fma != nullptr);
        static_cast<VkPhysicalDeviceMaintenance8FeaturesKHR *>(maintenance)->maintenance8 = VK_TRUE;
        static_cast<VkPhysicalDeviceShaderFmaFeaturesKHR *>(fma)->shaderFmaFloat32 = VK_TRUE;
        registry.note_enabled_extension("VK_KHR_swapchain");
        registry.resolve();
        expect(registry.enabled(OptionalExtension::MAINTENANCE8));
        expect(registry.enabled(OptionalExtension::SHADER_FMA));
        expect(registry.enabled(OptionalExtension::SURFACE_MAINTENANCE1));
        auto chain = registry.device_feature_chain(nullptr);
        expect(chain_length(chain) == 2u) << "featureless extension adds no node";
        expect(find_feature(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR) != nullptr);
        expect(find_feature(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR) != nullptr);
    };

      "vk_optional_extension_fma_accepts_any_supported_width"_test = [] {
          AllEnabledConfig config;
          auto supported = names({VK_KHR_SHADER_FMA_EXTENSION_NAME});
          {
              OptionalExtensionRegistry registry;
              select_names(registry, supported, config, false);
              auto fma = static_cast<VkPhysicalDeviceShaderFmaFeaturesKHR *>(
                  find_feature(registry.feature_query_chain(),
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR));
              expect(fma != nullptr);
              fma->shaderFmaFloat16 = VK_TRUE;
              registry.resolve();
              expect(registry.enabled(OptionalExtension::SHADER_FMA))
                  << "float16 FMA alone is a complete VK_KHR_shader_fma capability";
              auto *enabled = registry.feature_struct<VkPhysicalDeviceShaderFmaFeaturesKHR>(
                  OptionalExtension::SHADER_FMA);
              expect(enabled != nullptr);
              expect(enabled->shaderFmaFloat16 == VK_TRUE);
              expect(enabled->shaderFmaFloat32 == VK_FALSE);
              expect(enabled->shaderFmaFloat64 == VK_FALSE);
              expect(declares_extension(registry, VK_KHR_SHADER_FMA_EXTENSION_NAME));
          }
          {
              OptionalExtensionRegistry registry;
              select_names(registry, supported, config, false);
              registry.resolve();
              expect(!registry.enabled(OptionalExtension::SHADER_FMA))
                  << "no FMA width may not enable the extension";
              expect(registry.feature_struct<VkPhysicalDeviceShaderFmaFeaturesKHR>(
                         OptionalExtension::SHADER_FMA) == nullptr);
          }
          {
              OptionalExtensionRegistry registry;
              select_names(registry, supported, config, false);
              auto fma = static_cast<VkPhysicalDeviceShaderFmaFeaturesKHR *>(
                  find_feature(registry.feature_query_chain(),
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR));
              expect(fma != nullptr);
              fma->shaderFmaFloat64 = VK_TRUE;
              registry.resolve();
              expect(registry.enabled(OptionalExtension::SHADER_FMA));
              auto *enabled = registry.feature_struct<VkPhysicalDeviceShaderFmaFeaturesKHR>(
                  OptionalExtension::SHADER_FMA);
              expect(enabled != nullptr);
              expect(enabled->shaderFmaFloat16 == VK_FALSE);
              expect(enabled->shaderFmaFloat32 == VK_FALSE);
              expect(enabled->shaderFmaFloat64 == VK_TRUE);
          }
      };

      "vk_optional_extension_bfloat16_negotiates_type_and_optional_dot_product"_test = [] {
          AllEnabledConfig config;
          auto supported = names({VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME});
          constexpr auto layer = VK_MAKE_API_VERSION(0, 1, 4, 368);
          {
              OptionalExtensionRegistry registry;
              select_names(registry, supported, config, false, 0u, layer);
              auto feature = static_cast<VkPhysicalDeviceShaderBfloat16FeaturesKHR *>(
                  find_feature(registry.feature_query_chain(),
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR));
              expect(feature != nullptr);
              expect(registry.supported(OptionalExtension::SHADER_BFLOAT16));
              registry.resolve();
              expect(!registry.enabled(OptionalExtension::SHADER_BFLOAT16))
                  << "BFloat16TypeKHR is the mandatory entry point";
          }
          {
              OptionalExtensionRegistry registry;
              select_names(registry, supported, config, false, 0u, layer);
              auto feature = static_cast<VkPhysicalDeviceShaderBfloat16FeaturesKHR *>(
                  find_feature(registry.feature_query_chain(),
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR));
              expect(feature != nullptr);
              if (feature == nullptr) { return; }
              feature->shaderBFloat16Type = VK_TRUE;
              feature->shaderBFloat16CooperativeMatrix = VK_TRUE;
              registry.resolve();
              expect(registry.enabled(OptionalExtension::SHADER_BFLOAT16));
              auto *enabled = registry.feature_struct<VkPhysicalDeviceShaderBfloat16FeaturesKHR>(
                  OptionalExtension::SHADER_BFLOAT16);
              expect(enabled != nullptr);
              if (enabled == nullptr) { return; }
              expect(enabled->shaderBFloat16Type == VK_TRUE);
              expect(enabled->shaderBFloat16DotProduct == VK_FALSE)
                  << "unsupported dot product must not be requested";
              expect(enabled->shaderBFloat16CooperativeMatrix == VK_FALSE)
                  << "cooperative matrix is opted in only by the device after "
                     "cooperative-matrix negotiation";
              expect(declares_extension(registry, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME));
          }
            {
                OptionalExtensionRegistry registry;
                select_names(registry, supported, config, false, 0u, layer);
                auto feature = static_cast<VkPhysicalDeviceShaderBfloat16FeaturesKHR *>(
                    find_feature(registry.feature_query_chain(),
                                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR));
                expect(feature != nullptr);
                if (feature == nullptr) { return; }
                feature->shaderBFloat16Type = VK_FALSE;
                feature->shaderBFloat16DotProduct = VK_TRUE;
                feature->shaderBFloat16CooperativeMatrix = VK_TRUE;
                registry.resolve();
                expect(!registry.enabled(OptionalExtension::SHADER_BFLOAT16))
                    << "dot product and cooperative matrix require "
                       "shaderBFloat16Type";
                expect(registry.feature_struct<VkPhysicalDeviceShaderBfloat16FeaturesKHR>(
                           OptionalExtension::SHADER_BFLOAT16) == nullptr);
            }
            {
                OptionalExtensionRegistry registry;
                select_names(registry, supported, AllDisabledConfig{}, false, 0u, layer);
                expect(registry.requested(OptionalExtension::SHADER_BFLOAT16) == false);
                expect(find_feature(registry.feature_query_chain(),
                                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR) ==
                           nullptr);
                registry.resolve();
                expect(!registry.enabled(OptionalExtension::SHADER_BFLOAT16));
            }
            {
                OptionalExtensionRegistry registry;
                constexpr auto old_layer = VK_MAKE_API_VERSION(0, 1, 4, 363);
                select_names(registry, supported, config, false, 0u, old_layer);
                expect(registry.feature_query_chain() == nullptr)
                    << "a validation layer older than the feature sType must not "
                       "receive it in the probe chain";
                expect(!registry.validation_layer_knows(
                    OptionalExtension::SHADER_BFLOAT16));
                expect(!registry.supported(OptionalExtension::SHADER_BFLOAT16));
            }
            {
                OptionalExtensionRegistry registry;
                select_names(registry, supported, config, false, 0u, layer);
                auto feature = static_cast<VkPhysicalDeviceShaderBfloat16FeaturesKHR *>(
                    find_feature(registry.feature_query_chain(),
                                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR));
                expect(feature != nullptr);
                if (feature == nullptr) { return; }
                feature->shaderBFloat16Type = VK_TRUE;
                feature->shaderBFloat16DotProduct = VK_TRUE;
                registry.resolve();
                expect(registry.enabled(OptionalExtension::SHADER_BFLOAT16));
                auto *enabled = registry.feature_struct<VkPhysicalDeviceShaderBfloat16FeaturesKHR>(
                    OptionalExtension::SHADER_BFLOAT16);
                expect(enabled != nullptr);
                if (enabled == nullptr) { return; }
                expect(enabled->shaderBFloat16DotProduct == VK_TRUE);
            }
        };

    "vk_optional_extension_core_promotion_is_never_declared"_test = [] {
        // Plan P2.2: VK_KHR_descriptor_update_template was promoted to core Vulkan
        // 1.1, which is below this backend's floor. A 1.2-or-newer device therefore
        // supports it even when the driver no longer lists the name - and the name
        // must then stay out of VkDeviceCreateInfo, because enabling an extension
        // the device does not expose is an error.
        //
        // The switch itself defaults to false (the template path measured slower
        // than vkUpdateDescriptorSets on this driver), so "supported" must not
        // imply "requested": the default configuration has to leave it off.
        AllEnabledConfig default_config;
        {
            OptionalExtensionRegistry defaulted;
            select_names(defaulted, {}, default_config, false, VK_API_VERSION_1_2);
            expect(defaulted.supported(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
            defaulted.resolve();
            expect(!defaulted.requested(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE))
                << "the template switch is opt-in: the default must not request it";
            expect(!defaulted.enabled(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        }
        TemplateEnabledConfig config;
        OptionalExtensionRegistry modern;
        select_names(modern, {}, config, false, VK_API_VERSION_1_2);
        expect(modern.supported(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE))
            << "a promoted extension is supported by API version alone";
        modern.resolve();
        expect(modern.enabled(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        expect(modern.enabled_extension_names().empty())
            << "a promoted name the device does not expose must not be declared";
        // Below the promotion version nothing is assumed.
        OptionalExtensionRegistry ancient;
        select_names(ancient, {}, config, false, VK_API_VERSION_1_0);
        expect(!ancient.supported(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        ancient.resolve();
        expect(!ancient.enabled(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        // An exposed name is still declared, and its switch still decides.
        OptionalExtensionRegistry named;
        select_names(named, names({"VK_KHR_descriptor_update_template"}),
                     config, false, VK_API_VERSION_1_2);
        named.resolve();
        expect(named.enabled(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        auto declared = false;
        for (auto name : named.enabled_extension_names()) {
            if (luisa::string_view{name} == "VK_KHR_descriptor_update_template") {
                declared = true;
            }
        }
        expect(declared) << "an exposed name must still reach vkCreateDevice";
        // Switching it off keeps the fallback path: nothing is enabled or probed.
        AllDisabledConfig disabled;
        OptionalExtensionRegistry off;
        select_names(off, names({"VK_KHR_descriptor_update_template"}),
                     disabled, false, VK_API_VERSION_1_2);
        off.resolve();
        expect(off.supported(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        expect(!off.requested(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        expect(!off.enabled(OptionalExtension::DESCRIPTOR_UPDATE_TEMPLATE));
        expect(off.enabled_extension_names().empty());
    };

    "vk_optional_extension_imported_device_is_never_assumed"_test = [] {
        AllEnabledConfig config;
        // Even a device that exposes everything cannot attest its enabled
        // feature chain when the logical device is imported.
        luisa::vector<luisa::string> supported;
        // Keep the registry alive: `states()` returns a view into it.
        OptionalExtensionRegistry all;
        for (auto const &state : all.states()) {
            supported.emplace_back(state.name == nullptr ? "" : state.name);
        }
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, true);
        registry.resolve();
        for (auto const &state : registry.states()) {
            expect(!state.supported_by_device);
            expect(!state.requested_by_config);
            expect(!state.enabled);
        }
        expect(registry.enabled_extension_names().empty());
    };

    "vk_optional_extension_prerequisite_blocks_present_extensions"_test = [] {
        AllEnabledConfig config;
        auto supported = names({"VK_KHR_present_id2", "VK_KHR_present_wait2"});
        {
            // Without a swapchain the present extensions are unusable.
            OptionalExtensionRegistry registry;
            select_names(registry, supported, config, false);
            registry.resolve();
            expect(registry.supported(OptionalExtension::PRESENT_ID2));
            expect(!registry.enabled(OptionalExtension::PRESENT_ID2));
            expect(!registry.enabled(OptionalExtension::PRESENT_WAIT2));
        }
        {
            OptionalExtensionRegistry registry;
            select_names(registry, supported, config, false);
            // Simulate a driver that exposes both present features.
            auto id2 = static_cast<VkPhysicalDevicePresentId2FeaturesKHR *>(
                find_feature(registry.feature_query_chain(),
                             VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR));
            auto wait2 = static_cast<VkPhysicalDevicePresentWait2FeaturesKHR *>(
                find_feature(registry.feature_query_chain(),
                             VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR));
            expect(id2 != nullptr);
            expect(wait2 != nullptr);
            id2->presentId2 = VK_TRUE;
            wait2->presentWait2 = VK_TRUE;
            registry.note_enabled_extension("VK_KHR_swapchain");
            registry.resolve();
            expect(registry.enabled(OptionalExtension::PRESENT_ID2));
            expect(registry.enabled(OptionalExtension::PRESENT_WAIT2));
        }
    };

    // VUID-vkCreateDevice-ppEnabledExtensionNames-01387: enabling
    // VK_EXT/VK_KHR_pipeline_library_group_handles while VK_KHR_pipeline_library
    // stays disabled is a validation error. The prerequisite has no feature
    // structure, so `requires_extension` is satisfied by name registration only
    // (note_enabled_extension), never by a feature bit.
    "vk_optional_extension_group_handles_requires_pipeline_library"_test = [] {
        AllEnabledConfig config;
        // A driver that exposes both names. Only the feature bit can be checked
        // by the registry itself; the dependency is a name-list property.
        auto supported = names({"VK_KHR_pipeline_library_group_handles",
                                "VK_KHR_pipeline_library"});
        // Returns the probed feature structure, or null when the extension was
        // not probed (unsupported or switched off). Setting the bit simulates a
        // driver that advertises the feature.
        auto mark_group_handles_probed = [](OptionalExtensionRegistry &registry) {
            auto feature = static_cast<VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesKHR *>(
                find_feature(
                    registry.feature_query_chain(),
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_KHR));
            if (feature != nullptr) {
                feature->pipelineLibraryGroupHandles = VK_TRUE;
            }
            return feature;
        };
        auto declares = [](const OptionalExtensionRegistry &registry,
                           luisa::string_view name) {
            for (auto enabled : registry.enabled_extension_names()) {
                if (luisa::string_view{enabled} == name) { return true; }
            }
            return false;
        };
        {
            // Host regression: exposed group-handles name plus a true feature bit
            // must not enable the extension while VK_KHR_pipeline_library is not
            // enabled on the device. Before the fix the entry was accepted and
            // its name reached ppEnabledExtensionNames, which vkCreateDevice
            // rejects with the VUID above.
            OptionalExtensionRegistry registry;
            select_names(registry, supported, config, false);
            auto feature = mark_group_handles_probed(registry);
            expect(feature != nullptr);
            registry.resolve();
            expect(registry.state(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES)
                       .supported_by_device);
            expect(registry.requested(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES))
                << "the config switch allows it; only the dependency is missing";
            expect(!registry.enabled(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES))
                << "group handles without VK_KHR_pipeline_library are invalid";
            expect(!declares(registry,
                             VK_KHR_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME))
                << "an unusable extension must not be declared";
            expect(!declares(registry, "VK_EXT_pipeline_library_group_handles"));
            expect(registry.device_feature_chain(nullptr) == nullptr)
                << "a rejected extension must not chain its feature structure";
        }
        {
            // Device-side half of the fix: Device::_init_device enables the
            // prerequisite name (requested + exposed) before it registers every
            // enabled name, so resolve() sees the dependency and accepts the
            // entry - declared exactly once and chained.
            OptionalExtensionRegistry registry;
            select_names(registry, supported, config, false);
            auto feature = mark_group_handles_probed(registry);
            expect(feature != nullptr);
            note_device_enabled_extensions(registry, supported);
            registry.resolve();
            expect(registry.enabled(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES));
            auto count = 0u;
            for (auto enabled : registry.enabled_extension_names()) {
                if (luisa::string_view{enabled} ==
                    VK_KHR_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME) {
                    ++count;
                }
            }
            expect(count == 1u) << "the enabled name must be declared exactly once";
            expect(find_feature(
                       registry.device_feature_chain(nullptr),
                       VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_KHR) ==
                   feature)
                << "the enabled feature structure is what reaches vkCreateDevice";
            expect(static_cast<VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesKHR *>(feature)
                       ->pipelineLibraryGroupHandles == VK_TRUE);
        }
        {
            // Alias spelling: the EXT name of the same extension carries the same
            // dependency, and the spelling the device exposes is the one that is
            // declared.
            auto ext_spelling = names({"VK_EXT_pipeline_library_group_handles",
                                       "VK_KHR_pipeline_library"});
            OptionalExtensionRegistry blocked;
            select_names(blocked, ext_spelling, config, false);
            expect(mark_group_handles_probed(blocked) != nullptr);
            blocked.resolve();
            expect(!blocked.enabled(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES))
                << "the alias spelling needs the prerequisite too";
            expect(!declares(blocked, "VK_EXT_pipeline_library_group_handles"));

            OptionalExtensionRegistry registry;
            select_names(registry, ext_spelling, config, false);
            expect(mark_group_handles_probed(registry) != nullptr);
            note_device_enabled_extensions(registry, ext_spelling);
            registry.resolve();
            expect(registry.enabled(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES));
            expect(luisa::string_view{
                       registry.state(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES).name} ==
                   "VK_EXT_pipeline_library_group_handles")
                << "the spelling the device exposes must be the one enabled";
            expect(declares(registry, "VK_EXT_pipeline_library_group_handles"));
        }
        {
            // Dependency absent: the device exposes group handles but not
            // VK_KHR_pipeline_library, so the device never adds the prerequisite
            // name - and a true feature bit changes nothing. The registry must
            // also never declare the prerequisite itself: only the device knows
            // whether it enables it.
            auto group_only = names({"VK_KHR_pipeline_library_group_handles"});
            OptionalExtensionRegistry registry;
            select_names(registry, group_only, config, false);
            expect(mark_group_handles_probed(registry) != nullptr);
            note_device_enabled_extensions(registry, group_only);
            registry.resolve();
            expect(!registry.enabled(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES))
                << "a missing prerequisite must disable group handles";
            expect(!declares(registry,
                             VK_KHR_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME));
            expect(!declares(registry, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME))
                << "the registry must not declare the prerequisite itself";
            expect(registry.enabled_extension_names().empty());
        }
        {
            // Nor is the prerequisite enabled for a device that does not ask for
            // group handles at all: neither name is declared when the group-handle
            // switch is off.
            AllDisabledConfig off_config;
            OptionalExtensionRegistry registry;
            select_names(registry, supported, off_config, false);
            expect(mark_group_handles_probed(registry) == nullptr)
                << "a switched-off extension is never probed";
            note_device_enabled_extensions(registry, supported);
            registry.resolve();
            expect(!registry.enabled(OptionalExtension::PIPELINE_LIBRARY_GROUP_HANDLES));
            expect(!declares(registry, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME))
                << "the prerequisite is enabled only together with group handles";
            expect(registry.enabled_extension_names().empty());
        }
    };

    "vk_optional_extension_instance_level_extension_is_matched_separately"_test = [] {
        AllEnabledConfig config;
        // VK_KHR_surface_maintenance1 is an instance extension: it must never be
        // matched against the device extension list ...
        auto device_names = names({"VK_KHR_surface_maintenance1"});
        {
            OptionalExtensionRegistry registry;
            registry.select(luisa::span<const luisa::string>{device_names},
                            &config, false);
            expect(!registry.supported(OptionalExtension::SURFACE_MAINTENANCE1))
                << "an instance extension must not be matched against device "
                   "extensions";
        }
        // ... and only when the instance enabled it *and* a swapchain exists.
        {
            OptionalExtensionRegistry registry;
            registry.select(luisa::span<const luisa::string>{},
                            luisa::span<const luisa::string>{device_names},
                            &config, false);
            registry.resolve();
            expect(registry.supported(OptionalExtension::SURFACE_MAINTENANCE1));
            expect(!registry.enabled(OptionalExtension::SURFACE_MAINTENANCE1))
                << "no swapchain means no surface maintenance1";
            registry.note_enabled_extension("VK_KHR_swapchain");
            registry.resolve();
            expect(registry.enabled(OptionalExtension::SURFACE_MAINTENANCE1));
        }
        // An imported instance cannot attest its enabled extensions.
        {
            OptionalExtensionRegistry registry;
            registry.select(luisa::span<const luisa::string>{},
                            luisa::span<const luisa::string>{device_names},
                            &config, true);
            registry.note_enabled_extension("VK_KHR_swapchain");
            registry.resolve();
            expect(!registry.enabled(OptionalExtension::SURFACE_MAINTENANCE1));
        }
    };

    "vk_optional_extension_enabled_names_are_unique"_test = [] {
        AllEnabledConfig config;
        // A repeated device extension name must be negotiated once. The
        // instance-level surface maintenance extension is covered separately.
        auto supported = names({"VK_KHR_maintenance8",
                                "VK_KHR_maintenance8",
                                "VK_KHR_maintenance8"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        auto maintenance = static_cast<VkPhysicalDeviceMaintenance8FeaturesKHR *>(
            find_feature(registry.feature_query_chain(),
                         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR));
        expect(maintenance != nullptr);
        maintenance->maintenance8 = VK_TRUE;
        registry.resolve();
        auto enabled = registry.enabled_extension_names();
        expect(enabled.size() == 1u);
        // force_enable must not duplicate a name either.
        expect(registry.force_enable(OptionalExtension::MAINTENANCE8));
        expect(registry.enabled_extension_names().size() == 1u);
    };

    "vk_optional_extension_force_enable_requires_support"_test = [] {
        AllEnabledConfig config;
        OptionalExtensionRegistry registry;
        select_names(registry, {}, config, false);
        registry.resolve();
        expect(!registry.force_enable(OptionalExtension::SURFACE_MAINTENANCE1));
        expect(!registry.enabled(OptionalExtension::SURFACE_MAINTENANCE1));
    };

    // `select()` chains the feature structure of an extension only when
    // VulkanDeviceConfigExt asks for it. force_enable() therefore has no probed
    // feature state to work with for a switched-off extension: it must refuse,
    // because enabling the name without its VkPhysicalDevice*Features* bits would
    // create a logical device that reports the extension but not the feature it
    // exists for (and chaining the structure afterwards is impossible - the
    // vkGetPhysicalDeviceFeatures2 probe already ran).
    "vk_optional_extension_force_enable_never_enables_unprobed_features"_test = [] {
        AllDisabledConfig config;
        auto supported = names({"VK_KHR_maintenance8"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        expect(registry.supported(OptionalExtension::MAINTENANCE8));
        expect(!registry.requested(OptionalExtension::MAINTENANCE8));
        expect(find_feature(registry.feature_query_chain(),
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR) ==
               nullptr)
            << "a switched-off extension is never probed";
        expect(!registry.force_enable(OptionalExtension::MAINTENANCE8))
            << "force_enable must fail closed without probed feature bits";
        registry.resolve();
        expect(!registry.enabled(OptionalExtension::MAINTENANCE8));
        expect(registry.enabled_extension_names().empty())
            << "no name may reach VkDeviceCreateInfo without its feature struct";
    };

    "vk_optional_extension_status_string_reports_state"_test = [] {
        AllEnabledConfig config;
        auto supported = names({"VK_KHR_maintenance8", "VK_KHR_surface_maintenance1"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        auto maintenance = static_cast<VkPhysicalDeviceMaintenance8FeaturesKHR *>(
            find_feature(registry.feature_query_chain(),
                         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR));
        expect(maintenance != nullptr);
        maintenance->maintenance8 = VK_TRUE;
        registry.note_enabled_extension("VK_KHR_swapchain");
        registry.resolve();
        auto status = registry.status_string();
        expect(status.find("VK_KHR_maintenance8 [enabled]") != luisa::string::npos);
        expect(status.find("VK_KHR_surface_maintenance1 [enabled]") != luisa::string::npos);
        expect(status.find("VK_EXT_descriptor_heap") == luisa::string::npos)
            << "extensions the device never exposed stay out of the log";
    };

    "vk_optional_extension_debug_only_extensions_follow_ndebug"_test = [] {
        AllEnabledConfig config;
        auto supported = names({"VK_KHR_robustness2"});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        registry.resolve();
#ifdef NDEBUG
        expect(!registry.requested(OptionalExtension::ROBUSTNESS2))
            << "robustness2 is a debug-only aid";
        expect(!registry.enabled(OptionalExtension::ROBUSTNESS2));
#else
        expect(registry.requested(OptionalExtension::ROBUSTNESS2));
#endif
    };

    "vk_optional_extension_prefers_ext_opacity_micromap_regardless_of_driver_order"_test = [] {
        AllEnabledConfig config;
        // Driver lists KHR before EXT: primary EXT spelling must still win.
        auto supported = names({
            VK_KHR_OPACITY_MICROMAP_EXTENSION_NAME,
            VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME});
        OptionalExtensionRegistry registry;
        select_names(registry, supported, config, false);
        auto *feat = static_cast<VkPhysicalDeviceOpacityMicromapFeaturesEXT *>(
            find_feature(registry.feature_query_chain(),
                         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT));
        expect(feat != nullptr);
        feat->micromap = VK_TRUE;
        registry.note_enabled_extension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        registry.resolve();
        auto const &state = registry.state(OptionalExtension::OPACITY_MICROMAP);
        expect(state.enabled);
        expect(luisa::string_view{state.name} ==
               luisa::string_view{VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME})
            << "EXT spelling must take precedence over KHR alias when both are supported";
    };

    // A Khronos validation layer rejects any pNext chain that carries an sType it
    // does not know (VUID-VkDeviceCreateInfo-pNext-pNext, also for
    // vkGetPhysicalDeviceFeatures2), and the backend's debug messenger escalates
    // that into a failed device creation. Vulkan 1.4.321 is the oldest header set
    // this backend accepts, so every feature structure added after it is gated on
    // the active layer's spec version.
    "vk_optional_extension_validation_layer_version_gates_new_structures"_test = [] {
        AllEnabledConfig config;
        auto supported = names({"VK_KHR_shader_fma"});
        auto probe_fma = [](OptionalExtensionRegistry &registry) noexcept {
            return static_cast<VkPhysicalDeviceShaderFmaFeaturesKHR *>(
                find_feature(registry.feature_query_chain(),
                             VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR));
        };
        {
            // VK_KHR_shader_fma's feature structure postdates 1.4.321: it must
            // neither be probed nor declared, and the skip is reported so the
            // device log can explain the missing optimization.
            OptionalExtensionRegistry registry;
            select_names(registry, supported, config, false, 0u,
                         VK_MAKE_API_VERSION(0, 1, 4, 321));
            expect(registry.validation_layer_version() ==
                   VK_MAKE_API_VERSION(0, 1, 4, 321));
            expect(probe_fma(registry) == nullptr)
                << "a structure newer than the validation layer must not be probed";
            expect(!registry.supported(OptionalExtension::SHADER_FMA));
            expect(registry.validation_suppressed_extension_count() == 1u)
                << "the suppressed extension must be reported to the device log";
            registry.resolve();
            expect(!registry.enabled(OptionalExtension::SHADER_FMA));
            expect(registry.enabled_extension_names().empty())
                << "neither the name nor the structure may reach vkCreateDevice";
        }
        {
            // The vendored headers this backend compiles against (1.4.368) know
            // the structure, so a layer at that version restores the extension.
            OptionalExtensionRegistry registry;
            select_names(registry, supported, config, false, 0u,
                         VK_MAKE_API_VERSION(0, 1, 4, 368));
            auto *fma = probe_fma(registry);
            expect(fma != nullptr);
            expect(registry.validation_suppressed_extension_count() == 0u);
            fma->shaderFmaFloat32 = VK_TRUE;
            registry.resolve();
            expect(registry.enabled(OptionalExtension::SHADER_FMA));
        }
        {
            // ~0u means "no validation layer can reject anything" (validation off).
            OptionalExtensionRegistry registry;
            select_names(registry, supported, config, false, 0u, ~0u);
            expect(probe_fma(registry) != nullptr);
            expect(registry.validation_suppressed_extension_count() == 0u);
        }
        // A post-1.4.321 primary spelling with a pre-1.4.321 twin still
        // negotiates: VK_KHR_copy_memory_indirect arrived after 1.4.321 while
        // VK_NV_copy_memory_indirect defines its own, older sType.
        {
            auto both = names({VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME,
                               VK_NV_COPY_MEMORY_INDIRECT_EXTENSION_NAME});
            OptionalExtensionRegistry registry;
            select_names(registry, both, config, false, 0u,
                         VK_MAKE_API_VERSION(0, 1, 4, 321));
            expect(registry.supported(OptionalExtension::COPY_MEMORY_INDIRECT));
            expect(luisa::string_view{
                       registry.state(OptionalExtension::COPY_MEMORY_INDIRECT).name} ==
                   "VK_NV_copy_memory_indirect")
                << "the older twin spelling is the one the layer can validate";
            auto *feature = find_feature(
                registry.feature_query_chain(),
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_NV);
            expect(feature != nullptr)
                << "the downgraded spelling must be probed with its own sType";
            // The NV spelling shares the KHR layout (sType/pNext/bool), which is
            // why the registry can drive it through the KHR structure type.
            static_cast<VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR *>(feature)
                ->indirectMemoryCopy = VK_TRUE;
            registry.resolve();
            expect(registry.enabled(OptionalExtension::COPY_MEMORY_INDIRECT));
            auto declared = false;
            for (auto name : registry.enabled_extension_names()) {
                if (luisa::string_view{name} == "VK_NV_copy_memory_indirect") {
                    declared = true;
                }
            }
            expect(declared);
        }
        {
            // Only the newer spelling exposed: the entry fails closed instead of
            // probing an sType the layer does not know.
            auto newer_only = names({VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME});
            OptionalExtensionRegistry registry;
            select_names(registry, newer_only, config, false, 0u,
                         VK_MAKE_API_VERSION(0, 1, 4, 321));
            expect(!registry.supported(OptionalExtension::COPY_MEMORY_INDIRECT));
            expect(registry.feature_query_chain() == nullptr);
            expect(registry.validation_suppressed_extension_count() == 1u);
            registry.resolve();
            expect(registry.enabled_extension_names().empty());
        }
    };

    // V2/D2: VK_NV_shader_subgroup_partitioned is the legacy alias of
    // VK_EXT_shader_subgroup_partitioned. The NV spelling predates
    // VkPhysicalDeviceShaderSubgroupPartitionedFeaturesEXT and has no feature
    // structure or feature bit of its own, so extension presence alone implies
    // support: the registry must neither probe nor chain the EXT feature
    // structure, and the post-1.4.321 validation-layer gate (which guards the
    // EXT structure) must not suppress the NV alias.
    "vk_optional_extension_nv_subgroup_partitioned_alias_uses_presence_only"_test = [] {
        auto declares = [](const OptionalExtensionRegistry &registry,
                           const char *name) {
            for (auto enabled : registry.enabled_extension_names()) {
                if (luisa::string_view{enabled} == name) { return true; }
            }
            return false;
        };
        constexpr auto old_layer = VK_MAKE_API_VERSION(0, 1, 4, 321);
        constexpr auto new_layer = VK_MAKE_API_VERSION(0, 1, 4, 368);
        auto nv_only = names({VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME});
        auto ext_only = names({VK_EXT_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME});
        auto both = names({VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME,
                           VK_EXT_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME});
        AllEnabledConfig config;
        {
            // NV alias exposed, old validation layer: presence alone negotiates
            // the extension without any EXT feature probe or suppression.
            OptionalExtensionRegistry registry;
            select_names(registry, nv_only, config, false, 0u, old_layer);
            expect(registry.supported(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.requested(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(luisa::string_view{
                       registry.state(OptionalExtension::SHADER_SUBGROUP_PARTITIONED).name} ==
                   VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME)
                << "the spelling the device exposes must be the one enabled";
            expect(registry.validation_suppressed_extension_count() == 0u)
                << "the featureless NV alias must not be suppressed by the "
                   "post-1.4.321 EXT structure gate";
            expect(registry.feature_query_chain() == nullptr)
                << "NV alias presence alone must not chain the EXT feature "
                   "structure";
            registry.resolve();
            expect(registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.device_feature_chain(nullptr) == nullptr)
                << "a featureless alias must not extend the device chain";
            expect(declares(registry, VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME));
            expect(!declares(registry, VK_EXT_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME));
        }
        {
            // NV alias on a modern layer behaves identically.
            OptionalExtensionRegistry registry;
            select_names(registry, nv_only, config, false, 0u, new_layer);
            expect(registry.supported(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.feature_query_chain() == nullptr);
            expect(registry.validation_suppressed_extension_count() == 0u);
            registry.resolve();
            expect(registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.device_feature_chain(nullptr) == nullptr);
        }
        {
            // EXT spelling only, old layer: the EXT feature structure is newer
            // than the layer, so it stays suppressed and fails closed.
            OptionalExtensionRegistry registry;
            select_names(registry, ext_only, config, false, 0u, old_layer);
            expect(!registry.supported(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.validation_suppressed_extension_count() == 1u)
                << "the EXT structure must still respect the validation layer gate";
            expect(registry.feature_query_chain() == nullptr);
            registry.resolve();
            expect(!registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.enabled_extension_names().empty());
        }
        {
            // EXT spelling only, modern layer: the EXT structure is probed and
            // its feature bit decides enablement.
            OptionalExtensionRegistry registry;
            select_names(registry, ext_only, config, false, 0u, new_layer);
            expect(registry.supported(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            auto feature = find_feature(
                registry.feature_query_chain(),
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_PARTITIONED_FEATURES_EXT);
            expect(feature != nullptr)
                << "the EXT spelling must probe its feature structure";
            expect(registry.validation_suppressed_extension_count() == 0u);
            registry.resolve();
            expect(!registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED))
                << "a clear EXT feature bit must reject the extension";
            if (feature != nullptr) {
                static_cast<VkPhysicalDeviceShaderSubgroupPartitionedFeaturesEXT *>(feature)
                    ->shaderSubgroupPartitioned = VK_TRUE;
            }
            registry.resolve();
            expect(registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.device_feature_chain(nullptr) == feature);
            expect(declares(registry, VK_EXT_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME));
        }
        {
            // Both spellings, old layer: the EXT primary is suppressed while the
            // NV alias still negotiates by presence alone.
            OptionalExtensionRegistry registry;
            select_names(registry, both, config, false, 0u, old_layer);
            expect(registry.supported(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(luisa::string_view{
                       registry.state(OptionalExtension::SHADER_SUBGROUP_PARTITIONED).name} ==
                   VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME)
                << "the older alias must win when the EXT structure is unknown "
                   "to the active validation layer";
            expect(registry.validation_suppressed_extension_count() == 0u);
            expect(registry.feature_query_chain() == nullptr);
            registry.resolve();
            expect(registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.device_feature_chain(nullptr) == nullptr);
            expect(declares(registry, VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME));
            expect(!declares(registry, VK_EXT_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME));
        }
        {
            // force_enable() on a switched-off NV alias needs no probed feature
            // state: extension presence is the entire contract.
            AllDisabledConfig disabled;
            OptionalExtensionRegistry registry;
            select_names(registry, nv_only, disabled, false, 0u, old_layer);
            expect(registry.supported(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(!registry.requested(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            registry.resolve();
            expect(!registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.force_enable(OptionalExtension::SHADER_SUBGROUP_PARTITIONED))
                << "the featureless NV alias must be force-enableable by presence alone";
            expect(registry.enabled(OptionalExtension::SHADER_SUBGROUP_PARTITIONED));
            expect(registry.device_feature_chain(nullptr) == nullptr);
            expect(declares(registry, VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME));
        }
    };

    "vk_optional_extension_expect_assume_promotes_in_core_1_4_without_declaring_name"_test = [] {
        AllEnabledConfig config;
        constexpr auto v14 = VK_MAKE_API_VERSION(0, 1, 4, 0);
        {
            OptionalExtensionRegistry registry;
            select_names(registry, {}, config, false, v14);
            expect(registry.supported(OptionalExtension::SHADER_EXPECT_ASSUME))
                << "Vulkan 1.4 supplies shaderExpectAssume as a core feature";
            auto feature = static_cast<VkPhysicalDeviceShaderExpectAssumeFeatures *>(
                find_feature(registry.feature_query_chain(),
                             VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES));
            expect(feature != nullptr);
            if (feature != nullptr) { feature->shaderExpectAssume = VK_TRUE; }
            registry.resolve();
            expect(registry.enabled(OptionalExtension::SHADER_EXPECT_ASSUME));
            expect(registry.enabled_extension_names().empty())
                << "a feature supplied by core Vulkan 1.4 must not declare the KHR name";
            auto *enabled = registry.feature_struct<VkPhysicalDeviceShaderExpectAssumeFeatures>(
                OptionalExtension::SHADER_EXPECT_ASSUME);
            expect(enabled != nullptr);
            if (enabled != nullptr) {
                expect(enabled->shaderExpectAssume == VK_TRUE);
            }
        }
        {
            constexpr auto v13 = VK_MAKE_API_VERSION(0, 1, 3, 0);
            OptionalExtensionRegistry registry;
            select_names(registry, {}, config, false, v13);
            expect(!registry.supported(OptionalExtension::SHADER_EXPECT_ASSUME))
                << "before Vulkan 1.4 the extension name must be exposed";
        }
    };
}
