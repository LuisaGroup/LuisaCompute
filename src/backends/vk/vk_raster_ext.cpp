#include "vk_raster_ext.h"
#include "device.h"
#include "../common/hlsl/shader_compiler.h"
#include "../common/hlsl/hlsl_codegen.h"
#include "shader_serializer.h"
#include "raster_shader.h"
#include "sampler_anisotropy.h"
#include "../common/backend_print_code.h"
#include <luisa/ast/statement.h>
#include <string_view>
#include <utility>

namespace lc::vk {
namespace {

// Subgroup / warp operations that are legal in vertex and fragment stages once
// the device reports subgroup support for both stages. The compatibility HLSL
// raster route must fail closed for them when the physical device does not
// expose subgroup operations in both raster stages, and must reject the
// compute-only SubgroupId / NumSubgroups builtins outright.
[[nodiscard]] bool is_raster_subgroup_call_op(CallOp op) noexcept {
    switch (op) {
        case CallOp::WARP_IS_FIRST_ACTIVE_LANE:
        case CallOp::WARP_FIRST_ACTIVE_LANE:
        case CallOp::WARP_ACTIVE_ALL_EQUAL:
        case CallOp::WARP_ACTIVE_BIT_AND:
        case CallOp::WARP_ACTIVE_BIT_OR:
        case CallOp::WARP_ACTIVE_BIT_XOR:
        case CallOp::WARP_ACTIVE_COUNT_BITS:
        case CallOp::WARP_ACTIVE_MAX:
        case CallOp::WARP_ACTIVE_MIN:
        case CallOp::WARP_ACTIVE_PRODUCT:
        case CallOp::WARP_ACTIVE_SUM:
        case CallOp::WARP_ACTIVE_ALL:
        case CallOp::WARP_ACTIVE_ANY:
        case CallOp::WARP_ACTIVE_BIT_MASK:
        case CallOp::WARP_PREFIX_COUNT_BITS:
        case CallOp::WARP_PREFIX_SUM:
        case CallOp::WARP_PREFIX_PRODUCT:
        case CallOp::WARP_READ_LANE:
        case CallOp::WARP_READ_FIRST_ACTIVE_LANE:
        case CallOp::WARP_BROADCAST:
        case CallOp::WARP_SHUFFLE_XOR:
        case CallOp::WARP_SHUFFLE_UP:
        case CallOp::WARP_SHUFFLE_DOWN:
        case CallOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
        case CallOp::WARP_PREFIX_SUM_INCLUSIVE:
        case CallOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
        case CallOp::WARP_LAST_ACTIVE_LANE:
        case CallOp::WARP_BALLOT_FIND_MSB:
        case CallOp::WARP_BALLOT_BIT_EXTRACT:
        case CallOp::WARP_INVERSE_BALLOT:
        case CallOp::SYNCHRONIZE_SUBGROUP:
        case CallOp::WARP_MATCH_ANY:
        case CallOp::WARP_MULTI_PREFIX_SUM:
        case CallOp::WARP_MULTI_PREFIX_PRODUCT:
        case CallOp::WARP_MULTI_PREFIX_BIT_AND:
        case CallOp::WARP_MULTI_PREFIX_BIT_OR:
        case CallOp::WARP_MULTI_PREFIX_BIT_XOR:
        case CallOp::WARP_MULTI_PREFIX_COUNT_BITS:
        case CallOp::WARP_CLUSTERED_SUM:
        case CallOp::WARP_CLUSTERED_PRODUCT:
        case CallOp::WARP_CLUSTERED_MIN:
        case CallOp::WARP_CLUSTERED_MAX:
        case CallOp::WARP_CLUSTERED_BIT_AND:
        case CallOp::WARP_CLUSTERED_BIT_OR:
        case CallOp::WARP_CLUSTERED_BIT_XOR:
        case CallOp::QUAD_READ_LANE_AT:
        case CallOp::QUAD_SWAP_X:
        case CallOp::QUAD_SWAP_Y:
        case CallOp::QUAD_SWAP_DIAGONAL:
        case CallOp::QUAD_ALL:
        case CallOp::QUAD_ANY:
        case CallOp::WARP_ROTATE: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_raster_quad_call_op(CallOp op) noexcept {
    switch (op) {
        case CallOp::QUAD_READ_LANE_AT:
        case CallOp::QUAD_SWAP_X:
        case CallOp::QUAD_SWAP_Y:
        case CallOp::QUAD_SWAP_DIAGONAL:
        case CallOp::QUAD_ALL:
        case CallOp::QUAD_ANY: return true;
        default: return false;
    }
}

struct RasterSubgroupUse {
    bool subgroup_operations{false};
    bool quad_operations{false};
    const char *compute_only_register{nullptr};
};

[[nodiscard]] RasterSubgroupUse analyze_raster_subgroup_use(
    Function stage) noexcept {
    RasterSubgroupUse result{};
    luisa::unordered_set<decltype(stage.builder())> visited;
    auto inspect = [&](auto &&self, Function f) noexcept -> void {
        if (result.compute_only_register != nullptr) { return; }
        auto visit = [&](const Expression *expr) noexcept {
            if (result.compute_only_register != nullptr) { return; }
            switch (expr->tag()) {
                case Expression::Tag::CALL: {
                    auto call = static_cast<const CallExpr *>(expr);
                    if (call->is_custom()) {
                        auto callee = call->custom();
                        if (visited.emplace(callee.builder()).second) {
                            self(self, callee);
                        }
                    } else if (is_raster_subgroup_call_op(call->op())) {
                        result.subgroup_operations = true;
                        result.quad_operations |= is_raster_quad_call_op(call->op());
                    }
                    break;
                }
                case Expression::Tag::REF: {
                    auto tag =
                        static_cast<const RefExpr *>(expr)->variable().tag();
                    switch (tag) {
                        case Variable::Tag::SUBGROUP_COUNT:
                            result.compute_only_register = "subgroup_count";
                            break;
                        case Variable::Tag::SUBGROUP_ID:
                            result.compute_only_register = "subgroup_id";
                            break;
                        case Variable::Tag::WARP_LANE_COUNT:
                        case Variable::Tag::WARP_LANE_ID:
                        case Variable::Tag::WARP_LANE_MASK_EQ:
                        case Variable::Tag::WARP_LANE_MASK_GE:
                        case Variable::Tag::WARP_LANE_MASK_GT:
                        case Variable::Tag::WARP_LANE_MASK_LE:
                        case Variable::Tag::WARP_LANE_MASK_LT:
                            result.subgroup_operations = true;
                            break;
                        default: break;
                    }
                    break;
                }
                default: break;
            }
        };
        auto ignore = [](const Statement *) noexcept {};
        traverse_expressions<true>(f.body(), visit, ignore, ignore);
    };
    inspect(inspect, stage);
    return result;
}

}// namespace

// Rasterisation extensions (see `raster_extension_plan.h` for the decisions and
// `src/tests/unit/ext/test_vk_ext_raster.cpp` for the covered cases).
//
// The negotiated switches live in `VulkanDeviceConfigExt` and the fast paths are
// gated on `Device::optional_extension_enabled()`, so a device that does not
// expose an extension - or that has it switched off - keeps the code below
// unchanged. Four of the six extensions this file group negotiates stay
// *enabled but inactive*, because the public raster API
// (`DrawRasterSceneCommand` / `RasterState` / `RasterMesh`) cannot express what
// they would need; each one names the missing API here so a future change is
// local:
//
//  * VK_EXT_primitive_restart_index - `vkCmdSetPrimitiveRestartIndexEXT` must be
//    recorded after `vkCmdBindIndexBuffer` (that bind restores the index type's
//    default), i.e. in the draw loop of `stream.cpp`, which does not call
//    `cmd_set_primitive_restart_index()` yet. The public API has no restart index
//    at all (`RasterState` has list topologies only, so restart is illegal
//    without VK_EXT_primitive_topology_list_restart), so nothing requests one.
//    Missing: a restart index on `RasterState`, and a recording point in the
//    `RASTER_DRAW_SCENE` draw loop.
//  * VK_EXT_custom_resolve - needs a resolve attachment on the command
//    (`DrawRasterSceneCommand` has render targets + one depth buffer only), a
//    multisampled attachment (`create_raster_render_pass` always uses
//    VK_SAMPLE_COUNT_1_BIT), and a render pass instance opened by
//    `vkCmdBeginRendering` for `vkCmdBeginCustomResolveEXT`. Missing: resolve
//    attachments plus dynamic rendering in the raster draw path.
//  * VK_EXT_fragment_density_map_offset - needs a fragment density map
//    attachment (so VK_EXT_fragment_density_map must be negotiated too, and the
//    color/depth attachments need VK_IMAGE_CREATE_FRAGMENT_DENSITY_MAP_OFFSET_BIT_EXT)
//    and an end-of-pass structure, which requires `vkCmdEndRenderPass2` /
//    `vkCmdEndRendering2EXT` in the draw loop of `stream.cpp`. Missing: a
//    density map attachment in the public API and `VkSubpassEndInfo`-carrying
//    end-pass recording.
//  * VK_KHR_pipeline_library_group_handles - only meaningful for a ray tracing
//    pipeline that links VK_KHR_pipeline_library libraries
//    (VK_PIPELINE_CREATE_LIBRARY_BIT_KHR); `rt_shader.cpp` builds monolithic
//    pipelines. Missing: a pipeline-library code path in the RT shader.
//  * VK_EXT_multisampled_render_to_swapchain - needs the swapchain creation flag
//    (`swapchain.cpp`), VK_EXT_multisampled_render_to_single_sampled's
//    `VkRenderPassMultisampledRenderToSingleSampledInfoEXT` on a multisampled
//    subpass, and swapchain-image attachments. Missing: swapchain flags plus a
//    multisampled render pass.
//
// VK_KHR_depth_clamp_zero_one is the one extension of the group with a live fast
// path: its device feature clamps the fragment depth to [0, 1] on every raster
// pipeline, which is the range D3D12's rasteriser uses. Both pipeline creation
// sites take that decision from `plan_raster_pipeline_extensions()` and report
// the extension as active once such a pipeline exists.

ResourceCreationInfo VkRasterExt::create_raster_shader(
    [[maybe_unused]] const MeshFormat &mesh_format,
    Function vert,
    Function pixel,
    const ShaderOption &option) noexcept {
      LUISA_ASSERT(option.compile_only, "Raster only allow AOT.");
      LUISA_ASSERT(!option.name.empty(), "Raster shader name must not be empty.");
      // Subgroup / quad operations are only valid in raster stages when the
      // physical device reports subgroup support for both vertex and fragment.
      // Reject the compute-only subgroup builtins before codegen as well: their
      // SPIR-V BuiltIns (SubgroupId / NumSubgroups) are compute/mesh/task only.
      auto vert_subgroup = analyze_raster_subgroup_use(vert);
      auto pixel_subgroup = analyze_raster_subgroup_use(pixel);
      for (auto [stage_name, use] :
           {std::pair{"vertex", vert_subgroup},
            std::pair{"fragment", pixel_subgroup}}) {
          if (use.compute_only_register != nullptr) {
              LUISA_ERROR(
                  "Vulkan raster {} shader '{}' uses special register '{}', "
                  "which SPIR-V/Vulkan permits only in compute, mesh, and task "
                  "execution models ({}); vertex and fragment shaders cannot "
                  "use it.",
                  stage_name, option.name, use.compute_only_register,
                  std::string_view{use.compute_only_register} ==
                          std::string_view{"subgroup_count"} ?
                      "VUID-NumSubgroups-NumSubgroups-04293" :
                      "VUID-SubgroupId-SubgroupId-04367");
          }
      }
      if (vert_subgroup.subgroup_operations ||
          pixel_subgroup.subgroup_operations) {
          auto subgroup_caps = _device->query_subgroup_capabilities();
          if (!has_subgroup_feature(subgroup_caps.features,
                                    SubgroupFeatureFlags::RasterStages)) {
              LUISA_ERROR(
                  "Vulkan raster shader '{}' uses subgroup or quad operations, "
                  "but this logical device does not report subgroup support in "
                  "both the vertex and fragment stages "
                  "(VkPhysicalDeviceSubgroupProperties::supportedStages must "
                  "contain VK_SHADER_STAGE_VERTEX_BIT and "
                  "VK_SHADER_STAGE_FRAGMENT_BIT).",
                  option.name);
          }
          if (vert_subgroup.quad_operations &&
              !_device->subgroup_quad_operations_in_all_stages()) {
              LUISA_ERROR(
                  "Vulkan raster vertex shader '{}' uses quad subgroup "
                  "operations, but this device reports "
                  "VkPhysicalDeviceSubgroupProperties::"
                  "quadOperationsInAllStages == VK_FALSE; quad operations are "
                  "then only available in fragment and compute shaders.",
                  option.name);
          }
      }
      auto vert_sampler_usage = detail::analyze_sampler_usage(vert);
    auto pixel_sampler_usage = detail::analyze_sampler_usage(pixel);
    if (vert_sampler_usage.has_invalid_filter ||
        pixel_sampler_usage.has_invalid_filter) [[unlikely]] {
        LUISA_ERROR(
            "Vulkan raster shader '{}' contains an explicit texture sampler "
            "filter outside the valid [0, 4) selector range.",
            option.name);
    }
    auto has_dynamic_sampler_filter =
        vert_sampler_usage.has_dynamic_filter ||
        pixel_sampler_usage.has_dynamic_filter;
    auto unrestricted_native_sampler_access =
        !option.native_include.empty();
    auto requires_sampler_anisotropy =
        vert_sampler_usage.requires_anisotropy ||
        pixel_sampler_usage.requires_anisotropy ||
        unrestricted_native_sampler_access;
    if (!detail::sampler_requirement_is_supported(
            requires_sampler_anisotropy,
            _device->enable_sampler_anisotropy())) [[unlikely]] {
        if (unrestricted_native_sampler_access) {
            LUISA_ERROR(
                "Vulkan raster shader '{}' includes unrestricted native "
                "HLSL, which may access anisotropic sampler-heap entries, "
                "but samplerAnisotropy is not enabled on this logical device.",
                option.name);
        }
        if (has_dynamic_sampler_filter) {
            LUISA_ERROR(
                "Vulkan raster shader '{}' dynamically selects a texture "
                "sampler filter, which may select ANISOTROPIC, but "
                "samplerAnisotropy is not enabled on this logical device.",
                option.name);
        }
        LUISA_ERROR(
            "Vulkan raster shader '{}' selects ANISOTROPIC texture filtering, "
            "but samplerAnisotropy is not enabled on this logical device.",
            option.name);
    }
    uint mask = 0;
    if (option.enable_fast_math) {
        mask |= 1;
    }
    if (option.enable_debug_info) {
        mask |= 2;
    }
      // The software BF16 header is part of the generated source whenever this
      // device cannot compile the native type (see bfloat16_fallback.bytes).
      // See Device::_create_shader_hlsl: the optional instructions the generated HLSL
      // may use are exactly the ones this device negotiated.
      auto artifact_features = _device->enabled_spirv_artifact_features();
      hlsl::SpirvShaderCapabilities spirv_capabilities;
      spirv_capabilities.fma =
          (artifact_features & spirv::target_feature::shader_fma_float32) != 0u;
      spirv_capabilities.abort =
          (artifact_features & spirv::target_feature::shader_abort) != 0u;
      // A pixel shader can run an inline ray query too, so it can read the cluster ID of
      // the intersection it committed.  Same device decision as
      // Device::_create_shader_hlsl: VK_NV_cluster_acceleration_structure is a device
      // feature, not a shader-capability opt-in.
      spirv_capabilities.cluster_acceleration_structure =
          _device->enable_cluster_acceleration_structure();
      // Same device decision as Device::_create_shader_hlsl: maintenance9 only
      // relaxes the bitwise operand width, so it follows the negotiated
      // extension rather than an artifact-feature bit.
      spirv_capabilities.maintenance9_bitwise =
          _device->optional_extension_enabled(
              detail::OptionalExtension::MAINTENANCE9);
      auto code = hlsl::CodegenUtility{}.RasterCodegen(
          vert, pixel, option.native_include, mask, true, false,
          option.enable_debug_info, option.enable_fast_math,
          /*fallback_rtx=*/false,
          /*bf16_fallback=*/!_device->supports_native_bfloat16(),
          /*spirv_capabilities=*/spirv_capabilities);
    if (luisa::compute::backend_print_code_enabled()) {
        auto dump_name = option.name;
        auto dump_file_name = luisa::format("hlsl_output_{}.hlsl", dump_name);
        auto f = fopen(dump_file_name.c_str(), "wb");
        if (f) {
            fwrite(code.result.data(), code.result.size(), 1, f);
            fclose(f);
        }
    }
    vstd::MD5 check_md5({reinterpret_cast<uint8_t const *>(code.result.data() + code.immutableHeaderSize), code.result.size() - code.immutableHeaderSize});
    auto comp_result = Device::compiler()->compile_raster(code.result.view(), !option.enable_debug_info, kShaderModel, option.enable_fast_math, true, option.enable_debug_info,
                                        /*spirv_capabilities=*/spirv_capabilities);
    if (comp_result.vertex.is_type_of<vstd::string>()) [[unlikely]] {
        LUISA_ERROR("DXC compile vertex-shader error: {}", *comp_result.vertex.try_get<vstd::string>());
    }
    if (comp_result.pixel.is_type_of<vstd::string>()) [[unlikely]] {
        LUISA_ERROR("DXC compile pixel-shader error: {}", *comp_result.pixel.try_get<vstd::string>());
    }
    auto kernel_args = [&]() {
        auto vert_span = vert.arguments();
        auto vert_args =
            vstd::range_linker{
                vstd::make_ite_range(vert_span.subspan(1)),
                vstd::transform_range{
                    [&](Variable const &var) {
                        return std::pair<Variable, Usage>{var, vert.variable_usage(var.uid())};
                    }}};
        auto pixel_span = pixel.arguments();
        auto pixel_args =
            vstd::range_linker{
                vstd::make_ite_range(pixel_span.subspan(1)),
                vstd::transform_range{
                    [&](Variable const &var) {
                        return std::pair<Variable, Usage>{var, pixel.variable_usage(var.uid())};
                    }}};
        auto args = vstd::tuple_range(std::move(vert_args), std::move(pixel_args)).i_range();
        return ShaderSerializer::serialize_saved_args(args);
    }();
    auto &&vert_buffer = comp_result.vertex.get<0>();
    auto &&pixel_buffer = comp_result.pixel.get<0>();
      auto required_spirv_features =
          _device->enabled_spirv_artifact_features();
      if (requires_sampler_anisotropy) {
          required_spirv_features |=
              spirv::target_feature::sampler_anisotropy;
      }
      auto feature_check = spirv::check_spirv_target_feature_requirements(
          required_spirv_features,
          _device->enabled_spirv_artifact_features());
      LUISA_ASSERT(
          static_cast<bool>(feature_check),
          "Vulkan raster SPIR-V artifact requires unavailable features "
          "0x{:016x} or unknown features 0x{:016x}.",
          feature_check.missing_required_bits,
          feature_check.unknown_required_bits);
      auto required_spirv_features2 =
          enabled_spirv_artifact_features2(_device);
      auto feature_check2 =
          spirv::check_spirv_target_feature_requirements2(
              required_spirv_features2,
              enabled_spirv_artifact_features2(_device));
      LUISA_ASSERT(
          static_cast<bool>(feature_check2),
          "Vulkan raster SPIR-V artifact requires unavailable "
          "target-feature2 bits 0x{:016x} or unknown bits 0x{:016x}.",
          feature_check2.missing_required_bits,
          feature_check2.unknown_required_bits);
    // Plan P5.1: the shader cache is one device-wide resource; its lock is the same
    // one the compute path uses, so a raster artifact write cannot interleave with a
    // worker's compute artifact read.
    std::lock_guard cache_lock{_device->shader_cache_mutex()};
    ShaderSerializer::serialize_raster(
        code.properties,
        kernel_args,
        check_md5,
        code.typeMD5,
        option.name,
        {reinterpret_cast<const uint *>(vert_buffer->GetBufferPointer()), vert_buffer->GetBufferSize() / sizeof(uint)},
        {reinterpret_cast<const uint *>(pixel_buffer->GetBufferPointer()), pixel_buffer->GetBufferSize() / sizeof(uint)},
        SerdeType::kByteCode,
        _device->binary_io(),
        code.useTex2DBindless,
        code.useTex3DBindless,
        code.useBufferBindless,
        code.printers,
        code.validation_count,
          SpirvArtifactFeatureRequirements{required_spirv_features,
                                           required_spirv_features2},
          detail::ShaderCodegenDialect::HLSL_SPIRV);
    return ResourceCreationInfo::make_invalid();
}

ResourceCreationInfo VkRasterExt::load_raster_shader(
    luisa::span<Type const *const> types,
    luisa::string_view ser_path) noexcept {
    auto expected_type_md5 = hlsl::CodegenUtility::GetTypeMD5(types);
    std::lock_guard cache_lock{_device->shader_cache_mutex()};
    auto deser_result = ShaderSerializer::try_deser_raster(
        _device, {}, expected_type_md5, {}, ser_path,
        SerdeType::kByteCode, _device->binary_io());
    if (!deser_result.shader)
        return ResourceCreationInfo::make_invalid();
    ResourceCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(deser_result.shader);
    return info;
}

void VkRasterExt::destroy_raster_shader(uint64_t handle) noexcept {
    delete reinterpret_cast<RasterShader *>(handle);
}

}// namespace lc::vk
