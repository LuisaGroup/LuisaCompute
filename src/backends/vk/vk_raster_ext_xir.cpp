#if defined(LUISA_XIR_TO_SPIRV) && defined(LC_NO_HLSL_BUILTIN)

#include "vk_raster_ext.h"
#include "device.h"
#include "float_atomic_policy.h"
#include "raster_shader.h"
#include "shader_artifact_codec.h"
#include "shader_serializer.h"
#include "../common/env_flag.h"
#include "../common/backend_print_code.h"
#include <spirv_codegen/raster.h>
#include <luisa/ast/statement.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>

namespace lc::vk {
namespace {

constexpr auto kDialect = detail::ShaderCodegenDialect::XIR_SPIRV;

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

// Whether the vertex stage (or any callable it reaches) executes a quad
// subgroup operation. Vulkan only allows those in vertex shaders when
// VkPhysicalDeviceSubgroupProperties::quadOperationsInAllStages is VK_TRUE;
// otherwise the code generator must stay fail-closed or use its portable
// shuffle fallback.
[[nodiscard]] bool raster_stage_uses_quad_operations(Function stage) noexcept {
    auto result = false;
    luisa::unordered_set<decltype(stage.builder())> visited;
    auto inspect = [&](auto &&self, Function f) noexcept -> void {
        if (result) { return; }
        auto visit = [&](const Expression *expr) noexcept {
            if (result || expr->tag() != Expression::Tag::CALL) { return; }
            auto call = static_cast<const CallExpr *>(expr);
            if (call->is_custom()) {
                auto callee = call->custom();
                if (visited.emplace(callee.builder()).second) {
                    self(self, callee);
                }
            } else if (is_raster_quad_call_op(call->op())) {
                result = true;
            }
        };
        auto ignore = [](const Statement *) noexcept {};
        traverse_expressions<true>(f.body(), visit, ignore, ignore);
    };
    inspect(inspect, stage);
    return result;
}

[[nodiscard]] vstd::MD5 raster_cache_key(const raster::Plan &plan, const ShaderOption &option,
                                         const spirv::SpirvTargetFeatures &target) noexcept {
    auto captures = uint64_t{};
    for (auto &arg : plan.bindings) {
        if (arg.tag == Argument::Tag::BUFFER) {
            // The byte-buffer specialization depends on alignment, never on
            // the resource handle or the actual descriptor address.
            captures = luisa::hash_combine({captures, arg.buffer.offset & 3u});
        }
    }
      uint64_t key[] = {luisa::hash_value(luisa::string_view{"luisa-vk-xir-raster"}), kRasterCodegenRevision,
                        plan.hash(option), captures, target.enabled_mask(), target.enabled_mask2(),
                        target.enabled_raster_mask(),
                        static_cast<uint64_t>(target.buffer_float32_atomic_rmw_policy),
                        static_cast<uint64_t>(target.round_policy), vk_device_detail_2::xir_spirv_environment_hash()};
    return vstd::MD5{vstd::span<const uint8_t>{reinterpret_cast<const uint8_t *>(key), sizeof(key)}};
}

[[nodiscard]] ResourceCreationInfo creation_info(RasterShader *shader) noexcept {
    if (!shader) { return ResourceCreationInfo::make_invalid(); }
    if (luisa::compute::detail::env_flag("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV") &&
        shader->codegen_dialect() != detail::ShaderCodegenDialect::XIR_SPIRV) {
        LUISA_WARNING("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV rejected a non-native raster shader.");
        delete shader;
        return ResourceCreationInfo::make_invalid();
    }
    return {.handle = reinterpret_cast<uint64_t>(shader), .native_handle = shader->pipeline_layout()};
}

}// namespace

ResourceCreationInfo VkRasterExt::create_raster_shader(const MeshFormat &mesh_format, Function vert, Function pixel,
                                                       const ShaderOption &shader_option) noexcept {
    auto profile = shader_option.time_trace || luisa::compute::detail::env_flag("LUISA_VULKAN_PROFILE_COMPILATION");
    luisa::Clock clock;
    auto plan = raster::make_plan(mesh_format, vert, pixel, shader_option);
    if (!plan.diagnostic.empty()) {
        LUISA_WARNING("Invalid native raster {} interface. {}",
                      plan.diagnostic_stage == raster::Stage::vertex ? "vertex" : "fragment", plan.diagnostic);
        return ResourceCreationInfo::make_invalid();
    }
    if (vert.subgroup_config().mode == SubgroupSizeMode::Required ||
        pixel.subgroup_config().mode == SubgroupSizeMode::Required) {
        LUISA_ERROR(
            "Vulkan raster shader '{}' specifies a required subgroup size, "
            "which cannot be enforced on raster stages.",
            shader_option.name);
        return ResourceCreationInfo::make_invalid();
    }
        auto target = spirv::SpirvTargetFeatures::from_enabled_mask(
            _device->enabled_spirv_artifact_features(), RasterShader::enabled_raster_features(*_device));
        target.apply_enabled_mask2(enabled_spirv_artifact_features2(_device));
      // Vulkan's physical `supportedStages` is the per-stage gate for subgroup
      // operations. `RasterStages` is reported only when both vertex and
      // fragment expose subgroup support; otherwise clear every subgroup
      // operation bit before codegen so a raster shader using them fails closed
      // at target-feature validation instead of emitting an invalid module.
      // When the device reports both stages, intersect the target snapshot with
      // the physical `supportedOperations` bits; the shared device-wide enabled
      // mask only derives subgroup operation bits from the compute stage, so
      // this can narrow but never widen the artifact feature contract.
      auto subgroup_caps = _device->query_subgroup_capabilities();
      auto subgroup_features = subgroup_caps.features;
      if (!has_subgroup_feature(subgroup_features,
                                SubgroupFeatureFlags::RasterStages)) {
          target.subgroup_basic = false;
          target.subgroup_vote = false;
          target.subgroup_arithmetic = false;
          target.subgroup_ballot = false;
          target.subgroup_shuffle = false;
          target.subgroup_extended_types = false;
          target.shader_subgroup_partitioned = false;
          target.subgroup_shuffle_relative = false;
          target.subgroup_clustered = false;
          target.subgroup_quad = false;
          target.subgroup_rotate = false;
          target.subgroup_rotate_clustered = false;
          target.subgroup_quad_control = false;
          target.subgroup_partitioned_ext = false;
      } else {
          auto has_feature = [subgroup_features](SubgroupFeatureFlags flag) noexcept {
              return has_subgroup_feature(subgroup_features, flag);
          };
          target.subgroup_basic =
              target.subgroup_basic && has_feature(SubgroupFeatureFlags::Basic);
          target.subgroup_vote =
              target.subgroup_vote && has_feature(SubgroupFeatureFlags::Vote);
          target.subgroup_arithmetic =
              target.subgroup_arithmetic &&
              has_feature(SubgroupFeatureFlags::Arithmetic);
          target.subgroup_ballot =
              target.subgroup_ballot && has_feature(SubgroupFeatureFlags::Ballot);
          target.subgroup_shuffle =
              target.subgroup_shuffle && has_feature(SubgroupFeatureFlags::Shuffle);
          target.subgroup_shuffle_relative =
              target.subgroup_shuffle_relative &&
              has_feature(SubgroupFeatureFlags::ShuffleRelative);
          target.subgroup_clustered =
              target.subgroup_clustered &&
              has_feature(SubgroupFeatureFlags::Clustered);
          target.subgroup_quad =
              target.subgroup_quad && has_feature(SubgroupFeatureFlags::Quad);
          target.subgroup_rotate =
              target.subgroup_rotate &&
              has_feature(SubgroupFeatureFlags::Rotate);
          target.shader_subgroup_partitioned =
              target.shader_subgroup_partitioned &&
              has_feature(SubgroupFeatureFlags::Partitioned);
          target.subgroup_partitioned_ext =
              target.subgroup_partitioned_ext &&
              has_feature(SubgroupFeatureFlags::Partitioned);
          target.subgroup_extended_types =
              target.subgroup_extended_types &&
              (has_feature(SubgroupFeatureFlags::ExtendedTypesInt8) ||
               has_feature(SubgroupFeatureFlags::ExtendedTypesInt16) ||
               has_feature(SubgroupFeatureFlags::ExtendedTypesInt64) ||
               has_feature(SubgroupFeatureFlags::ExtendedTypesFloat16) ||
               has_feature(SubgroupFeatureFlags::ExtendedTypesFloat64) ||
               has_feature(SubgroupFeatureFlags::ExtendedTypesBFloat16));
          // Vulkan permits quad subgroup operations in vertex shaders only
          // when quadOperationsInAllStages is VK_TRUE. Without it, disable the
          // native quad paths for this raster pair so the emitter uses its
          // portable shuffle/ballot fallbacks (or fails closed when those
          // operations are unavailable too).
          if (raster_stage_uses_quad_operations(vert) &&
              !_device->subgroup_quad_operations_in_all_stages()) {
              target.subgroup_quad = false;
              target.subgroup_quad_control = false;
          }
      }
    auto policy = detail::plan_vulkan_float_atomic_codegen(_device->properties().vendorID);
    if (policy.native_xir_spirv_prefers_software_buffer_float32_rmw) {
        target.buffer_float32_atomic_rmw_policy = spirv::SpirvBufferFloat32AtomicRmwPolicy::PREFER_WORD_CAS;
    }
    auto key = raster_cache_key(plan, shader_option, target);
    auto name = shader_option.name;
    auto named = !name.empty();
    if (!named && shader_option.enable_cache) { name = luisa::format("raster_{}.spv", key.to_string(false)); }
    auto io = _device->binary_io();
    if ((named || shader_option.enable_cache) && shader_option.stats_file_path.empty() && !shader_option.compile_only && !luisa::compute::backend_print_code_enabled()) {
        auto cached = ShaderSerializer::try_deser_raster(
            _device, key, plan.type_hash, &plan.bindings, name,
            named ? SerdeType::kByteCode : SerdeType::kCache, io, kDialect);
        if (cached.shader) {
            if (profile) { LUISA_INFO("SPIR-V raster cache hit '{}' in {:.3f} ms", name, clock.toc()); }
            return creation_info(cached.shader);
        }
    }
    auto result = spirv::SpirvCodegenEntry::compile_raster(plan, shader_option, target);
    if (!result.succeeded()) {
        for (auto &diag : result.diagnostics()) {
            LUISA_WARNING("SPIR-V raster {} {} failed. {}", diag.stage == raster::Stage::vertex ? "vertex" : "fragment",
                          diag.phase, diag.message);
        }
        return ResourceCreationInfo::make_invalid();
    }
    auto &vs = result.vertex();
    auto &ps = result.fragment();
    RasterStageABI abi{
        .layout = plan.interface_layout(result.depth(), result.fragment_storage_resources()),
        .captures = static_cast<uint32_t>(plan.bindings.size()),
        .required_features = result.required_raster_features()};
    if (!RasterShader::supported(*_device, abi)) {
        LUISA_WARNING("Vulkan device cannot support the raster layout or required features.");
        return ResourceCreationInfo::make_invalid();
    }
    auto args = ShaderSerializer::serialize_saved_args(vs.argument_usages, true, vs.argument_roles);
    if (named || shader_option.enable_cache) {
        auto bytes = detail::encode_raster_shader_artifact({.properties = vs.properties,
                                                            .arguments = args,
                                                            .shader_md5 = key,
                                                            .type_md5 = plan.type_hash,
                                                            .vertex_spirv = vs.spv_bin,
                                                            .pixel_spirv = ps.spv_bin,
                                                            .printers = vs.printers,
                                                            .use_buffer_bindless = vs.useBufferBindless,
                                                            .use_tex2d_bindless = vs.useTex2DBindless,
                                                            .use_tex3d_bindless = vs.useTex3DBindless,
                                                            .codegen_dialect = kDialect,
                                                                .required_spirv_features = vs.required_target_features,
                                                                .raster_abi = abi,
                                                                .constant_ubo_data = vs.constant_ubo_data,
                                                                .required_spirv_features2 =
                                                                    vs.required_target_features2 |
                                                                    ps.required_target_features2,
                                                                .min_spirv_version =
                                                                    vs.min_spirv_version > ps.min_spirv_version ?
                                                                        vs.min_spirv_version :
                                                                        ps.min_spirv_version},
                                                           &result);
        std::lock_guard lock{_device->shader_cache_mutex()};
        if (named) {
            static_cast<void>(io->write_shader_bytecode(name, bytes));
        } else {
            static_cast<void>(io->write_shader_cache(name, bytes));
        }
    }
    if (profile) {
        LUISA_INFO("SPIR-V raster compile '{}' in {:.3f} ms ({} vertex words, {} fragment words)",
                   name, clock.toc(), vs.spv_bin.size(), ps.spv_bin.size());
    }
    if (shader_option.compile_only) { return ResourceCreationInfo::make_invalid(); }
    return creation_info(new RasterShader{
        _device, std::move(plan.bindings), std::move(args), vs.properties, {vs.spv_bin.begin(), vs.spv_bin.end()}, {ps.spv_bin.begin(), ps.spv_bin.end()}, vs.useTex2DBindless, vs.useTex3DBindless, vs.useBufferBindless, 0u, kDialect, abi, std::move(result).take_printers(), vs.constant_ubo_data});
}

ResourceCreationInfo VkRasterExt::load_raster_shader(luisa::span<const Type *const> types,
                                                     luisa::string_view ser_path) noexcept {
    auto result = ShaderSerializer::try_deser_raster(
        _device, {}, raster::type_hash(types), nullptr, ser_path, SerdeType::kByteCode, _device->binary_io(), kDialect);
    if (!result.shader) { LUISA_WARNING("Invalid or incompatible native SPIR-V raster artifact '{}'.", ser_path); }
    return creation_info(result.shader);
}

void VkRasterExt::destroy_raster_shader(uint64_t handle) noexcept {
    delete reinterpret_cast<RasterShader *>(handle);
}

}// namespace lc::vk
#endif
