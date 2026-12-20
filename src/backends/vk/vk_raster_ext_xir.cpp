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
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>

namespace lc::vk {
namespace {

constexpr auto kDialect = detail::ShaderCodegenDialect::XIR_SPIRV;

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
                      plan.hash(option), captures, target.enabled_mask(), target.enabled_raster_mask(),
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
    auto target = spirv::SpirvTargetFeatures::from_enabled_mask(
        _device->enabled_spirv_artifact_features(), RasterShader::enabled_raster_features(*_device));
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
                                                            .constant_ubo_data = vs.constant_ubo_data},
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
