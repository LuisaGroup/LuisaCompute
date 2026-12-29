#include "compute_shader.h"
#include "submit_profile.h"
#include "device.h"
#include "log.h"
// The compatibility HLSL-to-SPIR-V route (codegen + DXC) is compiled out of a
// strict XIR build: none of its headers may be reachable here.
#ifndef LC_NO_HLSL_BUILTIN
#include "../common/hlsl/hlsl_codegen.h"
#endif
#include "../common/env_flag.h"
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/vector.h>
#include "shader_serializer.h"
#include "../common/shader_cost/shader_cost_types.h"
#include "../common/shader_cost/opcode_cost_table.h"
#if defined(LUISA_XIR_TO_SPIRV) || defined(LUISA_AST_LLVM_TO_SPIRV)
#include <spirv_codegen/cost_model.h>
#define LUISA_VK_SHADER_COST_ENABLED 1
#endif
// Denormal-mode sanitizing is pure SPIR-V manipulation and is required on
// every route, including the native XIR one.
#include "spirv_denorm_modes.h"
#ifndef LC_NO_HLSL_BUILTIN
#include "hlsl_spirv_opt.h"
#endif
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/host_profiler.h>
#ifndef LC_NO_HLSL_BUILTIN
#include "../common/hlsl/shader_compiler.h"
#endif
#include <cstdlib>
#include <mutex>

namespace lc::vk {

struct ComputeShader::IndirectVariant {
    std::once_flag create_once;
    luisa::vector<uint32_t> code;
    luisa::string label;
    bool capture_pipeline_stats;
    PipelineRef *pipeline{nullptr};

    IndirectVariant(vstd::span<const uint32_t> words,
                    vstd::string_view shader_label, bool capture_stats)
        : code{words.begin(), words.end()},
          label{shader_label.empty() ? luisa::string{} :
                                       luisa::format("{}.indirect", shader_label)},
          capture_pipeline_stats{capture_stats} {}

    ~IndirectVariant() noexcept {
        if (pipeline != nullptr) { pipeline->release(); }
    }
};

ComputeShader::ComputeShader(
    Device *device,
    uint3 block_size,
    vstd::span<shader_abi::Property const> binds,
    vstd::vector<SavedArgument> &&saved_args,
    vstd::span<uint const> spv_code,
    vstd::vector<Argument> &&captured,
    bool use_tex2d_bindless,
    bool use_tex3d_bindless,
    bool use_buffer_bindless,
    vstd::vector<std::pair<luisa::string, luisa::compute::Type const *>> &&printers,
    luisa::span<const std::byte> constant_ubo_data,
    uint validation_count,
    luisa::optional<uint8_t> required_subgroup_size,
    uint32_t push_constant_size,
    detail::ShaderCodegenDialect codegen_dialect,
    bool enable_driver_optimization,
    bool allow_push_descriptors,
    bool capture_pipeline_stats,
    vstd::string_view label,
    vstd::span<uint const> indirect_spv_code,
    bool require_full_subgroups)
    : Shader{device, ShaderTag::kComputeShader, std::move(captured), std::move(saved_args), binds, use_tex2d_bindless, use_tex3d_bindless, use_buffer_bindless, std::move(printers), constant_ubo_data, validation_count, push_constant_size, codegen_dialect, allow_push_descriptors, label},
      _block_size(block_size),
      _pipeline_create_flags{
          pipeline_create_flags(enable_driver_optimization)},
      _required_subgroup_size{required_subgroup_size},
      _require_full_subgroups{require_full_subgroups} {
    if (!indirect_spv_code.empty()) {
        _indirect_variant = std::make_unique<IndirectVariant>(
            indirect_spv_code, _label, capture_pipeline_stats);
    }
    _pipeline_ref = _create_pipeline(
        device, {spv_code.data(), spv_code.size()}, capture_pipeline_stats,
        _label, false);
}

PipelineRef *ComputeShader::_create_pipeline(
    Device *device, luisa::span<const uint32_t> code,
    bool capture_pipeline_stats, vstd::string_view label,
    bool indirect) const noexcept {
    auto _hp = host_profiler::zone("luisa.vk.pipeline_create");
    auto profile =
        luisa::compute::detail::env_flag("LUISA_VULKAN_PROFILE_COMPILATION");
    Clock phase_clock;
    // Every route converges here, so the device's 32-bit denormal contract is
    // enforced once instead of per route: a module may only declare the behaviour
    // the device advertises (VUID-VkShaderModuleCreateInfo-pCode-08740). The XIR
    // route emits nothing when the device lacks float controls, but DXC emits
    // `DenormFlushToZero` for the fast-math profile and `DenormPreserve` for the
    // strict one regardless, and builtin/AOT modules are frozen blobs. Stripping
    // is a no-op when nothing unsupported is declared.
    auto denorm_stripped_code = luisa::vector<uint32_t>{};
    auto code_words = code;
    if (!device->denorm_preserve_float32() || !device->denorm_flush_float32()) {
        denorm_stripped_code.assign(code.begin(), code.end());
        static_cast<void>(strip_unsupported_denorm_modes(
            denorm_stripped_code, device->denorm_preserve_float32(),
            device->denorm_flush_float32()));
        code_words = luisa::span<const uint>{denorm_stripped_code.data(),
                                             denorm_stripped_code.size()};
    }
    VkShaderModuleCreateInfo module_create_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code_words.size_bytes(),
        .pCode = code_words.data()};
    VkShaderModule shader_module;
    VK_CHECK_RESULT(vkCreateShaderModule(device->logic_device(), &module_create_info, Device::alloc_callbacks(), &shader_module));
    if (profile) {
        LUISA_INFO(
            "Vulkan compute {}shader-module creation: {:.3f} ms",
            indirect ? "indirect " : "", phase_clock.toc());
    }
    phase_clock.tic();
    auto dispose_module = vstd::scope_exit([&] {
        vkDestroyShaderModule(device->logic_device(), shader_module, Device::alloc_callbacks());
    });
    if (!label.empty()) {
        device->set_debug_object_name(
            VK_OBJECT_TYPE_SHADER_MODULE,
            reinterpret_cast<uint64_t>(shader_module), label);
    }
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_subgroup_size_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        void *stage_next = nullptr;
        if (_require_full_subgroups) {
            if (!device->compute_full_subgroups_enabled) [[unlikely]] {
                LUISA_ERROR(
                    "Vulkan compute shader requests full subgroups, but "
                    "computeFullSubgroups is not enabled on this device.");
            }
            auto block_invocations =
                static_cast<uint64_t>(_block_size.x) *
                static_cast<uint64_t>(_block_size.y) *
                static_cast<uint64_t>(_block_size.z);
            if (_required_subgroup_size) {
                auto size = static_cast<uint32_t>(*_required_subgroup_size);
                if (size == 0u || (block_invocations % size) != 0u) [[unlikely]] {
                    LUISA_ERROR(
                        "Vulkan compute shader requests full subgroups with a "
                        "required subgroup size of {}, but the block size "
                        "({}, {}, {}) is not a multiple of that size.",
                        size, _block_size.x, _block_size.y, _block_size.z);
                }
            } else {
                auto default_size = static_cast<uint64_t>(device->compute_warp_size());
                if (default_size != 0u && (block_invocations % default_size) != 0u) [[unlikely]] {
                    LUISA_ERROR(
                        "Vulkan compute shader requests full subgroups with the native "
                        "subgroup size {}, but the block size ({}, {}, {}) is not a "
                        "multiple of that size.",
                        default_size, _block_size.x, _block_size.y, _block_size.z);
                }
            }
        }
        if (_required_subgroup_size) {
            auto size = static_cast<uint32_t>(*_required_subgroup_size);
            // `set_warp_size()` is hint-by-default; shader creation resolves the
            // mode (Auto/Hint/Required) in `effective_required_subgroup_size()`
            // before any persisted artifact or pipeline is built. Loading a
            // persisted artifact or compiling through the LLVM route can still
            // deliver an explicit requested size here, so keep the defensive
            // downgrade to the native subgroup size.
            if (device->supports_required_subgroup_size(size)) {
                required_subgroup_size_info.requiredSubgroupSize = size;
                stage_next = &required_subgroup_size_info;
            } else if (!device->subgroup_size_control_enabled) {
                LUISA_WARNING(
                    "Shader requested subgroup size {}, but Vulkan subgroup size "
                    "control is not enabled on this device; using the native "
                    "subgroup size.",
                    size);
            } else {
                auto &props = device->subgroup_size_control_properties();
                LUISA_WARNING(
                    "Shader requested subgroup size {}, but supported compute "
                    "subgroup sizes are [{}..{}] with stages 0x{:x}; using the "
                    "native subgroup size.",
                    size, props.minSubgroupSize, props.maxSubgroupSize,
                    props.requiredSubgroupSizeStages);
            }
        }
      VkPipelineShaderStageCreateFlags stage_flags = 0u;
      if (_require_full_subgroups) {
          stage_flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
      }
    auto pipe_create_flags = _pipeline_create_flags;
    if (capture_pipeline_stats &&
        device->pipeline_executable_properties_enabled) {
        pipe_create_flags |=
            VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    }
    VkComputePipelineCreateInfo pipe_ci{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = pipe_create_flags,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = stage_next,
            .flags = stage_flags,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader_module,
            .pName = "main"},
        .layout = _pipeline_layout};

    VkPipeline pipeline;
    {
        // The one device-scoped cache (plan P1.3). The lease holds the cache's
        // external-synchronization lock for exactly this driver call; the HLSL
        // and SPIR-V compilation above ran without it.
        auto cache = device->pipeline_cache().acquire();
        VK_CHECK_RESULT(vkCreateComputePipelines(device->logic_device(), cache.handle(), 1, &pipe_ci, Device::alloc_callbacks(), &pipeline));
    }
    submit_profile::record_pipeline_create();
    if (profile) {
        LUISA_INFO(
            "Vulkan compute {}pipeline creation: {:.3f} ms",
            indirect ? "indirect " : "", phase_clock.toc());
    }
    if (!label.empty()) {
        device->set_debug_object_name(
            VK_OBJECT_TYPE_PIPELINE,
            reinterpret_cast<uint64_t>(pipeline), label);
    }
    return PipelineRef::create(device->logic_device(), pipeline, Device::alloc_callbacks());
}

PipelineRef *ComputeShader::indirect_pipeline_ref(Device *device) const noexcept {
    auto *variant = _indirect_variant.get();
    if (variant == nullptr) { return nullptr; }
    // Command encoding already requires the shader and device to be alive.
    // Compile synchronously within that window; concurrent first submissions
    // share one creation, and no background job can outlive the resources.
    std::call_once(variant->create_once, [this, device, variant] {
        variant->pipeline = _create_pipeline(
            device, variant->code, variant->capture_pipeline_stats,
            {variant->label.data(), variant->label.size()}, true);
        luisa::vector<uint32_t>{}.swap(variant->code);
    });
    return variant->pipeline;
}

ComputeShader::~ComputeShader() {
    if (_pipeline_ref) {
        _pipeline_ref->release();
    }
}
#ifndef LC_NO_HLSL_BUILTIN
ComputeShader *ComputeShader::compile(
    BinaryIO const *bin_io,
    Device *device,
    vstd::vector<SavedArgument> &&saved_args,
    vstd::function<hlsl::CodegenResult()> const &codegen,
    vstd::optional<vstd::MD5> const &code_md5,
    luisa::optional<vstd::MD5> expected_type_md5,
    vstd::vector<Argument> &&bindings,
    uint3 block_size,
    vstd::string_view file_name,
    SerdeType serde_type,
    uint shader_model,
    bool unsafe_math,
    const hlsl::SpirvShaderCapabilities &spirv_capabilities,
    uint validation_count,
    luisa::optional<uint8_t> required_subgroup_size,
    bool requires_sampler_anisotropy,
    uint32_t push_constant_size,
    detail::ShaderCodegenDialect codegen_dialect,
    bool enable_driver_optimization,
    vstd::string_view dump_name_override,
    bool bypass_cache_read,
    lc::cost::KernelStatsReport *stats_out,
    vstd::function<void(vstd::span<const uint32_t>, double)> spirv_observer,
    bool require_full_subgroups) {
    auto _hp = host_profiler::zone("luisa.vk.compute_shader_compile");

    auto required_spirv_features =
        device->enabled_spirv_artifact_features();
    auto required_spirv_features2 =
        enabled_spirv_artifact_features2(device);
    if (requires_sampler_anisotropy) {
        required_spirv_features |=
            spirv::target_feature::sampler_anisotropy;
    }
    auto feature_check = spirv::check_spirv_target_feature_requirements(
        required_spirv_features,
        device->enabled_spirv_artifact_features());
    LUISA_ASSERT(
        static_cast<bool>(feature_check),
        "Vulkan HLSL-to-SPIR-V compute artifact requires unavailable "
        "features 0x{:016x} or unknown features 0x{:016x}.",
        feature_check.missing_required_bits,
        feature_check.unknown_required_bits);
    auto feature_check2 = spirv::check_spirv_target_feature_requirements2(
        required_spirv_features2, enabled_spirv_artifact_features2(device));
    LUISA_ASSERT(
        static_cast<bool>(feature_check2),
        "Vulkan HLSL-to-SPIR-V compute artifact requires unavailable "
        "target-feature2 bits 0x{:016x} or unknown bits 0x{:016x}.",
        feature_check2.missing_required_bits,
        feature_check2.unknown_required_bits);
    if (stats_out != nullptr &&
        stats_out->profile == lc::cost::TargetArchProfile::GenericGPU) {
        auto const &props = device->properties();
        stats_out->profile = lc::cost::profile_from_pci_vendor_device(
            props.vendorID, props.deviceID, props.deviceName);
    }
    auto artifact_requirements =
        SpirvArtifactFeatureRequirements{required_spirv_features,
                                         required_spirv_features2};
    luisa::optional<vstd::MD5> expected_shader_md5;
    if (code_md5) { expected_shader_md5.emplace(*code_md5); }

      ShaderSerializer::DeserResult result{};
      if (!bypass_cache_read) {
          result = ShaderSerializer::try_deser_compute(
              device,
              {.shader_md5 = expected_shader_md5,
               .type_md5 = expected_type_md5,
               .codegen_dialect = codegen_dialect,
               .required_subgroup_size = required_subgroup_size,
               .require_full_subgroups = require_full_subgroups},
              std::move(bindings), file_name, serde_type, bin_io,
              push_constant_size,
              enable_driver_optimization,
              dump_name_override.empty() ? vstd::string_view{file_name.data(), file_name.size()} : dump_name_override);
      }
    // cache invalid, need compile
    bool write_cache = !file_name.empty();
    if (!result.shader) {
        auto str = codegen();
        if (expected_type_md5) {
            LUISA_ASSERT(
                *expected_type_md5 == str.typeMD5,
                "Vulkan compute shader type identity changed across codegen: "
                "expected {}, generated {}.",
                expected_type_md5->to_string(false),
                str.typeMD5.to_string(false));
        }
        LUISA_ASSERT(
            validation_count == str.validation_count,
            "Vulkan HLSL validation-count handoff mismatch: caller supplied {}, "
            "but code generation produced {}.",
            validation_count, str.validation_count);
        validation_count = str.validation_count;
        vstd::MD5 md5;
        if (write_cache) {
            if (code_md5) {
                md5 = *code_md5;
            } else {
                md5 = hlsl_module_cache_md5(
                      vstd::string_view{str.result.data() + str.immutableHeaderSize,
                                        str.result.size() - str.immutableHeaderSize},
                      device->denorm_preserve_float32(),
                      device->denorm_flush_float32());
            }
        }
        luisa::string dump_name;
        if (Device::print_code()) {
            dump_name = [&]() -> luisa::string {
                if (!dump_name_override.empty()) return luisa::string{dump_name_override.data(), dump_name_override.size()};
                if (!file_name.empty()) return luisa::string{file_name.data(), file_name.size()};
                auto code_md5 = vstd::MD5({reinterpret_cast<uint8_t const *>(str.result.data()), str.result.size()});
                return luisa::string{code_md5.to_string(false)};
            }();
            auto dump_file_name = luisa::format("hlsl_output_{}.hlsl", dump_name);
            auto f = fopen(dump_file_name.c_str(), "wb");
            if (f) {
                fwrite(str.result.data(), str.result.size(), 1, f);
                fclose(f);
            }
        }
        auto profile =
            luisa::compute::detail::env_flag("LUISA_VULKAN_PROFILE_COMPILATION");
        auto profile_label = dump_name_override.empty() ? file_name : dump_name_override;
        Clock dxc_clock;
        auto comp_result = compile_hlsl_compute_to_spirv(
            Device::compiler(),
            str.result.view(),
            true,
            shader_model,
            unsafe_math,
            false,
            /*entry_point=*/{},
            /*include_dirs=*/{},
            // The capability set the codegen functor was given: the -fspv-extension
            // flags have to match the instructions the generated source contains.
            spirv_capabilities,
            profile_label);
        if (profile) {
            LUISA_INFO("Vulkan HLSL-to-SPIR-V DXC compile '{}' (hlsl={} B): {:.3f} ms",
                       profile_label, str.result.size(), dxc_clock.toc());
        }
        return comp_result.multi_visit_or(
            vstd::UndefEval<ComputeShader *>{},
            [&](hlsl::ComUniquePtr<IDxcBlob> const &buffer) {
                // DXC declares a 32-bit denormal behaviour (`DenormFlushToZero` for the
                // fast-math profile, `DenormPreserve` for the strict one) whether or not
                // the device advertises float controls; a declaration the device does not
                // support is VUID-VkShaderModuleCreateInfo-pCode-08740. Drop exactly the
                // unsupported ones, so the module asks for what the device can execute and
                // the driver default applies otherwise.
                auto spirv_words = luisa::vector<uint32_t>{
                    reinterpret_cast<const uint32_t *>(buffer->GetBufferPointer()),
                    reinterpret_cast<const uint32_t *>(buffer->GetBufferPointer()) +
                        buffer->GetBufferSize() / sizeof(uint32_t)};
                if (codegen_dialect == detail::ShaderCodegenDialect::HLSL_SPIRV) {
                    static_cast<void>(strip_unsupported_denorm_modes(
                        spirv_words, device->denorm_preserve_float32(),
                        device->denorm_flush_float32()));
                }
                auto spirv_span = luisa::span<const uint>{
                    spirv_words.data(), spirv_words.size()};
                if (spirv_observer) {
                    spirv_observer(vstd::span<const uint32_t>{spirv_words.data(), spirv_words.size()}, dxc_clock.toc());
                }
                if (!dump_name.empty()) {
                    auto spv_file_name = luisa::format("spv_output_{}.spv", dump_name);
                    auto f = fopen(spv_file_name.c_str(), "wb");
                    if (f) {
                        fwrite(buffer->GetBufferPointer(), buffer->GetBufferSize(), 1, f);
                        fclose(f);
                    }
                }
#ifdef LUISA_VK_SHADER_COST_ENABLED
                  if (stats_out != nullptr) {
                      if (stats_out->backend.empty()) {
                          stats_out->backend = "dxc_spirv";
                          stats_out->target_desc = "vulkan_1_2";
                      }
                      if (stats_out->profile ==
                          lc::cost::TargetArchProfile::GenericGPU) {
                          // Already the default; explicit only for clarity.
                      }
                      lc::spirv::SpirvCostAnalyzeOptions analyze_options{};
                      analyze_options.profile = stats_out->profile;
                      analyze_options.enable_fast_math = unsafe_math;
                      analyze_options.stage_name = "spirv_final";
                      stats_out->stages.emplace_back(
                          lc::spirv::analyze_spirv_cost(
                              luisa::span<const uint32_t>{
                                  spirv_words.data(), spirv_words.size()},
                              analyze_options));
                  }
#else
                  static_cast<void>(stats_out);
#endif
                  auto shader = new ComputeShader(
                      device,
                      block_size,
                      str.properties,
                      std::move(saved_args),
                      spirv_span,
                      std::move(bindings),
                      str.useTex2DBindless,
                      str.useTex3DBindless,
                      str.useBufferBindless,
                      std::move(str.printers),
                      {},
                      validation_count,
                      required_subgroup_size,
                      push_constant_size,
                      codegen_dialect,
                      enable_driver_optimization,
                      /*allow_push_descriptors=*/true,
                      /*capture_pipeline_stats=*/stats_out != nullptr,
                      dump_name_override.empty() ? vstd::string_view{file_name} :
                                                   dump_name_override,
                      {},
                      require_full_subgroups);
                  if (write_cache) {
                      std::lock_guard cache_lock{device->shader_cache_mutex()};
                      ShaderSerializer::serialize_bytecode(
                          shader->binds(),
                          shader->saved_arguments(),
                          md5,
                          str.typeMD5,
                          block_size,
                          file_name,
                          spirv_span,
                          serde_type,
                          bin_io,
                          str.useTex2DBindless,
                          str.useTex3DBindless,
                          str.useBufferBindless,
                          shader->printers(),
                          validation_count,
                          {},
                          required_subgroup_size,
                          artifact_requirements,
                          codegen_dialect,
                          push_constant_size,
                          require_full_subgroups);
                      // No per-shader PSO artifact (plan P1.3): the pipeline was
                      // created into the one device cache, which is persisted once
                      // at device teardown. Writing a per-shader blob here would
                      // put one file per compiled kernel in the cache directory for
                      // no reuse benefit.
                }
                return shader;
            },
            [](auto &&err) {
                LUISA_ERROR("Compile Error: {}", err);
                return nullptr;
            });
    }
    return static_cast<ComputeShader *>(result.shader);
}
#endif// LC_NO_HLSL_BUILTIN

}// namespace lc::vk
