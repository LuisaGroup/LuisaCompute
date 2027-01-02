#include "entry.h"
#include <luisa/xir/instructions/resource.h>
#include "raster.h"
#include "atomic_target_contract.h"
#include "cost_model.h"
#include "dialect.h"
#include "dump.h"
#include "optimizer.h"
#include "spirv_opt_ext_rewrite.h"
#include "texture_sampling.h"
#include "utils.h"
#include "../../backend_print_code.h"
#include "../../shader_cost/cost_report_serializer.h"
#include "../../env_flag.h"
#include <SPIRV/disassemble.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/algorithm.h>
#include <filesystem>
#include <luisa/core/stl/unordered_map.h>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cstring>

namespace lc::spirv {

namespace {

[[nodiscard]] bool profile_native_spirv() noexcept {
    return luisa::compute::detail::env_flag(
        "LUISA_VULKAN_PROFILE_COMPILATION");
}

[[nodiscard]] bool is_constant_ubo_element_layout_supported(
    const Type *type) noexcept {
    // The upload path below serializes one host value into each std140 array
    // element. That is exact for scalar, vector, and matrix values (the outer
    // array supplies the required 16-byte-rounded stride), except for logical
    // bools, which have no physical representation in a Uniform block.
    //
    // Structures and nested arrays require a recursive std140 layout and a
    // corresponding recursive serializer. Keep those as ordinary SPIR-V
    // constants until both halves of that ABI exist; memcpy-ing their host
    // layout into a differently decorated type is incorrect.
    if (type == nullptr) { return false; }
    switch (type->tag()) {
        case Type::Tag::BOOL: return false;
        case Type::Tag::VECTOR:
            return type->element() != nullptr &&
                   !type->element()->is_bool();
        case Type::Tag::MATRIX:
            return type->element() != nullptr;
        case Type::Tag::FLOAT8_E4M3:
        case Type::Tag::FLOAT8_E5M2:
        case Type::Tag::INT4:
        case Type::Tag::FP4_E2M1:
        case Type::Tag::FLOAT16:
        case Type::Tag::FLOAT32:
        case Type::Tag::FLOAT64:
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::INT64:
        case Type::Tag::UINT64: return true;
        default: return false;
    }
}

}// namespace

void SpirvCodegenEntry::_require_target_feature(
    SpirvTargetFeatureMask feature, bool supported) noexcept {
    LUISA_ASSERT(
        feature != 0u &&
            (feature & (feature - 1u)) == 0u &&
            (feature & target_feature::known_mask) != 0u,
        "SPIR-V codegen tried to require an invalid target-feature bit 0x{:016x}.",
        feature);
    // One-to-one capability requirements are deliberately deferred until
    // after optimization. A feature use may be dead, and SPIRV-Tools can then
    // remove both the instruction and its capability. Runtime/layout and
    // lowering-owned requirements cannot be reconstructed that way, so keep
    // their immediate availability check. Planners that choose a physical
    // representation (float atomics and narrow constant UBOs) or validate a
    // runtime sampler contract may also select a fallback or reject before
    // this recorder is reached.
    if (!supported &&
        !spirv_target_feature_is_capability_owned(feature)) [[unlikely]] {
        return _reject_stage("target", luisa::format(
            "Vulkan XIR-to-SPIR-V codegen requires target feature '{}', "
            "but it is not enabled for this logical device.",
            spirv_target_feature_name(feature)));
    }
    if (!supported &&
        feature == target_feature::shader_split_barrier) [[unlikely]] {
        // Actionable off-feature diagnostic: the generic capability-owned
        // message only names the abstract bit, while the fix is a concrete
        // device-extension opt-in. Never silently fall back to sync_block.
        LUISA_ERROR(
            "Vulkan XIR-to-SPIR-V split workgroup barriers "
            "(split_barrier_arrive()/split_barrier_wait()) require "
            "VK_EXT_shader_split_barrier with the shaderSplitBarrier feature "
            "enabled on this logical device "
            "(VulkanDeviceConfigExt::enable_shader_split_barrier()); the "
            "extension is not enabled here. Use sync_block() for a full "
            "workgroup barrier instead.");
    }
      _required_target_features |= feature;
  }

  void SpirvCodegenEntry::_require_target_feature2(
      SpirvTargetFeatureMask2 feature, bool supported) noexcept {
      LUISA_ASSERT(
          feature != 0u &&
              (feature & (feature - 1u)) == 0u &&
              (feature & kKnownSpirvTargetFeatureMask2) != 0u,
          "SPIR-V codegen tried to require an invalid v2 target-feature bit 0x{:016x}.",
          feature);
      // The v2 mask describes subgroup/execution-mode policy capabilities that
      // are selected explicitly by the code generator; availability is checked
      // against the logical device before any native form is emitted, and the
      // requirement is still persisted for cache/artifact validation.
      if (!supported) [[unlikely]] {
          _reject_stage("target", luisa::format(
              "Vulkan XIR-to-SPIR-V codegen requires target feature2 '{}', "
              "but it is not enabled for this logical device.",
              spirv_target_feature2_name(feature)));
      }
      _required_target_features2 |= feature;
  }

void SpirvCodegenEntry::_emit_opacity_micromap_execution_mode(
    spv::Function *function) noexcept {
    if (function == nullptr ||
        !_target_features.ray_tracing_opacity_micromap) {
        // VK_EXT_opacity_micromap (the alias) makes ray-query traversal use micromap
        // data without any execution mode, so a device that negotiated only that
        // name must not declare one.
        return;
    }
    _require_target_feature(target_feature::ray_tracing_opacity_micromap,
                            _target_features.ray_tracing_opacity_micromap);
    // The capability and the execution mode are both declared by
    // SPV_KHR_opacity_micromap (spirv.core.grammar.json: value 6032 with
    // extensions ["SPV_KHR_opacity_micromap"]), and the validator rejects them
    // without it.
    _builder.addExtension("SPV_KHR_opacity_micromap");
    _builder.addCapability(
        spv::Capability::RayTracingOpacityMicromapExecutionModeKHR);
    // `OpExecutionModeId %main OpacityMicromapIdKHR %enable`, where `%enable` is an
    // OpSpecConstantTrue: the grammar takes a single `IdRef` operand named "Enable",
    // not a literal.
    auto enable = _builder.makeBoolConstant(true, /* specConstant */ true);
    _builder.addExecutionModeId(function,
                                spv::ExecutionMode::OpacityMicromapIdKHR,
                                {enable});
}

void SpirvCodegenEntry::_require_sampled_image_array_indexing(
    bool nonuniform) noexcept {
    // Bindless slots contain descriptor indices in runtime metadata. Even a
    // literal slot therefore produces a dynamically-uniform descriptor index;
    // only divergent slot selection needs the stronger nonuniform contract.
    if (nonuniform) {
        _require_target_feature(
            target_feature::sampled_image_array_non_uniform_indexing,
            _target_features.sampled_image_array_non_uniform_indexing);
        _builder.addIncorporatedExtension(
            "SPV_EXT_descriptor_indexing", spv::Spv_1_5);
        _builder.addCapability(spv::Capability::ShaderNonUniformEXT);
        _builder.addCapability(
            spv::Capability::SampledImageArrayNonUniformIndexingEXT);
    } else {
        _require_target_feature(
            target_feature::sampled_image_array_dynamic_indexing,
            _target_features.sampled_image_array_dynamic_indexing);
        _builder.addCapability(
            spv::Capability::SampledImageArrayDynamicIndexing);
    }
}

void SpirvCodegenEntry::_require_storage_buffer_array_indexing(
    bool nonuniform) noexcept {
    if (nonuniform) {
        _require_target_feature(
            target_feature::storage_buffer_array_non_uniform_indexing,
            _target_features.storage_buffer_array_non_uniform_indexing);
        _builder.addIncorporatedExtension(
            "SPV_EXT_descriptor_indexing", spv::Spv_1_5);
        _builder.addCapability(spv::Capability::ShaderNonUniformEXT);
        _builder.addCapability(
            spv::Capability::StorageBufferArrayNonUniformIndexingEXT);
    } else {
        _require_target_feature(
            target_feature::storage_buffer_array_dynamic_indexing,
            _target_features.storage_buffer_array_dynamic_indexing);
        _builder.addCapability(
            spv::Capability::StorageBufferArrayDynamicIndexing);
    }
}

void SpirvCodegenEntry::_set_use_replicated_composites(bool enabled) noexcept {
    _use_replicated_composites = enabled;
    _builder.setUseReplicatedComposites(enabled);
}

void SpirvCodegenEntry::_require_subgroup_type(
    const Type *type, luisa::string_view operation) noexcept {
    LUISA_ASSERT(type != nullptr,
                 "SPIR-V subgroup operation '{}' has no value type.", operation);
    while (type->is_vector() || type->is_matrix()) {
        type = type->element();
    }
    LUISA_ASSERT(type->is_scalar(),
                 "SPIR-V subgroup operation '{}' does not support XIR type {}.",
                 operation, type->description());
    if (type->is_int4() || type->is_fp4()) [[unlikely]] {
        LUISA_ERROR(
            "Vulkan subgroup operation '{}' does not support {} values. "
            "The 4-bit quantized types INT4 and FP4_E2M1 have no plain "
            "SPIR-V scalar value type and no subgroup instruction; widen to "
            "a supported integer or float type before computing.",
            operation, type->description());
    }
    if (type->is_float8() || type->is_float64()) [[unlikely]] {
        LUISA_ERROR(
            "Vulkan subgroup operation '{}' does not support {} values. "
            "Vulkan subgroup extended types cover 8/16/64-bit integers and "
            "16-bit floats, but not 8-bit or 64-bit floats.",
            operation, type->description());
    }
    auto requires_extended_types =
        spirv_subgroup_type_requires_extended_types(type);
    if (requires_extended_types) {
        LUISA_ASSERT(
            _runtime_target_plan_installed &&
                _runtime_target_plan.uses_subgroup_extended_types &&
                _target_features.subgroup_extended_types,
            "SPIR-V subgroup extended type escaped runtime target preflight.");
        _require_target_feature(
            target_feature::subgroup_extended_types,
            _target_features.subgroup_extended_types);
    }
}

void SpirvCodegenEntry::_reject_stage(luisa::string_view phase, luisa::string message) noexcept {
    // The compute API retains its existing fatal contract. A raster pair
    // returns diagnostics to its caller and never publishes a partial module.
    if (!_raster) { LUISA_ERROR_WITH_LOCATION("{}", message); }
    if (!_raster->error) {
        _raster->error = SpirvRasterDiagnostic{_raster->info.stage, luisa::string{phase}, std::move(message)};
    }
}

bool SpirvCodegenEntry::_validate_stage(luisa::span<const uint32_t> words, luisa::string_view phase,
                                        luisa::string_view label, uint64_t hash) noexcept {
    auto env = spv_target_env_for_spirv_min_version(
        words.size() > 1u ? words[1] : 0u);
    auto report = validate_spirv(words.data(), words.size(), env);
    if (!report.valid) {
        auto dump_note = luisa::string{};
        if (auto path = dump_spirv_artifact(words, label, hash, phase); !path.empty()) {
            dump_note = luisa::format(" (failing module dumped to '{}')", path);
        }
        _reject_stage(phase, luisa::format("SPIR-V validation failed at {} stage{}:\n{}",
                                           phase, dump_note, report.diagnostics));
        return false;
    }
    if (report.has_warning && !report.diagnostics.empty()) {
        LUISA_WARNING("SPIR-V validation diagnostics at {} stage:\n{}", phase, report.diagnostics);
    }
    return true;
}

vstd::vector<std::pair<Variable, Usage>>
SpirvCodegenEntry::_collect_kernel_argument_usages(Function kernel, const xir::Module *module) const noexcept {
    const xir::FunctionDefinition *xir_kernel = _raster ? _raster->info.entry : nullptr;
    if (!_raster) {
        for (auto f : module->function_list()) {
            if (f->isa<xir::KernelFunction>()) {
                xir_kernel = f->definition();
                break;
            }
        }
    }
    auto ast_args = kernel.arguments();
    vstd::vector<std::pair<Variable, Usage>> result;
    result.reserve(ast_args.size());
    luisa::vector<const xir::Argument *> xir_args;
    if (xir_kernel != nullptr) {
        for (auto arg : xir_kernel->arguments()) {
            xir_args.emplace_back(arg);
        }
    }
    for (auto i = 0u; i < ast_args.size(); i++) {
        auto ast_arg = ast_args[i];
        auto usage = kernel.variable_usage(ast_arg.uid());
        if (i < xir_args.size()) {
            auto xir_usage = spirv_function_argument_usage_of(
                _function_argument_usage, xir_kernel, xir_args[i]);
            if (ast_arg.type()->is_accel()) {
                // Native accel descriptors are an exact optimized-XIR plan.
                // Keeping dead AST reads here would make Usage disagree with
                // the persisted zero-role mask and manufacture a descriptor.
                usage = xir_usage;
            } else {
                // Other public resource usages remain conservative for runtime
                // synchronization while their optional descriptor roles are
                // planned independently from exact XIR.
                usage = static_cast<Usage>(
                    luisa::to_underlying(usage) |
                    luisa::to_underlying(xir_usage));
            }
        }
        result.emplace_back(ast_arg, usage);
    }
    return result;
}

vstd::vector<SpirvKernelArgumentRoleMask>
SpirvCodegenEntry::_collect_kernel_argument_roles(
    Function kernel, const xir::Module *module) noexcept {
    const xir::FunctionDefinition *xir_kernel = _raster ? _raster->info.entry : nullptr;
    if (!_raster) {
        for (auto f : module->function_list()) {
            if (f->isa<xir::KernelFunction>()) {
                xir_kernel = f->definition();
                break;
            }
        }
    }
    auto ast_arguments = kernel.arguments();
    luisa::vector<const xir::Argument *> xir_arguments;
    if (xir_kernel != nullptr) {
        for (auto *argument : xir_kernel->arguments()) {
            xir_arguments.emplace_back(argument);
        }
    }
    LUISA_ASSERT(
        xir_kernel != nullptr &&
            xir_arguments.size() == ast_arguments.size(),
        "SPIR-V native argument-role planning requires an exact AST/XIR "
        "kernel ABI ({} AST arguments, {} XIR arguments).",
        ast_arguments.size(), xir_arguments.size());
    vstd::vector<SpirvKernelArgumentRoleMask> roles(
        ast_arguments.size(), kernel_argument_role::none);
    // The push-constant buffer-bias fast path is all-or-nothing for a kernel:
    // at most 24 metadata slots fit in Vulkan's portable 128-byte push-constant
    // budget after the fixed 32-byte dispatch block.
    constexpr uint32_t max_push_constant_bias_words = 24u;
    uint32_t metadata_slots = 0u;
    for (auto &&argument : ast_arguments) {
        if (argument.type()->is_buffer() || argument.type()->is_texture()) {
            ++metadata_slots;
        }
    }
    auto const push_bias_fast_path =
        !_raster && metadata_slots > 0u && metadata_slots <= max_push_constant_bias_words;
    for (auto i = 0u; i < ast_arguments.size(); ++i) {
        auto ast_argument = ast_arguments[i];
        auto *xir_argument = xir_arguments[i];
        if (ast_argument.type()->is_accel()) {
            LUISA_ASSERT(
                xir_argument->type() != nullptr &&
                    xir_argument->type()->is_accel(),
                "SPIR-V native accel role at argument {} has no matching "
                "XIR accel argument.",
                i);
            if (spirv_function_argument_requires_accel_traversal_descriptor(
                    _function_argument_usage, xir_kernel, xir_argument)) {
                roles[i] |= kernel_argument_role::accel_traversal;
            }
            if (spirv_function_argument_requires_accel_instance_buffer(
                    _function_argument_usage, xir_kernel, xir_argument)) {
                roles[i] |= kernel_argument_role::accel_instance;
            }
        } else if (_raster && ast_argument.type()->is_texture()) {
            // Plain texture loads name level zero of the bound view. Leave
            // samplers and escaped arguments with the full mip chain.
            auto base_only = true;
            for (auto use : xir_argument->use_list()) {
                auto user = use->user();
                if (!user || (!user->isa<xir::ResourceReadInst>() && !user->isa<xir::ResourceWriteInst>())) {
                    base_only = false;
                    break;
                }
            }
            if (base_only) { roles[i] |= kernel_argument_role::texture_base_only; }
        } else if (ast_argument.type()->is_buffer() ||
                   ast_argument.type()->is_bindless_array()) {
            if (spirv_function_argument_requires_buffer_device_address(
                    _function_argument_usage, xir_kernel, xir_argument)) {
                roles[i] |= kernel_argument_role::buffer_device_address;
            }
            if (push_bias_fast_path && ast_argument.type()->is_buffer() &&
                ast_argument.type()->element() != nullptr &&
                !_buffer_uses_word_storage(ast_argument.type())) {
                roles[i] |= kernel_argument_role::buffer_push_bias_elements;
            }
        }
    }
    return roles;
}

SpirvResult SpirvCodegenEntry::compile_spirv(
    Function kernel, const ShaderOption &opt,
    SpirvTargetFeatures target_features,
    bool write_stats_file,
    bool allow_indirect_dispatch) {
    auto profile = profile_native_spirv();
    if (profile) {
        LUISA_INFO(
            "Vulkan native AST-to-XIR begin for kernel '{}'",
            kernel.name());
    }
    const bool collect_stats = !opt.stats_file_path.empty();
    lc::cost::KernelStatsReport xir_stats;
    // compile_spirv_xir immediately runs validate_spirv_xir_codegen_dialect on
    // this module; skip the duplicate handoff validation inside AST-to-XIR.
    auto xir_module = luisa::compute::spirv::luisa_spirv_backend_translate_ast_to_xir(
        kernel, opt, /*validate_handoff=*/false,
        collect_stats ? &xir_stats : nullptr,
        target_features.profile, &target_features);
    if (profile) {
        LUISA_INFO(
            "Vulkan native AST-to-XIR finished for kernel '{}'",
            kernel.name());
    }
    auto result = compile_spirv_xir(
        kernel, xir_module.get(), opt, target_features,
        /*write_stats_file=*/false, allow_indirect_dispatch);
    if (collect_stats && result.cost_report.has_value()) {
        luisa::vector<lc::cost::StageCostReport> stages;
        stages.reserve(xir_stats.stages.size() +
                       result.cost_report->stages.size());
        for (auto &stage : xir_stats.stages) {
            stages.emplace_back(std::move(stage));
        }
        for (auto &stage : result.cost_report->stages) {
            stages.emplace_back(std::move(stage));
        }
        result.cost_report->stages = std::move(stages);
        result.cost_report->pass_trace = std::move(xir_stats.pass_trace);
        if (write_stats_file) {
            static_cast<void>(lc::cost::write_kernel_stats_report_to_file(
                *result.cost_report, opt.stats_file_path));
        }
    }
    return result;
}

SpirvCodegenEntry::SpirvDispatchVariantPair
SpirvCodegenEntry::compile_spirv_dispatch_variants(
    Function kernel, const ShaderOption &opt,
    SpirvTargetFeatures target_features,
    bool write_stats_file) {
    auto profile = profile_native_spirv();
    if (profile) {
        LUISA_INFO(
            "Vulkan native AST-to-XIR begin for kernel '{}'",
            kernel.name());
    }
    const bool collect_stats = !opt.stats_file_path.empty();
    lc::cost::KernelStatsReport xir_stats;
    auto xir_module = luisa::compute::spirv::luisa_spirv_backend_translate_ast_to_xir(
        kernel, opt, /*validate_handoff=*/false,
        collect_stats ? &xir_stats : nullptr,
        target_features.profile, &target_features);
    if (profile) {
        LUISA_INFO(
            "Vulkan native AST-to-XIR finished for kernel '{}'",
            kernel.name());
    }
    auto direct = compile_spirv_xir(
        kernel, xir_module.get(), opt, target_features,
        /*write_stats_file=*/false,
        /*allow_indirect_dispatch=*/false);
    if (collect_stats && direct.cost_report.has_value()) {
        luisa::vector<lc::cost::StageCostReport> stages;
        stages.reserve(xir_stats.stages.size() +
                       direct.cost_report->stages.size());
        for (auto &stage : xir_stats.stages) {
            stages.emplace_back(std::move(stage));
        }
        for (auto &stage : direct.cost_report->stages) {
            stages.emplace_back(std::move(stage));
        }
        direct.cost_report->stages = std::move(stages);
        direct.cost_report->pass_trace = std::move(xir_stats.pass_trace);
        if (write_stats_file) {
            static_cast<void>(lc::cost::write_kernel_stats_report_to_file(
                *direct.cost_report, opt.stats_file_path));
        }
    }
    if (opt.direct_dispatch_only) {
        return {.direct = std::move(direct), .indirect = {}};
    }
    auto indirect_opt = opt;
    indirect_opt.stats_file_path.clear();
    auto indirect = compile_spirv_xir(
        kernel, xir_module.get(), indirect_opt, target_features,
        /*write_stats_file=*/false,
        /*allow_indirect_dispatch=*/true);
    return {.direct = std::move(direct), .indirect = std::move(indirect)};
}

SpirvResult SpirvCodegenEntry::compile_spirv_xir(
    Function kernel, const xir::Module *xir_module,
    const ShaderOption &opt,
    SpirvTargetFeatures target_features,
    bool write_stats_file,
    bool allow_indirect_dispatch) {
    StringScratch scratch;
    SpirvCodegenEntry codegen{scratch, allow_indirect_dispatch};
    SpirvResult result;
    codegen._prepare_stage(kernel, xir_module, opt, target_features, result);
    codegen._build_stage(kernel, xir_module, opt, result, write_stats_file);
    if (opt.direct_dispatch_only && !allow_indirect_dispatch) {
        // Native compute artifacts share the descriptor layout, even when
        // only the direct binary is present. Add its reserved slot after
        // emission so the module itself never reads an indirect buffer.
        auto &properties = result.properties;
        properties.insert(properties.begin() + codegen._dispatch_property_index,
                          Property{ShaderVariableType::SPIRVIndirectDispatch,
                                   0u, codegen._dispatch_register, 1u});
    }
    return result;
}

int SpirvCodegenEntry::_compare_ubo_constants(const xir::Constant *lhs, const xir::Constant *rhs) noexcept {
    if (auto order = lhs->type()->description().compare(rhs->type()->description())) { return order; }
    if (lhs->hash() != rhs->hash()) { return lhs->hash() < rhs->hash() ? -1 : 1; }
    return std::memcmp(lhs->data(), rhs->data(), lhs->type()->size());
}

void SpirvCodegenEntry::_prepare_stage(
    Function kernel, const xir::Module *xir_module, const ShaderOption &opt,
    SpirvTargetFeatures target_features, SpirvResult &result) {
    auto &codegen = *this;
    auto profile = profile_native_spirv();
    Clock phase_clock;
    auto report_phase = [&](const char *phase) noexcept {
        if (profile) {
            LUISA_INFO(
                "Vulkan native SPIR-V phase '{}' kernel '{}': {:.3f} ms",
                phase, kernel.name(), phase_clock.toc());
        }
        phase_clock.tic();
    };
    if (profile) {
        LUISA_INFO("Vulkan native SPIR-V compile begin for kernel '{}'",
                   kernel.name());
    }
    if (!xir_module) { return _reject_stage("input", "Cannot compile a null XIR module to SPIR-V."); }
    if (!_raster) {
        auto kernel_abi = validate_spirv_xir_kernel_abi(kernel, xir_module);
        if (!kernel_abi.succeeded()) {
            LUISA_ERROR_WITH_LOCATION(
                "Invalid AST/XIR kernel ABI at direct SPIR-V codegen handoff: {}.",
                kernel_abi.diagnostic);
        }
    }
    auto dialect = validate_spirv_xir_codegen_dialect(
        xir_module,
        {.release_assertions_are_no_op =
             !opt.enable_debug_info,
         .raster_stage = _raster ? &_raster->info : nullptr});
    if (!dialect.succeeded()) {
        return _reject_stage("dialect", luisa::format(
            "Invalid XIR at direct SPIR-V codegen handoff: {} "
            "({} diagnostic(s) total).",
            dialect.diagnostics.front().message,
            dialect.diagnostics.size()));
    }
    report_phase("handoff validation");
    codegen._enable_fast_math = opt.enable_fast_math;
    codegen._enable_debug_info = opt.enable_debug_info;
    codegen._target_features = target_features;
    // VK_EXT_shader_replicated_composites is a pure instruction-size policy for
    // the shader builder: with the negotiated feature it lowers an exact splat
    // composite to a single replicated instruction, and glslang declares the
    // capability/extension itself only when it really emits one. Without the
    // feature every composite keeps its ordinary N-constituent form, so this is
    // never set unconditionally in the constructor.
    codegen._set_use_replicated_composites(
        target_features.shader_replicated_composites);
    codegen._analyze_module_usage(xir_module);
    auto &analysis = codegen._usage;
    auto atomic_buffers = plan_spirv_atomic_buffers(
        luisa::span<const xir::Function *const>{
            analysis.used_functions_post_order.data(),
            analysis.used_functions_post_order.size()},
        {.target_features = &target_features});
    if (!atomic_buffers.succeeded()) {
        return _reject_stage("atomic buffers", luisa::format(
            "Invalid atomic-buffer representation at direct SPIR-V codegen "
            "handoff: {} ({} diagnostic(s) total).",
            atomic_buffers.diagnostics.front().message,
            atomic_buffers.diagnostics.size()));
    }
    auto atomic_target = validate_spirv_atomic_target_contract(
        luisa::span<const xir::Function *const>{
            analysis.used_functions_post_order.data(),
            analysis.used_functions_post_order.size()},
        target_features);
    if (!atomic_target.succeeded()) {
        return _reject_stage("atomic target", luisa::format(
            "Invalid atomic target contract at direct SPIR-V codegen "
            "handoff: {} ({} diagnostic(s) total).",
            atomic_target.diagnostics.front().message,
            atomic_target.diagnostics.size()));
    }
    auto sampler_target =
        validate_spirv_sampler_target_contract(
            luisa::span<const xir::Function *const>{
                analysis.used_functions_post_order.data(),
                analysis.used_functions_post_order.size()},
            target_features.sampler_anisotropy);
    if (!sampler_target.succeeded()) {
        return _reject_stage("sampler", luisa::format(
            "Invalid configured sampler at direct SPIR-V target handoff: "
            "{} ({} diagnostic(s) total).",
            sampler_target.diagnostics.front().message,
            sampler_target.diagnostics.size()));
    }
    auto runtime_target = plan_spirv_runtime_target_contract(
        luisa::span<const xir::Function *const>{
            analysis.used_functions_post_order.data(),
            analysis.used_functions_post_order.size()},
        analysis.bindless_resources, target_features);
    if (!runtime_target.succeeded()) {
        return _reject_stage("runtime target", luisa::format(
            "Invalid runtime target contract at direct SPIR-V codegen "
            "handoff: {} ({} diagnostic(s) total, missing mask "
            "0x{:016x}).",
            runtime_target.diagnostics.front().message,
            runtime_target.diagnostics.size(),
            runtime_target.missing_features));
    }
    codegen._install_runtime_target_plan(runtime_target.plan);
    codegen._install_atomic_buffer_plan(atomic_buffers);
    codegen._analyze_function_argument_usage(xir_module);
    result.argument_usages = codegen._collect_kernel_argument_usages(
        kernel, xir_module);
    result.argument_roles = codegen._collect_kernel_argument_roles(
        kernel, xir_module);
    report_phase("module and target analysis");

    for (auto c : analysis.used_constants) {
        if (auto t = c->type();
            t != nullptr && t->is_array() &&
            is_constant_ubo_element_layout_supported(t->element())) {
            codegen._ubo_array_constants.emplace_back(c);
        }
    }
    luisa::sort(
        codegen._ubo_array_constants.begin(),
        codegen._ubo_array_constants.end(),
        [](const xir::Constant *lhs, const xir::Constant *rhs) noexcept {
            return _compare_ubo_constants(lhs, rhs) < 0;
        });

    if (!_raster) {
        auto plan = _plan_bindings(kernel, result.argument_usages,
                                   analysis.used_functions_post_order.back()->definition());
        _emit_bindings(plan);
        report_phase("binding planning");
    }
}

void SpirvCodegenEntry::_build_stage(
    Function kernel, const xir::Module *xir_module, const ShaderOption &opt,
    SpirvResult &result, bool write_stats_file) {
    auto &codegen = *this;
    auto &target_features = _target_features;
    const bool collect_stats = !opt.stats_file_path.empty();
    const auto cost_profile = target_features.profile;
    lc::cost::KernelStatsReport cost_report;
    if (collect_stats) {
        cost_report.kernel_name = kernel.name();
        cost_report.kernel_hash = kernel.hash();
        cost_report.block_size = kernel.block_size();
        cost_report.backend = "spirv";
        cost_report.route = "vk_spirv_xir";
        cost_report.target_desc = "vulkan_1_2";
        cost_report.enable_fast_math = opt.enable_fast_math;
        cost_report.enable_debug_info = opt.enable_debug_info;
        cost_report.profile = cost_profile;
    }
    auto profile = profile_native_spirv();
    Clock phase_clock;
    auto report_phase = [&](const char *phase) noexcept {
        if (profile) {
            LUISA_INFO(
                "Vulkan native SPIR-V phase '{}' kernel '{}': {:.3f} ms",
                phase, kernel.name(), phase_clock.toc());
        }
        phase_clock.tic();
    };
    codegen._emit(xir_module, kernel.bound_arguments());
    if (_raster && _raster->error) { return; }
    report_phase("SPIR-V emission");
    std::vector<uint32_t> words;
    codegen._builder.dump(words);
      // Select the minimum SPIR-V version / target environment required by the
      // extensions present in the emitted module. The module's own header is a
      // floor (the current builder emits SPIR-V 1.5); extensions requiring
      // SPIR-V 1.3/1.6 promote the header word and select the optimizer and
      // validator target environment.
    auto min_spirv_version =
        spirv_min_version_for_module(words.data(), words.size());
    if (words.size() > 1u && words[1] < min_spirv_version) {
        words[1] = min_spirv_version;
    }
    if (collect_stats) {
        cost_report.target_desc =
            spv_target_env_for_spirv_min_version(min_spirv_version) ==
                    SPV_ENV_VULKAN_1_3 ?
                "vulkan_1_3" :
                "vulkan_1_2";
    }
    luisa::string ext_inst_diagnostic;
    if (!validate_spirv_no_redundant_glsl_ext_inst(words, &ext_inst_diagnostic)) {
        return _reject_stage("dialect", luisa::format(
            "SPIR-V dialect validation failed: {}", ext_inst_diagnostic.empty() ?
                "unknown redundant GLSL.std.450 ExtInst" : luisa::string_view{ext_inst_diagnostic}));
    }
    report_phase("SPIR-V serialization");
    if (luisa::compute::backend_print_code_enabled()) {
        std::ostringstream disasm;
        spv::Disassemble(disasm, words);
        _scratch << disasm.str();
        LUISA_VERBOSE("=== PRE-VALIDATION SPIR-V for {} (size={}) ===\n{}", kernel.name(), words.size(), disasm.str());
    }
    // Keep the exact emitter output available when the mandatory validator
    // rejects it. Dumping after validation made LUISA_DUMP_SPV ineffective for
    // precisely the failures it is intended to diagnose.
    //
    // The directory is resolved instead of hardcoded: a plain boolean flag
    // selects `temp_directory_path()/luisa_spv` (the previous `/tmp/opencode`
    // path only ever existed on one development machine and silently failed
    // everywhere else, including all of Windows), while any other value is taken
    // as the exact output directory. Falsy spellings disable the knob, exactly
    // like the other flags below.
    if (auto dump_env = luisa::get_environment_variable("LUISA_DUMP_SPV");
        dump_env.has_value() && !dump_env->empty() &&
        *dump_env != "0" && *dump_env != "false" && *dump_env != "FALSE") {
        auto dump_directory =
            *dump_env == "1" || *dump_env == "true" || *dump_env == "TRUE" ?
                std::filesystem::temp_directory_path() /
                    std::filesystem::path{"luisa_spv"} :
                std::filesystem::path{dump_env->c_str()};
        std::error_code ec;
        std::filesystem::create_directories(dump_directory, ec);
        auto dump_path = dump_directory.string();
        if (!dump_path.empty() &&
            dump_path.back() != '/' && dump_path.back() != '\\') {
            dump_path.push_back('/');
        }
        dump_path.append(
            luisa::format("kernel_{:016x}.spv", kernel.hash()).c_str());
        std::ofstream file(dump_path, std::ios::binary);
        file.write(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint32_t));
    }
    // Validation is a diagnostic boundary, not a semantic stage, so every
    // artifact is validated exactly once by the owner that produced it.
    auto validation_requested = [](const char *name) noexcept {
        auto value = luisa::get_environment_variable(name);
        return value.has_value() && !value->empty() && *value != "0";
    };
    auto validate_all = validation_requested("LUISA_SPIRV_VALIDATE_ALL") ||
                        validation_requested("LUISA_DUMP_SPV");
    // The optimizer's numeric policy is explicit: only the DECISION to run the
    // fast-math-only stages comes from the shader option, and the contraction
    // output form comes from the negotiated shaderFmaFloat32 feature. The
    // passes still honor the emitted module: FmaContractionPass keeps
    // NoContraction as a per-instruction veto and propagates RelaxedPrecision,
    // so these flags never override a decoration the emitter wrote.
    auto optimizer_options = spirv_optimizer_options_from_environment();
    optimizer_options.target_env =
        spv_target_env_for_spirv_min_version(min_spirv_version);
    optimizer_options.enable_fast_math = opt.enable_fast_math;
    optimizer_options.protect_quad_operations = _raster && _raster->info.protect_quad_operations;
    optimizer_options.use_khr_fma = target_features.shader_fma_float32;
    optimizer_options.debug_name = luisa::string{kernel.name()};
    optimizer_options.debug_hash = kernel.hash();
    // Level 0 (and below) disables the optimizer, so the emitted words are the
    // final artifact and this stage is their only validation boundary.
    auto optimization_disabled = optimizer_options.level <= 0;
    if (optimization_disabled) {
        static_cast<void>(
            luisa::compute::detail::materialize_loop_phi_outer_backedges(words));
    }
    auto pre_optimization_validated = validate_all || optimization_disabled;
    if (pre_optimization_validated) {
        if (!_validate_stage(words, "pre-optimization", kernel.name(), kernel.hash())) { return; }
        report_phase("pre-optimization validation");
    }
    if (collect_stats) {
        SpirvCostAnalyzeOptions cost_options{};
        cost_options.profile = cost_profile;
        cost_options.enable_fast_math = opt.enable_fast_math;
        cost_options.stage_name = "spirv_pre_opt";
        cost_report.stages.emplace_back(analyze_spirv_cost(
            luisa::span<const uint32_t>{words.data(), words.size()},
            cost_options));
    }
    auto optimizer_report = optimize_spirv(
        words, std::move(optimizer_options));
    if (collect_stats) {
        SpirvCostAnalyzeOptions cost_options{};
        cost_options.profile = cost_profile;
        cost_options.enable_fast_math = opt.enable_fast_math;
        cost_options.stage_name = "spirv_post_opt";
        cost_report.stages.emplace_back(analyze_spirv_cost(
            luisa::span<const uint32_t>{words.data(), words.size()},
            cost_options));
    }
    report_phase("SPIR-V optimization");
    if (!optimizer_report.attempted) {
        LUISA_INFO("SPIR-V optimization skipped (preset={})",
                   optimizer_report.effective_preset);
    } else if (!optimizer_report.succeeded) {
        LUISA_WARNING(
            "SPIR-V optimization preset '{}' failed; using the validated "
            "unoptimized binary.\n{}",
            optimizer_report.effective_preset,
            optimizer_report.diagnostics);
    } else {
        if (!optimizer_report.diagnostics.empty()) {
            LUISA_WARNING("SPIR-V optimizer diagnostics:\n{}",
                          optimizer_report.diagnostics);
        }
        LUISA_INFO(
            "SPIR-V optimization preset '{}' completed: {} -> {} words{}{}",
            optimizer_report.effective_preset,
            optimizer_report.input_word_count,
            optimizer_report.output_word_count,
            optimizer_report.changed ? " (changed)" : " (unchanged)",
            // applied means the post-FMA stage really rewrote the binary;
            // attempted without applied is a successful no-op, e.g. when a
            // NoContraction decoration vetoes every candidate.
            optimizer_report.fma_contraction_applied ?
                " + fma-contraction" :
                (optimizer_report.fma_contraction_attempted ?
                     " (fma-contraction no-op)" :
                     ""));
    }
    // The optimizer validates its own candidate before committing it
    // (`output_validated`), and a disabled optimizer left the emitted words
    // validated above, so only an unvalidated artifact (a failed or rolled-back
    // optimization) still needs this boundary.
    auto post_optimization_words_validated =
        pre_optimization_validated ||
        (optimizer_report.succeeded && optimizer_report.output_validated);
    if (validate_all || !post_optimization_words_validated) {
        if (!_validate_stage(words, "post-optimization", kernel.name(), kernel.hash())) { return; }
        report_phase("post-optimization validation");
    }
    // The module owns capability requirements. Side effects are a separate
    // stage property and remain conservative after dead-code elimination.
    if (_raster && _raster->writes) {
        _raster->required_features |= _raster->info.vertex() ?
                                          raster_feature::kVertexPipelineStoresAndAtomics :
                                          raster_feature::kFragmentStoresAndAtomics;
    }
    codegen._required_target_features = reconcile_spirv_target_features(
        words.data(), words.size(), codegen._required_target_features,
        _raster ? &_raster->required_features : nullptr);
    codegen._required_target_features2 = reconcile_spirv_target_features2(
        words.data(), words.size(), codegen._required_target_features2);
    auto feature_check = check_spirv_target_feature_requirements(
        codegen._required_target_features,
        target_features.enabled_mask());
    if (feature_check.unknown_required_bits) {
        return _reject_stage("target", luisa::format(
            "SPIR-V codegen produced unknown target-feature requirements 0x{:016x}.", feature_check.unknown_required_bits));
    }
      if (feature_check.missing_required_bits != 0u) [[unlikely]] {
          auto missing = list_spirv_target_features(
              feature_check.missing_required_bits);
          LUISA_ASSERT(missing.count != 0u,
                       "SPIR-V target-feature check reported no named missing feature.");
          return _reject_stage("target", luisa::format(
              "Vulkan XIR-to-SPIR-V final optimized artifact requires target "
              "feature '{}', but it is not enabled for this logical device.",
              missing.features.front().name));
      }
      auto feature2_check = check_spirv_target_feature_requirements2(
          codegen._required_target_features2,
          target_features.enabled_mask2());
      if (feature2_check.unknown_required_bits != 0u) {
          return _reject_stage("target", luisa::format(
              "SPIR-V codegen produced unknown v2 target-feature requirements 0x{:016x}.",
              feature2_check.unknown_required_bits));
      }
      if (feature2_check.missing_required_bits != 0u) [[unlikely]] {
          auto missing = describe_target_feature_mask2(
              feature2_check.missing_required_bits);
          LUISA_ASSERT(missing.count != 0u,
                       "SPIR-V v2 target-feature check reported no named missing feature.");
          return _reject_stage("target", luisa::format(
              "Vulkan XIR-to-SPIR-V final optimized artifact requires target "
              "feature2 '{}', but it is not enabled for this logical device.",
              missing.features.front().name));
      }
    report_phase("target-feature reconciliation");
    if (profile) {
        LUISA_INFO("Vulkan native SPIR-V compile complete for kernel '{}'",
                   kernel.name());
    }
    LUISA_INFO("SPIR-V compilation successful, binary size: {} words, properties: {} binds",
               words.size(), codegen._properties.size());
    if (luisa::compute::backend_print_code_enabled()) {
        std::ostringstream disasm;
        spv::Disassemble(disasm, words);
        LUISA_INFO("=== Kernel: {} (size={}) ===\n{}", kernel.name(), words.size(), disasm.str());
    }
    result.spv_bin = std::move(words);
    result.properties = std::move(_properties);
    result.printers = std::move(*this).move_print_formats();
    result.constant_ubo_data = std::move(_constant_ubo_data);
          result.required_target_features = _required_target_features;
      result.required_target_features2 = _required_target_features2;
      result.min_spirv_version = min_spirv_version;
    result.useTex2DBindless = _use_tex2d_bindless;
    result.useTex3DBindless = _use_tex3d_bindless;
    result.useBufferBindless = _use_buffer_bindless;
    result.push_constant_size = _raster ? 16u : (32u + _push_constant_bias_words * 4u);
    if (collect_stats) {
        result.cost_report = std::move(cost_report);
        if (write_stats_file) {
            static_cast<void>(lc::cost::write_kernel_stats_report_to_file(
                *result.cost_report, opt.stats_file_path));
        }
    }
}
}// namespace lc::spirv
