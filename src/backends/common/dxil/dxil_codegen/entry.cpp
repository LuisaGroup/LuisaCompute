#include "entry.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include <luisa/core/clock.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/module.h>

#include "../../dump_artifact.h"
#include "../../shader_artifact_manifest.h"
#include "../../shader_cost/cost_report_serializer.h"
#include "../../shader_cost/opcode_cost_table.h"
#include "../../shader_cost/xir_cost_bridge.h"

#include "dialect.h"
#include "dump_dxil.h"
#include "emit.h"
#include "layout.h"
#include "normalize.h"
#include "resource_plan.h"
#include "target.h"

namespace lc::dxil {
namespace {

[[nodiscard]] luisa::string_view severity_name(DxilDiagnosticSeverity severity) noexcept {
    switch (severity) {
        case DxilDiagnosticSeverity::Info: return "info";
        case DxilDiagnosticSeverity::Warning: return "warning";
        case DxilDiagnosticSeverity::Error: return "error";
    }
    return "unknown";
}

// The diagnostic sink itself lives in dump_dxil.cpp: the on-error dump path has
// to report through exactly the same structured diagnostics as the pipeline, so
// there is one implementation of the severity mapping instead of two.
void append_diagnostics(DxilResult &result, luisa::string_view stage,
                        const luisa::vector<DxilDiagnostic> &diagnostics) noexcept {
    for (auto &&diagnostic : diagnostics) {
        append_dxil_diagnostic(result, diagnostic.severity,
                               diagnostic.stage.empty() ? stage : luisa::string_view{diagnostic.stage},
                               diagnostic.message);
    }
}

// Input policy check shared by both entries (plan 01 §3 step 1). It runs before
// any normalization, target mutation or module dereference, so a rejected shader
// never reaches a later phase with a half-validated contract.
void check_input_policy(DxilResult &result,
                        luisa::compute::Function kernel,
                        const luisa::compute::ShaderOption &option,
                        const DxilTarget &target) noexcept {
    if (!kernel) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                               "the AST function is empty; nothing can be compiled to DXIL");
        return;// nothing else can be inspected without a function
    }
    if (kernel.tag() != luisa::compute::Function::Tag::KERNEL) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                               "the native DXIL compiler only compiles AST kernels "
                               "(Function::Tag::KERNEL); callables, raster stages and "
                               "coroutines must be reached from a kernel instead");
    }
    if (!option.native_include.empty()) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                               "ShaderOption::native_include is not supported by the native "
                               "XIR-to-DXIL profile: no HLSL/source text is read or injected, "
                               "so the option must be empty");
    }
    auto target_reason = target.validate_reason();
    if (!target_reason.empty()) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "target",
                               luisa::format("invalid DxilTarget: {}", target_reason));
    }
    if (target.use_fallback_rtx && kernel.requires_raytracing()) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "target",
                               "software fallback RTX traversal is unavailable in the native "
                               "XIR-to-DXIL profile; a ray-tracing kernel requires hardware "
                               "inline ray query (enable_ray_query)");
    }
}

// Records the target facts that are already known to be consistent, so a
// fail-closed result still describes the compile that was requested.
void record_resolved_target_facts(DxilResult &result,
                                  luisa::compute::Function kernel,
                                  const DxilTarget &target) noexcept {
    result.codegen_abi_version = kDxilCodegenAbiVersion;
    result.shader_model = target.max_shader_model;
    result.wave_size = target.default_wave_size;
    if (kernel) { result.block_size = kernel.block_size(); }
}

[[nodiscard]] const luisa::compute::xir::KernelFunction *
find_xir_kernel(const luisa::compute::xir::Module *module) noexcept {
    if (module == nullptr) { return nullptr; }
    for (auto *function : module->function_list()) {
        if (function->derived_function_tag() ==
            luisa::compute::xir::DerivedFunctionTag::KERNEL) {
            return static_cast<const luisa::compute::xir::KernelFunction *>(function);
        }
    }
    return nullptr;
}

[[nodiscard]] luisa::string_view shader_model_kind_prefix(luisa::dxil::ShaderKind kind) noexcept {
    switch (kind) {
        case luisa::dxil::ShaderKind::Compute: return "cs";
        case luisa::dxil::ShaderKind::Vertex: return "vs";
        case luisa::dxil::ShaderKind::Pixel: return "ps";
        case luisa::dxil::ShaderKind::Geometry: return "gs";
        case luisa::dxil::ShaderKind::Hull: return "hs";
        case luisa::dxil::ShaderKind::Domain: return "ds";
        case luisa::dxil::ShaderKind::Mesh: return "ms";
        case luisa::dxil::ShaderKind::Amplification: return "as";
        case luisa::dxil::ShaderKind::Library: return "lib";
        case luisa::dxil::ShaderKind::Node: return "node";
        default: return "cs";
    }
}

[[nodiscard]] luisa::string shader_model_desc(const luisa::dxil::ShaderModel &model) noexcept {
    return luisa::format("{}_{}_{}", shader_model_kind_prefix(model.kind), model.major, model.minor);
}

[[nodiscard]] lc::cost::StageCostReport map_dxil_cost_to_stage_report(
    luisa::string_view stage_name,
    const luisa::dxil::DxilCostMetrics &m,
    lc::cost::TargetArchProfile profile) noexcept {
    lc::cost::StageCostReport stage;
    stage.stage = luisa::string{stage_name};
    stage.total_instructions = m.total_instructions;
    stage.total_basic_blocks = m.total_basic_blocks;
    stage.binary_bytes = m.binary_bytes;
    auto weights = lc::cost::cost_table_for_profile(profile);
    for (uint32_t i = 0u; i < lc::cost::kAluOpClassCount && i < luisa::dxil::kDxilOpClassCount; ++i) {
        const auto &c = m.alu_ops[i];
        lc::cost::record_alu_op_counts(stage.alu, weights,
                                       static_cast<lc::cost::AluOpClass>(i),
                                       c.static_ops, c.dynamic_ops,
                                       c.uniform_ops, c.divergent_ops);
    }
    stage.alu.critical_path_cycles = m.critical_path_static_ops * weights.fp32_simple;
    stage.mem_ctrl.global_loads = m.global_loads;
    stage.mem_ctrl.global_stores = m.global_stores;
    stage.mem_ctrl.shared_loads = m.shared_loads;
    stage.mem_ctrl.shared_stores = m.shared_stores;
    stage.mem_ctrl.local_alloca_loads = m.local_alloca_loads;
    stage.mem_ctrl.local_alloca_stores = m.local_alloca_stores;
    stage.mem_ctrl.uniform_loads = m.uniform_loads;
    stage.mem_ctrl.texture_ops = m.texture_ops;
    stage.mem_ctrl.atomic_ops = m.atomic_ops;
    stage.mem_ctrl.ray_query_ops = m.ray_query_ops;
    stage.mem_ctrl.barriers = m.barriers;
    stage.mem_ctrl.wave_ops = m.wave_ops;
    stage.mem_ctrl.conditional_branches = m.conditional_branches;
    stage.mem_ctrl.non_inlined_calls = m.non_inlined_calls;
    stage.mem_ctrl.aligned_16_mem_ops = m.aligned_16_mem_ops;
    stage.mem_ctrl.dynamic_global_loads = m.dynamic_global_loads;
    stage.mem_ctrl.dynamic_global_stores = m.dynamic_global_stores;
    stage.mem_ctrl.dynamic_shared_loads = m.dynamic_shared_loads;
    stage.mem_ctrl.dynamic_shared_stores = m.dynamic_shared_stores;
    stage.mem_ctrl.dynamic_local_alloca_loads = m.dynamic_local_alloca_loads;
    stage.mem_ctrl.dynamic_local_alloca_stores = m.dynamic_local_alloca_stores;
    stage.mem_ctrl.dynamic_uniform_loads = m.dynamic_uniform_loads;
    stage.mem_ctrl.dynamic_texture_ops = m.dynamic_texture_ops;
    stage.mem_ctrl.dynamic_atomic_ops = m.dynamic_atomic_ops;
    stage.mem_ctrl.dynamic_ray_query_ops = m.dynamic_ray_query_ops;
    stage.mem_ctrl.dynamic_barriers = m.dynamic_barriers;
    stage.mem_ctrl.dynamic_wave_ops = m.dynamic_wave_ops;
    stage.mem_ctrl.dynamic_conditional_branches = m.dynamic_conditional_branches;
    stage.mem_ctrl.global_load_bytes = m.global_load_bytes;
    stage.mem_ctrl.global_store_bytes = m.global_store_bytes;
    stage.mem_ctrl.shared_load_bytes = m.shared_load_bytes;
    stage.mem_ctrl.shared_store_bytes = m.shared_store_bytes;
    stage.mem_ctrl.local_alloca_load_bytes = m.local_alloca_load_bytes;
    stage.mem_ctrl.local_alloca_store_bytes = m.local_alloca_store_bytes;
    stage.mem_ctrl.dynamic_global_load_bytes = m.dynamic_global_load_bytes;
    stage.mem_ctrl.dynamic_global_store_bytes = m.dynamic_global_store_bytes;
    stage.mem_ctrl.dynamic_shared_load_bytes = m.dynamic_shared_load_bytes;
    stage.mem_ctrl.dynamic_shared_store_bytes = m.dynamic_shared_store_bytes;
    stage.mem_ctrl.dynamic_local_alloca_load_bytes = m.dynamic_local_alloca_load_bytes;
    stage.mem_ctrl.dynamic_local_alloca_store_bytes = m.dynamic_local_alloca_store_bytes;
    stage.pressure.peak_live_regs_32b = m.peak_live_regs_32b;
    stage.pressure.peak_loop_live_regs_32b = m.peak_loop_live_regs_32b;
    stage.pressure.max_loop_carried_phis_32b = m.max_loop_carried_phis_32b;
    stage.pressure.local_alloca_bytes = m.local_alloca_bytes;
    stage.pressure.dynamic_local_array_accesses = m.dynamic_local_array_accesses;
    stage.defects.uncontracted_fma_candidates = m.uncontracted_fma_candidates;
    stage.defects.redundant_cast_roundtrips = m.redundant_cast_roundtrips;
    stage.defects.unfolded_bitfield_decodes = m.unfolded_bitfield_decodes;
    stage.defects.constant_foldable_ops = m.constant_foldable_ops;
    stage.defects.dead_pure_instructions = m.dead_pure_instructions;
    stage.defects.same_block_cse_duplicates = m.same_block_cse_duplicates;
    stage.defects.fp_div_by_constant = m.fp_div_by_constant;
    stage.defects.int_div_mod_by_constant = m.int_div_mod_by_constant;
    stage.defects.loop_invariant_pure_ops = m.loop_invariant_pure_ops;
    stage.defects.unpromoted_scalar_allocas = m.unpromoted_scalar_allocas;
    stage.defects.unintended_libdevice_calls = m.unintended_libdevice_calls;
    stage.abi_prologue_instructions = m.abi_prologue_instructions;
    stage.abi_prologue_cycles = m.abi_prologue_cycles * weights.fp32_simple;
    stage.metadata_load_count = m.metadata_load_count;
    stage.hot_loops.reserve(m.hot_loops.size());
    for (const auto &l : m.hot_loops) {
        lc::cost::LoopCostSummary summary;
        summary.loop_id = l.loop_id;
        summary.depth = l.depth;
        summary.static_trip_count = l.static_trip_count;
        summary.assumed_weight = l.assumed_weight;
        summary.body_alu_cycles = l.body_alu_cycles;
        summary.peak_live_regs_32b = l.peak_live_regs_32b;
        summary.invariant_op_count = l.invariant_op_count;
        stage.hot_loops.emplace_back(summary);
    }
    lc::cost::finalize_stage_cost_model(stage, weights);
    return stage;
}

// Whole-module instruction count used by the megakernel policy: every function
// definition (the kernel, its callables and any helper the normalization emitted)
// contributes all instructions of all of its basic blocks. Counting the module,
// not just the kernel entry, is what makes the threshold a proxy for the work the
// builder's optimization pipeline has to perform.
[[nodiscard]] size_t count_module_instructions(const luisa::compute::xir::Module *module) noexcept {
    if (module == nullptr) { return 0u; }
    size_t count = 0u;
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        for (auto *block : definition->basic_blocks()) {
            count += block->instructions().count_size();
        }
    }
    return count;
}

// Validate + emit an already normalized module. Both public entries funnel
// through this function, so the *only* difference between them is whether AST
// normalization ran first.
void compile_dxil_xir_impl(DxilResult &result,
                           luisa::compute::Function kernel,
                           const luisa::compute::xir::Module *module,
                           const luisa::compute::ShaderOption &option,
                           const DxilTarget &target,
                           const DxilNormalizeResult *normalized = nullptr) noexcept {
    // -----------------------------------------------------------------------
    // 1. AST/XIR ABI agreement
    // -----------------------------------------------------------------------
    auto abi = validate_dxil_xir_kernel_abi(kernel, module, target);
    if (!abi.succeeded()) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "abi", abi.diagnostic);
        return;
    }
    record_resolved_target_facts(result, kernel, target);

    // -----------------------------------------------------------------------
    // 2. Native dialect contract
    // -----------------------------------------------------------------------
    // The release lowering policy is explicit at the handoff boundary: a compile
    // without `enable_debug_info` accepts an assertion only as the documented no-op.
    auto dialect = validate_dxil_xir_dialect(module, target, !option.enable_debug_info);
    if (!dialect.succeeded()) {
        for (auto &&diagnostic : dialect.diagnostics) {
            append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "dialect",
                                   diagnostic.message);
        }
        return;
    }

    // -----------------------------------------------------------------------
    // 3. Frozen plans: argument block layout, then the descriptor plan
    // -----------------------------------------------------------------------
    // The host appends one resource-size word per buffer/bindless/accel/indirect
    // argument whenever `validation_count != 0` (LCCmdBuffer's
    // `pending_validations`), so a release shader needs the complete trailer as soon
    // as one direct size query *or* one GPU-authored indirect dispatch record write
    // exists (the latter reads the dispatch-buffer capacity from its own word); a
    // debug shader always needs it (plan 00 §3.3).
    auto validation_word_count = size_t{0u};
if (option.enable_debug_info || module_has_direct_size_query(module) ||
    module_has_direct_texture_gradient(module) ||
    module_has_indirect_dispatch_write(module)) {

        validation_word_count = count_resource_trailer_words(kernel);
    }
    auto uniforms = plan_argument_block(kernel, validation_word_count);
    if (!uniforms.valid) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "plan",
                               std::move(uniforms.diagnostic));
        return;
    }
    // M4a: printing, debug assertions and (in a debug build) the debug out-of-range
    // guards all report through the two printer UAVs, which are appended after every
    // kernel argument property.
    auto needs_printers = module_needs_printers(kernel, module, option);
    auto resources = plan_resources(kernel, module, uniforms, target, needs_printers);
    if (!resources.valid) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "plan",
                               std::move(resources.diagnostic));
        return;
    }
    auto *xir_kernel = find_xir_kernel(module);
    if (xir_kernel == nullptr) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "abi",
                               "the XIR module has no kernel definition");
        return;
    }
    // -----------------------------------------------------------------------
    // 3b. Exact minimum shader model (plan 00 §3.1)
    // -----------------------------------------------------------------------
    // The model is computed from the *reachable* XIR and the frozen descriptor plan
    // before the builder exists, so a plain binary32 kernel on an SM 6.9 device stays
    // a `cs_6_5` module and never inherits a requirement from an unrelated AST
    // builtin bit or from the device maximum.
    auto shader_model = target.min_shader_model;
    auto model_diagnostic = luisa::string{};
    if (!select_required_shader_model(kernel, module, target, resources,
                                      shader_model, model_diagnostic)) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "target",
                               std::move(model_diagnostic));
        return;
    }
    result.shader_model = shader_model;
    auto profiling = is_compilation_profiling_enabled() || option.time_trace;
    luisa::Clock clock;
    result.timings.analyze_ms = profiling ? clock.toc() : 0.0;

    // -----------------------------------------------------------------------
    // 4. Emission + build + validation
    // -----------------------------------------------------------------------
    luisa::dxil::BuildResult build_result;
    const bool collect_stats = !option.stats_file_path.empty();
    const auto cost_profile = target.profile;
    // The resolved wave size and the target requirements the emitted module really
    // depends on are reported by the emission context, so a failed compile still
    // describes what it decided before it stopped.
    luisa::optional<luisa::dxil::WaveSize> emitted_wave_size;
    DxilTargetFeatureMask emitted_features{DxilTargetFeatureMask::None};
    // M4a: the deterministic printer table the emission produced (one entry per print
    // site, in emission order, plus the OOB report at slot 0 when applicable).
    vstd::vector<std::pair<vstd::string, luisa::compute::Type const *>> printers;
    // Raw pre-optimization IR of this emission, captured while the builder context
    // is still alive. The builder's own optimize/legalize stage can reject the
    // module, and then no container and no disassembly exist: this text is the
    // only failing artifact a dump can write, so it has to be taken before the
    // context goes out of scope. It is captured only when some artifact dump could
    // actually be written, and it never influences the compile.
    luisa::string pre_opt_ir;
    auto dumping_artifacts = luisa::compute::detail::dump_enabled();
    {
        if (profiling) { clock.tic(); }
        DxilCodegenContext context{kernel, module, *xir_kernel, option, target,
                                   shader_model, uniforms, resources};
        auto emitted = context.emit();
        if (profiling) { result.timings.emit_ms = clock.toc(); }
        emitted_wave_size = context.wave_size();
        emitted_features = context.required_target_features();
        printers = context.take_printers();
        if (!emitted) {
            for (auto &&diagnostic : context.diagnostics()) {
                append_dxil_diagnostic(result, diagnostic.severity, diagnostic.stage,
                                       diagnostic.message);
            }
            // Emission failures have no module to disassemble yet, but the
            // partially emitted IR is exactly what a rejected lowering must be
            // diagnosed from. The builder context is still alive here.
            if (dumping_artifacts) {
                if (auto path = dump_dxil_ir_text(
                        context.builder().dump_pre_opt_ir(),
                        kernel.name(), kernel.hash(), "emit");
                    !path.empty()) {
                    append_dxil_diagnostic(
                        result, DxilDiagnosticSeverity::Info, "emit",
                        luisa::format("failing pre-emission DXIL IR dumped to '{}'",
                                      path));
                }
            }
            return;
        }
        luisa::dxil::BuildOptions build_options;
        // `LUISA_DXIL_OPT_LEVEL` wins; otherwise the caller's bounded-compilation
        // escape hatch (`enable_driver_optimization == false`) resolves to O0.
        build_options.opt_level = resolve_dxil_opt_level(option.enable_driver_optimization);
        build_options.debug_name = kernel.name().empty() ?
                                       luisa::string{"luisa_dxil"} :
                                       luisa::string{kernel.name()};
        // Megakernel policy (plan 01 §6): a module whose instruction count
        // reaches the threshold is compiled with a bounded pipeline. Generic
        // LLVM unrolling is quadratic in the module size and the aggressive
        // fixed point multiplies the whole pipeline, so on a large kernel they
        // dominate the compile without improving the emitted code; the
        // DXIL-aware `DxilLoopUnroll` still honors every explicit unroll hint.
        // The threshold and its opt-out come from the resolved native policy, so
        // the decision is part of the cache identity (`compute_cache_policy_hash`).
        if (build_options.opt_level >= luisa::dxil::OptLevel::O2) {
            auto large_threshold = resolve_dxil_large_shader_threshold();
            auto inst_count = count_module_instructions(module);
            if (inst_count >= large_threshold) {
                build_options.enable_generic_loop_unroll = false;
                build_options.aggressive_opt_max_iterations =
                    std::min(build_options.aggressive_opt_max_iterations, 2u);
            }
        }
        if (collect_stats) {
            build_options.collect_cost_metrics = true;
            build_options.cost_options.enable_fast_math = option.enable_fast_math;
        }
        if (profiling) { clock.tic(); }
        build_result = context.builder().build(build_options);
        if (profiling) { result.timings.builder_build_ms = clock.toc(); }
        // `dump_pre_opt_ir()` serializes the whole module, so it is captured only
        // when the build failed and a dump could actually be written: the success
        // path must not pay for a full IR print it never consumes. The builder
        // keeps its module alive after `build()`, so this still runs while the
        // context is in scope and describes the IR the pipeline rejected.
        if (!build_result.ok() && dumping_artifacts) {
            pre_opt_ir = context.builder().dump_pre_opt_ir();
        }
    }
    if (!build_result.ok()) {
        append_dxil_builder_diagnostics(result, "build", build_result.diagnostics);
        if (build_result.diagnostics.messages.empty()) {
            append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "build",
                                   "the DXIL builder produced no container");
        }
        // On-error dumps require `LUISA_DUMP_SOURCE` to be set; the helpers
        // gate through `dump_enabled()` and report the written path through a
        // diagnostic. `LUISA_DUMP_ON_ERROR=0` can only suppress. A failed build
        // has no container, so the pre-optimization IR (and the raw bitcode,
        // when the builder got that far) is what gets written.
        if (auto path = dump_dxil_ir_text(
                pre_opt_ir, kernel.name(), kernel.hash(), "build");
            !path.empty()) {
            append_dxil_diagnostic(
                result, DxilDiagnosticSeverity::Info, "build",
                luisa::format("failing pre-optimization DXIL IR dumped to '{}'",
                              path));
        }
        static_cast<void>(dump_dxil_assembly(
            luisa::span<const std::byte>{build_result.bitcode_bytes.data(),
                                         build_result.bitcode_bytes.size()},
            kernel.name(), kernel.hash(), "build", result));
        return;
    }
    if (profiling) { clock.tic(); }
    auto validation = luisa::dxil::Builder::validate(build_result.container_bytes);
    if (profiling) { result.timings.validate_ms = clock.toc(); }
    if (!validation.valid) {
        append_dxil_builder_diagnostics(result, "validate", validation.diagnostics);
        if (validation.diagnostics.messages.empty()) {
            append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "validate",
                                   "the produced DXIL container did not validate");
        }
        // The rejected container is exactly what a validator bug report needs, so
        // dump its disassembly before the fail-closed return.
        static_cast<void>(dump_dxil_assembly(
            luisa::span<const std::byte>{build_result.container_bytes.data(),
                                         build_result.container_bytes.size()},
            kernel.name(), kernel.hash(), "validate", result));
        return;
    }
    // Fail closed on a printer contract violation: the resource plan reserved the two
    // printer UAVs, so the emission must have registered at least one printer.
    // Anything else would bind `_printCounter`/`_printBuffer` for a shader that never
    // writes them and silently lose a device-side report.
    if (resources.has_printers && printers.empty()) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "codegen",
                               "internal error: the resource plan reserved the printer UAVs "
                               "but the emitted shader registered no printer; the printer "
                               "contract is broken");
        static_cast<void>(dump_dxil_assembly(
            luisa::span<const std::byte>{build_result.container_bytes.data(),
                                         build_result.container_bytes.size()},
            kernel.name(), kernel.hash(), "codegen", result));
        return;
    }

    // -----------------------------------------------------------------------
    // 5. Assemble the immutable result
    // -----------------------------------------------------------------------
    auto hash = build_result.shader_hash.data();
    std::copy(hash.begin(), hash.end(), result.shader_hash.begin());
    if (is_source_dump_enabled() || is_dxil_dump_enabled() ||
        luisa::compute::detail::shader_manifest_enabled()) {
        auto disassembly = luisa::dxil::Builder::disassemble(build_result.container_bytes);
        if (disassembly.succeeded) {
            result.disassembly = std::move(disassembly.text);
        } else {
            append_dxil_builder_diagnostics(result, "disassemble", disassembly.diagnostics);
        }
    }
    result.dxil_container = std::move(build_result.container_bytes);
    // The three `use_*_bindless` flags are exactly `bindless_count()`: the DX
    // dispatch path pushes one `DescriptorHeapView(device->global_heap)` per flag
    // (`CommandBuffer.cpp`), in the buffer/2D/3D order of the property list.
    result.use_buffer_bindless =
        resources.uses_bindless_heap(DxilResourceKind::BindlessBufferHeap);
    result.use_tex2d_bindless =
        resources.uses_bindless_heap(DxilResourceKind::BindlessTexture2DHeap);
    result.use_tex3d_bindless =
        resources.uses_bindless_heap(DxilResourceKind::BindlessTexture3DHeap);
    result.properties = std::move(resources.properties);
    result.printers = std::move(printers);
    result.argument_usages = std::move(resources.argument_usages);
    result.type_md5 = std::move(resources.type_md5);
    result.validation_count = static_cast<uint32_t>(uniforms.validation_word_count);
    result.required_target_features = emitted_features;
    // The emission context is the authority on the wave-size metadata it really
    // emitted (a kernel-declared `allowed_warp_size()` overrides the device
    // default), so its value replaces the pre-emission target snapshot.
    result.wave_size = emitted_wave_size;
    if (resources.bindless_count() != 0u) {
        result.required_target_features |= DxilTargetFeatureMask::Bindless;
    }
    if (resources.uses_sampler_heap) {
        // A sampler heap is a plain descriptor table on every shader model; it
        // carries no additional device requirement.
    }
    if (collect_stats) {
        lc::cost::KernelStatsReport report;
        report.kernel_name = kernel.name();
        report.kernel_hash = kernel.hash();
        report.block_size = kernel.block_size();
        report.backend = "dxil";
        report.route = "dx_dxil_xir";
        report.target_desc = shader_model_desc(shader_model);
        report.enable_fast_math = option.enable_fast_math;
        report.enable_debug_info = option.enable_debug_info;
        report.profile = cost_profile;
        if (normalized != nullptr) {
            report.stages = normalized->xir_stages;
            report.pass_trace = normalized->pass_trace;
        } else {
            report.stages.emplace_back(lc::cost::make_xir_stage_report(
                "xir_post_opt", module, cost_profile, option.enable_fast_math));
        }
        report.stages.emplace_back(map_dxil_cost_to_stage_report(
            "dxil_pre_opt", build_result.pre_opt_cost, cost_profile));
        report.stages.emplace_back(map_dxil_cost_to_stage_report(
            "dxil_post_opt", build_result.post_opt_cost, cost_profile));
        result.cost_report = report;
        static_cast<void>(lc::cost::write_kernel_stats_report_to_file(
            report, option.stats_file_path));
    }
}

}// namespace

bool DxilResult::has_errors() const noexcept {
    for (auto &&diagnostic : diagnostics) {
        if (diagnostic.severity == DxilDiagnosticSeverity::Error) { return true; }
    }
    return false;
}

luisa::string DxilResult::format_diagnostics() const noexcept {
    auto text = luisa::string{};
    for (auto &&diagnostic : diagnostics) {
        if (!text.empty()) { text.push_back('\n'); }
        text += luisa::format("[{}] {}: {}",
                              severity_name(diagnostic.severity),
                              diagnostic.stage,
                              diagnostic.message);
    }
    return text;
}

DxilResult compile_dxil(luisa::compute::Function kernel,
                        const luisa::compute::ShaderOption &option,
                        const DxilTarget &target) noexcept {
    DxilResult result;
    result.codegen_abi_version = kDxilCodegenAbiVersion;
    check_input_policy(result, kernel, option, target);
    if (result.has_errors()) { return result; }
    record_resolved_target_facts(result, kernel, target);
    // The AST entry owns AST -> XIR normalization (plan 01 §2/§3): translation,
    // milestone rejection, mandatory legalization, CFG destructuring and SSA
    // promotion. Only the XIR entry below skips that work.
    luisa::Clock normalize_clock;
    auto normalized = normalize_ast_to_dxil_xir(kernel, option, target);
    if (is_compilation_profiling_enabled() || option.time_trace) {
        // AST -> XIR translation, milestone rejection, destructuring and SSA
        // promotion are all part of normalization, so the measured phase covers
        // the whole normalization; `ast_to_xir_ms` is deliberately left at zero
        // instead of reporting an invented split.
        result.timings.normalize_ms = normalize_clock.toc();
    }
    append_diagnostics(result, "normalize", normalized.diagnostics);
    if (!normalized.succeeded()) { return result; }
    compile_dxil_xir_impl(result, kernel, normalized.module.get(), option, target, &normalized);
    return result;
}

DxilResult compile_dxil_xir(luisa::compute::Function kernel,
                            const luisa::compute::xir::Module *module,
                            const luisa::compute::ShaderOption &option,
                            const DxilTarget &target) noexcept {
    DxilResult result;
    result.codegen_abi_version = kDxilCodegenAbiVersion;
    check_input_policy(result, kernel, option, target);
    if (module == nullptr) {
        append_dxil_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                               "compile_dxil_xir requires a non-null XIR module; the given "
                               "module is null");
    }
    if (result.has_errors()) { return result; }
    record_resolved_target_facts(result, kernel, target);
    compile_dxil_xir_impl(result, kernel, module, option, target);
    return result;
}

}// namespace lc::dxil
