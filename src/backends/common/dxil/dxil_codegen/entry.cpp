#include "entry.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include <luisa/core/clock.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/module.h>

#include "dialect.h"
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

void add_diagnostic(DxilResult &result, DxilDiagnosticSeverity severity,
                    luisa::string_view stage, luisa::string message) noexcept {
    result.diagnostics.emplace_back(DxilDiagnostic{
        .severity = severity,
        .stage = luisa::string{stage},
        .message = std::move(message)});
}

void append_diagnostics(DxilResult &result, luisa::string_view stage,
                        const luisa::vector<DxilDiagnostic> &diagnostics) noexcept {
    for (auto &&diagnostic : diagnostics) {
        add_diagnostic(result, diagnostic.severity,
                       diagnostic.stage.empty() ? stage : luisa::string_view{diagnostic.stage},
                       diagnostic.message);
    }
}

[[nodiscard]] DxilDiagnosticSeverity to_dxil_severity(
    luisa::dxil::DiagnosticSeverity severity) noexcept {
    switch (severity) {
        case luisa::dxil::DiagnosticSeverity::Info: return DxilDiagnosticSeverity::Info;
        case luisa::dxil::DiagnosticSeverity::Warning: return DxilDiagnosticSeverity::Warning;
        case luisa::dxil::DiagnosticSeverity::Error: return DxilDiagnosticSeverity::Error;
    }
    return DxilDiagnosticSeverity::Error;
}

void append_builder_diagnostics(DxilResult &result, luisa::string_view stage,
                                const luisa::dxil::Diagnostics &diagnostics) noexcept {
    for (auto &&message : diagnostics.messages) {
        add_diagnostic(result, to_dxil_severity(message.severity), stage, message.message);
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
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                       "the AST function is empty; nothing can be compiled to DXIL");
        return;// nothing else can be inspected without a function
    }
    if (kernel.tag() != luisa::compute::Function::Tag::KERNEL) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                       "the native DXIL compiler only compiles AST kernels "
                       "(Function::Tag::KERNEL); callables, raster stages and "
                       "coroutines must be reached from a kernel instead");
    }
    if (!option.native_include.empty()) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                       "ShaderOption::native_include is not supported by the native "
                       "XIR-to-DXIL profile: no HLSL/source text is read or injected, "
                       "so the option must be empty");
    }
    auto target_reason = target.validate_reason();
    if (!target_reason.empty()) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "target",
                       luisa::format("invalid DxilTarget: {}", target_reason));
    }
    if (target.use_fallback_rtx && kernel.requires_raytracing()) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "target",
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

// Validate + emit an already normalized module. Both public entries funnel
// through this function, so the *only* difference between them is whether AST
// normalization ran first.
void compile_dxil_xir_impl(DxilResult &result,
                           luisa::compute::Function kernel,
                           const luisa::compute::xir::Module *module,
                           const luisa::compute::ShaderOption &option,
                           const DxilTarget &target) noexcept {
    // -----------------------------------------------------------------------
    // 1. AST/XIR ABI agreement
    // -----------------------------------------------------------------------
    auto abi = validate_dxil_xir_kernel_abi(kernel, module, target);
    if (!abi.succeeded()) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "abi", abi.diagnostic);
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
            add_diagnostic(result, DxilDiagnosticSeverity::Error, "dialect",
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
        module_has_indirect_dispatch_write(module)) {
        validation_word_count = count_resource_trailer_words(kernel);
    }
    auto uniforms = plan_argument_block(kernel, validation_word_count);
    if (!uniforms.valid) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "plan",
                       std::move(uniforms.diagnostic));
        return;
    }
    // M4a: printing, debug assertions and (in a debug build) the debug out-of-range
    // guards all report through the two printer UAVs, which are appended after every
    // kernel argument property.
    auto needs_printers = module_needs_printers(kernel, module, option);
    auto resources = plan_resources(kernel, module, uniforms, target, needs_printers);
    if (!resources.valid) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "plan",
                       std::move(resources.diagnostic));
        return;
    }
    auto *xir_kernel = find_xir_kernel(module);
    if (xir_kernel == nullptr) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "abi",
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
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "target",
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
    // The resolved wave size and the target requirements the emitted module really
    // depends on are reported by the emission context, so a failed compile still
    // describes what it decided before it stopped.
    luisa::optional<luisa::dxil::WaveSize> emitted_wave_size;
    DxilTargetFeatureMask emitted_features{DxilTargetFeatureMask::None};
    // M4a: the deterministic printer table the emission produced (one entry per print
    // site, in emission order, plus the OOB report at slot 0 when applicable).
    vstd::vector<std::pair<vstd::string, luisa::compute::Type const *>> printers;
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
                add_diagnostic(result, diagnostic.severity, diagnostic.stage,
                               diagnostic.message);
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
        if (profiling) { clock.tic(); }
        build_result = context.builder().build(build_options);
        if (profiling) { result.timings.builder_build_ms = clock.toc(); }
    }
    if (!build_result.ok()) {
        append_builder_diagnostics(result, "build", build_result.diagnostics);
        if (build_result.diagnostics.messages.empty()) {
            add_diagnostic(result, DxilDiagnosticSeverity::Error, "build",
                           "the DXIL builder produced no container");
        }
        return;
    }
    if (profiling) { clock.tic(); }
    auto validation = luisa::dxil::Builder::validate(build_result.container_bytes);
    if (profiling) { result.timings.validate_ms = clock.toc(); }
    if (!validation.valid) {
        append_builder_diagnostics(result, "validate", validation.diagnostics);
        if (validation.diagnostics.messages.empty()) {
            add_diagnostic(result, DxilDiagnosticSeverity::Error, "validate",
                           "the produced DXIL container did not validate");
        }
        return;
    }
    // Fail closed on a printer contract violation: the resource plan reserved the two
    // printer UAVs, so the emission must have registered at least one printer.
    // Anything else would bind `_printCounter`/`_printBuffer` for a shader that never
    // writes them and silently lose a device-side report.
    if (resources.has_printers && printers.empty()) {
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "codegen",
                       "internal error: the resource plan reserved the printer UAVs "
                       "but the emitted shader registered no printer; the printer "
                       "contract is broken");
        return;
    }

    // -----------------------------------------------------------------------
    // 5. Assemble the immutable result
    // -----------------------------------------------------------------------
    auto hash = build_result.shader_hash.data();
    std::copy(hash.begin(), hash.end(), result.shader_hash.begin());
    if (is_source_dump_enabled() || is_dxil_dump_enabled()) {
        auto disassembly = luisa::dxil::Builder::disassemble(build_result.container_bytes);
        if (disassembly.succeeded) {
            result.disassembly = std::move(disassembly.text);
        } else {
            append_builder_diagnostics(result, "disassemble", disassembly.diagnostics);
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
    compile_dxil_xir_impl(result, kernel, normalized.module.get(), option, target);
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
        add_diagnostic(result, DxilDiagnosticSeverity::Error, "input",
                       "compile_dxil_xir requires a non-null XIR module; the given "
                       "module is null");
    }
    if (result.has_errors()) { return result; }
    record_resolved_target_facts(result, kernel, target);
    compile_dxil_xir_impl(result, kernel, module, option, target);
    return result;
}

}// namespace lc::dxil