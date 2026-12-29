#include "raster.h"
#include <luisa/core/clock.h>
#include "dialect.h"
#include "normalize.h"
#include "../../shader_cost/cost_report_serializer.h"
#include "../../argument_block_layout.h"

namespace lc::dxil {
namespace {
using namespace luisa::compute;
using Property = shader_abi::Property;
using Binding = shader_abi::ShaderVariableType;

struct StagePlan {
    DxilNormalizeResult normalized;
    const xir::Module *module{};
    DxilRasterStage stage;
    DxilUniformPlan uniforms;
    DxilResourcePlan resources;
    luisa::vector<uint32_t> first_resource;
    bool needs_trailer{};

    [[nodiscard]] bool normalize(const raster::Plan &plan, raster::Stage role, const ShaderOption &option,
                                 const DxilTarget &target, DxilResult &result, const raster::StageModules *modules) noexcept {
        auto identity = role == raster::Stage::vertex ? xir::RasterStage::VERTEX : xir::RasterStage::FRAGMENT;
        auto profiling = is_compilation_profiling_enabled() || option.time_trace;
        luisa::Clock clock;
        if (modules) {
            module = modules->get(role);
            if (auto check = xir::xir_verify_module(module); !check.succeeded()) {
                result.diagnostics.emplace_back(DxilDiagnostic{DxilDiagnosticSeverity::Error, "input", std::move(check.errors.front().message)});
                return false;
            }
        } else {
            normalized = normalize_ast_to_dxil_xir(plan.function(role), option, target, identity);
            result.diagnostics = std::move(normalized.diagnostics);
            if (!normalized.module || result.has_errors()) { return false; }
            module = normalized.module.get();
        }
        if (profiling) {
            result.timings.normalize_ms = clock.toc();
            clock.tic();
        }
        if (plan.function(role).subgroup_config().mode == luisa::compute::SubgroupSizeMode::Required) {
            result.diagnostics.emplace_back(DxilDiagnostic{
                DxilDiagnosticSeverity::Error, "raster",
                "a required subgroup/wave size cannot be enforced on a DXIL raster stage "
                "(WaveSize metadata is compute/node-only)"});
            return false;
        }
        stage.info = raster::analyze_stage(plan, role, *module);
        if (!stage.info.diagnostic.empty()) {
            result.diagnostics.emplace_back(DxilDiagnostic{DxilDiagnosticSeverity::Error, "raster",
                                                           std::move(stage.info.diagnostic)});
            return false;
        }
        auto dialect = validate_dxil_xir_dialect(module, target, !option.enable_debug_info, &stage.info);
        if (!dialect.succeeded()) {
            for (auto &&diagnostic : dialect.diagnostics) {
                result.diagnostics.emplace_back(DxilDiagnostic{DxilDiagnosticSeverity::Error, "dialect",
                                                               std::move(diagnostic.message)});
            }
            return false;
        }
        needs_trailer = option.enable_debug_info || module_has_direct_size_query(module) ||
                        module_has_direct_texture_gradient(module) ||
                        module_has_indirect_dispatch_write(module);
        if (profiling) { result.timings.analyze_ms = clock.toc(); }
        return true;
    }

    [[nodiscard]] bool prepare(const ShaderOption &option, const DxilTarget &target,
                               DxilResult &result) noexcept {
        luisa::Clock analysis;
        auto function = stage.info.plan->function(stage.info.stage);
        auto printers = module_needs_printers(function, module, option);
        resources = plan_resources(function, module, uniforms, target, printers);
        if (!resources.valid) {
            result.diagnostics.emplace_back(DxilDiagnostic{DxilDiagnosticSeverity::Error, "plan",
                                                           std::move(resources.diagnostic)});
            return false;
        }
        first_resource.resize(function.arguments().size(), ~0u);
        for (auto i = 0u; i < resources.resources.size(); ++i) {
            auto index = resources.resources[i].ast_arg_index;
            if (index < first_resource.size() && first_resource[index] == ~0u) { first_resource[index] = i; }
        }
        if (is_compilation_profiling_enabled() || option.time_trace) { result.timings.analyze_ms += analysis.toc(); }
        return true;
    }
};

struct Pair {
    StagePlan vertex;
    StagePlan fragment;

    [[nodiscard]] StagePlan &owner(const raster::Root &root) noexcept {
        return root.stage == raster::Stage::vertex ? vertex : fragment;
    }

    [[nodiscard]] ArgumentBlockLayoutStatus place_uniforms(const raster::Plan &plan) noexcept {
        ArgumentBlockLayout layout;
        auto trailer = vertex.needs_trailer || fragment.needs_trailer;
        size_t words = 0u;
        for (auto root : plan.roots) {
            auto type = root.type;
            if (type->is_resource() || type->is_custom()) {
                if (trailer) { ++words; }
                continue;
            }
            size_t offset{};
            if (!layout.append(type->size(), type->alignment(), offset)) { return layout.status(); }
            owner(root).uniforms.placements.emplace_back(DxilUniformArgPlacement{root.index, offset, type});
        }
        ArgumentBlockTrailerPlacement placement{};
        if (!layout.append_trailers({.validation_count = words, .validation_stride = sizeof(uint32_t)}, placement)) {
            return layout.status();
        }
        if (words) {
            auto offset = placement.validation_offset;
            for (auto root : plan.roots) {
                auto type = root.type;
                if (!type->is_resource() && !type->is_custom()) { continue; }
                owner(root).uniforms.trailer_words.emplace_back(DxilTrailerWordPlacement{root.index, offset});
                offset += sizeof(uint32_t);
            }
        }
        for (auto stage : {&vertex, &fragment}) {
            stage->uniforms.total_size_bytes = layout.size();
            // DX uploads and each block start on 32-byte boundaries. DXIL
            // rawBufferLoad can use up to 16 of those bytes as alignment.
            stage->uniforms.raw_alignment = 16u;
            stage->uniforms.validation_word_count = words;
            stage->uniforms.validation_offset_bytes = placement.validation_offset;
        }
        return layout.status();
    }

    // Assign a single descriptor namespace to two independently optimized
    // modules. A stage declares only its own resources. All register numbers
    // are frozen before either module enters the DXIL builder.
    void merge_bindings(const raster::Plan &plan) noexcept {
        auto &vs = vertex.resources;
        auto &ps = fragment.resources;
        vstd::vector<Property> properties;
        properties.reserve(vs.properties.size() + ps.properties.size());
        auto prefix = vs.has_argument_block ? 3u : 2u;
        for (auto i = 0u; i < prefix; ++i) { properties.emplace_back(vs.properties[i]); }
        auto space = 1u;
        for (auto kind : {DxilResourceKind::BindlessBufferHeap, DxilResourceKind::BindlessTexture2DHeap,
                          DxilResourceKind::BindlessTexture3DHeap}) {
            if (!vs.uses_bindless_heap(kind) && !ps.uses_bindless_heap(kind)) { continue; }
            for (auto resources : {&vs, &ps}) {
                for (auto &heap : resources->bindless_heaps) {
                    if (heap.kind == kind) { heap.register_space = space; }
                }
            }
            properties.emplace_back(Property{kind == DxilResourceKind::BindlessBufferHeap ?
                                                 Binding::SRVBufferHeap :
                                                 Binding::SRVTextureHeap,
                                             space++, 0u, ~0u});
        }
        auto srv = vs.has_argument_block ? 1u : 0u;
        auto uav = static_cast<uint32_t>(plan.colors.size());
        decltype(vs.argument_usages) usages;
        usages.reserve(plan.roots.size());
        for (auto root : plan.roots) {
            auto &stage = owner(root);
            auto &resources = stage.resources;
            usages.emplace_back(resources.argument_usages[root.index]);
            auto index = stage.first_resource[root.index];
            for (; index < resources.resources.size(); ++index) {
                auto &entry = resources.resources[index];
                if (entry.ast_arg_index != root.index) { break; }
                auto property = resources.properties[index + 1u + resources.bindless_count()];
                auto writable = property.type == Binding::RWStructuredBuffer || property.type == Binding::UAVTextureHeap;
                entry.register_index = property.register_index = writable ? uav++ : srv++;
                properties.emplace_back(property);
            }
        }
        if (vs.has_printers || ps.has_printers) {
            for (auto resources : {&vs, &ps}) {
                resources->print_counter_register = uav;
                resources->print_buffer_register = uav + 1u;
            }
            properties.emplace_back(Property{Binding::RWStructuredBuffer, 0u, uav, 1u});
            properties.emplace_back(Property{Binding::RWStructuredBuffer, 0u, uav + 1u, 1u});
        }
        vs.argument_usages = std::move(usages);
        vs.properties = std::move(properties);
        vs.type_md5 = plan.type_hash;
        ps.properties.clear();
        ps.argument_usages.clear();
    }
};

}// namespace

DxilRasterResult compile_dxil_raster(const raster::Plan &plan, const ShaderOption &option,
                                     const DxilTarget &target, const raster::StageModules *modules) noexcept {
    DxilRasterResult result{};
    if (auto error = plan.validate(option); !error.message.empty()) {
        auto &stage = error.stage == raster::Stage::vertex ? result.vertex : result.fragment;
        stage.diagnostics.emplace_back(DxilDiagnostic{DxilDiagnosticSeverity::Error, "input", std::move(error.message)});
        return result;
    }
    if (auto reason = target.validate_reason(); !reason.empty()) {
        result.vertex.diagnostics.emplace_back(DxilDiagnostic{DxilDiagnosticSeverity::Error, "target",
                                                              luisa::format("Invalid DXIL raster target. {}", reason)});
        return result;
    }
    if (target.use_fallback_rtx && (plan.vertex.requires_raytracing() || plan.fragment.requires_raytracing())) {
        auto &stage = plan.vertex.requires_raytracing() ? result.vertex : result.fragment;
        stage.diagnostics.emplace_back(DxilDiagnostic{DxilDiagnosticSeverity::Error, "target",
                                                      "DXIL raster traversal requires hardware inline ray query."});
        return result;
    }
    Pair pair;
    auto &vs = pair.vertex;
    auto &ps = pair.fragment;
    if (!vs.normalize(plan, raster::Stage::vertex, option, target, result.vertex, modules) ||
        !ps.normalize(plan, raster::Stage::fragment, option, target, result.fragment, modules)) { return result; }
    if (auto status = pair.place_uniforms(plan); status != ArgumentBlockLayoutStatus::SUCCESS) {
        result.vertex.diagnostics.emplace_back(DxilDiagnostic{
            DxilDiagnosticSeverity::Error, "plan",
            luisa::format("Invalid DXIL raster argument layout. {}", argument_block_layout_status_name(status))});
        return result;
    }
    if (!vs.prepare(option, target, result.vertex) || !ps.prepare(option, target, result.fragment)) { return result; }
    pair.merge_bindings(plan);
    build_raster_stage(result.vertex, vs.stage, vs.module, option, target, vs.uniforms, vs.resources, modules ? nullptr : &vs.normalized);
    if (!result.vertex) { return result; }
    ps.stage.printer_offset = static_cast<uint32_t>(result.vertex.printers.size());
    build_raster_stage(result.fragment, ps.stage, ps.module, option, target, ps.uniforms, ps.resources, modules ? nullptr : &ps.normalized);
    if (!result.fragment) {
        // Do not expose a usable vertex shader with a missing fragment
        // partner. Keep the per-stage diagnostics and compilation timings.
        auto diagnostics = std::move(result.vertex.diagnostics);
        auto timings = result.vertex.timings;
        result.vertex = {};
        result.vertex.diagnostics = std::move(diagnostics);
        result.vertex.timings = timings;
        return result;
    }
    if (result.vertex.cost_report && result.fragment.cost_report) {
        static_cast<void>(lc::cost::write_raster_stats_report_to_file(*result.vertex.cost_report, *result.fragment.cost_report, option.stats_file_path));
    }
    result.depth = ps.stage.info.depth;
    result.barycentrics = ps.stage.info.barycentrics;
    result.vertex.use_buffer_bindless |= result.fragment.use_buffer_bindless;
    result.vertex.use_tex2d_bindless |= result.fragment.use_tex2d_bindless;
    result.vertex.use_tex3d_bindless |= result.fragment.use_tex3d_bindless;
    result.vertex.required_target_features |= result.fragment.required_target_features;
    for (auto &printer : result.fragment.printers) { result.vertex.printers.emplace_back(std::move(printer)); }
    result.fragment.printers.clear();
    return result;
}

}// namespace lc::dxil
