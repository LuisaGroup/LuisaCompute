#include "raster.h"
#include "../../shader_cost/cost_report_serializer.h"
#include "utils.h"
#include <luisa/core/stl/format.h>

namespace lc::spirv {
namespace {

[[nodiscard]] luisa::string describe_missing_features(SpirvRasterFeatureMask mask) noexcept {
    auto message = luisa::format("Missing Vulkan raster features 0x{:x}.", mask);
    auto append = [&](SpirvRasterFeatureMask bit, const char *name) noexcept {
        if (mask & bit) {
            message += ' ';
            message += name;
        }
    };
    append(raster_feature::kFragmentShaderBarycentric, "fragmentShaderBarycentric");
    append(raster_feature::kGeometryShader, "geometryShader");
    append(raster_feature::kSampleRateShading, "sampleRateShading");
    append(raster_feature::kShaderDemoteToHelperInvocation, "shaderDemoteToHelperInvocation");
    append(raster_feature::kVertexPipelineStoresAndAtomics, "vertexPipelineStoresAndAtomics");
    append(raster_feature::kFragmentStoresAndAtomics, "fragmentStoresAndAtomics");
    return message;
}

[[nodiscard]] ArgumentBlockLayoutStatus plan_arguments(const raster::Plan &plan, SpirvRasterStage &vertex, SpirvRasterStage &fragment) noexcept {
    struct StageArguments {
        luisa::vector<const xir::Argument *> values;
        luisa::vector<uint32_t> buffer_indices;
        explicit StageArguments(SpirvRasterStage &stage) noexcept {
            for (auto argument : stage.info.entry->arguments()) {
                values.emplace_back(argument);
                buffer_indices.emplace_back(static_cast<uint32_t>(stage.metadata_indices.size()));
                if (argument->type()->is_buffer() || argument->type()->is_texture()) {
                    stage.metadata_indices.emplace_back();
                }
            }
        }
    };
    StageArguments vs{vertex};
    StageArguments ps{fragment};
    ArgumentBlockLayout layout;
    uint32_t metadata_count = 0u;
    for (auto root : plan.roots) {
        auto vertex_arg = root.stage == raster::Stage::vertex;
        auto &stage = vertex_arg ? vertex : fragment;
        auto &args = vertex_arg ? vs : ps;
        if (root.type->is_buffer() || root.type->is_texture()) {
            stage.metadata_indices[args.buffer_indices[root.index]] = metadata_count++;
        } else if (!root.type->is_resource() && !root.type->is_custom()) {
            size_t offset{};
            if (!layout.append(root.type->size(), root.type->alignment(), offset)) { return layout.status(); }
            stage.layout.value_arguments.emplace_back(SpirvKernelValueArgumentPlacement{
                args.values[root.index], root.index, static_cast<uint32_t>(offset)});
        }
    }
    ArgumentBlockTrailerPlacement trailer;
    if (!layout.append_trailers({.metadata_count = metadata_count,
                                 .metadata_stride = sizeof(StorageBufferMetadata),
                                 .metadata_alignment = alignof(StorageBufferMetadata),
                                 .word_alignment = sizeof(uint32_t)},
                                trailer)) { return layout.status(); }
    for (auto stage : {&vertex, &fragment}) {
        stage->layout.buffer_metadata_count = metadata_count;
        stage->layout.buffer_metadata_offset = trailer.metadata_offset;
        stage->layout.final_size = trailer.final_size;
    }
    return layout.status();
}

}// namespace

SpirvRasterResult SpirvCodegenEntry::compile_raster(const raster::Plan &plan, const ShaderOption &option,
                                                    SpirvTargetFeatures target, const raster::StageModules *modules) noexcept {
    struct Stage {
        StringScratch scratch;
        SpirvCodegenEntry compiler{scratch, false};
        luisa::unique_ptr<xir::Module> translated;
        const xir::Module *module{};
        SpirvRasterStage data;
        SpirvResult result;
        lc::cost::KernelStatsReport xir_stats;
        BindingPlan bindings;
    };
    SpirvRasterResult result{};
    if (auto error = plan.validate(option); !error.message.empty()) {
        result._diagnostics.emplace_back(SpirvRasterDiagnostic{error.stage, "input", std::move(error.message)});
        return result;
    }
    auto failed = [&](Stage &stage) noexcept {
        if (!stage.data.error) { return false; }
        result._diagnostics.emplace_back(std::move(*stage.data.error));
        return true;
    };
    Stage vs;
    Stage ps;
    auto prepare = [&](Stage &stage, raster::Stage role) {
        auto ast = plan.function(role);
        auto identity = role == raster::Stage::vertex ? xir::RasterStage::VERTEX : xir::RasterStage::FRAGMENT;
        if (modules) {
            stage.module = modules->get(role);
            auto check = xir::xir_verify_module(stage.module, {.require_canonical_break_continue_targets = true});
            if (!check.succeeded()) {
                result._diagnostics.emplace_back(SpirvRasterDiagnostic{role, "input", std::move(check.errors.front().message)});
                return false;
            }
        } else {
            luisa::string error;
            stage.translated = luisa::compute::spirv::luisa_spirv_backend_translate_ast_to_xir(
                ast, option, false, option.stats_file_path.empty() ? nullptr : &stage.xir_stats, target.profile, &target, identity, &error);
            if (!stage.translated) {
                result._diagnostics.emplace_back(SpirvRasterDiagnostic{role, "normalize", std::move(error)});
                return false;
            }
            stage.module = stage.translated.get();
        }
        stage.data.info = raster::analyze_stage(plan, role, *stage.module);
        if (!stage.data.info.diagnostic.empty()) {
            result._diagnostics.emplace_back(SpirvRasterDiagnostic{role, "raster", std::move(stage.data.info.diagnostic)});
            return false;
        }
        auto &info = stage.data.info;
        if (info.discard && info.has_quad_operations && !target.shader_demote_to_helper_invocation) {
            auto required = raster_feature::kShaderDemoteToHelperInvocation;
            if (info.barycentrics) { required |= raster_feature::kFragmentShaderBarycentric; }
            if (info.primitive_id) { required |= raster_feature::kGeometryShader; }
            result._diagnostics.emplace_back(SpirvRasterDiagnostic{
                role, "target", describe_missing_features(required & ~target.enabled_raster_mask())});
            return false;
        }
        stage.compiler._raster = &stage.data;
        stage.compiler._prepare_stage(ast, stage.module, option, target, stage.result);
        return !failed(stage);
    };
    if (!prepare(vs, raster::Stage::vertex) || !prepare(ps, raster::Stage::fragment)) { return result; }
    if (auto status = plan_arguments(plan, vs.data, ps.data); status != ArgumentBlockLayoutStatus::SUCCESS) {
        result._diagnostics.emplace_back(SpirvRasterDiagnostic{
            raster::Stage::vertex, "layout",
            luisa::format("Invalid SPIR-V raster argument layout. {}", argument_block_layout_status_name(status))});
        return result;
    }

    // One portable constant UBO layout for both stages. Each stage retains
    // its own Constant pointers and only accesses the members it uses.
    auto &arrays = vs.compiler._ubo_array_constants;
    auto &pixel_arrays = ps.compiler._ubo_array_constants;
    if (arrays.empty()) {
        arrays = pixel_arrays;
    } else if (pixel_arrays.empty()) {
        pixel_arrays = arrays;
    } else {
        // Both input lists are sorted. Match exact duplicates in a linear
        // pass and use the stage-local pointer at the same member index.
        auto pixels = std::move(pixel_arrays);
        auto n = arrays.size();
        arrays.reserve(n + pixels.size());
        pixel_arrays.reserve(n + pixels.size());
        pixel_arrays.assign(arrays.begin(), arrays.end());
        size_t i = 0u;
        for (auto c : pixels) {
            auto order = 1;
            while (i < n && (order = _compare_ubo_constants(arrays[i], c)) < 0) { ++i; }
            if (order == 0) {
                pixel_arrays[i++] = c;
            } else {
                arrays.emplace_back(c);
                pixel_arrays.emplace_back(c);
            }
        }
    }
    for (auto stage : {&vs, &ps}) {
        stage->bindings = stage->compiler._plan_bindings(
            plan.function(stage->data.info.stage), stage->result.argument_usages, stage->data.info.entry);
        if (failed(*stage)) { return result; }
        stage->data.writes = stage->bindings.may_alias_writes || stage->compiler._requires_printing;
    }

    // Number descriptors once, before the builder decorates either module.
    // Positions in the per-stage property vector stay local so every resource
    // (including multi-descriptor textures and accels) retains its exact role.
    // Publish the combined ABI only after both stages have built successfully.
    SpirvResult abi;
    auto &props = abi.properties;
    auto &v = vs.compiler;
    auto &p = ps.compiler;
    auto prefix = 1u + v._has_argument_buffer + v._has_constant_ubo;
    if (v._has_constant_ubo != p._has_constant_ubo || v._constant_ubo_data != p._constant_ubo_data) {
        result._diagnostics.emplace_back(SpirvRasterDiagnostic{
            raster::Stage::fragment, "layout", "Mismatched SPIR-V raster constant layout."});
        return result;
    }
    for (auto i = 0u; i < prefix; ++i) { props.emplace_back(v._properties[i]); }
    abi.useBufferBindless = v._use_buffer_bindless || p._use_buffer_bindless;
    abi.useTex2DBindless = v._use_tex2d_bindless || p._use_tex2d_bindless;
    abi.useTex3DBindless = v._use_tex3d_bindless || p._use_tex3d_bindless;
    auto set = 2u;
    auto vi = prefix;
    auto pi = prefix;
    auto heap = [&](bool vertex, bool fragment) {
        if (!vertex && !fragment) { return; }
        if (vertex) { v._properties[vi].space_index = set; }
        if (fragment) { p._properties[pi].space_index = set; }
        props.emplace_back(vertex ? v._properties[vi] : p._properties[pi]);
        vi += vertex;
        pi += fragment;
        ++set;
    };
    heap(v._use_buffer_bindless, p._use_buffer_bindless);
    heap(v._use_tex2d_bindless, p._use_tex2d_bindless);
    heap(v._use_tex3d_bindless, p._use_tex3d_bindless);
    auto binding = prefix - 1u;
    for (auto root : plan.roots) {
        auto &stage = root.stage == raster::Stage::vertex ? vs : ps;
        auto range = stage.data.resources[root.index];
        abi.argument_usages.emplace_back(stage.result.argument_usages[root.index]);
        abi.argument_roles.emplace_back(stage.result.argument_roles[root.index]);
        for (auto i = range.begin; i < range.end; ++i) {
            auto &property = stage.compiler._properties[i];
            property.register_index = binding++;
            props.emplace_back(property);
        }
    }
    if (v._requires_printing || p._requires_printing) {
        for (auto compiler : {&v, &p}) {
            if (compiler->_requires_printing) {
                auto &local = compiler->_properties;
                local[local.size() - 2u].register_index = binding;
                local.back().register_index = binding + 1u;
            }
        }
        for (auto i = 0u; i < 2u; ++i) {
            props.emplace_back(Property{ShaderVariableType::RWStructuredBuffer, 0u, binding + i, 1u});
        }
    }
    auto build = [&](Stage &stage) {
        stage.compiler._emit_bindings(stage.bindings);
        if (failed(stage)) { return false; }
        stage.compiler._build_stage(plan.function(stage.data.info.stage), stage.module, option, stage.result, false);
        if (auto &report = stage.result.cost_report; report) {
            for (auto &item : report->stages) stage.xir_stats.stages.emplace_back(std::move(item));
            report->stages = std::move(stage.xir_stats.stages);
            report->pass_trace = std::move(stage.xir_stats.pass_trace);
        }
        if (failed(stage)) { return false; }
        if (auto missing = stage.data.required_features & ~target.enabled_raster_mask()) {
            result._diagnostics.emplace_back(SpirvRasterDiagnostic{
                stage.data.info.stage, "target", describe_missing_features(missing)});
            return false;
        }
        return true;
    };
    if (!build(vs)) { return result; }
    ps.data.printer_offset = static_cast<uint32_t>(vs.result.printers.size());
    if (!build(ps)) { return result; }
    if (vs.result.cost_report && ps.result.cost_report) {
        static_cast<void>(lc::cost::write_raster_stats_report_to_file(*vs.result.cost_report, *ps.result.cost_report, option.stats_file_path));
    }
    abi.push_constant_size = vs.result.push_constant_size;
    result._fragment.push_constant_size = ps.result.push_constant_size;
    abi.cost_report = std::move(vs.result.cost_report);
    result._fragment.cost_report = std::move(ps.result.cost_report);
    abi.printers = std::move(vs.result.printers);
    for (auto &printer : ps.result.printers) { abi.printers.emplace_back(std::move(printer)); }
    abi.constant_ubo_data = std::move(vs.result.constant_ubo_data);
      abi.spv_bin = std::move(vs.result.spv_bin);
      abi.required_target_features = vs.result.required_target_features | ps.result.required_target_features;
      abi.required_target_features2 = vs.result.required_target_features2 | ps.result.required_target_features2;
      result._vertex = std::move(abi);
      result._fragment.spv_bin = std::move(ps.result.spv_bin);
      result._fragment.required_target_features = ps.result.required_target_features;
      result._fragment.required_target_features2 = ps.result.required_target_features2;
    for (auto &property : ps.result.properties) {
        if (property.space_index != 0u) continue;
        switch (property.type) {
            case ShaderVariableType::StructuredBuffer:
            case ShaderVariableType::RWStructuredBuffer:
            case ShaderVariableType::SPIRVAccelInstance:
            case ShaderVariableType::SPIRVAccelInstanceRW:
            case ShaderVariableType::SPIRVBindlessBufferMetadata:
            case ShaderVariableType::SPIRVIndirectDispatch:
            case ShaderVariableType::UAVTextureHeap:
                result._fragment_storage_resources += property.array_size;
                break;
            default: break;
        }
    }
    result._depth = ps.data.info.depth;
    result._required_features = vs.data.required_features | ps.data.required_features;
    return result;
}

}// namespace lc::spirv
