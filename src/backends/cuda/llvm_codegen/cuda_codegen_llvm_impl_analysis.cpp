//
// Created by mike on 11/14/25.
//

#include <luisa/xir/metadata/curve_basis.h>
#include "cuda_codegen_llvm_impl.h"

namespace luisa::compute::cuda {

void CUDACodegenLLVMImpl::_analyze_ray_tracing_usage(const xir::Module &module) noexcept {
    // Shader metadata reflects the original kernel, including dead traces.
    // Preserve its OptiX entry ABI after XIR optimization removes those traces.
    _rt_analysis.uses_ray_tracing = _config.requires_ray_tracing || _config.requires_ray_query;
    _rt_analysis.uses_ray_query = _config.requires_ray_query;
    _rt_analysis.ray_query_pipeline_count = 0u;
    _rt_analysis.functions_requiring_inline.clear();
    llvm::DenseSet<const xir::Function *> visited;
    for (auto f : module.function_list()) {
        // Count every RayQueryPipelineInst across defined functions matching generate()'s translation loop.
        if (auto def = f->definition()) {
            for (auto block : def->basic_blocks()) {
                for (auto inst : block->instructions()) {
                    if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::RAY_QUERY_PIPELINE) {
                        _rt_analysis.ray_query_pipeline_count++;
                        auto pipeline = static_cast<const xir::RayQueryPipelineInst *>(inst);
                        if (auto s = pipeline->on_surface_function()) {
                            _rt_analysis.functions_requiring_inline.insert(s);
                        }
                        if (auto p = pipeline->on_procedural_function()) {
                            _rt_analysis.functions_requiring_inline.insert(p);
                        }
                        _rt_analysis.functions_requiring_inline.insert(f);
                    } else if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ ||
                               inst->derived_instruction_tag() == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE ||
                               inst->derived_instruction_tag() == xir::DerivedInstructionTag::RAY_QUERY_LOOP ||
                               inst->derived_instruction_tag() == xir::DerivedInstructionTag::RAY_QUERY_DISPATCH) {
                        _rt_analysis.functions_requiring_inline.insert(f);
                    } else if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::RESOURCE_QUERY) {
                        switch (static_cast<const xir::ResourceQueryInst *>(inst)->op()) {
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY:
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY:
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR:
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
                                _rt_analysis.functions_requiring_inline.insert(f);
                                break;
                            default: break;
                        }
                    }
                }
            }
            for (auto arg : f->arguments()) {
                if (arg->type() != nullptr && arg->type()->is_custom() &&
                    arg->type()->description().find("RayQuery") != luisa::string_view::npos) {
                    _rt_analysis.functions_requiring_inline.insert(f);
                }
            }
        }
        // we only start from kernel functions so that unused functions are not analyzed
        if (f->isa<xir::KernelFunction>()) {
            _analyze_ray_tracing_in_function(f, visited);
        }
    }
    // Propagate bottom-up across the call graph: any callable invoking a
    // ray-tracing/ray-query callable must also be inlined into the OptiX entry.
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto f : module.function_list()) {
            if (!f->isa<xir::CallableFunction>() || _rt_analysis.functions_requiring_inline.contains(f)) {
                continue;
            }
            auto def = f->definition();
            if (def == nullptr) { continue; }
            for (auto block : def->basic_blocks()) {
                for (auto inst : block->instructions()) {
                    if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::CALL) {
                        auto callee = static_cast<const xir::CallInst *>(inst)->callee();
                        if (_rt_analysis.functions_requiring_inline.contains(callee)) {
                            _rt_analysis.functions_requiring_inline.insert(f);
                            changed = true;
                            break;
                        }
                    }
                }
                if (_rt_analysis.functions_requiring_inline.contains(f)) { break; }
            }
        }
    }
}

void CUDACodegenLLVMImpl::_analyze_ray_tracing_in_function(const xir::Function *f, llvm::DenseSet<const xir::Function *> &visited) noexcept {
    if (auto def = f->definition(); def != nullptr && visited.insert(f).second) {
        for (auto block : def->basic_blocks()) {
            for (auto inst : block->instructions()) {
                // propagate curve basis info
                if (auto curve_set = inst->find_metadata<xir::CurveBasisMD>()) {
                    _rt_analysis.curve_basis_set.propagate(curve_set->curve_basis_set());
                }
                // look for ray tracing related instructions
                switch (inst->derived_instruction_tag()) {
                    case xir::DerivedInstructionTag::RAY_QUERY_PIPELINE: {
                        auto pipeline = static_cast<const xir::RayQueryPipelineInst *>(inst);
                        _rt_analysis.uses_ray_tracing = true;
                        _rt_analysis.uses_ray_query = true;
                        if (auto surface = pipeline->on_surface_function()) {
                            _analyze_ray_tracing_in_function(surface, visited);
                        }
                        if (auto procedural = pipeline->on_procedural_function()) {
                            _analyze_ray_tracing_in_function(procedural, visited);
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::RESOURCE_QUERY: {
                        switch (static_cast<const xir::ResourceQueryInst *>(inst)->op()) {
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST: [[fallthrough]];
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY: {
                                _rt_analysis.uses_ray_tracing = true;
                                break;
                            }
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL: [[fallthrough]];
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY: {
                                _rt_analysis.uses_ray_tracing = true;
                                _rt_analysis.uses_ray_query = true;
                                break;
                            }
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR: [[fallthrough]];
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR: {
                                _rt_analysis.uses_ray_tracing = true;
                                _rt_analysis.uses_motion_blur = true;
                                break;
                            }
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR: [[fallthrough]];
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR: {
                                _rt_analysis.uses_ray_tracing = true;
                                _rt_analysis.uses_ray_query = true;
                                _rt_analysis.uses_motion_blur = true;
                                break;
                            }
                            default: break;
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::CALL: {
                        auto call = static_cast<const xir::CallInst *>(inst);
                        _analyze_ray_tracing_in_function(call->callee(), visited);
                        break;
                    }
                    default: break;
                }
            }
        }
    }
}

}// namespace luisa::compute::cuda
