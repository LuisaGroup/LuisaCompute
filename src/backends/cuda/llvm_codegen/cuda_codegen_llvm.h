//
// Created by mike on 9/17/25.
//

#pragma once

#include "cuda_codegen_llvm_config.h"
#include <luisa/core/stl/optional.h>
#include "../../common/shader_cost/shader_cost_types.h"

namespace luisa::compute::xir {
class Module;
}// namespace luisa::compute::xir

namespace luisa::compute::cuda {

struct CUDACodegenLLVMResult {
    luisa::string code;
    uint32_t ray_query_payload_count{2u};
    uint32_t ray_query_payload_rw_mask{0u};
    bool requires_procedural_ray_query{false};
    luisa::optional<lc::cost::StageCostReport> llvm_pre_opt_cost;
    luisa::optional<lc::cost::StageCostReport> llvm_post_opt_cost;
    bool huge_ir_throttled{false};
};

[[nodiscard]] CUDACodegenLLVMResult luisa_compute_cuda_codegen_llvm(
    const xir::Module &xir_module,
    const CUDACodegenLLVMConfig &config) noexcept;

}// namespace luisa::compute::cuda
