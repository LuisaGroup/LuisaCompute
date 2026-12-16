#pragma once

#include <luisa/core/stl/string.h>
#include "../../common/shader_cost/shader_cost_types.h"

namespace llvm {
class Module;
}

namespace luisa::compute::cuda {

struct CUDACodegenLLVMConfig;

// Read-only LLVM IR cost analysis used by the opt-in shader stats path.
// Never mutates the module; every LLVM analysis it runs is analysis-only.
[[nodiscard]] lc::cost::StageCostReport analyze_cuda_llvm_module_cost(
    llvm::Module &module,
    const CUDACodegenLLVMConfig &config,
    luisa::string_view stage_name) noexcept;

}// namespace luisa::compute::cuda
