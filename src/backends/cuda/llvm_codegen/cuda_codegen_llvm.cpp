//
// Created by mike on 9/17/25.
//

#include <luisa/core/clock.h>
#include "cuda_codegen_llvm_impl.h"
#include "cuda_codegen_llvm.h"

namespace luisa::compute::cuda {

CUDACodegenLLVMResult luisa_compute_cuda_codegen_llvm(const xir::Module &xir_module, const CUDACodegenLLVMConfig &config) noexcept {
    Clock clk;
    CUDACodegenLLVMImpl impl{config};
    auto code = impl.generate(xir_module);
    auto optix_ir = config.output_format == CUDACodegenLLVMConfig::OutputFormat::OPTIX_IR;
    LUISA_INFO_WITH_LOCATION("Generated {} with CUDA LLVM CodeGen in {} ms.", optix_ir ? "OptiX IR" : "PTX", clk.toc());
    static auto dump_ptx = [] {
        using namespace std::string_view_literals;
        auto env = getenv("LUISA_DUMP_PTX");
        return env != nullptr && env == "1"sv;
    }();
    if (dump_ptx && !optix_ir) {
        LUISA_INFO("Generated PTX:\n{}", code);
    }
    CUDACodegenLLVMResult result{
        .code = std::move(code),
        .ray_query_payload_count = impl.ray_query_payload_count(),
        .ray_query_payload_rw_mask = impl.ray_query_payload_rw_mask(),
        .requires_procedural_ray_query = impl.requires_procedural_ray_query(),
        .llvm_pre_opt_cost = impl.llvm_pre_opt_cost(),
        .llvm_post_opt_cost = impl.llvm_post_opt_cost(),
        .huge_ir_throttled = impl.huge_ir_throttled()};
    return result;
}

}// namespace luisa::compute::cuda
