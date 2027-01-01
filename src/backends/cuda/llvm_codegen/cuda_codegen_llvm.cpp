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
    const auto elapsed_ms = clk.toc();
    LUISA_INFO_WITH_LOCATION("Generated {} with CUDA LLVM CodeGen in {} ms.", optix_ir ? "OptiX IR" : "PTX", elapsed_ms);
    if (!optix_ir && config.log_ptx_stats) {
        size_t ptx_funcs = 0u;
        size_t ptx_calls = 0u;
        size_t pos = 0u;
        while (pos < code.size()) {
            auto nl = code.find('\n', pos);
            if (nl == luisa::string::npos) { nl = code.size(); }
            luisa::string_view line{code.data() + pos, nl - pos};
            if (line.starts_with(".func")) { ++ptx_funcs; }
            if (line.find("call.uni") != luisa::string_view::npos ||
                line.find("\tcall ") != luisa::string_view::npos) { ++ptx_calls; }
            pos = nl + 1u;
        }
        const char *mode_name = "legacy";
        switch (config.noinline_policy) {
            case CUDACodegenLLVMConfig::NoInlinePolicy::LEGACY: mode_name = "legacy"; break;
            case CUDACodegenLLVMConfig::NoInlinePolicy::KEEP: mode_name = "keep"; break;
            case CUDACodegenLLVMConfig::NoInlinePolicy::STRIP_BEFORE_PTX: mode_name = "strip_before_ptx"; break;
            case CUDACodegenLLVMConfig::NoInlinePolicy::POST_OPT_INLINE: mode_name = "post_opt_inline"; break;
        }
        LUISA_INFO("CUDA LLVM PTX stats [mode={} thresh={} rt={} rq={}]: ptx_bytes={} ptx_funcs={} ptx_calls={} codegen_ms={:.3f} ({}).",
                   mode_name, config.post_opt_inline_threshold,
                   config.requires_ray_tracing, config.requires_ray_query,
                   code.size(), ptx_funcs, ptx_calls, elapsed_ms, config.source_file);
    }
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
