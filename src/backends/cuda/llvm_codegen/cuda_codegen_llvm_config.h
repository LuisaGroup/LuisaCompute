//
// Created by mike on 9/19/25.
//

#pragma once

#include <cstdint>
#include <array>

#include <luisa/core/stl/string.h>
#include <luisa/ast/function.h>

namespace luisa::compute::cuda {

struct CUDACodegenLLVMConfig {

    enum struct OptLevel : uint8_t {
        LEVEL_NONE = 0,
        LEVEL_LESS = 1,
        LEVEL_DEFAULT = 2,
        LEVEL_AGGRESSIVE = 3,
    };

    enum struct OutputFormat : uint8_t {
        PTX,
        OPTIX_IR,
    };

    enum struct NoInlinePolicy : uint8_t {
        LEGACY = 0,
        KEEP,
        STRIP_BEFORE_PTX,
        POST_OPT_INLINE,
    };

    luisa::string source_file{};
    // Unique PTX entry point for a compute kernel (see cuda_kernel_entry.h).
    // Empty keeps the legacy `kernel_main` symbol for host tools that build a
    // config without a device.
    luisa::string kernel_entry_name{};
    luisa::span<const Function::Binding> bindings{};
    luisa::span<const uint32_t> texture_sampler_masks{};
    std::array<uint32_t, 3> block_size{};// {0, 0, 0} if dynamic, must be constant for now
    uint32_t cuda_arch{};
    // CUDA driver API version from cuDriverGetVersion (e.g. 13000 for 13.0).
    // Zero leaves compute PTX ISA selection at the architecture baseline.
    uint32_t cuda_driver_version{0u};
    // Optional NVPTX target feature string. Empty keeps the generic
    // `sm_<cuda_arch>` target; architecture-specific features such as
    // `+sm_100a` must be opted into explicitly.
    luisa::string target_features{};
    OptLevel opt_level{OptLevel::LEVEL_AGGRESSIVE};
    bool enable_fast_math{true};
    bool enable_debug_info{false};
    bool requires_ray_tracing{false};
    bool requires_ray_query{false};
    OutputFormat output_format{OutputFormat::PTX};
    bool collect_cost_metrics{false};
    NoInlinePolicy noinline_policy{NoInlinePolicy::LEGACY};
    int32_t post_opt_inline_threshold{40};
    bool log_ptx_stats{false};
};

}// namespace luisa::compute::cuda
