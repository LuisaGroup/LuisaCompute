#pragma once

#include <cstdint>

namespace luisa::compute::xir {

// Plain POD target-capability/policy knobs used by local XIR transformation
// profitability heuristics. This is intentionally independent from the
// observational shader cost model (`include/luisa/xir/passes/cost_model.h`):
// optimization decisions must never consume cost-model metrics.
struct TargetTransformPolicy {
    bool prefer_packed_fp16_alu{true};
    bool prefer_vector_fp32_alu{false};
    bool prefer_vector_memory_ops{true};
    uint32_t max_vector_width_bits{128u};
    uint32_t max_vector_lanes{4u};
    uint32_t extract_insert_penalty{1u};
    uint32_t max_live_reg_increase_32b{4u};

    [[nodiscard]] static constexpr TargetTransformPolicy gpu_default() noexcept { return {}; }
    [[nodiscard]] static constexpr TargetTransformPolicy cpu_simd() noexcept {
        return TargetTransformPolicy{
            .prefer_packed_fp16_alu = true,
            .prefer_vector_fp32_alu = true,
            .prefer_vector_memory_ops = true,
            .max_vector_width_bits = 128u,
            .max_vector_lanes = 4u,
            .extract_insert_penalty = 1u,
            .max_live_reg_increase_32b = 8u,
        };
    }
};

}// namespace luisa::compute::xir
