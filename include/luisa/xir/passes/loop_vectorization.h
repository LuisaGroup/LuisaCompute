#pragma once

#include <luisa/core/dll_export.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/target_transform_info.h>

namespace luisa::compute::xir {

class PassReport;

struct LoopVectorizationOptions {
    TargetTransformPolicy target_policy{};
    // GPU-safe mode: only vectorize loops whose element width supports packed
    // 16-bit (fp16/i16/u16) ALU. Scalar gather/scatter float loops are rejected
    // because they inflate GPU register pressure without producing packed ALU.
    bool packed_fp16_only{false};
    bool enable_symbolic_trip_count{true};
    bool enable_fast_math{false};
    uint32_t max_vector_factor{4u};
};

struct LoopVectorizationInfo {
    size_t vectorized_loop_count{0u};
    size_t created_vector_inst_count{0u};
    size_t structured_cfg_error_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return vectorized_loop_count != 0u ||
               created_vector_inst_count != 0u;
    }
    [[nodiscard]] bool succeeded() const noexcept { return structured_cfg_error_count == 0u; }
};

// Unstructured-CFG-only: structured functions are rejected without mutation.
// Plain-CFG counted loops (constant or SCEV-proven symbolic trip count, unit
// stride, single-block elementwise body) are packed into vector ALU form with
// scalar gather/scatter; trip-count remainders are peeled as scalar epilogues
// (constant) or a scalar epilogue loop (symbolic), and a single scalar
// reduction accumulator (add/mul/min/max) is supported via horizontal folding
// of the packed lanes. Floating-point reductions require `enable_fast_math`.
//
// The two-argument `options` overloads use the supplied target policy and
// eligibility gates. The legacy entry points below preserve the historical
// CPU-directed defaults (full-width float/int vectorization, strict math).
[[nodiscard]] LUISA_XIR_API LoopVectorizationInfo
loop_vectorization_pass_run_on_function(Function *function) noexcept;

[[nodiscard]] LUISA_XIR_API LoopVectorizationInfo
loop_vectorization_pass_run_on_function(
    Function *function, LoopVectorizationOptions options) noexcept;

[[nodiscard]] LUISA_XIR_API LoopVectorizationInfo
loop_vectorization_pass_run_on_module(
    Module *module, PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API LoopVectorizationInfo
loop_vectorization_pass_run_on_module(
    Module *module, LoopVectorizationOptions options,
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
