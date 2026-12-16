#pragma once

#include <cstdint>

#include <luisa/ast/type.h>
#include <luisa/core/dll_export.h>
#include <luisa/xir/op.h>
#include <luisa/xir/passes/target_transform_info.h>

namespace luisa::compute::xir::detail {

// Deterministic, lightweight transform-profitability estimator private to
// `src/xir/passes/`. It is deliberately independent from the observational
// per-module shader cost model (`cost_model.h`): passes consult these local
// per-instruction costs to decide whether a rewrite is profitable, while
// `analyze_xir_module_cost` remains read-only reporting.
class LUISA_XIR_API TransformCostEstimator {

private:
    TargetTransformPolicy _policy{};

public:
    explicit constexpr TransformCostEstimator(
        TargetTransformPolicy policy = TargetTransformPolicy::gpu_default()) noexcept
        : _policy{policy} {}

    [[nodiscard]] constexpr const TargetTransformPolicy &policy() const noexcept {
        return _policy;
    }

    // Scalar ALU cost in integer units: basic ALU 1, multiply/FMA/rotate 2,
    // divide/modulo/transcendental/SFU 4. A vector argument is normalized to
    // its element type.
    [[nodiscard]] uint32_t scalar_op_cost(ArithmeticOp op,
                                          const Type *scalar_type) const noexcept;

    // Vector ALU cost for `lanes` element-wise operations:
    // - packed 16-bit (fp16/i16/u16) with `prefer_packed_fp16_alu`: 2 lanes
    //   cost one scalar op (dual-issue packed ALU), 4 lanes cost two scalar ops;
    // - with `prefer_vector_fp32_alu` (CPU SIMD): a vector op costs about
    //   1.5x a scalar op;
    // - otherwise (SIMT GPU scalarization): `lanes * scalar_op_cost`.
    [[nodiscard]] uint32_t vector_op_cost(ArithmeticOp op,
                                          const Type *element_type,
                                          uint32_t lanes) const noexcept;

    // Memory access cost in integer units. Scalar access costs 4; a contiguous
    // vector access up to `max_vector_width_bits` costs 5 (2/3-lane) or 6
    // (4-lane), strictly cheaper than `lanes * scalar_memory_cost`.
    [[nodiscard]] uint32_t scalar_memory_cost(const Type *scalar_type) const noexcept;
    [[nodiscard]] uint32_t vector_memory_cost(const Type *element_type,
                                              uint32_t lanes) const noexcept;

    [[nodiscard]] uint32_t extract_cost(uint32_t count = 1u) const noexcept;
    [[nodiscard]] uint32_t insert_cost(uint32_t count = 1u) const noexcept;
    [[nodiscard]] uint32_t shuffle_cost(uint32_t lanes) const noexcept;
    [[nodiscard]] uint32_t gather_cost(uint32_t non_contiguous_lanes) const noexcept;

    // Horizontal reduction cost (`REDUCE_SUM`/`REDUCE_PRODUCT`/`REDUCE_MIN`/
    // `REDUCE_MAX`, or the matching associative binary op), compared by callers
    // against the scalar tree cost `(lanes - 1) * scalar_op_cost(...)`.
    [[nodiscard]] uint32_t reduction_cost(ArithmeticOp reduce_op,
                                          const Type *element_type,
                                          uint32_t lanes) const noexcept;

    // Estimated number of 32-bit registers occupied by a value (ceil(bytes/4),
    // at least 1 for scalar/bool values).
    [[nodiscard]] uint32_t register_slots_32b(const Type *type) const noexcept;

    // Checks policy limits and XIR `Type::vector` validity (lanes in [2, 4],
    // element scalar, vector width within `max_vector_width_bits`).
    [[nodiscard]] bool is_legal_vector_type(const Type *element_type,
                                            uint32_t lanes) const noexcept;
};

}// namespace luisa::compute::xir::detail

namespace luisa::compute::xir {
using detail::TransformCostEstimator;
}// namespace luisa::compute::xir
