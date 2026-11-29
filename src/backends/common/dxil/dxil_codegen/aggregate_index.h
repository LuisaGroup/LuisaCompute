#pragma once

#include <cstdint>

#include <luisa/ast/type.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/value.h>

#include "type.h"

// Validated aggregate index walk (`aggregate_index.*`, plans 03 §5.2/§6).
//
// One `GEP` (or one `EXTRACT`/`INSERT` index path) is planned as a whole before
// any DXIL is emitted: every step is checked against the aggregate level it
// indexes, structure members must be constant and in bounds, and every
// array/matrix/vector index keeps its legal integer value (constant or dynamic).
// The plan carries the exact byte stride of each level, so the emitter can fold
// the constant part of the address and scale the dynamic part without
// re-deriving any layout rule.
namespace lc::dxil {

namespace xir = luisa::compute::xir;

struct DxilAggregateStepKind {
    enum Value : uint8_t {
        StructMember,
        ArrayElement,
        MatrixColumn,
        VectorLane,
    };
};

struct DxilAggregateStep {
    DxilAggregateStepKind::Value kind{DxilAggregateStepKind::StructMember};
    // Aggregate type at this level.
    const luisa::compute::Type *level{nullptr};
    // Element type reached by the step.
    const luisa::compute::Type *element{nullptr};
    // Byte distance between successive elements of this level.
    uint32_t stride{0u};
    // Byte offset of the selected element for a constant step.
    uint32_t constant_offset{0u};
    // Alignment of one element (the addressing alignment proof).
    uint32_t element_alignment{1u};
    // Constant index, or the dynamic index operand.
    bool dynamic{false};
    uint32_t index{0u};
    const xir::Value *index_value{nullptr};
};

struct DxilAggregateWalk {
    const luisa::compute::Type *pointee{nullptr};
    luisa::vector<DxilAggregateStep> steps;
    // Byte offset contributed by the constant steps.
    uint32_t constant_byte_offset{0u};
    // False as soon as one step is dynamic.
    bool all_constant{true};
};

// Reads a non-negative integer constant index. Returns false for a dynamic value
// (and for a negative or out-of-range constant, which is reported by the walk).
[[nodiscard]] bool dxil_constant_index(const xir::Value *value, uint32_t &index) noexcept;

// Plans the complete walk from `base_type` through `indices`. `result_type`, when
// given, must equal the type reached by the walk (the XIR `GEP`/`EXTRACT` result
// type is part of the contract, so a mismatch is an error rather than a fixup).
[[nodiscard]] bool plan_aggregate_index(const luisa::compute::Type *base_type,
                                        luisa::span<const xir::Value *const> indices,
                                        const luisa::compute::Type *result_type,
                                        DxilLayoutKind kind,
                                        DxilAggregateWalk &walk,
                                        luisa::string &diagnostic) noexcept;

}// namespace lc::dxil