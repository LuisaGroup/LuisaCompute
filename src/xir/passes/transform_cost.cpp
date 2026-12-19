#include "transform_cost.h"

#include <luisa/ast/type.h>
#include <luisa/ast/type_registry.h>

namespace luisa::compute::xir::detail {

namespace {

constexpr uint32_t kScalarMemoryCost = 4u;

[[nodiscard]] const Type *normalize_element_type(const Type *type) noexcept {
    if (type != nullptr && type->is_vector()) {
        return type->element();
    }
    return type;
}

[[nodiscard]] bool is_packed_16bit_element(const Type *element) noexcept {
    if (element == nullptr) { return false; }
    return element->is_float16() ||
           element->is_int16() ||
           element->is_uint16();
}

[[nodiscard]] uint32_t element_bit_width(const Type *element) noexcept {
    element = normalize_element_type(element);
    if (element == nullptr || !element->is_scalar()) { return 0u; }
    return static_cast<uint32_t>(element->size() * 8u);
}

[[nodiscard]] uint32_t classify_scalar_op_cost(ArithmeticOp op) noexcept {
    switch (op) {
        // Multiply/FMA/rotate family: ~2 cycles.
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::FMA:
        case ArithmeticOp::BINARY_ROTATE_LEFT:
        case ArithmeticOp::BINARY_ROTATE_RIGHT:
            return 2u;

        // Divide/modulo and transcendental/SFU family: ~4 cycles.
        case ArithmeticOp::BINARY_DIV:
        case ArithmeticOp::BINARY_MOD:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::EXP:
        case ArithmeticOp::EXP2:
        case ArithmeticOp::EXP10:
        case ArithmeticOp::LOG:
        case ArithmeticOp::LOG2:
        case ArithmeticOp::LOG10:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::LDEXP:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::SIN:
        case ArithmeticOp::COS:
        case ArithmeticOp::TAN:
        case ArithmeticOp::ASIN:
        case ArithmeticOp::ACOS:
        case ArithmeticOp::ATAN:
        case ArithmeticOp::SINH:
        case ArithmeticOp::COSH:
        case ArithmeticOp::TANH:
        case ArithmeticOp::ASINH:
        case ArithmeticOp::ACOSH:
        case ArithmeticOp::ATANH:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::SINCOS_2PI:
        case ArithmeticOp::EXPM1:
            return 4u;

        default:
            return 1u;
    }
}

[[nodiscard]] ArithmeticOp reduction_base_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::REDUCE_SUM: return ArithmeticOp::BINARY_ADD;
        case ArithmeticOp::REDUCE_PRODUCT: return ArithmeticOp::BINARY_MUL;
        case ArithmeticOp::REDUCE_MIN: return ArithmeticOp::MIN;
        case ArithmeticOp::REDUCE_MAX: return ArithmeticOp::MAX;
        default: return op;
    }
}

}// namespace

uint32_t TransformCostEstimator::scalar_op_cost(
    ArithmeticOp op, const Type *scalar_type) const noexcept {
    static_cast<void>(scalar_type);
    return classify_scalar_op_cost(op);
}

uint32_t TransformCostEstimator::vector_op_cost(
    ArithmeticOp op, const Type *element_type, uint32_t lanes) const noexcept {
    if (lanes == 0u) { return 0u; }
    element_type = normalize_element_type(element_type);
    auto base = scalar_op_cost(op, element_type);
    if (lanes == 1u) { return base; }
    if (_policy.prefer_packed_fp16_alu && is_packed_16bit_element(element_type)) {
        // Packed 16-bit lanes dual-issue: 2 lanes ≈ 1 scalar op, 4 lanes ≈ 2.
        return ((lanes + 1u) / 2u) * base;
    }
    if (_policy.prefer_vector_fp32_alu) {
        // CPU SIMD: one vector instruction handles all lanes at ~1.5x the
        // throughput cost of a scalar instruction.
        return base + base / 2u;
    }
    // SIMT GPU: vector ALU is scalarized lane by lane by downstream codegen.
    return lanes * base;
}

uint32_t TransformCostEstimator::scalar_memory_cost(
    const Type *scalar_type) const noexcept {
    static_cast<void>(scalar_type);
    return kScalarMemoryCost;
}

uint32_t TransformCostEstimator::vector_memory_cost(
    const Type *element_type, uint32_t lanes) const noexcept {
    if (lanes == 0u) { return 0u; }
    if (lanes == 1u) { return scalar_memory_cost(element_type); }
    if (!_policy.prefer_vector_memory_ops) {
        return lanes * scalar_memory_cost(element_type);
    }
    auto bits = static_cast<uint64_t>(element_bit_width(element_type)) * lanes;
    if (bits == 0u || bits > _policy.max_vector_width_bits) {
        return lanes * scalar_memory_cost(element_type);
    }
    // 2-lane -> 5, 3-lane -> 5, 4-lane -> 6, all below lanes * 4.
    return scalar_memory_cost(element_type) + lanes / 2u;
}

uint32_t TransformCostEstimator::extract_cost(uint32_t count) const noexcept {
    return count * _policy.extract_insert_penalty;
}

uint32_t TransformCostEstimator::insert_cost(uint32_t count) const noexcept {
    return count * _policy.extract_insert_penalty;
}

uint32_t TransformCostEstimator::shuffle_cost(uint32_t lanes) const noexcept {
    return (lanes + 1u) / 2u;
}

uint32_t TransformCostEstimator::gather_cost(
    uint32_t non_contiguous_lanes) const noexcept {
    return non_contiguous_lanes *
           (kScalarMemoryCost + _policy.extract_insert_penalty);
}

uint32_t TransformCostEstimator::reduction_cost(
    ArithmeticOp reduce_op, const Type *element_type, uint32_t lanes) const noexcept {
    if (lanes <= 1u) { return 0u; }
    auto base = scalar_op_cost(reduction_base_op(reduce_op), element_type);
    // Native horizontal reduction is cheap: one tree step plus a single
    // cross-lane combine for 3/4-lane vectors.
    return base + (lanes > 2u ? 1u : 0u);
}

uint32_t TransformCostEstimator::register_slots_32b(
    const Type *type) const noexcept {
    if (type == nullptr) { return 0u; }
    if (type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() || type->is_cooperative_matrix_ref()) {
        return 1u;
    }
    if (type->is_bool()) { return 1u; }
    uint64_t bytes = 0u;
    if (type->is_vector()) {
        auto *element = type->element();
        if (element == nullptr || !element->is_scalar()) { return 1u; }
        bytes = static_cast<uint64_t>(element->size()) * type->dimension();
    } else {
        bytes = type->size();
    }
    auto slots = (bytes + 3u) / 4u;
    if (slots == 0u) {
        return type->is_scalar() ? 1u : 0u;
    }
    return static_cast<uint32_t>(slots);
}

bool TransformCostEstimator::is_legal_vector_type(
    const Type *element_type, uint32_t lanes) const noexcept {
    if (element_type == nullptr || !element_type->is_scalar()) {
        return false;
    }
    if (lanes < 2u || lanes > 4u ||
        lanes > _policy.max_vector_lanes) {
        return false;
    }
    auto bits = static_cast<uint64_t>(element_type->size()) * 8u * lanes;
    if (bits == 0u || bits > _policy.max_vector_width_bits) {
        return false;
    }
    return Type::vector(element_type, lanes) != nullptr;
}

}// namespace luisa::compute::xir::detail
