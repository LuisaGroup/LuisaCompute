#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/instructions/assume.h>

#include "helpers.h"
#include "inst_combine_internal.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace luisa::compute::xir::inst_combine_detail {

namespace inst_combine_arith_detail {

[[nodiscard]] bool is_commutative_arithmetic_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_int_constant_one(const Value *value) noexcept {
    uint64_t bits = 0u;
    return decode_uniform_int_constant(value, bits) && bits == 1u;
}

[[nodiscard]] uint64_t load_int_lane_bits(const std::byte *lane, uint32_t width) noexcept {
    switch (width) {
        case 8u: {
            uint8_t value{};
            std::memcpy(&value, lane, sizeof(value));
            return value;
        }
        case 16u: {
            uint16_t value{};
            std::memcpy(&value, lane, sizeof(value));
            return value;
        }
        case 32u: {
            uint32_t value{};
            std::memcpy(&value, lane, sizeof(value));
            return value;
        }
        case 64u: {
            uint64_t value{};
            std::memcpy(&value, lane, sizeof(value));
            return value;
        }
        default: return 0u;
    }
}

[[nodiscard]] bool is_int_constant_nonzero_all_lanes(const Value *value) noexcept {
    if (value == nullptr || !value->isa<Constant>() || value->type() == nullptr ||
        !is_int_arith_type(value->type())) {
        return false;
    }
    auto *type = value->type();
    auto *element = element_type_of(type);
    auto width = int_element_bits(type);
    auto mask = int_width_mask(width);
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(value)->data());
    for (uint32_t i = 0u; i < lanes; ++i) {
        if ((load_int_lane_bits(bytes + i * stride, width) & mask) == 0u) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool try_canonicalize_commutative(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    if (!is_commutative_arithmetic_op(op) || inst->operand_count() != 2u) {
        return false;
    }
    auto *type = inst->type();
    if (type == nullptr) { return false; }
    if (type->is_float_or_float_vector()) {
        auto result_is_bool = op == ArithmeticOp::BINARY_EQUAL ||
                              op == ArithmeticOp::BINARY_NOT_EQUAL;
        if (!result_is_bool && !ctx.options.enable_fast_math) {
            return false;
        }
    }
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    if (lhs == nullptr || rhs == nullptr || lhs == rhs) { return false; }
    auto lhs_is_constant = lhs->isa<Constant>();
    auto rhs_is_constant = rhs->isa<Constant>();
    bool should_swap = false;
    if (lhs_is_constant && !rhs_is_constant) {
        should_swap = true;
    } else if (!lhs_is_constant && !rhs_is_constant) {
        should_swap = ctx.value_order(lhs) > ctx.value_order(rhs);
    }
    if (should_swap) {
        inst->set_operand(0, rhs);
        inst->set_operand(1, lhs);
        ctx.note_in_place(inst, CombineKind::COMBINED);
        return true;
    }
    return false;
}

[[nodiscard]] bool try_associative_constant_fold(
    Context &ctx, ArithmeticInst *inst,
    ArithmeticOp op, bool allow_float) noexcept {
    auto *type = inst->type();
    if (inst->operand_count() != 2u) { return false; }
    auto allow = is_int_arith_type(type) || is_bool_arith_type(type) ||
                 (allow_float && ctx.options.enable_fast_math && is_float_arith_type(type));
    if (!allow) { return false; }
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    if (lhs == nullptr || rhs == nullptr || !rhs->isa<Constant>()) {
        return false;
    }
    if (!lhs->isa<ArithmeticInst>()) { return false; }
    auto *inner = static_cast<ArithmeticInst *>(lhs);
    if (!inner->is_linked() || inner->op() != op || inner->operand_count() != 2u) {
        return false;
    }
    Value *inner_other = nullptr;
    Value *inner_constant = nullptr;
    if (inner->operand(1)->isa<Constant>()) {
        inner_constant = inner->operand(1);
        inner_other = inner->operand(0);
    } else if (inner->operand(0)->isa<Constant>()) {
        inner_constant = inner->operand(0);
        inner_other = inner->operand(1);
    }
    if (inner_constant == nullptr || inner_other == nullptr ||
        inner_constant->type() != type || inner_other->isa<Constant>()) {
        return false;
    }
    if (inner_other == lhs) { return false; }
    Constant *combined = nullptr;
    if (is_int_arith_type(type) || is_bool_arith_type(type)) {
        combined = combine_int_constants(
            ctx.module, op, inner_constant, rhs, type);
    } else {
        combined = combine_float_constants(
            ctx.module, op, inner_constant, rhs, type);
    }
    if (combined == nullptr) { return false; }
    if (inst->operand(0) == inner_other && inst->operand(1) == combined) {
        return false;
    }
    auto *old_lhs = lhs;
    inst->set_operand(0, inner_other);
    inst->set_operand(1, combined);
    ctx.notify_use_decreased(old_lhs);
    ctx.note_in_place(inst, CombineKind::COMBINED);
    return true;
}

[[nodiscard]] bool constant_zero_like(const Value *value) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *type = value->type();
    if (is_int_arith_type(type)) {
        return int_constant_all_zero(value);
    }
    if (is_float_arith_type(type)) {
        return is_float_constant_zero_any_sign(value);
    }
    return false;
}

[[nodiscard]] bool constant_zero_integer_like(const Value *value) noexcept {
    return value != nullptr && value->isa<Constant>() &&
           is_int_arith_type(value->type()) &&
           int_constant_all_zero(value);
}

[[nodiscard]] bool replace_with_bool_constant(
    Context &ctx, Instruction *inst, bool value) noexcept {
    auto *constant = create_uniform_bool_constant(ctx.module, inst->type(), value);
    if (constant == nullptr) { return false; }
    return ctx.collapse_to_value(inst, constant, CombineKind::CMP_SELECT);
}

[[nodiscard]] bool replace_with_zero_constant(
    Context &ctx, Instruction *inst, CombineKind kind) noexcept {
    auto *constant = ctx.module->create_constant_zero(inst->type());
    if (constant == nullptr) { return false; }
    return ctx.collapse_to_value(inst, constant, kind);
}

[[nodiscard]] ArithmeticOp invert_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS_EQUAL;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_EQUAL: return ArithmeticOp::BINARY_NOT_EQUAL;
        case ArithmeticOp::BINARY_NOT_EQUAL: return ArithmeticOp::BINARY_EQUAL;
        default: return op;
    }
}

[[nodiscard]] ArithmeticOp swap_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS_EQUAL;
        default: return op;
    }
}

[[nodiscard]] bool is_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL: return true;
        default: return false;
    }
}

[[nodiscard]] bool try_basic_identity(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    auto *type = inst->type();
    if (type == nullptr) { return false; }

    switch (op) {
        case ArithmeticOp::BINARY_ADD: {
            if (inst->operand_count() != 2u) { break; }
            auto *lhs = inst->operand(0);
            auto *rhs = inst->operand(1);
            if (is_int_arith_type(type)) {
                if (int_constant_all_zero(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (int_constant_all_zero(lhs)) {
                    return ctx.collapse_to_value(inst, rhs, CombineKind::COMBINED);
                }
            }
            return try_associative_constant_fold(
                ctx, inst, ArithmeticOp::BINARY_ADD, true);
        }
        case ArithmeticOp::BINARY_SUB: {
            if (inst->operand_count() != 2u) { break; }
            auto *lhs = inst->operand(0);
            auto *rhs = inst->operand(1);
            if (lhs == rhs) {
                if (is_int_arith_type(type) ||
                    (ctx.options.enable_fast_math && is_float_arith_type(type))) {
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
                return false;
            }
            if (is_int_arith_type(type)) {
                if (int_constant_all_zero(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (rhs->isa<Constant>() && !lhs->isa<Constant>()) {
                    auto *negated = negate_int_constant(ctx.module, rhs);
                    if (negated != nullptr) {
                        inst->set_op(ArithmeticOp::BINARY_ADD);
                        inst->set_operand(1, negated);
                        ctx.note_in_place(inst, CombineKind::COMBINED);
                        return true;
                    }
                }
                // 0 - (0 - x) -> x
                if (int_constant_all_zero(lhs) && rhs->isa<ArithmeticInst>()) {
                    auto *inner = static_cast<ArithmeticInst *>(rhs);
                    if (inner->is_linked() && inner->op() == ArithmeticOp::BINARY_SUB &&
                        inner->operand_count() == 2u &&
                        int_constant_all_zero(inner->operand(0))) {
                        return ctx.collapse_to_value(
                            inst, inner->operand(1), CombineKind::COMBINED);
                    }
                }
            } else if (is_float_arith_type(type)) {
                if (is_float_constant_positive_zero(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (ctx.options.enable_fast_math) {
                    if (constant_zero_like(lhs) && rhs->isa<ArithmeticInst>()) {
                        auto *inner = static_cast<ArithmeticInst *>(rhs);
                        if (inner->is_linked() &&
                            inner->op() == ArithmeticOp::BINARY_SUB &&
                            inner->operand_count() == 2u &&
                            constant_zero_like(inner->operand(0))) {
                            return ctx.collapse_to_value(
                                inst, inner->operand(1), CombineKind::COMBINED);
                        }
                    }
                }
            }
            break;
        }
        case ArithmeticOp::BINARY_MUL: {
            if (inst->operand_count() != 2u) { break; }
            auto *lhs = inst->operand(0);
            auto *rhs = inst->operand(1);
            if (is_int_arith_type(type)) {
                if (is_int_constant_one(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (is_int_constant_one(lhs)) {
                    return ctx.collapse_to_value(inst, rhs, CombineKind::COMBINED);
                }
                if (int_constant_all_zero(rhs) || int_constant_all_zero(lhs)) {
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
            } else if (is_float_arith_type(type)) {
                if (is_float_constant_one(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (is_float_constant_one(lhs)) {
                    return ctx.collapse_to_value(inst, rhs, CombineKind::COMBINED);
                }
                if (ctx.options.enable_fast_math &&
                    (is_float_constant_zero_any_sign(rhs) ||
                     is_float_constant_zero_any_sign(lhs))) {
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
            }
            return try_associative_constant_fold(
                ctx, inst, ArithmeticOp::BINARY_MUL, true);
        }
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR: {
            if (inst->operand_count() != 2u) { break; }
            auto *lhs = inst->operand(0);
            auto *rhs = inst->operand(1);
            if (lhs == rhs) {
                if (op == ArithmeticOp::BINARY_BIT_XOR) {
                    if (is_bool_arith_type(type)) {
                        return replace_with_bool_constant(ctx, inst, false);
                    }
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
                return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
            }
            if (is_bool_arith_type(type)) {
                bool rhs_bool = false;
                bool lhs_bool = false;
                auto rhs_is_bool_const = decode_uniform_bool_constant(rhs, rhs_bool);
                auto lhs_is_bool_const = decode_uniform_bool_constant(lhs, lhs_bool);
                if (op == ArithmeticOp::BINARY_BIT_AND) {
                    if (rhs_is_bool_const) {
                        return ctx.collapse_to_value(
                            inst, rhs_bool ? lhs : rhs, CombineKind::COMBINED);
                    }
                    if (lhs_is_bool_const) {
                        return ctx.collapse_to_value(
                            inst, lhs_bool ? rhs : lhs, CombineKind::COMBINED);
                    }
                } else if (op == ArithmeticOp::BINARY_BIT_OR) {
                    if (rhs_is_bool_const) {
                        return ctx.collapse_to_value(
                            inst, rhs_bool ? rhs : lhs, CombineKind::COMBINED);
                    }
                    if (lhs_is_bool_const) {
                        return ctx.collapse_to_value(
                            inst, lhs_bool ? lhs : rhs, CombineKind::COMBINED);
                    }
                } else {
                    // XOR
                    Value *not_operand = nullptr;
                    if (rhs_is_bool_const) {
                        if (!rhs_bool) {
                            return ctx.collapse_to_value(
                                inst, lhs, CombineKind::COMBINED);
                        }
                        not_operand = lhs;
                    } else if (lhs_is_bool_const) {
                        if (!lhs_bool) {
                            return ctx.collapse_to_value(
                                inst, rhs, CombineKind::COMBINED);
                        }
                        not_operand = rhs;
                    }
                    if (not_operand != nullptr) {
                        ctx.builder.set_insertion_point(inst);
                        auto *not_inst = ctx.builder.call(
                            type, ArithmeticOp::UNARY_BIT_NOT, {not_operand});
                        return ctx.replace_with_new_inst(
                            inst, not_inst, CombineKind::COMBINED);
                    }
                }
                return try_associative_constant_fold(
                    ctx, inst, op, false);
            }
            if (!is_int_arith_type(type)) { break; }
            if (op == ArithmeticOp::BINARY_BIT_AND) {
                if (int_constant_all_zero(rhs) || int_constant_all_zero(lhs)) {
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
                if (int_constant_all_ones(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (int_constant_all_ones(lhs)) {
                    return ctx.collapse_to_value(inst, rhs, CombineKind::COMBINED);
                }
            } else if (op == ArithmeticOp::BINARY_BIT_OR) {
                if (int_constant_all_zero(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (int_constant_all_zero(lhs)) {
                    return ctx.collapse_to_value(inst, rhs, CombineKind::COMBINED);
                }
                if (int_constant_all_ones(rhs)) {
                    return ctx.collapse_to_value(inst, rhs, CombineKind::COMBINED);
                }
                if (int_constant_all_ones(lhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
            } else {
                // XOR
                if (int_constant_all_zero(rhs)) {
                    return ctx.collapse_to_value(inst, lhs, CombineKind::COMBINED);
                }
                if (int_constant_all_zero(lhs)) {
                    return ctx.collapse_to_value(inst, rhs, CombineKind::COMBINED);
                }
                Value *not_operand = nullptr;
                if (int_constant_all_ones(rhs)) {
                    not_operand = lhs;
                } else if (int_constant_all_ones(lhs)) {
                    not_operand = rhs;
                }
                if (not_operand != nullptr) {
                    ctx.builder.set_insertion_point(inst);
                    auto *not_inst = ctx.builder.call(
                        type, ArithmeticOp::UNARY_BIT_NOT, {not_operand});
                    return ctx.replace_with_new_inst(
                        inst, not_inst, CombineKind::COMBINED);
                }
            }
            return try_associative_constant_fold(ctx, inst, op, false);
        }
        case ArithmeticOp::BINARY_DIV: {
            if (inst->operand_count() != 2u) { break; }
            auto *lhs = inst->operand(0);
            auto *rhs = inst->operand(1);
            if (is_int_arith_type(type)) {
                if (is_int_constant_one(rhs)) {
                    return ctx.collapse_to_value(
                        inst, lhs, CombineKind::COMBINED);
                }
                if (int_constant_all_zero(lhs) &&
                    is_int_constant_nonzero_all_lanes(rhs)) {
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
            } else if (is_float_arith_type(type)) {
                if (is_float_constant_one(rhs)) {
                    return ctx.collapse_to_value(
                        inst, lhs, CombineKind::COMBINED);
                }
            }
            break;
        }
        case ArithmeticOp::BINARY_MOD: {
            if (inst->operand_count() != 2u) { break; }
            auto *lhs = inst->operand(0);
            auto *rhs = inst->operand(1);
            if (is_int_arith_type(type)) {
                if (is_int_constant_one(rhs)) {
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
                if (int_constant_all_zero(lhs) &&
                    is_int_constant_nonzero_all_lanes(rhs)) {
                    return replace_with_zero_constant(
                        ctx, inst, CombineKind::COMBINED);
                }
            }
            break;
        }
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT: {
            if (inst->operand_count() != 2u) { break; }
            if (!is_int_arith_type(type)) { break; }
            auto *rhs = inst->operand(1);
            if (int_constant_all_zero(rhs)) {
                return ctx.collapse_to_value(
                    inst, inst->operand(0), CombineKind::COMBINED);
            }
            break;
        }
        case ArithmeticOp::UNARY_MINUS: {
            if (inst->operand_count() != 1u) { break; }
            auto *operand = inst->operand(0);
            if (!operand->isa<ArithmeticInst>()) { break; }
            auto *inner = static_cast<ArithmeticInst *>(operand);
            if (!inner->is_linked()) { break; }
            if (inner->op() == ArithmeticOp::UNARY_MINUS &&
                inner->operand_count() == 1u) {
                if (is_int_arith_type(type) ||
                    is_float_arith_type(type)) {
                    return ctx.collapse_to_value(
                        inst, inner->operand(0), CombineKind::COMBINED);
                }
            }
            if (inner->op() == ArithmeticOp::BINARY_SUB &&
                inner->operand_count() == 2u) {
                auto allow = is_int_arith_type(type) ||
                             (ctx.options.enable_fast_math &&
                              is_float_arith_type(type));
                if (allow) {
                    ctx.builder.set_insertion_point(inst);
                    auto *reversed = ctx.builder.call(
                        type, ArithmeticOp::BINARY_SUB,
                        {inner->operand(1), inner->operand(0)});
                    return ctx.replace_with_new_inst(
                        inst, reversed, CombineKind::COMBINED);
                }
            }
            break;
        }
        case ArithmeticOp::UNARY_BIT_NOT: {
            if (inst->operand_count() != 1u) { break; }
            auto *operand = inst->operand(0);
            if (!operand->isa<ArithmeticInst>()) { break; }
            auto *inner = static_cast<ArithmeticInst *>(operand);
            if (!inner->is_linked()) { break; }
            if (inner->op() == ArithmeticOp::UNARY_BIT_NOT &&
                inner->operand_count() == 1u) {
                return ctx.collapse_to_value(
                    inst, inner->operand(0), CombineKind::COMBINED);
            }
            if (is_comparison_op(inner->op()) &&
                inner->operand_count() == 2u) {
                auto *cmp_type = inner->operand(0) == nullptr ?
                                     nullptr :
                                     inner->operand(0)->type();
                bool allow = false;
                if (inner->op() == ArithmeticOp::BINARY_EQUAL ||
                    inner->op() == ArithmeticOp::BINARY_NOT_EQUAL) {
                    allow = cmp_type != nullptr &&
                            (is_int_arith_type(cmp_type) ||
                             is_bool_arith_type(cmp_type) ||
                             is_float_arith_type(cmp_type) ||
                             cmp_type->is_float_or_float_vector());
                } else if (cmp_type != nullptr) {
                    if (is_int_arith_type(cmp_type)) {
                        allow = true;
                    } else if (ctx.options.enable_fast_math &&
                               (is_float_arith_type(cmp_type) ||
                                cmp_type->is_float_or_float_vector())) {
                        allow = true;
                    }
                }
                if (allow) {
                    auto inverse = invert_comparison_op(inner->op());
                    ctx.builder.set_insertion_point(inst);
                    auto *inverted = ctx.builder.call(
                        inst->type(), inverse,
                        {inner->operand(0), inner->operand(1)});
                    return ctx.replace_with_new_inst(
                        inst, inverted, CombineKind::CMP_SELECT);
                }
            }
            break;
        }
        default: break;
    }
    return false;
}

[[nodiscard]] bool try_unsigned_bound_compare(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
            break;
        default: return false;
    }
    if (inst->operand_count() != 2u) { return false; }
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    Value *u = nullptr;
    Value *zero = nullptr;
    auto cmp_op = op;
    if (is_unsigned_int_arith_type(lhs->type()) &&
        constant_zero_integer_like(rhs)) {
        u = lhs;
        zero = rhs;
    } else if (is_unsigned_int_arith_type(rhs->type()) &&
               constant_zero_integer_like(lhs)) {
        u = rhs;
        zero = lhs;
        cmp_op = swap_comparison_op(cmp_op);
    }
    if (u == nullptr) { return false; }
    switch (cmp_op) {
        case ArithmeticOp::BINARY_LESS: {
            // u < 0 -> false
            return replace_with_bool_constant(ctx, inst, false);
        }
        case ArithmeticOp::BINARY_GREATER_EQUAL: {
            // u >= 0 -> true
            return replace_with_bool_constant(ctx, inst, true);
        }
        case ArithmeticOp::BINARY_LESS_EQUAL: {
            // u <= 0 -> u == 0
            ctx.builder.set_insertion_point(inst);
            auto *cmp = ctx.builder.call(
                inst->type(), ArithmeticOp::BINARY_EQUAL, {u, zero});
            return ctx.replace_with_new_inst(
                inst, cmp, CombineKind::CMP_SELECT);
        }
        case ArithmeticOp::BINARY_GREATER: {
            // u > 0 -> u != 0
            ctx.builder.set_insertion_point(inst);
            auto *cmp = ctx.builder.call(
                inst->type(), ArithmeticOp::BINARY_NOT_EQUAL, {u, zero});
            return ctx.replace_with_new_inst(
                inst, cmp, CombineKind::CMP_SELECT);
        }
        default: return false;
    }
}

[[nodiscard]] bool try_compare_of_casts(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    if (!is_comparison_op(op) || inst->operand_count() != 2u) {
        return false;
    }
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    if (lhs == nullptr || rhs == nullptr) { return false; }

    // cast<int>(bool) == 0 -> !bool, cast<int>(bool) != 0 -> bool
    if (op == ArithmeticOp::BINARY_EQUAL ||
        op == ArithmeticOp::BINARY_NOT_EQUAL) {
        CastInst *bool_cast = nullptr;
        auto check_cast_and_zero = [&](Value *candidate, Value *other) noexcept -> CastInst * {
            if (candidate == nullptr || !candidate->isa<CastInst>()) {
                return nullptr;
            }
            auto *cast = static_cast<CastInst *>(candidate);
            if (cast->op() != CastOp::STATIC_CAST || cast->value() == nullptr) {
                return nullptr;
            }
            auto *src_type = cast->value()->type();
            if (src_type == nullptr ||
                (!src_type->is_bool() && !src_type->is_bool_vector())) {
                return nullptr;
            }
            if (!is_int_arith_type(cast->type())) { return nullptr; }
            if (!int_constant_all_zero(other)) { return nullptr; }
            return cast;
        };
        bool_cast = check_cast_and_zero(lhs, rhs);
        if (bool_cast == nullptr) {
            bool_cast = check_cast_and_zero(rhs, lhs);
        }
        if (bool_cast != nullptr) {
            auto *source_bool = bool_cast->value();
            if (source_bool->type() != inst->type()) { return false; }
            if (op == ArithmeticOp::BINARY_NOT_EQUAL) {
                return ctx.collapse_to_value(
                    inst, source_bool, CombineKind::CMP_SELECT);
            }
            ctx.builder.set_insertion_point(inst);
            auto *not_inst = ctx.builder.call(
                inst->type(), ArithmeticOp::UNARY_BIT_NOT, {source_bool});
            return ctx.replace_with_new_inst(
                inst, not_inst, CombineKind::CMP_SELECT);
        }
    }

    // Widening integer cast comparison:
    // static_cast<T>(a) < static_cast<T>(b) -> a < b
    if (!lhs->isa<CastInst>() || !rhs->isa<CastInst>()) { return false; }
    auto *lhs_cast = static_cast<CastInst *>(lhs);
    auto *rhs_cast = static_cast<CastInst *>(rhs);
    if (lhs_cast->op() != CastOp::STATIC_CAST ||
        rhs_cast->op() != CastOp::STATIC_CAST) {
        return false;
    }
    auto *lhs_src = lhs_cast->value();
    auto *rhs_src = rhs_cast->value();
    if (lhs_src == nullptr || rhs_src == nullptr) { return false; }
    auto *source_type = lhs_src->type();
    if (source_type == nullptr || source_type != rhs_src->type() ||
        !is_int_arith_type(source_type)) {
        return false;
    }
    auto *target_type = lhs_cast->type();
    if (target_type == nullptr || target_type != rhs_cast->type() ||
        !is_int_arith_type(target_type)) {
        return false;
    }
    auto source_width = int_element_bits(source_type);
    auto target_width = int_element_bits(target_type);
    if (target_width <= source_width) { return false; }
    if (!is_unsigned_int_arith_type(source_type)) {
        // Signed source preserves ordering only when the widening target is
        // also signed.
        if (!is_signed_int_arith_type(target_type)) { return false; }
    }
    if (lhs_src->type() != rhs_src->type()) { return false; }
    auto *old_lhs = lhs;
    auto *old_rhs = rhs;
    inst->set_operand(0, lhs_src);
    inst->set_operand(1, rhs_src);
    ctx.notify_use_decreased(old_lhs);
    ctx.notify_use_decreased(old_rhs);
    ctx.note_in_place(inst, CombineKind::CMP_SELECT);
    return true;
}

[[nodiscard]] bool try_compare_identity_and_bounds(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    if (op != ArithmeticOp::BINARY_EQUAL &&
        op != ArithmeticOp::BINARY_NOT_EQUAL) {
        return false;
    }
    if (inst->operand_count() != 2u) { return false; }
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    if (lhs == rhs) {
        auto *type = lhs->type();
        if (type == nullptr) { return false; }
        if (is_int_arith_type(type) || is_bool_arith_type(type) ||
            (ctx.options.enable_fast_math && is_float_arith_type(type))) {
            return replace_with_bool_constant(
                ctx, inst, op == ArithmeticOp::BINARY_EQUAL);
        }
    }
    return false;
}

[[nodiscard]] bool try_select(Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::SELECT || inst->operand_count() != 3u) {
        return false;
    }
    auto *type = inst->type();
    if (type == nullptr) { return false; }
    auto *false_val = inst->operand(0);
    auto *true_val = inst->operand(1);
    auto *cond = inst->operand(2);

    if (false_val == true_val) {
        return ctx.collapse_to_value(
            inst, false_val, CombineKind::CMP_SELECT);
    }
    bool cond_bool = false;
    if (decode_uniform_bool_constant(cond, cond_bool)) {
        return ctx.collapse_to_value(
            inst, cond_bool ? true_val : false_val,
            CombineKind::CMP_SELECT);
    }
    // select(!c, a, b) -> select(c, b, a)
    if (cond->isa<ArithmeticInst>()) {
        auto *cond_inst = static_cast<ArithmeticInst *>(cond);
        if (cond_inst->is_linked() &&
            cond_inst->op() == ArithmeticOp::UNARY_BIT_NOT &&
            cond_inst->operand_count() == 1u) {
            auto *inner_cond = cond_inst->operand(0);
            if (inner_cond->type() == cond->type()) {
                inst->set_operand(0, true_val);
                inst->set_operand(1, false_val);
                inst->set_operand(2, inner_cond);
                ctx.note_in_place(inst, CombineKind::CMP_SELECT);
                return true;
            }
        }
    }
    if (is_bool_arith_type(type) && cond->type() == type) {
        bool true_const = false;
        bool false_const = false;
        auto true_is_const = decode_uniform_bool_constant(true_val, true_const);
        auto false_is_const = decode_uniform_bool_constant(false_val, false_const);
        if (true_is_const && false_is_const) {
            if (true_const && !false_const) {
                return ctx.collapse_to_value(
                    inst, cond, CombineKind::CMP_SELECT);
            }
            if (!true_const && false_const) {
                ctx.builder.set_insertion_point(inst);
                auto *not_inst = ctx.builder.call(
                    type, ArithmeticOp::UNARY_BIT_NOT, {cond});
                return ctx.replace_with_new_inst(
                    inst, not_inst, CombineKind::CMP_SELECT);
            }
            // Both same value handled by pointer-equal earlier, but keep a
            // fallback in case distinct constants represent the same bool.
            if (true_const == false_const) {
                return ctx.collapse_to_value(
                    inst, true_const ? true_val : false_val,
                    CombineKind::CMP_SELECT);
            }
        }
        if (true_is_const && true_const && !false_is_const) {
            // select(c, true, b) -> c | b
            ctx.builder.set_insertion_point(inst);
            auto *or_inst = ctx.builder.call(
                type, ArithmeticOp::BINARY_BIT_OR, {cond, false_val});
            return ctx.replace_with_new_inst(
                inst, or_inst, CombineKind::CMP_SELECT);
        }
        if (false_is_const && !false_const && !true_is_const) {
            // select(c, a, false) -> c & a
            ctx.builder.set_insertion_point(inst);
            auto *and_inst = ctx.builder.call(
                type, ArithmeticOp::BINARY_BIT_AND, {cond, true_val});
            return ctx.replace_with_new_inst(
                inst, and_inst, CombineKind::CMP_SELECT);
        }
    }

    // Nested select chains with identical condition.
    if (true_val->isa<ArithmeticInst>()) {
        auto *inner = static_cast<ArithmeticInst *>(true_val);
        if (inner->is_linked() && inner->op() == ArithmeticOp::SELECT &&
            inner->operand_count() == 3u && inner->operand(2) == cond) {
            auto *new_true = inner->operand(1);
            if (new_true != true_val) {
                inst->set_operand(1, new_true);
                ctx.note_in_place(inst, CombineKind::CMP_SELECT);
                return true;
            }
        }
    }
    if (false_val->isa<ArithmeticInst>()) {
        auto *inner = static_cast<ArithmeticInst *>(false_val);
        if (inner->is_linked() && inner->op() == ArithmeticOp::SELECT &&
            inner->operand_count() == 3u && inner->operand(2) == cond) {
            auto *new_false = inner->operand(0);
            if (new_false != false_val) {
                inst->set_operand(0, new_false);
                ctx.note_in_place(inst, CombineKind::CMP_SELECT);
                return true;
            }
        }
    }

    // select(a < b, a, b) -> min(a, b) (and comparison variants).
    if (cond->isa<ArithmeticInst>()) {
        auto *cmp = static_cast<ArithmeticInst *>(cond);
        if (!cmp->is_linked() || cmp->operand_count() != 2u) {
            return false;
        }
        auto cmp_op = cmp->op();
        switch (cmp_op) {
            case ArithmeticOp::BINARY_LESS:
            case ArithmeticOp::BINARY_GREATER:
            case ArithmeticOp::BINARY_LESS_EQUAL:
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                break;
            default: return false;
        }
        auto *lhs = cmp->operand(0);
        auto *rhs = cmp->operand(1);
        if (lhs == nullptr || rhs == nullptr ||
            lhs->type() != type || rhs->type() != type) {
            return false;
        }
        bool allow = false;
        if (is_int_arith_type(type)) {
            allow = true;
        } else if (ctx.options.enable_fast_math &&
                   is_float_arith_type(type)) {
            allow = true;
        }
        if (!allow) { return false; }
        auto true_matches_lhs = true_val == lhs && false_val == rhs;
        auto true_matches_rhs = true_val == rhs && false_val == lhs;
        if (!true_matches_lhs && !true_matches_rhs) { return false; }
        bool is_min = false;
        if (true_matches_lhs) {
            is_min = cmp_op == ArithmeticOp::BINARY_LESS ||
                     cmp_op == ArithmeticOp::BINARY_LESS_EQUAL;
        } else {
            is_min = cmp_op == ArithmeticOp::BINARY_GREATER ||
                     cmp_op == ArithmeticOp::BINARY_GREATER_EQUAL;
        }
        auto target_op = is_min ? ArithmeticOp::MIN : ArithmeticOp::MAX;
        ctx.builder.set_insertion_point(inst);
        auto *minmax = ctx.builder.call(type, target_op, {lhs, rhs});
        return ctx.replace_with_new_inst(
            inst, minmax, CombineKind::CMP_SELECT);
    }
    return false;
}

[[nodiscard]] bool constant_less_equal(
    Context &ctx, const Value *lo, const Value *hi) noexcept {
    if (lo == nullptr || hi == nullptr ||
        !lo->isa<Constant>() || !hi->isa<Constant>() ||
        lo->type() != hi->type() || lo->type() == nullptr) {
        return false;
    }
    auto *type = lo->type();
    if (is_int_arith_type(type)) {
        auto *element = element_type_of(type);
        auto width = int_element_bits(type);
        auto is_signed = element->is_int();
        auto lanes = shape_dimension_of(type);
        auto stride = element->size();
        auto *lo_bytes = static_cast<const std::byte *>(
            static_cast<const Constant *>(lo)->data());
        auto *hi_bytes = static_cast<const std::byte *>(
            static_cast<const Constant *>(hi)->data());
        for (uint32_t i = 0u; i < lanes; ++i) {
            auto a = load_int_lane_bits(lo_bytes + i * stride, width);
            auto b = load_int_lane_bits(hi_bytes + i * stride, width);
            if (is_signed) {
                int64_t sa = 0, sb = 0;
                if (width == 8u) {
                    sa = static_cast<int8_t>(a);
                    sb = static_cast<int8_t>(b);
                } else if (width == 16u) {
                    sa = static_cast<int16_t>(a);
                    sb = static_cast<int16_t>(b);
                } else if (width == 32u) {
                    sa = static_cast<int32_t>(a);
                    sb = static_cast<int32_t>(b);
                } else {
                    sa = static_cast<int64_t>(a);
                    sb = static_cast<int64_t>(b);
                }
                if (sa > sb) { return false; }
            } else {
                auto mask = int_width_mask(width);
                if ((a & mask) > (b & mask)) { return false; }
            }
        }
        return true;
    }
    if (is_float_arith_type(type)) {
        auto *element = element_type_of(type);
        auto width = element->size() * 8u;
        if (width != 32u && width != 64u) { return false; }
        auto lanes = shape_dimension_of(type);
        auto stride = element->size();
        auto *lo_bytes = static_cast<const std::byte *>(
            static_cast<const Constant *>(lo)->data());
        auto *hi_bytes = static_cast<const std::byte *>(
            static_cast<const Constant *>(hi)->data());
        for (uint32_t i = 0u; i < lanes; ++i) {
            if (width == 32u) {
                uint32_t a_bits = 0u, b_bits = 0u;
                std::memcpy(&a_bits, lo_bytes + i * stride, sizeof(a_bits));
                std::memcpy(&b_bits, hi_bytes + i * stride, sizeof(b_bits));
                auto a = luisa::bit_cast<float>(a_bits);
                auto b = luisa::bit_cast<float>(b_bits);
                if (std::isnan(a) || std::isnan(b) || !(a <= b)) {
                    return false;
                }
            } else {
                uint64_t a_bits = 0u, b_bits = 0u;
                std::memcpy(&a_bits, lo_bytes + i * stride, sizeof(a_bits));
                std::memcpy(&b_bits, hi_bytes + i * stride, sizeof(b_bits));
                auto a = luisa::bit_cast<double>(a_bits);
                auto b = luisa::bit_cast<double>(b_bits);
                if (std::isnan(a) || std::isnan(b) || !(a <= b)) {
                    return false;
                }
            }
        }
        return true;
    }
    return false;
}

[[nodiscard]] bool try_min_max_clamp(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    auto *type = inst->type();
    if (type == nullptr || inst->operand_count() != 2u ||
        (op != ArithmeticOp::MIN && op != ArithmeticOp::MAX)) {
        return false;
    }
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    if (lhs == rhs) {
        if (is_int_arith_type(type) || is_bool_arith_type(type) ||
            (ctx.options.enable_fast_math && is_float_arith_type(type))) {
            return ctx.collapse_to_value(
                inst, lhs, CombineKind::CMP_SELECT);
        }
        return false;
    }
    bool allow = is_int_arith_type(type) ||
                 (ctx.options.enable_fast_math && is_float_arith_type(type));
    if (!allow) { return false; }
    if (op == ArithmeticOp::MIN) {
        // MIN(MAX(x, lo), hi) -> CLAMP(x, lo, hi)
        Value *hi = nullptr;
        ArithmeticInst *inner_max = nullptr;
        if (rhs->isa<Constant>() && lhs->isa<ArithmeticInst>()) {
            hi = rhs;
            inner_max = static_cast<ArithmeticInst *>(lhs);
        } else if (lhs->isa<Constant>() && rhs->isa<ArithmeticInst>()) {
            hi = lhs;
            inner_max = static_cast<ArithmeticInst *>(rhs);
        }
        if (inner_max != nullptr && inner_max->is_linked() &&
            inner_max->op() == ArithmeticOp::MAX &&
            inner_max->operand_count() == 2u) {
            Value *lo = nullptr;
            Value *x = nullptr;
            if (inner_max->operand(1)->isa<Constant>()) {
                lo = inner_max->operand(1);
                x = inner_max->operand(0);
            } else if (inner_max->operand(0)->isa<Constant>()) {
                lo = inner_max->operand(0);
                x = inner_max->operand(1);
            }
            if (lo != nullptr && x != nullptr && x->type() == type &&
                constant_less_equal(ctx, lo, hi)) {
                ctx.builder.set_insertion_point(inst);
                auto *clamp = ctx.builder.call(
                    type, ArithmeticOp::CLAMP, {x, lo, hi});
                return ctx.replace_with_new_inst(
                    inst, clamp, CombineKind::CMP_SELECT);
            }
        }
    } else {
        // MAX(MIN(x, hi), lo) -> CLAMP(x, lo, hi)
        Value *lo = nullptr;
        ArithmeticInst *inner_min = nullptr;
        if (rhs->isa<Constant>() && lhs->isa<ArithmeticInst>()) {
            lo = rhs;
            inner_min = static_cast<ArithmeticInst *>(lhs);
        } else if (lhs->isa<Constant>() && rhs->isa<ArithmeticInst>()) {
            lo = lhs;
            inner_min = static_cast<ArithmeticInst *>(rhs);
        }
        if (inner_min != nullptr && inner_min->is_linked() &&
            inner_min->op() == ArithmeticOp::MIN &&
            inner_min->operand_count() == 2u) {
            Value *hi = nullptr;
            Value *x = nullptr;
            if (inner_min->operand(1)->isa<Constant>()) {
                hi = inner_min->operand(1);
                x = inner_min->operand(0);
            } else if (inner_min->operand(0)->isa<Constant>()) {
                hi = inner_min->operand(0);
                x = inner_min->operand(1);
            }
            if (hi != nullptr && x != nullptr && x->type() == type &&
                constant_less_equal(ctx, lo, hi)) {
                ctx.builder.set_insertion_point(inst);
                auto *clamp = ctx.builder.call(
                    type, ArithmeticOp::CLAMP, {x, lo, hi});
                return ctx.replace_with_new_inst(
                    inst, clamp, CombineKind::CMP_SELECT);
            }
        }
    }
    return false;
}

[[nodiscard]] bool try_clamp_saturate(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::CLAMP || inst->operand_count() != 3u) {
        return false;
    }
    auto *type = inst->type();
    if (type == nullptr) { return false; }
    auto *x = inst->operand(0);
    auto *lo = inst->operand(1);
    auto *hi = inst->operand(2);
    if (lo == hi) {
        if (is_int_arith_type(type) ||
            (ctx.options.enable_fast_math && is_float_arith_type(type))) {
            return ctx.collapse_to_value(
                inst, lo, CombineKind::CMP_SELECT);
        }
        return false;
    }
    if (is_float_arith_type(type) && ctx.options.enable_fast_math &&
        is_float_constant_positive_zero(lo) &&
        is_float_constant_one(hi)) {
        ctx.builder.set_insertion_point(inst);
        auto *saturate = ctx.builder.call(
            type, ArithmeticOp::SATURATE, {x});
        return ctx.replace_with_new_inst(
            inst, saturate, CombineKind::CMP_SELECT);
    }
    return false;
}

[[nodiscard]] bool is_eligible_fma_multiply(
    Value *value, const Type *type, const Instruction *user) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return false; }
    auto *mul = static_cast<ArithmeticInst *>(value);
    if (!mul->is_linked() || mul->op() != ArithmeticOp::BINARY_MUL ||
        mul->type() != type || mul->operand_count() != 2u ||
        !mul->metadata_list().empty()) {
        return false;
    }
    // Ignore AssumeInst users (and ephemeral chains feeding only assumes):
    // they do not represent a second real use of the multiply, and the
    // multiply is left in place while any assume still references it.
    if (count_non_assume_uses(mul) != 1u) { return false; }
    auto matched_user = false;
    for (auto &&use : mul->use_list()) {
        if (use == nullptr) { continue; }
        auto *use_user = use->user();
        if (use_user == nullptr || use_user->isa<AssumeInst>()) { continue; }
        if (use_user->isa<Instruction>() &&
            is_ephemeral_value(static_cast<const Instruction *>(use_user))) {
            continue;
        }
        if (use_user != static_cast<const User *>(user)) { return false; }
        matched_user = true;
    }
    if (!matched_user) { return false; }
    // Only contract same-block multiplies: pulling a multiply from a dominating
    // block (such as a loop preheader after LICM) into a loop body undoes LICM,
    // increases dynamic work, and can inhibit downstream loop unrolling.
    return mul->parent_block() == user->parent_block();
}

[[nodiscard]] bool try_fma_contraction(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (!ctx.options.contract_fma || !ctx.options.enable_fast_math) {
        return false;
    }
    auto op = inst->op();
    if (op != ArithmeticOp::BINARY_ADD &&
        op != ArithmeticOp::BINARY_SUB) {
        return false;
    }
    if (inst->operand_count() != 2u) { return false; }
    auto *type = inst->type();
    if (!is_float_arith_type(type)) { return false; }
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);

    if (op == ArithmeticOp::BINARY_ADD) {
        if (is_eligible_fma_multiply(lhs, type, inst)) {
            auto *mul = static_cast<ArithmeticInst *>(lhs);
            ctx.builder.set_insertion_point(inst);
            auto *fma = ctx.builder.call(
                type, ArithmeticOp::FMA,
                {mul->operand(0), mul->operand(1), rhs});
            return ctx.replace_with_new_inst(
                inst, fma, CombineKind::FMA);
        }
        if (is_eligible_fma_multiply(rhs, type, inst)) {
            auto *mul = static_cast<ArithmeticInst *>(rhs);
            ctx.builder.set_insertion_point(inst);
            auto *fma = ctx.builder.call(
                type, ArithmeticOp::FMA,
                {mul->operand(0), mul->operand(1), lhs});
            return ctx.replace_with_new_inst(
                inst, fma, CombineKind::FMA);
        }
        // BINARY_ADD(FMA(a, b, c1), c2) -> FMA(a, b, c1 + c2)
        auto try_combine_fma_addend = [&](Value *fma_candidate,
                                          Value *addend_candidate) noexcept -> bool {
            if (fma_candidate == nullptr || addend_candidate == nullptr ||
                !fma_candidate->isa<ArithmeticInst>() ||
                !addend_candidate->isa<Constant>()) {
                return false;
            }
            auto *inner_fma = static_cast<ArithmeticInst *>(fma_candidate);
            if (!inner_fma->is_linked() ||
                inner_fma->parent_block() != inst->parent_block() ||
                inner_fma->op() != ArithmeticOp::FMA ||
                inner_fma->type() != type || inner_fma->operand_count() != 3u ||
                !inner_fma->metadata_list().empty() ||
                count_non_assume_uses(inner_fma) != 1u) {
                return false;
            }
            auto *c1 = inner_fma->operand(2);
            if (c1 == nullptr || !c1->isa<Constant>() ||
                c1->type() != type) {
                return false;
            }
            auto *combined = combine_float_constants(
                ctx.module, ArithmeticOp::BINARY_ADD, c1,
                addend_candidate, type);
            if (combined == nullptr) { return false; }
            ctx.builder.set_insertion_point(inst);
            auto *fma = ctx.builder.call(
                type, ArithmeticOp::FMA,
                {inner_fma->operand(0), inner_fma->operand(1), combined});
            return ctx.replace_with_new_inst(
                inst, fma, CombineKind::FMA);
        };
        if (try_combine_fma_addend(lhs, rhs) ||
            try_combine_fma_addend(rhs, lhs)) {
            return true;
        }
        return false;
    }

    // BINARY_SUB
    if (is_eligible_fma_multiply(lhs, type, inst)) {
        auto *mul = static_cast<ArithmeticInst *>(lhs);
        Value *addend = nullptr;
        bool created_unary_minus = false;
        if (rhs->isa<ArithmeticInst>()) {
            auto *rhs_inst = static_cast<ArithmeticInst *>(rhs);
            if (rhs_inst->is_linked() &&
                rhs_inst->op() == ArithmeticOp::UNARY_MINUS &&
                rhs_inst->operand_count() == 1u) {
                addend = rhs_inst->operand(0);
            }
        }
        if (addend == nullptr && rhs->isa<Constant>()) {
            addend = negate_float_constant(ctx.module, rhs, type);
        }
        if (addend == nullptr) {
            ctx.builder.set_insertion_point(inst);
            addend = ctx.builder.call(type, ArithmeticOp::UNARY_MINUS, {rhs});
            created_unary_minus = true;
        }
        if (!created_unary_minus) {
            ctx.builder.set_insertion_point(inst);
        }
        auto *fma = ctx.builder.call(
            type, ArithmeticOp::FMA,
            {mul->operand(0), mul->operand(1), addend});
        return ctx.replace_with_new_inst(inst, fma, CombineKind::FMA);
    }
    if (is_eligible_fma_multiply(rhs, type, inst)) {
        auto *mul = static_cast<ArithmeticInst *>(rhs);
        Value *fa = mul->operand(0);
        Value *fb = mul->operand(1);
        bool created_unary_minus = false;
        auto *a_inst = fa->isa<ArithmeticInst>() ?
                           static_cast<ArithmeticInst *>(fa) : nullptr;
        auto *b_inst = fb->isa<ArithmeticInst>() ?
                           static_cast<ArithmeticInst *>(fb) : nullptr;
        if (a_inst != nullptr && a_inst->is_linked() &&
            a_inst->op() == ArithmeticOp::UNARY_MINUS &&
            a_inst->operand_count() == 1u) {
            fa = a_inst->operand(0);
        } else if (b_inst != nullptr && b_inst->is_linked() &&
                   b_inst->op() == ArithmeticOp::UNARY_MINUS &&
                   b_inst->operand_count() == 1u) {
            fb = b_inst->operand(0);
        } else if (fa->isa<Constant>()) {
            fa = negate_float_constant(ctx.module, fa, type);
        } else if (fb->isa<Constant>()) {
            fb = negate_float_constant(ctx.module, fb, type);
        } else {
            ctx.builder.set_insertion_point(inst);
            fa = ctx.builder.call(type, ArithmeticOp::UNARY_MINUS, {fa});
            created_unary_minus = true;
        }
        if (fa == nullptr || fb == nullptr) { return false; }
        if (!created_unary_minus) {
            ctx.builder.set_insertion_point(inst);
        }
        auto *fma = ctx.builder.call(
            type, ArithmeticOp::FMA, {fa, fb, lhs});
        return ctx.replace_with_new_inst(inst, fma, CombineKind::FMA);
    }
    // BINARY_SUB(FMA(a,b,c1), c2) -> FMA(a,b,c1 - c2)
    if (lhs->isa<ArithmeticInst>() && rhs->isa<Constant>()) {
        auto *inner_fma = static_cast<ArithmeticInst *>(lhs);
        if (inner_fma->is_linked() &&
            inner_fma->parent_block() == inst->parent_block() &&
            inner_fma->op() == ArithmeticOp::FMA &&
            inner_fma->type() == type && inner_fma->operand_count() == 3u &&
            inner_fma->metadata_list().empty() &&
            count_non_assume_uses(inner_fma) == 1u &&
            inner_fma->operand(2)->isa<Constant>() &&
            inner_fma->operand(2)->type() == type) {
            auto *combined = combine_float_constants(
                ctx.module, ArithmeticOp::BINARY_SUB,
                inner_fma->operand(2), rhs, type);
            if (combined != nullptr) {
                ctx.builder.set_insertion_point(inst);
                auto *fma = ctx.builder.call(
                    type, ArithmeticOp::FMA,
                    {inner_fma->operand(0), inner_fma->operand(1), combined});
                return ctx.replace_with_new_inst(
                    inst, fma, CombineKind::FMA);
            }
        }
    }
    return false;
}

[[nodiscard]] bool try_div_mod_reduce(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    if (op != ArithmeticOp::BINARY_DIV && op != ArithmeticOp::BINARY_MOD) {
        return false;
    }
    if (inst->operand_count() != 2u) { return false; }
    auto *type = inst->type();
    auto *rhs = inst->operand(1);
    if (type == nullptr || rhs == nullptr || !rhs->isa<Constant>()) {
        return false;
    }
    auto *lhs = inst->operand(0);
    if (is_int_arith_type(type)) {
        if (!ctx.options.reduce_int_div_mod_const) { return false; }
        uint64_t bits = 0u;
        uint32_t width = 0u;
        bool is_signed = false;
        if (!decode_uniform_int_constant(rhs, bits, &width, &is_signed) ||
            width != int_element_bits(type) ||
            is_signed != is_signed_int_arith_type(type) || bits == 0u) {
            return false;
        }
        auto mask = int_width_mask(width);
        bits &= mask;
        if (bits == 1u) {
            if (op == ArithmeticOp::BINARY_DIV) {
                return ctx.collapse_to_value(
                    inst, lhs, CombineKind::DIV_MOD);
            }
            return replace_with_zero_constant(
                ctx, inst, CombineKind::DIV_MOD);
        }
        auto is_power_two = bits != 0u && (bits & (bits - 1u)) == 0u;
        if (!is_power_two) { return false; }
        bool positive = true;
        if (is_signed) {
            auto sign_bit = uint64_t{1u} << (width - 1u);
            if ((bits & sign_bit) != 0u) {
                positive = false;
            }
        }
        if (!positive) { return false; }
        if (is_signed && !is_proven_nonnegative(lhs)) {
            return false;
        }
        uint32_t shift = 0u;
        auto tmp = bits;
        while ((tmp & 1u) == 0u) {
            tmp >>= 1u;
            ++shift;
        }
        if (shift >= width) { return false; }
        if (op == ArithmeticOp::BINARY_DIV) {
            auto *shift_const = create_uniform_int_constant(
                ctx.module, type, shift);
            if (shift_const == nullptr) { return false; }
            inst->set_op(ArithmeticOp::BINARY_SHIFT_RIGHT);
            inst->set_operand(1, shift_const);
            ctx.note_in_place(inst, CombineKind::DIV_MOD);
            return true;
        }
        auto *mask_const = create_uniform_int_constant(
            ctx.module, type, bits - 1u);
        if (mask_const == nullptr) { return false; }
        inst->set_op(ArithmeticOp::BINARY_BIT_AND);
        inst->set_operand(1, mask_const);
        ctx.note_in_place(inst, CombineKind::DIV_MOD);
        return true;
    }
    if (op == ArithmeticOp::BINARY_DIV && is_float_arith_type(type)) {
        bool used_approximate = false;
        auto *recip = build_div_reciprocal_float_constant(
            ctx.module, rhs, type, ctx.options.enable_fast_math,
            used_approximate);
        if (recip == nullptr) { return false; }
        inst->set_op(ArithmeticOp::BINARY_MUL);
        inst->set_operand(1, recip);
        ctx.note_in_place(inst, CombineKind::DIV_MOD);
        return true;
    }
    return false;
}

}// namespace inst_combine_arith_detail

bool is_proven_nonnegative(const Value *value, uint32_t depth) noexcept {
    if (value == nullptr || depth > 8u || value->type() == nullptr) {
        return false;
    }
    auto *type = value->type();
    if (!is_signed_int_arith_type(type)) { return false; }
    // The bounded KnownBits query subsumes the structural cases below and also
    // proves non-negativity for bitwise/shift/cast results, count operations
    // (CLZ/CTZ/POPCOUNT), and narrow/widen chains.
    if (depth == 0u) {
        auto known = compute_known_bits(value, 8u);
        if (known.bit_width == int_element_bits(type) && known.is_non_negative()) {
            return true;
        }
    }
    if (value->isa<Constant>()) {
        return int_constant_all_nonnegative(value);
    }
    if (value->isa<CastInst>()) {
        auto *cast = static_cast<const CastInst *>(value);
        if (cast->op() != CastOp::STATIC_CAST) { return false; }
        auto *src = cast->value();
        if (src == nullptr || src->type() == nullptr) { return false; }
        auto *src_type = src->type();
        if (!is_int_arith_type(src_type) ||
            shape_dimension_of(src_type) != shape_dimension_of(type)) {
            return false;
        }
        auto src_width = int_element_bits(src_type);
        auto dst_width = int_element_bits(type);
        if (is_unsigned_int_arith_type(src_type)) {
            return src_width < dst_width;
        }
        if (is_signed_int_arith_type(src_type) && src_width <= dst_width) {
            return is_proven_nonnegative(src, depth + 1u);
        }
        return false;
    }
    if (!value->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<const ArithmeticInst *>(value);
    switch (arith->op()) {
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR: {
            if (arith->operand_count() != 2u) { return false; }
            auto *lhs = arith->operand(0);
            auto *rhs = arith->operand(1);
            if (arith->op() == ArithmeticOp::BINARY_BIT_AND) {
                if (lhs->isa<Constant>() && int_constant_all_nonnegative(lhs)) {
                    return true;
                }
                if (rhs->isa<Constant>() && int_constant_all_nonnegative(rhs)) {
                    return true;
                }
            }
            return is_proven_nonnegative(lhs, depth + 1u) &&
                   is_proven_nonnegative(rhs, depth + 1u);
        }
        case ArithmeticOp::BINARY_SHIFT_RIGHT: {
            if (arith->operand_count() != 2u) { return false; }
            return is_proven_nonnegative(arith->operand(0), depth + 1u);
        }
        case ArithmeticOp::MAX: {
            if (arith->operand_count() != 2u) { return false; }
            for (uint32_t i = 0u; i < 2u; ++i) {
                auto *operand = arith->operand(i);
                if (operand->isa<Constant>() &&
                    int_constant_all_nonnegative(operand)) {
                    return true;
                }
            }
            return is_proven_nonnegative(arith->operand(0), depth + 1u) &&
                   is_proven_nonnegative(arith->operand(1), depth + 1u);
        }
        case ArithmeticOp::MIN: {
            if (arith->operand_count() != 2u) { return false; }
            return is_proven_nonnegative(arith->operand(0), depth + 1u) &&
                   is_proven_nonnegative(arith->operand(1), depth + 1u);
        }
        case ArithmeticOp::BINARY_MOD: {
            if (arith->operand_count() != 2u) { return false; }
            return is_proven_nonnegative(arith->operand(0), depth + 1u);
        }
        case ArithmeticOp::BINARY_DIV: {
            if (arith->operand_count() != 2u) { return false; }
            if (!is_proven_nonnegative(arith->operand(0), depth + 1u)) {
                return false;
            }
            auto *divisor = arith->operand(1);
            if (divisor == nullptr || !divisor->isa<Constant>()) {
                return false;
            }
            uint64_t bits = 0u;
            uint32_t width = 0u;
            bool is_signed = false;
            if (!decode_uniform_int_constant(divisor, bits, &width, &is_signed) ||
                !is_signed || bits == 0u) {
                return false;
            }
            auto sign_bit = uint64_t{1u} << (width - 1u);
            return (bits & sign_bit) == 0u;
        }
        case ArithmeticOp::SELECT: {
            if (arith->operand_count() != 3u) { return false; }
            return is_proven_nonnegative(arith->operand(0), depth + 1u) &&
                   is_proven_nonnegative(arith->operand(1), depth + 1u);
        }
        default: return false;
    }
}

bool simplify_arith_core(Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return false; }
    using namespace inst_combine_arith_detail;

    if (try_canonicalize_commutative(ctx, inst)) { return true; }
    if (try_basic_identity(ctx, inst)) { return true; }
    switch (inst->op()) {
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            if (try_compare_identity_and_bounds(ctx, inst)) { return true; }
            break;
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
            break;
        default: break;
    }
    if (is_comparison_op(inst->op())) {
        if (try_unsigned_bound_compare(ctx, inst)) { return true; }
        if (try_compare_of_casts(ctx, inst)) { return true; }
    }
    if (inst->op() == ArithmeticOp::SELECT) {
        if (try_select(ctx, inst)) { return true; }
    }
    if (inst->op() == ArithmeticOp::MIN ||
        inst->op() == ArithmeticOp::MAX) {
        if (try_min_max_clamp(ctx, inst)) { return true; }
    }
    if (inst->op() == ArithmeticOp::CLAMP) {
        if (try_clamp_saturate(ctx, inst)) { return true; }
    }
    if (try_fma_contraction(ctx, inst)) { return true; }
    if (try_div_mod_reduce(ctx, inst)) { return true; }
    return false;
}

}// namespace luisa::compute::xir::inst_combine_detail
