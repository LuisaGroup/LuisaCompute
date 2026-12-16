#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/xir/passes/inst_combine.h>

#include "helpers.h"
#include "inst_combine_internal.h"

#include <cstring>

namespace luisa::compute::xir::inst_combine_detail {

namespace inst_combine_bits_detail {

[[nodiscard]] uint64_t low_bits_mask(uint32_t bits) noexcept {
    if (bits >= 64u) { return ~uint64_t{0u}; }
    if (bits == 0u) { return 0u; }
    return (uint64_t{1u} << bits) - 1u;
}

[[nodiscard]] bool decode_shift_count(
    const Value *value, uint32_t width, uint64_t &count) noexcept {
    if (!decode_uniform_int_nonnegative(value, count)) {
        return false;
    }
    return count < width;
}

[[nodiscard]] bool try_shift_chain(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    if (op != ArithmeticOp::BINARY_SHIFT_LEFT &&
        op != ArithmeticOp::BINARY_SHIFT_RIGHT) {
        return false;
    }
    if (inst->operand_count() != 2u) { return false; }
    auto *type = inst->type();
    if (!is_int_arith_type(type)) { return false; }
    auto width = int_element_bits(type);
    uint64_t c2 = 0u;
    if (!decode_shift_count(inst->operand(1), width, c2)) {
        return false;
    }
    auto *lhs = inst->operand(0);
    if (lhs == nullptr || !lhs->isa<ArithmeticInst>()) { return false; }
    auto *inner = static_cast<ArithmeticInst *>(lhs);
    if (!inner->is_linked() || inner->op() != op ||
        inner->type() != type || inner->operand_count() != 2u) {
        return false;
    }
    uint64_t c1 = 0u;
    if (!decode_shift_count(inner->operand(1), width, c1)) {
        return false;
    }
    auto sum = c1 + c2;
    if (op == ArithmeticOp::BINARY_SHIFT_LEFT) {
        if (sum < width) {
            auto *shift_const = create_uniform_int_constant(
                ctx.module, inst->operand(1)->type(), sum);
            if (shift_const == nullptr) { return false; }
            auto *old_lhs = lhs;
            inst->set_operand(0, inner->operand(0));
            inst->set_operand(1, shift_const);
            ctx.notify_use_decreased(old_lhs);
            ctx.note_in_place(inst, CombineKind::BITFIELD_ROTATE);
            return true;
        }
        auto *zero = ctx.module->create_constant_zero(type);
        return ctx.collapse_to_value(
            inst, zero, CombineKind::BITFIELD_ROTATE);
    }
    // SHIFT_RIGHT
    if (sum < width) {
        auto *shift_const = create_uniform_int_constant(
            ctx.module, inst->operand(1)->type(), sum);
        if (shift_const == nullptr) { return false; }
        auto *old_lhs = lhs;
        inst->set_operand(0, inner->operand(0));
        inst->set_operand(1, shift_const);
        ctx.notify_use_decreased(old_lhs);
        ctx.note_in_place(inst, CombineKind::BITFIELD_ROTATE);
        return true;
    }
    if (is_unsigned_int_arith_type(type)) {
        auto *zero = ctx.module->create_constant_zero(type);
        return ctx.collapse_to_value(
            inst, zero, CombineKind::BITFIELD_ROTATE);
    }
    // Signed arithmetic right shift: after at least W bits the sign bit fills
    // every lane; x >> (W - 1) is the exact canonical form.
    auto *shift_const = create_uniform_int_constant(
        ctx.module, inst->operand(1)->type(), width - 1u);
    if (shift_const == nullptr) { return false; }
    auto *old_lhs = lhs;
    inst->set_operand(0, inner->operand(0));
    inst->set_operand(1, shift_const);
    ctx.notify_use_decreased(old_lhs);
    ctx.note_in_place(inst, CombineKind::BITFIELD_ROTATE);
    return true;
}

[[nodiscard]] bool try_shift_right_of_shift_left(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::BINARY_SHIFT_RIGHT ||
        inst->operand_count() != 2u) {
        return false;
    }
    auto *type = inst->type();
    if (!is_unsigned_int_arith_type(type)) { return false; }
    auto width = int_element_bits(type);
    uint64_t k_right = 0u;
    if (!decode_shift_count(inst->operand(1), width, k_right)) {
        return false;
    }
    auto *lhs = inst->operand(0);
    if (lhs == nullptr || !lhs->isa<ArithmeticInst>()) { return false; }
    auto *inner = static_cast<ArithmeticInst *>(lhs);
    if (!inner->is_linked() || inner->op() != ArithmeticOp::BINARY_SHIFT_LEFT ||
        inner->type() != type || inner->operand_count() != 2u) {
        return false;
    }
    uint64_t k_left = 0u;
    if (!decode_shift_count(inner->operand(1), width, k_left)) {
        return false;
    }
    if (k_left == 0u || k_left != k_right) { return false; }
    auto mask_value = low_bits_mask(width - static_cast<uint32_t>(k_left));
    auto *mask_const = create_uniform_int_constant(
        ctx.module, type, mask_value);
    if (mask_const == nullptr) { return false; }
    auto *old_lhs = lhs;
    inst->set_op(ArithmeticOp::BINARY_BIT_AND);
    inst->set_operand(0, inner->operand(0));
    inst->set_operand(1, mask_const);
    ctx.notify_use_decreased(old_lhs);
    ctx.note_in_place(inst, CombineKind::BITFIELD_ROTATE);
    return true;
}

[[nodiscard]] bool try_bit_and_mask(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::BINARY_BIT_AND ||
        inst->operand_count() != 2u) {
        return false;
    }
    auto *type = inst->type();
    if (!is_unsigned_int_arith_type(type)) { return false; }
    auto width = int_element_bits(type);
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    Value *mask_value = nullptr;
    Value *other = nullptr;
    size_t mask_index = 0u;
    if (rhs != nullptr && rhs->isa<Constant>()) {
        mask_value = rhs;
        other = lhs;
        mask_index = 1u;
    } else if (lhs != nullptr && lhs->isa<Constant>()) {
        mask_value = lhs;
        other = rhs;
        mask_index = 0u;
    } else {
        return false;
    }
    uint64_t mask_bits = 0u;
    uint32_t mask_width = 0u;
    if (!decode_uniform_int_constant(mask_value, mask_bits, &mask_width) ||
        mask_width != width) {
        return false;
    }
    auto mask = int_width_mask(width);
    mask_bits &= mask;
    if (other == nullptr || !other->isa<ArithmeticInst>()) { return false; }
    auto *shift = static_cast<ArithmeticInst *>(other);
    if (!shift->is_linked() || shift->type() != type ||
        shift->operand_count() != 2u) {
        return false;
    }
    if (shift->op() == ArithmeticOp::BINARY_SHIFT_RIGHT) {
        uint64_t k = 0u;
        if (!decode_shift_count(shift->operand(1), width, k)) {
            return false;
        }
        auto low_mask = low_bits_mask(width - static_cast<uint32_t>(k));
        if ((mask_bits & low_mask) == low_mask) {
            if (ctx.collapse_to_value(
                    inst, shift, CombineKind::BITFIELD_ROTATE)) {
                return true;
            }
            return false;
        }
        // ((x & M1) >> k) & M2 -> (x >> k) & ((M1 >> k) & M2)
        auto *inner_value = shift->operand(0);
        if (inner_value == nullptr || !inner_value->isa<ArithmeticInst>()) {
            return false;
        }
        auto *inner_and = static_cast<ArithmeticInst *>(inner_value);
        if (!inner_and->is_linked() ||
            inner_and->op() != ArithmeticOp::BINARY_BIT_AND ||
            inner_and->type() != type || inner_and->operand_count() != 2u) {
            return false;
        }
        // Keep the strict total-use check: the rewrite below mutates `shift` in
    // place (its operand changes from `x & M1` to `x`), so an AssumeInst user
    // must block the rewrite just like any other user.
    if (shift->use_list().count_size() != 1u) { return false; }
        Value *inner_mask_value = nullptr;
        Value *x = nullptr;
        if (inner_and->operand(1)->isa<Constant>()) {
            inner_mask_value = inner_and->operand(1);
            x = inner_and->operand(0);
        } else if (inner_and->operand(0)->isa<Constant>()) {
            inner_mask_value = inner_and->operand(0);
            x = inner_and->operand(1);
        }
        if (inner_mask_value == nullptr || x == nullptr) { return false; }
        uint64_t inner_mask_bits = 0u;
        uint32_t inner_mask_width = 0u;
        if (!decode_uniform_int_constant(
                inner_mask_value, inner_mask_bits, &inner_mask_width) ||
            inner_mask_width != width) {
            return false;
        }
        inner_mask_bits &= mask;
        auto shifted_mask = (inner_mask_bits >> k) & low_mask;
        auto combined = shifted_mask & mask_bits;
        auto *combined_const = create_uniform_int_constant(
            ctx.module, type, combined);
        if (combined_const == nullptr) { return false; }
        auto *old_inner = inner_value;
        shift->set_operand(0, x);
        inst->set_operand(mask_index, combined_const);
        ctx.notify_use_decreased(old_inner);
        ctx.note_in_place(inst, CombineKind::BITFIELD_ROTATE);
        ctx.push(shift);
        return true;
    }
    if (shift->op() == ArithmeticOp::BINARY_SHIFT_LEFT) {
        uint64_t k = 0u;
        if (!decode_shift_count(shift->operand(1), width, k)) {
            return false;
        }
        if (k == 0u) { return false; }
        auto high_mask = mask & ~low_bits_mask(static_cast<uint32_t>(k));
        if ((mask_bits & high_mask) == high_mask) {
            if (ctx.collapse_to_value(
                    inst, shift, CombineKind::BITFIELD_ROTATE)) {
                return true;
            }
        }
    }
    return false;
}

struct ShiftDesc {
    bool valid{false};
    bool is_left{false};
    Value *source{nullptr};
    Value *amount{nullptr};
};

[[nodiscard]] ShiftDesc get_shift_desc(
    Value *value, const Type *type) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return {}; }
    auto *shift = static_cast<ArithmeticInst *>(value);
    if (!shift->is_linked() || shift->type() != type ||
        shift->operand_count() != 2u) {
        return {};
    }
    if (shift->op() != ArithmeticOp::BINARY_SHIFT_LEFT &&
        shift->op() != ArithmeticOp::BINARY_SHIFT_RIGHT) {
        return {};
    }
    return ShiftDesc{
        .valid = true,
        .is_left = shift->op() == ArithmeticOp::BINARY_SHIFT_LEFT,
        .source = shift->operand(0),
        .amount = shift->operand(1),
    };
}

[[nodiscard]] bool match_masked_amount(
    const Type *result_type, Value *amount, Value *&base) noexcept {
    if (amount == nullptr || !amount->isa<ArithmeticInst>()) {
        return false;
    }
    auto *and_inst = static_cast<ArithmeticInst *>(amount);
    if (!and_inst->is_linked() ||
        and_inst->op() != ArithmeticOp::BINARY_BIT_AND ||
        and_inst->operand_count() != 2u) {
        return false;
    }
    auto *amount_type = amount->type();
    auto width = int_element_bits(result_type);
    if (!is_int_arith_type(amount_type) ||
        int_element_bits(amount_type) != width ||
        shape_dimension_of(amount_type) != shape_dimension_of(result_type)) {
        return false;
    }
    Value *mask_value = nullptr;
    Value *other = nullptr;
    if (and_inst->operand(1)->isa<Constant>()) {
        mask_value = and_inst->operand(1);
        other = and_inst->operand(0);
    } else if (and_inst->operand(0)->isa<Constant>()) {
        mask_value = and_inst->operand(0);
        other = and_inst->operand(1);
    }
    if (mask_value == nullptr || other == nullptr) { return false; }
    uint64_t mask_bits = 0u;
    uint32_t mask_width = 0u;
    if (!decode_uniform_int_constant(mask_value, mask_bits, &mask_width) ||
        mask_width != width || mask_bits != static_cast<uint64_t>(width - 1u)) {
        return false;
    }
    base = other;
    return true;
}

[[nodiscard]] bool match_complement_amount(
    const Type *result_type, Value *amount,
    Value *raw_base, Value *masked_base) noexcept {
    if (amount == nullptr || !amount->isa<ArithmeticInst>()) {
        return false;
    }
    auto *and_inst = static_cast<ArithmeticInst *>(amount);
    if (!and_inst->is_linked() ||
        and_inst->op() != ArithmeticOp::BINARY_BIT_AND ||
        and_inst->operand_count() != 2u) {
        return false;
    }
    auto *amount_type = amount->type();
    auto width = int_element_bits(result_type);
    if (!is_int_arith_type(amount_type) ||
        int_element_bits(amount_type) != width ||
        shape_dimension_of(amount_type) != shape_dimension_of(result_type)) {
        return false;
    }
    Value *mask_value = nullptr;
    Value *inner = nullptr;
    if (and_inst->operand(1)->isa<Constant>()) {
        mask_value = and_inst->operand(1);
        inner = and_inst->operand(0);
    } else if (and_inst->operand(0)->isa<Constant>()) {
        mask_value = and_inst->operand(0);
        inner = and_inst->operand(1);
    }
    if (mask_value == nullptr || inner == nullptr ||
        !inner->isa<ArithmeticInst>()) {
        return false;
    }
    uint64_t mask_bits = 0u;
    uint32_t mask_width = 0u;
    if (!decode_uniform_int_constant(mask_value, mask_bits, &mask_width) ||
        mask_width != width || mask_bits != static_cast<uint64_t>(width - 1u)) {
        return false;
    }
    auto *inner_inst = static_cast<ArithmeticInst *>(inner);
    if (!inner_inst->is_linked()) { return false; }
    Value *negated = nullptr;
    if (inner_inst->op() == ArithmeticOp::UNARY_MINUS &&
        inner_inst->operand_count() == 1u) {
        negated = inner_inst->operand(0);
    } else if (inner_inst->op() == ArithmeticOp::BINARY_SUB &&
               inner_inst->operand_count() == 2u &&
               inner_inst->operand(0) != nullptr &&
               inner_inst->operand(0)->isa<Constant>()) {
        uint64_t constant_value = 0u;
        if (decode_uniform_int_nonnegative(
                inner_inst->operand(0), constant_value) &&
            (constant_value == 0u || constant_value == width)) {
            negated = inner_inst->operand(1);
        }
    }
    if (negated == nullptr) { return false; }
    return negated == raw_base || negated == masked_base;
}

[[nodiscard]] bool try_rotate_or(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::BINARY_BIT_OR ||
        inst->operand_count() != 2u) {
        return false;
    }
    auto *type = inst->type();
    if (!is_uint32_or_uint64_type(type)) { return false; }
    auto width = int_element_bits(type);
    auto *lhs = inst->operand(0);
    auto *rhs = inst->operand(1);
    auto lhs_desc = get_shift_desc(lhs, type);
    auto rhs_desc = get_shift_desc(rhs, type);
    if (!lhs_desc.valid || !rhs_desc.valid ||
        lhs_desc.source == nullptr ||
        lhs_desc.source != rhs_desc.source ||
        lhs_desc.is_left == rhs_desc.is_left) {
        return false;
    }
    auto *source = lhs_desc.source;
    auto *left_amount = lhs_desc.is_left ? lhs_desc.amount : rhs_desc.amount;
    auto *right_amount = lhs_desc.is_left ? rhs_desc.amount : lhs_desc.amount;

    // Constant rotate amounts.
    uint64_t k_left = 0u, k_right = 0u;
    auto left_const = decode_uniform_int_nonnegative(left_amount, k_left);
    auto right_const = decode_uniform_int_nonnegative(right_amount, k_right);
    if (left_const && right_const && k_left > 0u && k_left < width &&
        k_right > 0u && k_right < width && k_left + k_right == width) {
        ArithmeticOp rotate_op;
        Value *rotate_amount = nullptr;
        if (lhs_desc.is_left) {
            rotate_op = ArithmeticOp::BINARY_ROTATE_LEFT;
            rotate_amount = left_amount;
        } else {
            rotate_op = ArithmeticOp::BINARY_ROTATE_RIGHT;
            rotate_amount = right_amount;
        }
        ctx.builder.set_insertion_point(inst);
        auto *rotate = ctx.builder.call(
            type, rotate_op, {source, rotate_amount});
        return ctx.replace_with_new_inst(
            inst, rotate, CombineKind::BITFIELD_ROTATE);
    }

    // Dynamic masked rotate amounts:
    // ((x << (r & (W-1))) | (x >> ((-r) & (W-1)))) -> rotate_left(x, r & (W-1))
    Value *masked_base = nullptr;
    if (match_masked_amount(type, left_amount, masked_base) &&
        match_complement_amount(type, right_amount, masked_base, left_amount)) {
        ctx.builder.set_insertion_point(inst);
        auto *rotate = ctx.builder.call(
            type, ArithmeticOp::BINARY_ROTATE_LEFT,
            {source, left_amount});
        return ctx.replace_with_new_inst(
            inst, rotate, CombineKind::BITFIELD_ROTATE);
    }
    if (match_masked_amount(type, right_amount, masked_base) &&
        match_complement_amount(type, left_amount, masked_base, right_amount)) {
        ctx.builder.set_insertion_point(inst);
        auto *rotate = ctx.builder.call(
            type, ArithmeticOp::BINARY_ROTATE_RIGHT,
            {source, right_amount});
        return ctx.replace_with_new_inst(
            inst, rotate, CombineKind::BITFIELD_ROTATE);
    }
    return false;
}

[[nodiscard]] bool try_popcount_zero(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::POPCOUNT || inst->operand_count() != 1u) {
        return false;
    }
    if (!int_constant_all_zero(inst->operand(0))) { return false; }
    auto *zero = ctx.module->create_constant_zero(inst->type());
    return ctx.collapse_to_value(
        inst, zero, CombineKind::BITFIELD_ROTATE);
}

[[nodiscard]] bool try_reverse_reverse(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::REVERSE || inst->operand_count() != 1u) {
        return false;
    }
    auto *operand = inst->operand(0);
    if (operand == nullptr || !operand->isa<ArithmeticInst>()) {
        return false;
    }
    auto *inner = static_cast<ArithmeticInst *>(operand);
    if (!inner->is_linked() || inner->op() != ArithmeticOp::REVERSE ||
        inner->operand_count() != 1u || inner->type() != inst->type()) {
        return false;
    }
    return ctx.collapse_to_value(
        inst, inner->operand(0), CombineKind::BITFIELD_ROTATE);
}

enum class ScalarCategory : uint8_t {
    OTHER,
    BOOL,
    INT,
    FLOAT,
};

struct ScalarInfo {
    ScalarCategory category{ScalarCategory::OTHER};
    uint32_t width{0u};
    bool is_signed{false};
};

[[nodiscard]] ScalarInfo classify_type(const Type *type) noexcept {
    if (type == nullptr || (!type->is_scalar() && !type->is_vector())) {
        return {};
    }
    auto *element = element_type_of(type);
    if (element == nullptr) { return {}; }
    if (element->is_bool()) {
        return {ScalarCategory::BOOL, 8u, false};
    }
    if (is_int_arith_type(type)) {
        return {ScalarCategory::INT, int_element_bits(type),
                is_signed_int_arith_type(type)};
    }
    if (is_float_arith_type(type)) {
        return {ScalarCategory::FLOAT, static_cast<uint32_t>(element->size() * 8u),
                true};
    }
    return {};
}

[[nodiscard]] bool try_static_cast_chain(
    Context &ctx, CastInst *inst, CastInst *inner) noexcept {
    auto *target_type = inst->type();
    auto *middle_type = inner->type();
    auto *source_type = inner->value()->type();
    if (source_type == nullptr || middle_type == nullptr ||
        target_type == nullptr) {
        return false;
    }
    if (middle_type == target_type) {
        return ctx.collapse_to_value(
            inst, inner, CombineKind::CAST);
    }
    if (source_type == middle_type) {
        auto *old = inner;
        inst->set_value(inner->value());
        ctx.notify_use_decreased(old);
        ctx.note_in_place(inst, CombineKind::CAST);
        return true;
    }
    auto source_info = classify_type(source_type);
    auto middle_info = classify_type(middle_type);
    auto target_info = classify_type(target_type);
    if (source_info.category == ScalarCategory::OTHER ||
        middle_info.category == ScalarCategory::OTHER ||
        target_info.category == ScalarCategory::OTHER) {
        return false;
    }
    if (shape_dimension_of(source_type) != shape_dimension_of(middle_type) ||
        shape_dimension_of(source_type) != shape_dimension_of(target_type)) {
        return false;
    }
    bool identity = false;
    bool equivalent_single = false;
    if (source_info.category == ScalarCategory::INT &&
        middle_info.category == ScalarCategory::INT &&
        target_info.category == ScalarCategory::INT) {
        auto ws = source_info.width;
        auto wm = middle_info.width;
        auto wt = target_info.width;
        auto ss = source_info.is_signed;
        auto sm = middle_info.is_signed;
        if (source_type == target_type && wm >= ws) {
            identity = true;
        } else {
            bool eq = false;
            if (ss == sm && wm >= ws) { eq = true; }
            if (wt <= wm && wm <= ws) { eq = true; }
            if (!ss && sm && wm > ws) { eq = true; }
            if (ss && !sm && wm > ws && wt <= wm) { eq = true; }
            if (eq) {
                if (source_type == target_type) {
                    identity = true;
                } else {
                    equivalent_single = true;
                }
            }
        }
    } else if (source_info.category == ScalarCategory::FLOAT &&
               middle_info.category == ScalarCategory::FLOAT &&
               target_info.category == ScalarCategory::FLOAT) {
        auto fs = source_info.width;
        auto fm = middle_info.width;
        auto ft = target_info.width;
        if (source_type == target_type && fm > fs) {
            identity = true;
        } else if (fs < fm && fm < ft) {
            equivalent_single = true;
        }
    } else if (source_type == target_type &&
               source_info.category == ScalarCategory::INT &&
               middle_info.category == ScalarCategory::FLOAT) {
        auto p = middle_info.width == 16u ? 11u :
                 middle_info.width == 32u ? 24u : 53u;
        auto needed = source_info.width;
        if (source_info.is_signed ? needed <= p + 1u : needed <= p) {
            identity = true;
        }
    } else if (source_type == target_type &&
               source_info.category == ScalarCategory::BOOL &&
               (middle_info.category == ScalarCategory::INT ||
                middle_info.category == ScalarCategory::FLOAT)) {
        identity = true;
    }
    if (identity) {
        return ctx.collapse_to_value(
            inst, inner->value(), CombineKind::CAST);
    }
    if (equivalent_single) {
        auto *old = inner;
        inst->set_value(inner->value());
        ctx.notify_use_decreased(old);
        ctx.note_in_place(inst, CombineKind::CAST);
        return true;
    }
    return false;
}

}// namespace inst_combine_bits_detail

bool simplify_bitfield_arith(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return false; }
    if (!ctx.options.fold_bitfield_and_rotate) { return false; }
    using namespace inst_combine_bits_detail;
    switch (inst->op()) {
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT:
            if (try_shift_chain(ctx, inst)) { return true; }
            if (try_shift_right_of_shift_left(ctx, inst)) { return true; }
            return false;
        case ArithmeticOp::BINARY_BIT_AND:
            return try_bit_and_mask(ctx, inst);
        case ArithmeticOp::BINARY_BIT_OR:
            return try_rotate_or(ctx, inst);
        case ArithmeticOp::POPCOUNT:
            return try_popcount_zero(ctx, inst);
        case ArithmeticOp::REVERSE:
            return try_reverse_reverse(ctx, inst);
        default: return false;
    }
}

bool simplify_cast(Context &ctx, CastInst *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return false; }
    auto *value = inst->value();
    if (value == nullptr || inst->type() == nullptr || value->type() == nullptr) {
        return false;
    }
    if (value->type() == inst->type()) {
        return ctx.collapse_to_value(
            inst, value, CombineKind::CAST);
    }
    if (!value->isa<CastInst>()) { return false; }
    auto *inner = static_cast<CastInst *>(value);
    if (!inner->is_linked() || inner->value() == nullptr) { return false; }
    using namespace inst_combine_bits_detail;
    auto outer_op = inst->op();
    auto inner_op = inner->op();
    if (outer_op == CastOp::BITWISE_CAST && inner_op == CastOp::BITWISE_CAST) {
        auto *origin = inner->value();
        if (origin->type() == inst->type()) {
            return ctx.collapse_to_value(
                inst, origin, CombineKind::CAST);
        }
        auto *old = inner;
        inst->set_value(origin);
        ctx.notify_use_decreased(old);
        ctx.note_in_place(inst, CombineKind::CAST);
        return true;
    }
    if (outer_op == CastOp::STATIC_CAST && inner_op == CastOp::STATIC_CAST) {
        return try_static_cast_chain(ctx, inst, inner);
    }
    return false;
}

bool try_aggressive_narrow(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return false; }
    if (!ctx.options.aggressive_narrowing) { return false; }
    if (inst->operand_count() != 2u) { return false; }
    auto op = inst->op();
    switch (op) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_SHIFT_LEFT: break;
        default: return false;
    }
    auto *wide_type = inst->type();
    if (!is_int_arith_type(wide_type)) { return false; }
    auto wide_width = int_element_bits(wide_type);
    if (inst->use_list().empty()) { return false; }
    luisa::vector<CastInst *> cast_users;
    const Type *narrow_type = nullptr;
    for (auto *use : inst->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (!user_inst->isa<CastInst>()) { return false; }
        auto *cast = static_cast<CastInst *>(user_inst);
        if (!cast->is_linked() || cast->op() != CastOp::STATIC_CAST ||
            cast->value() != inst || !cast->metadata_list().empty()) {
            return false;
        }
        auto *cast_type = cast->type();
        if (!is_int_arith_type(cast_type) ||
            shape_dimension_of(cast_type) != shape_dimension_of(wide_type)) {
            return false;
        }
        auto cast_width = int_element_bits(cast_type);
        if (cast_width >= wide_width) { return false; }
        if (narrow_type == nullptr) {
            narrow_type = cast_type;
        } else if (narrow_type != cast_type) {
            return false;
        }
        cast_users.emplace_back(cast);
    }
    if (narrow_type == nullptr || cast_users.empty()) { return false; }
    auto narrow_width = int_element_bits(narrow_type);
    bool target_allowed = false;
    if (narrow_width == 32u && wide_width == 64u) {
        target_allowed = true;
    } else if (narrow_width == 16u) {
        target_allowed = ctx.options.allow_narrow_16bit_int;
    } else if (narrow_width == 8u) {
        target_allowed = ctx.options.allow_narrow_8bit_int;
    }
    if (!target_allowed) { return false; }

    auto narrow_operand = [&](Value *operand) noexcept -> Value * {
        if (operand == nullptr || operand->type() != wide_type) {
            return nullptr;
        }
        if (operand->isa<CastInst>()) {
            auto *cast = static_cast<CastInst *>(operand);
            if (cast->op() == CastOp::STATIC_CAST &&
                cast->type() == wide_type && cast->value() != nullptr &&
                cast->value()->type() == narrow_type) {
                return cast->value();
            }
        }
        if (operand->isa<Constant>()) {
            return truncate_int_constant(ctx.module, operand, narrow_type);
        }
        return nullptr;
    };

    luisa::vector<Value *> narrow_operands;
    narrow_operands.reserve(2u);
    if (op == ArithmeticOp::BINARY_SHIFT_LEFT) {
        auto *lhs_narrow = narrow_operand(inst->operand(0));
        if (lhs_narrow == nullptr) { return false; }
        uint64_t shift = 0u;
        if (!decode_uniform_int_nonnegative(inst->operand(1), shift) ||
            shift >= narrow_width) {
            return false;
        }
        auto *shift_const = create_uniform_int_constant(
            ctx.module, narrow_type, shift);
        if (shift_const == nullptr) { return false; }
        narrow_operands.emplace_back(lhs_narrow);
        narrow_operands.emplace_back(shift_const);
    } else {
        auto *lhs_narrow = narrow_operand(inst->operand(0));
        auto *rhs_narrow = narrow_operand(inst->operand(1));
        if (lhs_narrow == nullptr || rhs_narrow == nullptr) {
            return false;
        }
        narrow_operands.emplace_back(lhs_narrow);
        narrow_operands.emplace_back(rhs_narrow);
    }

    ctx.builder.set_insertion_point(inst);
    auto *narrow_op = ctx.builder.call(narrow_type, op, narrow_operands);
    if (narrow_op == nullptr) { return false; }
    clone_metadata(inst, narrow_op);

    // Redirect every truncating cast user to the narrow operation before
    // detaching the wide producer and its casts.
    for (auto *cast : cast_users) {
        cast->replace_all_uses_with(narrow_op);
    }
    for (auto *cast : cast_users) {
        if (cast->is_linked()) {
            auto removed = cast->remove_self();
            if (removed != nullptr) {
                ctx.removed_storage.emplace_back(std::move(removed));
            }
        }
    }
    luisa::vector<Instruction *> old_operands;
    for (auto *use : inst->operand_uses()) {
        auto *operand = use->value();
        if (operand != nullptr && operand->isa<Instruction>()) {
            auto *operand_inst = static_cast<Instruction *>(operand);
            if (std::find(old_operands.begin(), old_operands.end(),
                          operand_inst) == old_operands.end()) {
                old_operands.emplace_back(operand_inst);
            }
        }
    }
    if (inst->is_linked()) {
        auto removed = inst->remove_self();
        if (removed != nullptr) {
            ctx.removed_storage.emplace_back(std::move(removed));
        }
    }
    for (auto *operand : old_operands) {
        ctx.notify_use_decreased(operand);
    }
    ctx.push(narrow_op);
    ctx.push_users(narrow_op);
    ctx.note_change(CombineKind::NARROWED, 1u);
    return true;
}

}// namespace luisa::compute::xir::inst_combine_detail
