#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/xir/passes/inst_combine.h>

#include "helpers.h"
#include "inst_combine_internal.h"

namespace luisa::compute::xir::inst_combine_detail {

namespace inst_combine_agg_detail {

[[nodiscard]] bool is_scalarizable_elementwise_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::UNARY_BIT_NOT:
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_DIV:
        case ArithmeticOp::BINARY_MOD:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT:
        case ArithmeticOp::BINARY_ROTATE_LEFT:
        case ArithmeticOp::BINARY_ROTATE_RIGHT:
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
        case ArithmeticOp::SELECT:
        case ArithmeticOp::CLAMP:
        case ArithmeticOp::SATURATE:
        case ArithmeticOp::LERP:
        case ArithmeticOp::STEP:
        case ArithmeticOp::SMOOTHSTEP:
        case ArithmeticOp::ABS:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
        case ArithmeticOp::CLZ:
        case ArithmeticOp::CTZ:
        case ArithmeticOp::POPCOUNT:
        case ArithmeticOp::REVERSE:
        case ArithmeticOp::ISINF:
        case ArithmeticOp::ISNAN:
        case ArithmeticOp::ACOS:
        case ArithmeticOp::ACOSH:
        case ArithmeticOp::ASIN:
        case ArithmeticOp::ASINH:
        case ArithmeticOp::ATAN:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::ATANH:
        case ArithmeticOp::COS:
        case ArithmeticOp::COSH:
        case ArithmeticOp::SIN:
        case ArithmeticOp::SINH:
        case ArithmeticOp::TAN:
        case ArithmeticOp::TANH:
        case ArithmeticOp::EXP:
        case ArithmeticOp::EXP2:
        case ArithmeticOp::EXP10:
        case ArithmeticOp::LOG:
        case ArithmeticOp::LOG2:
        case ArithmeticOp::LOG10:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::CEIL:
        case ArithmeticOp::FLOOR:
        case ArithmeticOp::FRACT:
        case ArithmeticOp::TRUNC:
        case ArithmeticOp::ROUND:
        case ArithmeticOp::RINT:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::EXPM1:
        case ArithmeticOp::LDEXP:
        case ArithmeticOp::FMA:
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::COPYSIGN: return true;
        default: return false;
    }
}

[[nodiscard]] bool try_extract_scalarize_binop(
    Context &ctx, ArithmeticInst *extract) noexcept {
    if (extract->operand_count() != 2u) { return false; }
    auto *source = extract->operand(0);
    if (source == nullptr || !source->isa<ArithmeticInst>()) {
        return false;
    }
    auto *binop = static_cast<ArithmeticInst *>(source);
    if (!binop->is_linked() || !binop->type() ||
        !binop->type()->is_vector() ||
        binop->parent_block() != extract->parent_block() ||
        !is_scalarizable_elementwise_op(binop->op()) ||
        !binop->metadata_list().empty() ||
    binop->operand_count() == 0u ||
    count_non_assume_uses(binop) != 1u) {
    return false;
}
    auto *vector_type = binop->type();
    auto dim = vector_type->dimension();
    if (extract->type() != vector_type->element()) { return false; }
    auto *index = extract->operand(1);

    // Pre-validate every operand before emitting any instructions so a late
    // bailout never leaves orphaned EXTRACT instructions in the block.
    bool any_extracted = false;
    for (uint32_t i = 0u; i < binop->operand_count(); ++i) {
        auto *operand = binop->operand(i);
        if (operand == nullptr || operand->type() == nullptr) {
            return false;
        }
        auto *operand_type = operand->type();
        if (operand_type->is_vector()) {
            if (operand_type->dimension() != dim) { return false; }
            any_extracted = true;
        }
    }
    if (!any_extracted) { return false; }

    ctx.builder.set_insertion_point(extract);
    luisa::vector<Value *> scalar_operands;
    scalar_operands.reserve(binop->operand_count());
    luisa::vector<Instruction *> new_lanes;
    for (uint32_t i = 0u; i < binop->operand_count(); ++i) {
        auto *operand = binop->operand(i);
        auto *operand_type = operand->type();
        if (operand_type->is_vector()) {
            auto *lane = ctx.builder.call(
                operand_type->element(), ArithmeticOp::EXTRACT,
                {operand, index});
            scalar_operands.emplace_back(lane);
            new_lanes.emplace_back(lane);
        } else {
            scalar_operands.emplace_back(operand);
        }
    }
    auto *scalar = ctx.builder.call(
        extract->type(), binop->op(), scalar_operands);
    if (scalar == nullptr) { return false; }
    if (!ctx.replace_with_new_inst(extract, scalar, CombineKind::VECTOR_AGG)) {
        return false;
    }
    for (auto *lane : new_lanes) { ctx.push(lane); }
    return true;
}

[[nodiscard]] bool try_extract(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::EXTRACT || inst->operand_count() < 2u) {
        return false;
    }
    auto *source = inst->operand(0);
    if (source == nullptr) { return false; }

    // EXTRACT(MATRIX_TRANSPOSE(m), col, row) -> EXTRACT(m, row, col)
    if (inst->operand_count() == 3u && source->isa<ArithmeticInst>()) {
        auto *src_inst = static_cast<ArithmeticInst *>(source);
        if (src_inst->is_linked() &&
            src_inst->op() == ArithmeticOp::MATRIX_TRANSPOSE &&
            src_inst->operand_count() == 1u &&
            src_inst->operand(0) != nullptr &&
            src_inst->operand(0)->type() == source->type()) {
            auto *i1 = inst->operand(1);
            auto *i2 = inst->operand(2);
            inst->set_operand(0, src_inst->operand(0));
            inst->set_operand(1, i2);
            inst->set_operand(2, i1);
            ctx.notify_use_decreased(source);
            ctx.note_in_place(inst, CombineKind::VECTOR_AGG);
            return true;
        }
    }

    size_t index0 = 0u;
    const auto has_const_index0 = decode_constant_index(inst->operand(1), index0);

    if (source->isa<ArithmeticInst>()) {
        auto *src_inst = static_cast<ArithmeticInst *>(source);
        if (!src_inst->is_linked()) {
            return try_extract_scalarize_binop(ctx, inst);
        }
        // EXTRACT(AGGREGATE(v0, ...), const_idx, ...) -> v[idx] or EXTRACT(v[idx], ...)
        // Also handles uniform splat AGGREGATE(s, s, ..., s) with dynamic index.
        if (src_inst->op() == ArithmeticOp::AGGREGATE &&
            src_inst->operand_count() > 0u) {
            if (has_const_index0 && index0 < src_inst->operand_count()) {
                auto *element = src_inst->operand(index0);
                if (inst->operand_count() == 2u) {
                    return ctx.collapse_to_value(
                        inst, element, CombineKind::VECTOR_AGG);
                }
                inst->set_operand(0, element);
                inst->remove_operand(1);
                ctx.notify_use_decreased(source);
                ctx.note_in_place(inst, CombineKind::VECTOR_AGG);
                return true;
            }
            if (!has_const_index0 && inst->operand_count() == 2u) {
                auto *first = src_inst->operand(0);
                if (first != nullptr && first->type() == inst->type()) {
                    bool all_same = true;
                    for (size_t i = 1u; i < src_inst->operand_count(); ++i) {
                        if (src_inst->operand(i) != first) {
                            all_same = false;
                            break;
                        }
                    }
                    if (all_same) {
                        return ctx.collapse_to_value(
                            inst, first, CombineKind::VECTOR_AGG);
                    }
                }
            }
        }
        // EXTRACT(SHUFFLE(v, mask...), i) -> EXTRACT(v, mask[i])
        if (has_const_index0 && inst->operand_count() == 2u &&
            src_inst->op() == ArithmeticOp::SHUFFLE &&
            src_inst->operand_count() >= 2u &&
            src_inst->type() != nullptr && src_inst->type()->is_vector()) {
            auto shuffle_dim = src_inst->type()->dimension();
            if (index0 < shuffle_dim) {
                auto *mask_operand = src_inst->operand(1u + index0);
                size_t lane_index = 0u;
                if (decode_constant_index(mask_operand, lane_index)) {
                    auto *base = src_inst->operand(0);
                    if (base != nullptr && base->type() != nullptr &&
                        base->type()->is_vector() &&
                        lane_index < base->type()->dimension()) {
                        auto *new_index = create_scalar_index_constant(
                            ctx.module, lane_index);
                        if (new_index != nullptr) {
                            inst->set_operand(0, base);
                            inst->set_operand(1, new_index);
                            ctx.notify_use_decreased(source);
                            ctx.note_in_place(inst, CombineKind::VECTOR_AGG);
                            return true;
                        }
                    }
                }
            }
        }
        // EXTRACT(INSERT(agg, val, i...), j...)
        if (src_inst->op() == ArithmeticOp::INSERT &&
            src_inst->operand_count() >= 3u) {
            auto insert_index_count = src_inst->operand_count() - 2u;
            auto extract_index_count = inst->operand_count() - 1u;
            auto common = std::min(insert_index_count, extract_index_count);
            bool all_equal = true;
            bool provably_different = false;
            for (size_t i = 0u; i < common; ++i) {
                auto *extract_index = inst->operand(1u + i);
                auto *insert_index = src_inst->operand(2u + i);
                if (!indices_equal(extract_index, insert_index)) {
                    all_equal = false;
                }
                if (indices_provably_different(extract_index, insert_index)) {
                    provably_different = true;
                    break;
                }
            }
            if (provably_different) {
                inst->set_operand(0, src_inst->operand(0));
                ctx.notify_use_decreased(source);
                ctx.note_in_place(inst, CombineKind::VECTOR_AGG);
                return true;
            }
            if (all_equal) {
                if (extract_index_count == insert_index_count) {
                    return ctx.collapse_to_value(
                        inst, src_inst->operand(1), CombineKind::VECTOR_AGG);
                }
                if (extract_index_count > insert_index_count) {
                    inst->set_operand(0, src_inst->operand(1));
                    for (size_t i = 0u; i < insert_index_count; ++i) {
                        inst->remove_operand(1);
                    }
                    ctx.notify_use_decreased(source);
                    ctx.note_in_place(inst, CombineKind::VECTOR_AGG);
                    return true;
                }
            }
        }
    }
    return try_extract_scalarize_binop(ctx, inst);
}

[[nodiscard]] bool try_insert(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::INSERT || inst->operand_count() < 3u) {
        return false;
    }
    auto *base = inst->operand(0);
    if (base == nullptr || !base->isa<ArithmeticInst>()) {
        return false;
    }
    auto *inner = static_cast<ArithmeticInst *>(base);
    if (!inner->is_linked()) {
        return false;
    }
    // INSERT(INSERT(agg, v1, i...), v2, i...) -> INSERT(agg, v2, i...)
    if (inner->op() == ArithmeticOp::INSERT &&
        inner->operand_count() >= 3u &&
        inner->operand_count() == inst->operand_count()) {
        bool all_equal = true;
        for (size_t i = 2u; i < inst->operand_count(); ++i) {
            if (!indices_equal(inst->operand(i), inner->operand(i))) {
                all_equal = false;
                break;
            }
        }
        if (all_equal) {
            auto *old_base = base;
            inst->set_operand(0, inner->operand(0));
            ctx.notify_use_decreased(old_base);
            ctx.note_in_place(inst, CombineKind::VECTOR_AGG);
            return true;
        }
    }
    // INSERT(AGGREGATE(v0, ...), val, const_idx) -> AGGREGATE(replaced...)
    if (inst->operand_count() == 3u &&
        inner->op() == ArithmeticOp::AGGREGATE &&
        inner->type() == inst->type() &&
        inner->operand_count() > 0u) {
        size_t index = 0u;
        if (decode_constant_index(inst->operand(2), index) &&
            index < inner->operand_count()) {
            luisa::vector<Value *> elements;
            elements.reserve(inner->operand_count());
            for (size_t i = 0u; i < inner->operand_count(); ++i) {
                elements.emplace_back(
                    i == index ? inst->operand(1) : inner->operand(i));
            }
            ctx.builder.set_insertion_point(inst);
            auto *aggregate = ctx.builder.call(
                inst->type(), ArithmeticOp::AGGREGATE, elements);
            return ctx.replace_with_new_inst(
                inst, aggregate, CombineKind::VECTOR_AGG);
        }
    }
    return false;
}

[[nodiscard]] bool try_aggregate(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::AGGREGATE || inst->operand_count() == 0u) {
        return false;
    }
    auto *type = inst->type();
    if (type == nullptr) { return false; }
    // Identity reconstruction: AGGREGATE(EXTRACT(v, 0), ..., EXTRACT(v, N-1)) -> v
    if (type->is_vector() || type->is_array() || type->is_matrix() ||
        type->is_structure()) {
        size_t expected = type->is_structure() ?
                              type->members().size() :
                              static_cast<size_t>(type->dimension());
        if (inst->operand_count() == expected) {
            Value *common_source = nullptr;
            bool all_match = true;
            for (size_t i = 0u; i < expected; ++i) {
                auto *operand = inst->operand(i);
                if (operand == nullptr || !operand->isa<ArithmeticInst>()) {
                    all_match = false;
                    break;
                }
                auto *extract = static_cast<ArithmeticInst *>(operand);
                if (!extract->is_linked() ||
                    extract->op() != ArithmeticOp::EXTRACT ||
                    extract->operand_count() != 2u) {
                    all_match = false;
                    break;
                }
                auto *source = extract->operand(0);
                size_t index = 0u;
                if (source == nullptr || source->type() != type ||
                    !decode_constant_index(extract->operand(1), index) ||
                    index != i) {
                    all_match = false;
                    break;
                }
                if (common_source == nullptr) {
                    common_source = source;
                } else if (common_source != source) {
                    all_match = false;
                    break;
                }
            }
            if (all_match && common_source != nullptr) {
                return ctx.collapse_to_value(
                    inst, common_source, CombineKind::VECTOR_AGG);
            }
        }
    }
    // Vector AGGREGATE(EXTRACT(v, i0), ...) -> SHUFFLE(v, i0, ...)
    if (type->is_vector() && inst->operand_count() == type->dimension()) {
        Value *common_source = nullptr;
        luisa::vector<size_t> indices;
        indices.reserve(inst->operand_count());
        bool all_match = true;
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            auto *operand = inst->operand(i);
            if (operand == nullptr || !operand->isa<ArithmeticInst>()) {
                all_match = false;
                break;
            }
            auto *extract = static_cast<ArithmeticInst *>(operand);
            if (!extract->is_linked() ||
                extract->op() != ArithmeticOp::EXTRACT ||
                extract->operand_count() != 2u) {
                all_match = false;
                break;
            }
            auto *source = extract->operand(0);
            if (source == nullptr || source->type() == nullptr ||
                !source->type()->is_vector() ||
                source->type()->element() != type->element()) {
                all_match = false;
                break;
            }
            size_t index = 0u;
            if (!decode_constant_index(extract->operand(1), index) ||
                index >= source->type()->dimension()) {
                all_match = false;
                break;
            }
            if (common_source == nullptr) {
                common_source = source;
            } else if (common_source != source) {
                all_match = false;
                break;
            }
            indices.emplace_back(index);
        }
        if (all_match && common_source != nullptr) {
            luisa::vector<Value *> operands;
            operands.reserve(1u + indices.size());
            operands.emplace_back(common_source);
            for (auto index : indices) {
                auto *index_const = create_scalar_index_constant(
                    ctx.module, index);
                if (index_const == nullptr) { return false; }
                operands.emplace_back(index_const);
            }
            ctx.builder.set_insertion_point(inst);
            auto *shuffle = ctx.builder.call(
                type, ArithmeticOp::SHUFFLE, operands);
            return ctx.replace_with_new_inst(
                inst, shuffle, CombineKind::VECTOR_AGG);
        }
    }
    return false;
}

[[nodiscard]] bool try_shuffle(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::SHUFFLE || inst->operand_count() < 2u) {
        return false;
    }
    auto *type = inst->type();
    auto *base = inst->operand(0);
    if (type == nullptr || !type->is_vector() || base == nullptr ||
        base->type() == nullptr || !base->type()->is_vector()) {
        return false;
    }
    auto dim = type->dimension();
    if (inst->operand_count() != dim + 1u) { return false; }
    auto base_dim = base->type()->dimension();
    luisa::vector<size_t> indices(dim, 0u);
    for (uint32_t i = 0u; i < dim; ++i) {
        if (!decode_constant_index(inst->operand(1u + i), indices[i]) ||
            indices[i] >= base_dim) {
            return false;
        }
    }
    // Identity shuffle
    if (base->type() == type) {
        bool identity = true;
        for (uint32_t i = 0u; i < dim; ++i) {
            if (indices[i] != i) {
                identity = false;
                break;
            }
        }
        if (identity) {
            return ctx.collapse_to_value(
                inst, base, CombineKind::VECTOR_AGG);
        }
    }
    // Compose nested shuffles: shuffle(shuffle(v, m1), m2)
    if (base->isa<ArithmeticInst>()) {
        auto *inner = static_cast<ArithmeticInst *>(base);
        if (!inner->is_linked() || inner->op() != ArithmeticOp::SHUFFLE ||
            inner->type() != base->type() ||
            inner->operand_count() != base_dim + 1u) {
            return false;
        }
        auto *inner_base = inner->operand(0);
        if (inner_base == nullptr || inner_base->type() == nullptr ||
            !inner_base->type()->is_vector()) {
            return false;
        }
        auto inner_base_dim = inner_base->type()->dimension();
        luisa::vector<size_t> inner_indices(base_dim, 0u);
        for (uint32_t i = 0u; i < base_dim; ++i) {
            if (!decode_constant_index(
                    inner->operand(1u + i), inner_indices[i]) ||
                inner_indices[i] >= inner_base_dim) {
                return false;
            }
        }
        luisa::vector<Value *> operands;
        operands.reserve(1u + dim);
        operands.emplace_back(inner_base);
        for (uint32_t i = 0u; i < dim; ++i) {
            auto composed = inner_indices[indices[i]];
            auto *index_const = create_scalar_index_constant(
                ctx.module, composed);
            if (index_const == nullptr) { return false; }
            operands.emplace_back(index_const);
        }
        ctx.builder.set_insertion_point(inst);
        auto *shuffle = ctx.builder.call(
            type, ArithmeticOp::SHUFFLE, operands);
        return ctx.replace_with_new_inst(
            inst, shuffle, CombineKind::VECTOR_AGG);
    }
    return false;
}

[[nodiscard]] bool try_matrix(
    Context &ctx, ArithmeticInst *inst) noexcept {
    auto op = inst->op();
    if (op == ArithmeticOp::MATRIX_TRANSPOSE && inst->operand_count() == 1u) {
        auto *operand = inst->operand(0);
        if (operand == nullptr || !operand->isa<ArithmeticInst>()) {
            return false;
        }
        auto *inner = static_cast<ArithmeticInst *>(operand);
        if (inner->is_linked() &&
            inner->op() == ArithmeticOp::MATRIX_TRANSPOSE &&
            inner->operand_count() == 1u && inner->type() == inst->type()) {
            return ctx.collapse_to_value(
                inst, inner->operand(0), CombineKind::VECTOR_AGG);
        }
        return false;
    }
    if (op == ArithmeticOp::MATRIX_COMP_NEG && inst->operand_count() == 1u) {
        auto *operand = inst->operand(0);
        if (operand == nullptr || !operand->isa<ArithmeticInst>()) {
            return false;
        }
        auto *inner = static_cast<ArithmeticInst *>(operand);
        if (inner->is_linked() &&
            inner->op() == ArithmeticOp::MATRIX_COMP_NEG &&
            inner->operand_count() == 1u && inner->type() == inst->type()) {
            return ctx.collapse_to_value(
                inst, inner->operand(0), CombineKind::VECTOR_AGG);
        }
        return false;
    }
    if (op == ArithmeticOp::MATRIX_LINALG_MUL &&
        inst->operand_count() == 2u && ctx.options.enable_fast_math) {
        auto *lhs = inst->operand(0);
        auto *rhs = inst->operand(1);
        if (is_identity_matrix_value(lhs) &&
            rhs != nullptr && rhs->type() == inst->type()) {
            return ctx.collapse_to_value(
                inst, rhs, CombineKind::VECTOR_AGG);
        }
        if (is_identity_matrix_value(rhs) &&
            lhs != nullptr && lhs->type() == inst->type()) {
            return ctx.collapse_to_value(
                inst, lhs, CombineKind::VECTOR_AGG);
        }
    }
    return false;
}

[[nodiscard]] Value *collect_gep_indices(
    GEPInst *gep, luisa::vector<Value *> &indices) noexcept {
    auto *base = gep->base();
    Value *origin = base;
    if (base != nullptr && base->isa<GEPInst>()) {
        auto *base_gep = static_cast<GEPInst *>(base);
        if (base_gep->metadata_list().empty()) {
            origin = collect_gep_indices(base_gep, indices);
        }
    }
    for (size_t i = 0u; i < gep->index_count(); ++i) {
        indices.emplace_back(gep->index(i));
    }
    return origin;
}

[[nodiscard]] Value *simplify_zero_index_expr(Value *value) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) {
        return nullptr;
    }
    auto *arith = static_cast<ArithmeticInst *>(value);
    if (!arith->is_linked() || arith->operand_count() != 2u) {
        return nullptr;
    }
    auto *type = arith->type();
    if (type == nullptr || !type->is_scalar() || !is_int_arith_type(type)) {
        return nullptr;
    }
    auto *lhs = arith->operand(0);
    auto *rhs = arith->operand(1);
    switch (arith->op()) {
        case ArithmeticOp::BINARY_ADD:
            if (int_constant_all_zero(rhs)) { return lhs; }
            if (int_constant_all_zero(lhs)) { return rhs; }
            break;
        case ArithmeticOp::BINARY_SUB:
            if (int_constant_all_zero(rhs)) { return lhs; }
            break;
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
            if (int_constant_all_zero(rhs)) { return lhs; }
            if (int_constant_all_zero(lhs)) { return rhs; }
            break;
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT:
            if (int_constant_all_zero(rhs)) { return lhs; }
            break;
        default: break;
    }
    return nullptr;
}

}// namespace inst_combine_agg_detail

bool simplify_vector_agg_arith(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return false; }
    if (!ctx.options.fold_vector_and_aggregate) { return false; }
    using namespace inst_combine_agg_detail;
    switch (inst->op()) {
        case ArithmeticOp::EXTRACT: return try_extract(ctx, inst);
        case ArithmeticOp::INSERT: return try_insert(ctx, inst);
        case ArithmeticOp::AGGREGATE: return try_aggregate(ctx, inst);
        case ArithmeticOp::SHUFFLE: return try_shuffle(ctx, inst);
        case ArithmeticOp::MATRIX_TRANSPOSE:
        case ArithmeticOp::MATRIX_COMP_NEG:
        case ArithmeticOp::MATRIX_LINALG_MUL: return try_matrix(ctx, inst);
        default: return false;
    }
}

bool simplify_gep(Context &ctx, GEPInst *gep) noexcept {
    if (gep == nullptr || !gep->is_linked()) { return false; }
    if (!ctx.options.fold_gep_arithmetic) { return false; }
    using namespace inst_combine_agg_detail;
    if (gep->index_count() == 0u) {
        auto *base = gep->base();
        if (base != nullptr && base->type() == gep->type()) {
            return ctx.collapse_to_value(gep, base, CombineKind::GEP);
        }
        return false;
    }
    if (gep->base() != nullptr && gep->base()->isa<GEPInst>()) {
        luisa::vector<Value *> flat_indices;
        auto *old_base = gep->base();
        auto *origin = collect_gep_indices(gep, flat_indices);
        if (origin != old_base && origin != nullptr) {
            gep->set_operand_count(1u + flat_indices.size());
            gep->set_operand(0u, origin);
            for (size_t i = 0u; i < flat_indices.size(); ++i) {
                gep->set_operand(1u + i, flat_indices[i]);
            }
            ctx.notify_use_decreased(old_base);
            ctx.note_in_place(gep, CombineKind::GEP);
            return true;
        }
    }
    for (size_t i = 0u; i < gep->index_count(); ++i) {
        auto *index = gep->index(i);
        auto *simplified = simplify_zero_index_expr(index);
        if (simplified != nullptr && simplified != index &&
            simplified->type() == index->type()) {
            gep->set_index(i, simplified);
            ctx.notify_use_decreased(index);
            ctx.note_in_place(gep, CombineKind::GEP);
            return true;
        }
    }
    return false;
}

}// namespace luisa::compute::xir::inst_combine_detail
