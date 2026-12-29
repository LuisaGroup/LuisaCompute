#include <luisa/xir/passes/load_store_vectorizer.h>
#include <luisa/xir/passes/integer_alignment.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>

#include <luisa/ast/type.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>

#include "helpers.h"
#include "memory_ssa_internal.h"

namespace luisa::compute::xir {
namespace load_store_vectorizer_detail {

// ---------------------------------------------------------------------------
// Scalar / vector type helpers
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr bool is_power_of_two(size_t value) noexcept {
    return value != 0u && (value & (value - 1u)) == 0u;
}

[[nodiscard]] constexpr uint64_t bit_mask(uint32_t width) noexcept {
    return width >= 64u ? ~uint64_t{0u} : ((uint64_t{1u} << width) - 1u);
}

[[nodiscard]] bool is_scalar_integer_type(const Type *type) noexcept {
    return type != nullptr && (type->is_int() || type->is_uint());
}

[[nodiscard]] bool is_offset_integer_type(
    const Type *type, uint32_t &width, bool &signed_type) noexcept {
    if (!is_scalar_integer_type(type)) { return false; }
    auto bytes = type->size();
    if (bytes != 1u && bytes != 2u && bytes != 4u && bytes != 8u) {
        return false;
    }
    width = static_cast<uint32_t>(bytes * 8u);
    signed_type = type->is_int();
    return true;
}

[[nodiscard]] bool is_vectorizable_scalar_type(
    const Type *type, const LoadStoreVectorizerOptions &options) noexcept {
    if (type == nullptr || !type->is_scalar() ||
        !type->is_arithmetic() || type->is_bool()) {
        return false;
    }
    switch (type->tag()) {
        case Type::Tag::FLOAT32:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::FLOAT64:
        case Type::Tag::INT64:
        case Type::Tag::UINT64: return true;
        case Type::Tag::FLOAT16:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::INT8:
        case Type::Tag::UINT8: return options.allow_subword_pack;
        default: return false;
    }
}

[[nodiscard]] bool is_four_byte_scalar_type(const Type *type) noexcept {
    return type != nullptr && type->is_scalar() && !type->is_bool() &&
           (type->is_float32() || type->is_int32() || type->is_uint32());
}

[[nodiscard]] bool decode_constant_bits(
    const Value *value, uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (!is_scalar_integer_type(type)) { return false; }
    switch (type->tag()) {
        case Type::Tag::INT8:
            bits = static_cast<uint8_t>(constant->as<int8_t>());
            return true;
        case Type::Tag::UINT8:
            bits = constant->as<uint8_t>();
            return true;
        case Type::Tag::INT16:
            bits = static_cast<uint16_t>(constant->as<int16_t>());
            return true;
        case Type::Tag::UINT16:
            bits = constant->as<uint16_t>();
            return true;
        case Type::Tag::INT32:
            bits = static_cast<uint32_t>(constant->as<int32_t>());
            return true;
        case Type::Tag::UINT32:
            bits = constant->as<uint32_t>();
            return true;
        case Type::Tag::INT64:
            bits = static_cast<uint64_t>(constant->as<int64_t>());
            return true;
        case Type::Tag::UINT64:
            bits = constant->as<uint64_t>();
            return true;
        default: return false;
    }
}

[[nodiscard]] Constant *create_integer_constant(
    Module *module, const Type *type, uint64_t value) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::INT8: {
            auto v = static_cast<int8_t>(value);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT8: {
            auto v = static_cast<uint8_t>(value);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT16: {
            auto v = static_cast<int16_t>(value);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT16: {
            auto v = static_cast<uint16_t>(value);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT32: {
            auto v = static_cast<int32_t>(value);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT32: {
            auto v = static_cast<uint32_t>(value);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT64: {
            auto v = static_cast<int64_t>(value);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT64: {
            auto v = value;
            return module->create_constant(type, &v);
        }
        default: return nullptr;
    }
}

[[nodiscard]] uint64_t max_value_for_offset_type(
    const Type *offset_type, bool &valid) noexcept {
    valid = true;
    if (offset_type == nullptr) {
        return static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    }
    if (!is_scalar_integer_type(offset_type)) {
        valid = false;
        return 0u;
    }
    auto width = static_cast<uint32_t>(offset_type->size() * 8u);
    if (offset_type->is_int()) {
        if (width >= 64u) {
            return static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        }
        return (uint64_t{1u} << (width - 1u)) - 1u;
    }
    if (width >= 64u) {
        return static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    }
    return (uint64_t{1u} << width) - 1u;
}

// ---------------------------------------------------------------------------
// Affine offset normalization (exact modulo the offset type's bit width)
// ---------------------------------------------------------------------------

struct AffineTerm {
    const Value *atom{nullptr};
    uint64_t coefficient{0u};
};

struct AffineForm {
    luisa::vector<AffineTerm> terms;
    uint64_t constant_bits{0u};
    uint32_t bit_width{32u};
    bool signed_type{false};
    bool valid{false};
};

class AffineDecomposer {

public:
    uint32_t width{32u};
    bool signed_type{false};
    uint64_t mask{~uint64_t{0u}};
    uint64_t constant{0u};
    luisa::vector<AffineTerm> terms;
    uint32_t budget{96u};

    [[nodiscard]] bool collect(
        const Value *value, uint64_t scale, uint32_t depth) noexcept {
        if (budget == 0u || depth > 24u) { return false; }
        --budget;
        if (value == nullptr) { return false; }
        if (scale == 0u) { return true; }
        auto *type = value->type();
        if (type == nullptr) { return false; }
        uint64_t bits = 0u;
        if (value->isa<Constant>()) {
            if (!decode_constant_bits(value, bits)) { return false; }
            if (type->size() * 8u != width) { return false; }
            constant = (constant + (bits & mask) * scale) & mask;
            return true;
        }
        if (!(type->is_int() || type->is_uint()) ||
            type->size() * 8u != width) {
            return false;
        }
        if (!value->isa<Instruction>()) {
            terms.emplace_back(AffineTerm{value, scale});
            return true;
        }
        auto *inst = static_cast<const Instruction *>(value);
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<const ArithmeticInst *>(inst);
            switch (arith->op()) {
                case ArithmeticOp::BINARY_ADD:
                    if (arith->operand_count() != 2u) { break; }
                    return collect(arith->operand(0u), scale, depth + 1u) &&
                           collect(arith->operand(1u), scale, depth + 1u);
                case ArithmeticOp::BINARY_SUB:
                    if (arith->operand_count() != 2u) { break; }
                    return collect(arith->operand(0u), scale, depth + 1u) &&
                           collect(arith->operand(1u),
                                   (uint64_t{0u} - scale) & mask,
                                   depth + 1u);
                case ArithmeticOp::BINARY_MUL: {
                    if (arith->operand_count() != 2u) { break; }
                    auto *lhs = arith->operand(0u);
                    auto *rhs = arith->operand(1u);
                    uint64_t lhs_bits = 0u;
                    uint64_t rhs_bits = 0u;
                    auto lhs_const = lhs != nullptr && lhs->isa<Constant>() &&
                                     decode_constant_bits(lhs, lhs_bits);
                    auto rhs_const = rhs != nullptr && rhs->isa<Constant>() &&
                                     decode_constant_bits(rhs, rhs_bits);
                    if (lhs_const && rhs_const) {
                        auto product = ((lhs_bits & mask) * (rhs_bits & mask)) & mask;
                        constant = (constant + product * scale) & mask;
                        return true;
                    }
                    if (lhs_const) {
                        return collect(rhs, (scale * (lhs_bits & mask)) & mask,
                                       depth + 1u);
                    }
                    if (rhs_const) {
                        return collect(lhs, (scale * (rhs_bits & mask)) & mask,
                                       depth + 1u);
                    }
                    break;
                }
                case ArithmeticOp::BINARY_SHIFT_LEFT: {
                    if (arith->operand_count() != 2u) { break; }
                    uint64_t shift = 0u;
                    if (!try_decode_constant_nonnegative_integer(
                            arith->operand(1u), shift) ||
                        shift >= width) {
                        break;
                    }
                    auto factor = (uint64_t{1u} << shift) & mask;
                    return collect(arith->operand(0u),
                                   (scale * factor) & mask, depth + 1u);
                }
                case ArithmeticOp::BINARY_BIT_OR: {
                    if (arith->operand_count() != 2u) { break; }
                    auto *lhs = arith->operand(0u);
                    auto *rhs = arith->operand(1u);
                    uint64_t lhs_bits = 0u;
                    uint64_t rhs_bits = 0u;
                    auto lhs_const = lhs != nullptr && lhs->isa<Constant>() &&
                                     decode_constant_bits(lhs, lhs_bits);
                    auto rhs_const = rhs != nullptr && rhs->isa<Constant>() &&
                                     decode_constant_bits(rhs, rhs_bits);
                    if (lhs_const && rhs_const) {
                        auto combined = ((lhs_bits | rhs_bits) & mask) * scale;
                        constant = (constant + combined) & mask;
                        return true;
                    }
                    const Value *dynamic = nullptr;
                    uint64_t constant_bits_part = 0u;
                    if (lhs_const) {
                        dynamic = rhs;
                        constant_bits_part = lhs_bits & mask;
                    } else if (rhs_const) {
                        dynamic = lhs;
                        constant_bits_part = rhs_bits & mask;
                    }
                    if (dynamic != nullptr) {
                        auto known = compute_known_bits(dynamic);
                        if (known.bit_width == width &&
                            ((constant_bits_part & ~known.zero) & mask) == 0u) {
                            if (!collect(dynamic, scale, depth + 1u)) {
                                return false;
                            }
                            constant = (constant +
                                        constant_bits_part * scale) &
                                       mask;
                            return true;
                        }
                    }
                    break;
                }
                default: break;
            }
            terms.emplace_back(AffineTerm{inst, scale});
            return true;
        }
        if (inst->isa<CastInst>()) {
            auto *cast = static_cast<const CastInst *>(inst);
            auto *source = cast->value();
            auto *source_type = source == nullptr ? nullptr : source->type();
            if (source_type != nullptr &&
                (source_type->is_int() || source_type->is_uint()) &&
                source_type->size() == type->size()) {
                return collect(source, scale, depth + 1u);
            }
        }
        terms.emplace_back(AffineTerm{inst, scale});
        return true;
    }
};

[[nodiscard]] bool decompose_affine(
    const Value *offset_value, AffineForm &out) noexcept {
    out = AffineForm{};
    if (offset_value == nullptr) { return false; }
    uint32_t width = 0u;
    bool signed_type = false;
    if (!is_offset_integer_type(offset_value->type(), width, signed_type)) {
        return false;
    }
    out.bit_width = width;
    out.signed_type = signed_type;
    out.valid = true;
    AffineDecomposer decomposer;
    decomposer.width = width;
    decomposer.signed_type = signed_type;
    decomposer.mask = bit_mask(width);
    if (!decomposer.collect(offset_value, 1u, 0u)) {
        out.terms.emplace_back(AffineTerm{offset_value, 1u});
        out.constant_bits = 0u;
        return true;
    }
    std::sort(decomposer.terms.begin(), decomposer.terms.end(),
              [](const AffineTerm &a, const AffineTerm &b) noexcept {
                  return std::less<const Value *>{}(a.atom, b.atom);
              });
    for (size_t i = 0u; i < decomposer.terms.size();) {
        auto *atom = decomposer.terms[i].atom;
        uint64_t coefficient = 0u;
        while (i < decomposer.terms.size() &&
               decomposer.terms[i].atom == atom) {
            coefficient = (coefficient + decomposer.terms[i].coefficient) &
                          decomposer.mask;
            ++i;
        }
        if (coefficient != 0u) {
            out.terms.emplace_back(AffineTerm{atom, coefficient});
        }
    }
    out.constant_bits = decomposer.constant & decomposer.mask;
    return true;
}

[[nodiscard]] bool decode_int64_offset(
    const AffineForm &form, int64_t &out) noexcept {
    auto bits = form.constant_bits & bit_mask(form.bit_width);
    if (form.bit_width >= 64u) {
        if (form.signed_type) {
            out = static_cast<int64_t>(bits);
            return true;
        }
        if (bits > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(bits);
        return true;
    }
    if (form.signed_type) {
        auto sign_bit = uint64_t{1u} << (form.bit_width - 1u);
        if ((bits & sign_bit) != 0u) {
            bits |= ~bit_mask(form.bit_width);
        }
    }
    out = static_cast<int64_t>(bits);
    return true;
}

[[nodiscard]] bool build_offset_form(
    const Value *offset_operand, AffineForm &form, int64_t &offset) noexcept {
    if (!decompose_affine(offset_operand, form)) { return false; }
    if (!decode_int64_offset(form, offset)) {
        form.terms.clear();
        form.constant_bits = 0u;
        form.terms.emplace_back(AffineTerm{offset_operand, 1u});
        form.valid = true;
        offset = 0;
    }
    return true;
}

[[nodiscard]] size_t affine_form_alignment(
    const AffineForm &form, const AlignmentAnalysis &alignment,
    const Instruction *context, size_t need) noexcept {
    if (need <= 1u) { return need; }
    auto result = static_cast<size_t>(std::gcd(
        form.constant_bits, static_cast<uint64_t>(need)));
    if (result == 0u || result > need) { result = need; }
    for (auto &&term : form.terms) {
        if (result <= 1u) { break; }
        auto atom_alignment =
            alignment.guaranteed_alignment(term.atom, context, need);
        if (atom_alignment == 0u) { atom_alignment = 1u; }
        auto trailing_zeros =
            static_cast<uint32_t>(std::countr_zero(term.coefficient));
        auto term_alignment = std::min(atom_alignment, need);
        for (uint32_t i = 0u;
             i < trailing_zeros && term_alignment < need; ++i) {
            if (term_alignment > need / 2u) {
                term_alignment = need;
            } else {
                term_alignment = std::min(need, term_alignment * 2u);
            }
        }
        result = std::min(result, term_alignment);
    }
    return static_cast<size_t>(result);
}

[[nodiscard]] bool is_affine_offset_aligned_and_nowrap(
    const AffineForm &form, int64_t constant_offset,
    const Type *offset_type, size_t span_bytes, size_t required_alignment,
    const Instruction *context, const AlignmentAnalysis &alignment,
    bool allow_unaligned) noexcept {
    if (!form.valid || span_bytes == 0u || required_alignment == 0u ||
        !is_power_of_two(required_alignment)) {
        return false;
    }
    uint32_t width = 0u;
    bool signed_type = false;
    if (!is_offset_integer_type(offset_type, width, signed_type)) {
        return false;
    }
    if (form.bit_width != width) { return false; }
    if (form.terms.empty()) {
        if (constant_offset < 0) { return false; }
        auto c = static_cast<uint64_t>(constant_offset);
        auto valid_type = false;
        auto max_value = max_value_for_offset_type(offset_type, valid_type);
        if (!valid_type || c > max_value) { return false; }
        if (span_bytes - 1u > max_value - c) { return false; }
        if (!allow_unaligned && (c % required_alignment) != 0u) {
            return false;
        }
        return true;
    }
    auto span_alignment = std::bit_ceil(span_bytes);
    if (span_alignment == 0u || !is_power_of_two(span_alignment)) {
        return false;
    }
    auto required = std::max(required_alignment, span_alignment);
    if (static_cast<uint32_t>(std::countr_zero(required)) > width) {
        return false;
    }
    auto c = static_cast<uint64_t>(constant_offset);
    if ((c & (required - 1u)) != 0u) { return false; }
    auto overall = affine_form_alignment(
        form, alignment, context, required);
    return overall >= required;
}

[[nodiscard]] bool is_affine_index_aligned_and_nowrap(
    const AffineForm &form, int64_t index_offset,
    const Type *offset_type, uint32_t lanes, size_t array_size,
    const Instruction *context, const AlignmentAnalysis &alignment) noexcept {
    if (!form.valid || lanes == 0u || !is_power_of_two(lanes)) {
        return false;
    }
    uint32_t width = 0u;
    bool signed_type = false;
    if (!is_offset_integer_type(offset_type, width, signed_type)) {
        return false;
    }
    if (form.bit_width != width) { return false; }
    if (form.terms.empty()) {
        if (index_offset < 0) { return false; }
        auto c = static_cast<uint64_t>(index_offset);
        if ((c % lanes) != 0u) { return false; }
        auto valid_type = false;
        auto max_value = max_value_for_offset_type(offset_type, valid_type);
        if (!valid_type || c > max_value) { return false; }
        if (lanes - 1u > max_value - c) { return false; }
        if (c > array_size || lanes > array_size - c) { return false; }
        return true;
    }
    if (static_cast<uint32_t>(std::countr_zero(lanes)) > width) {
        return false;
    }
    auto c = static_cast<uint64_t>(index_offset);
    if ((c & (lanes - 1u)) != 0u) { return false; }
    auto overall = affine_form_alignment(
        form, alignment, context, lanes);
    return overall >= lanes;
}

// ---------------------------------------------------------------------------
// Reordering / hazard / SSA helpers
// ---------------------------------------------------------------------------

[[nodiscard]] bool is_barrier_instruction(
    Instruction *inst, const FunctionAttrsAnalysis *attrs) noexcept {
    if (inst == nullptr) { return true; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ATOMIC:
        case DerivedInstructionTag::THREAD_GROUP:
        case DerivedInstructionTag::CLOCK:
        case DerivedInstructionTag::PRINT:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::ASSUME:
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::OUTLINE:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE:
            return true;
        case DerivedInstructionTag::CALL: {
            if (attrs == nullptr) { return true; }
            auto *call = static_cast<CallInst *>(inst);
            auto *fx = attrs->get(call->callee());
            if (fx == nullptr) { return true; }
            return fx->is_volatile_or_sync ||
                   fx->is_convergent ||
                   fx->may_not_return;
        }
        default: break;
    }
    return get_memory_info(inst, attrs).is_volatile;
}

[[nodiscard]] bool member_contains(
    const luisa::vector<const Instruction *> &members,
    const Instruction *inst) noexcept {
    for (auto *member : members) {
        if (member == inst) { return true; }
    }
    return false;
}

[[nodiscard]] bool check_intervening_hazards(
    const luisa::vector<Instruction *> &block_instructions,
    uint32_t lo, uint32_t hi,
    const luisa::vector<const Instruction *> &member_insts,
    bool is_load_chain,
    const FunctionAttrsAnalysis *attrs) noexcept {
    if (lo >= hi || hi >= block_instructions.size()) { return false; }
    for (uint32_t pos = lo + 1u; pos < hi; ++pos) {
        auto *mid = block_instructions[pos];
        if (member_contains(member_insts, mid)) { continue; }
        if (is_barrier_instruction(mid, attrs)) { return false; }
        if (mid->isa<CallInst>()) {
            auto *call = static_cast<CallInst *>(mid);
            for (auto *member : member_insts) {
                auto *query = const_cast<Instruction *>(member);
                if (is_load_chain) {
                    if (memory_ssa_call_may_write_aliasing(query, call, attrs)) {
                        return false;
                    }
                } else {
                    if (memory_ssa_call_may_write_aliasing(query, call, attrs) ||
                        memory_ssa_call_may_read_aliasing(query, call, attrs)) {
                        return false;
                    }
                }
            }
            continue;
        }
        auto info = get_memory_info(mid, attrs);
        if (is_load_chain) {
            if (!info.writes_memory()) { continue; }
        } else {
            if (!info.reads_memory() && !info.writes_memory()) { continue; }
        }
        for (auto *member : member_insts) {
            if (alias_analysis_query(
                    mid, const_cast<Instruction *>(member)) !=
                AliasResult::NoAlias) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] bool value_available_before(
    const Value *value, const BasicBlock *block,
    const luisa::unordered_map<const Instruction *, uint32_t> &positions,
    uint32_t insert_pos,
    const luisa::vector<const Instruction *> &member_insts) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *inst = static_cast<const Instruction *>(value);
    if (member_contains(member_insts, inst)) { return false; }
    auto *def_block = inst->parent_block();
    if (def_block == nullptr) { return false; }
    if (def_block == block) {
        auto iter = positions.find(inst);
        if (iter == positions.end()) { return false; }
        return iter->second < insert_pos;
    }
    // Valid SSA guarantees a value defined in another block dominates this
    // block as a whole.
    return true;
}

[[nodiscard]] bool instruction_operands_available(
    const Instruction *inst, const BasicBlock *block,
    const luisa::unordered_map<const Instruction *, uint32_t> &positions,
    uint32_t insert_pos,
    const luisa::vector<const Instruction *> &member_insts) noexcept {
    if (inst == nullptr) { return false; }
    for (size_t i = 0u; i < inst->operand_count(); ++i) {
        if (!value_available_before(
                inst->operand(i), block, positions,
                insert_pos, member_insts)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool no_user_before(
    const luisa::vector<const Instruction *> &member_insts,
    const BasicBlock *block,
    const luisa::unordered_map<const Instruction *, uint32_t> &positions,
    uint32_t anchor_pos) noexcept {
    for (auto *member : member_insts) {
        auto *mutable_member = const_cast<Instruction *>(member);
        for (auto *use : mutable_member->use_list()) {
            if (use == nullptr) { continue; }
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto *user_inst = static_cast<Instruction *>(user);
            if (member_contains(member_insts, user_inst)) { continue; }
            if (user_inst->parent_block() != block) { continue; }
            auto iter = positions.find(user_inst);
            if (iter != positions.end() && iter->second < anchor_pos) {
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Byte-addressed domain vectorization
// ---------------------------------------------------------------------------

enum class ByteDomain : uint8_t {
    ByteBuffer = 0u,
    BindlessByteBuffer = 1u,
    DeviceAddress = 2u,
};

struct ByteAccessRecord {
    Instruction *inst{nullptr};
    bool is_load{false};
    ByteDomain domain{ByteDomain::ByteBuffer};
    const Type *element_type{nullptr};
    const Type *offset_type{nullptr};
    Value *resource0{nullptr};
    Value *resource1{nullptr};
    BindlessResourceAccess bindless_access{};
    AffineForm offset_form;
    int64_t offset{0};
    uint32_t pos{0};
    bool consumed{false};
};

struct GroupKey {
    bool is_load{false};
    uint8_t domain{0u};
    const Type *element_bucket{nullptr};
    const Type *offset_type{nullptr};
    const Value *resource0{nullptr};
    const Value *resource1{nullptr};
    uint8_t bindless_access{0u};
    luisa::vector<AffineTerm> terms;
};

[[nodiscard]] GroupKey make_group_key(
    const ByteAccessRecord &record, const Type *element_bucket) noexcept {
    GroupKey key;
    key.is_load = record.is_load;
    key.domain = static_cast<uint8_t>(record.domain);
    key.element_bucket = element_bucket;
    key.offset_type = record.offset_type;
    key.resource0 = record.resource0;
    key.resource1 = record.resource1;
    key.bindless_access = record.bindless_access.encoded();
    key.terms = record.offset_form.terms;
    return key;
}

[[nodiscard]] bool group_key_less(
    const GroupKey &a, const GroupKey &b) noexcept {
    if (a.is_load != b.is_load) { return a.is_load < b.is_load; }
    if (a.domain != b.domain) { return a.domain < b.domain; }
    auto ptr_less = [](const void *lhs, const void *rhs) noexcept {
        return std::less<const void *>{}(lhs, rhs);
    };
    if (a.element_bucket != b.element_bucket) {
        return ptr_less(a.element_bucket, b.element_bucket);
    }
    if (a.offset_type != b.offset_type) {
        return ptr_less(a.offset_type, b.offset_type);
    }
    if (a.resource0 != b.resource0) {
        return ptr_less(a.resource0, b.resource0);
    }
    if (a.resource1 != b.resource1) {
        return ptr_less(a.resource1, b.resource1);
    }
    if (a.bindless_access != b.bindless_access) {
        return a.bindless_access < b.bindless_access;
    }
    if (a.terms.size() != b.terms.size()) {
        return a.terms.size() < b.terms.size();
    }
    for (size_t i = 0u; i < a.terms.size(); ++i) {
        if (a.terms[i].atom != b.terms[i].atom) {
            return ptr_less(a.terms[i].atom, b.terms[i].atom);
        }
        if (a.terms[i].coefficient != b.terms[i].coefficient) {
            return a.terms[i].coefficient < b.terms[i].coefficient;
        }
    }
    return false;
}

[[nodiscard]] bool group_key_equal(
    const GroupKey &a, const GroupKey &b) noexcept {
    return !group_key_less(a, b) && !group_key_less(b, a);
}

struct VectorCandidate {
    uint32_t lanes{0u};
    size_t span{0u};
    const Type *vector_type{nullptr};
    size_t required_alignment{0u};
};

void collect_vector_candidates(
    const Type *element_type, const LoadStoreVectorizerOptions &options,
    luisa::vector<VectorCandidate> &out) noexcept {
    out.clear();
    if (element_type == nullptr || !element_type->is_scalar()) { return; }
    auto element_size = element_type->size();
    if (element_size == 0u || !is_power_of_two(element_size)) { return; }
    for (uint32_t lanes : {4u, 2u}) {
        auto span = element_size * static_cast<size_t>(lanes);
        if (!is_power_of_two(span)) { continue; }
        if (span < options.min_vector_bytes ||
            span > options.max_vector_bytes || span > 64u) {
            continue;
        }
        auto *vector_type = Type::vector(element_type, lanes);
        if (vector_type == nullptr || vector_type->size() != span) {
            continue;
        }
        auto alignment = vector_type->alignment();
        if (alignment == 0u || alignment > span ||
            !is_power_of_two(alignment)) {
            continue;
        }
        out.emplace_back(VectorCandidate{
            .lanes = lanes,
            .span = span,
            .vector_type = vector_type,
            .required_alignment = alignment});
    }
}

struct ByteChainPlan {
    bool is_load{false};
    bool heterogeneous{false};
    bool used_fallback_anchor{false};
    ByteDomain domain{ByteDomain::ByteBuffer};
    uint32_t lanes{0u};
    const Type *element_type{nullptr};
    const Type *vector_type{nullptr};
    Instruction *anchor{nullptr};
    luisa::vector<ByteAccessRecord *> members;
};

void collect_byte_records(
    const luisa::vector<Instruction *> &block_instructions,
    const LoadStoreVectorizerOptions &options,
    luisa::vector<ByteAccessRecord> &records) noexcept {
    for (uint32_t pos = 0u;
         pos < static_cast<uint32_t>(block_instructions.size()); ++pos) {
        auto *inst = block_instructions[pos];
        if (inst->isa<ResourceReadInst>()) {
            auto *read = static_cast<ResourceReadInst *>(inst);
            ByteAccessRecord record{};
            record.inst = inst;
            record.is_load = true;
            record.pos = pos;
            record.bindless_access = read->bindless_access();
            const Value *offset_operand = nullptr;
            switch (read->op()) {
                case ResourceReadOp::BYTE_BUFFER_READ:
                    if (!options.vectorize_byte_buffers ||
                        read->operand_count() < 2u) {
                        continue;
                    }
                    record.domain = ByteDomain::ByteBuffer;
                    record.resource0 = read->operand(0u);
                    offset_operand = read->operand(1u);
                    record.element_type = read->type();
                    break;
                case ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
                    if (!options.vectorize_bindless_byte_buffers ||
                        read->operand_count() < 3u) {
                        continue;
                    }
                    record.domain = ByteDomain::BindlessByteBuffer;
                    record.resource0 = read->operand(0u);
                    record.resource1 = read->operand(1u);
                    offset_operand = read->operand(2u);
                    record.element_type = read->type();
                    break;
                case ResourceReadOp::DEVICE_ADDRESS_READ:
                    if (!options.vectorize_device_address ||
                        read->operand_count() < 1u) {
                        continue;
                    }
                    record.domain = ByteDomain::DeviceAddress;
                    offset_operand = read->operand(0u);
                    record.element_type = read->type();
                    break;
                default: continue;
            }
            if (record.domain != ByteDomain::DeviceAddress &&
                record.resource0 == nullptr) {
                continue;
            }
            if (record.domain == ByteDomain::BindlessByteBuffer &&
                record.resource1 == nullptr) {
                continue;
            }
            if (!is_vectorizable_scalar_type(record.element_type, options)) {
                continue;
            }
            if (offset_operand == nullptr) { continue; }
            uint32_t width = 0u;
            bool signed_type = false;
            if (!is_offset_integer_type(
                    offset_operand->type(), width, signed_type)) {
                continue;
            }
            record.offset_type = offset_operand->type();
            if (!build_offset_form(
                    offset_operand, record.offset_form, record.offset)) {
                continue;
            }
            records.emplace_back(std::move(record));
        } else if (inst->isa<ResourceWriteInst>()) {
            auto *write = static_cast<ResourceWriteInst *>(inst);
            if (!write->metadata_list().empty()) { continue; }
            auto operand_count = write->operand_count();
            ByteAccessRecord record{};
            record.inst = inst;
            record.is_load = false;
            record.pos = pos;
            record.bindless_access = write->bindless_access();
            const Value *offset_operand = nullptr;
            switch (write->op()) {
                case ResourceWriteOp::BYTE_BUFFER_WRITE:
                    if (!options.vectorize_byte_buffers ||
                        operand_count < 3u) {
                        continue;
                    }
                    record.domain = ByteDomain::ByteBuffer;
                    record.resource0 = write->operand(0u);
                    offset_operand = write->operand(1u);
                    record.element_type = write->operand(2u) == nullptr ?
                                              nullptr :
                                              write->operand(2u)->type();
                    break;
                case ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
                    if (!options.vectorize_bindless_byte_buffers ||
                        operand_count < 4u) {
                        continue;
                    }
                    record.domain = ByteDomain::BindlessByteBuffer;
                    record.resource0 = write->operand(0u);
                    record.resource1 = write->operand(1u);
                    offset_operand = write->operand(2u);
                    record.element_type = write->operand(3u) == nullptr ?
                                              nullptr :
                                              write->operand(3u)->type();
                    break;
                case ResourceWriteOp::DEVICE_ADDRESS_WRITE:
                    if (!options.vectorize_device_address ||
                        operand_count < 2u) {
                        continue;
                    }
                    record.domain = ByteDomain::DeviceAddress;
                    offset_operand = write->operand(0u);
                    record.element_type = write->operand(1u) == nullptr ?
                                              nullptr :
                                              write->operand(1u)->type();
                    break;
                default: continue;
            }
            if (record.domain != ByteDomain::DeviceAddress &&
                record.resource0 == nullptr) {
                continue;
            }
            if (record.domain == ByteDomain::BindlessByteBuffer &&
                record.resource1 == nullptr) {
                continue;
            }
            if (offset_operand == nullptr || record.element_type == nullptr) {
                continue;
            }
            if (!is_vectorizable_scalar_type(record.element_type, options)) {
                continue;
            }
            uint32_t width = 0u;
            bool signed_type = false;
            if (!is_offset_integer_type(
                    offset_operand->type(), width, signed_type)) {
                continue;
            }
            record.offset_type = offset_operand->type();
            if (!build_offset_form(
                    offset_operand, record.offset_form, record.offset)) {
                continue;
            }
            records.emplace_back(std::move(record));
        }
    }
}

struct GroupedEntry {
    GroupKey key;
    uint32_t record_index{0u};
    int64_t offset{0};
    uint32_t pos{0};
    bool heterogeneous{false};
};

void collect_group_plans(
    luisa::vector<ByteAccessRecord> &mutable_records,
    const luisa::vector<Instruction *> &block_instructions,
    const BasicBlock *block,
    const luisa::unordered_map<const Instruction *, uint32_t> &positions,
    const AlignmentAnalysis &alignment,
    const LoadStoreVectorizerOptions &options,
    bool heterogeneous_mode,
    luisa::vector<ByteChainPlan> &plans,
    const FunctionAttrsAnalysis *attrs) noexcept {
    luisa::vector<GroupedEntry> entries;
    entries.reserve(mutable_records.size());
    auto *uint32_type = Type::of<uint32_t>();
    for (uint32_t index = 0u; index < mutable_records.size(); ++index) {
        auto &&record = mutable_records[index];
        if (record.consumed) { continue; }
        if (heterogeneous_mode) {
            if (!options.allow_heterogeneous_byte_buffers) { continue; }
            if (record.domain != ByteDomain::ByteBuffer &&
                record.domain != ByteDomain::BindlessByteBuffer) {
                continue;
            }
            if (!is_four_byte_scalar_type(record.element_type)) { continue; }
            entries.emplace_back(GroupedEntry{
                .key = make_group_key(record, uint32_type),
                .record_index = index,
                .offset = record.offset,
                .pos = record.pos,
                .heterogeneous = true});
        } else {
            entries.emplace_back(GroupedEntry{
                .key = make_group_key(record, record.element_type),
                .record_index = index,
                .offset = record.offset,
                .pos = record.pos,
                .heterogeneous = false});
        }
    }
    if (entries.size() < 2u) { return; }
    std::sort(entries.begin(), entries.end(),
              [](const GroupedEntry &a, const GroupedEntry &b) noexcept {
                  if (group_key_less(a.key, b.key)) { return true; }
                  if (group_key_less(b.key, a.key)) { return false; }
                  if (a.offset != b.offset) { return a.offset < b.offset; }
                  return a.pos < b.pos;
              });

    size_t run_begin = 0u;
    while (run_begin < entries.size()) {
        size_t run_end = run_begin + 1u;
        while (run_end < entries.size() &&
               group_key_equal(entries[run_begin].key, entries[run_end].key)) {
            ++run_end;
        }
        if (run_end - run_begin >= 2u) {
            auto *element_bucket = entries[run_begin].key.element_bucket;
            luisa::vector<VectorCandidate> candidates;
            collect_vector_candidates(element_bucket, options, candidates);
            for (auto &&candidate : candidates) {
                auto element_size = element_bucket->size();
                for (size_t start = run_begin; start < run_end; ++start) {
                    auto start_record_index = entries[start].record_index;
                    auto &&start_record = mutable_records[start_record_index];
                    if (start_record.consumed) { continue; }
                    auto base_offset = entries[start].offset;
                    auto max_delta = static_cast<int64_t>(
                        element_size * (candidate.lanes - 1u));
                    if (base_offset >
                        std::numeric_limits<int64_t>::max() - max_delta) {
                        continue;
                    }
                    luisa::vector<ByteAccessRecord *> members;
                    members.reserve(candidate.lanes);
                    members.emplace_back(&mutable_records[start_record_index]);
                    auto found_all = true;
                    for (uint32_t lane = 1u;
                         lane < candidate.lanes; ++lane) {
                        auto target = base_offset +
                                      static_cast<int64_t>(element_size * lane);
                        ByteAccessRecord *found = nullptr;
                        for (size_t t = run_begin; t < run_end; ++t) {
                            auto record_index = entries[t].record_index;
                            auto &&maybe = mutable_records[record_index];
                            if (maybe.consumed) { continue; }
                            if (entries[t].offset != target) { continue; }
                            found = &maybe;
                            break;
                        }
                        if (found == nullptr) {
                            found_all = false;
                            break;
                        }
                        members.emplace_back(found);
                    }
                    if (!found_all) { continue; }
                    auto *first = members.front();
                    if (!is_affine_offset_aligned_and_nowrap(
                            first->offset_form, first->offset,
                            first->offset_type, candidate.span,
                            candidate.required_alignment,
                            first->inst, alignment,
                            options.allow_unaligned_vector_access)) {
                        continue;
                    }
                    luisa::vector<const Instruction *> member_insts;
                    member_insts.reserve(members.size());
                    uint32_t lo = std::numeric_limits<uint32_t>::max();
                    uint32_t hi = 0u;
                    auto min_pos_member = size_t{0u};
                    auto max_pos_member = size_t{0u};
                    for (size_t i = 0u; i < members.size(); ++i) {
                        auto *member_inst =
                            static_cast<const Instruction *>(members[i]->inst);
                        member_insts.emplace_back(member_inst);
                        if (members[i]->pos < lo) {
                            lo = members[i]->pos;
                            min_pos_member = i;
                        }
                        if (members[i]->pos >= hi) {
                            hi = members[i]->pos;
                            max_pos_member = i;
                        }
                    }
                      if (!check_intervening_hazards(
                              block_instructions, lo, hi,
                              member_insts, first->is_load, attrs)) {
                          continue;
                      }
                    Instruction *anchor = nullptr;
                    auto used_fallback_anchor = false;
                    if (first->is_load) {
                        if (instruction_operands_available(
                                members.front()->inst, block,
                                positions, lo, member_insts)) {
                            anchor = members[min_pos_member]->inst;
                        } else {
                            auto anchor_pos = positions.find(
                                members.front()->inst);
                            if (anchor_pos == positions.end() ||
                                !instruction_operands_available(
                                    members.front()->inst, block,
                                    positions, anchor_pos->second,
                                    member_insts) ||
                                !no_user_before(
                                    member_insts, block, positions,
                                    anchor_pos->second)) {
                                continue;
                            }
                            anchor = members.front()->inst;
                            used_fallback_anchor = anchor_pos->second > lo;
                        }
                    } else {
                        anchor = members[max_pos_member]->inst;
                        if (!instruction_operands_available(
                                members.front()->inst, block,
                                positions, hi, member_insts)) {
                            continue;
                        }
                    }
                    if (anchor == nullptr) { continue; }
                    ByteChainPlan plan;
                    plan.is_load = first->is_load;
                    plan.heterogeneous = entries[start].heterogeneous;
                    plan.used_fallback_anchor = used_fallback_anchor;
                    plan.domain = first->domain;
                    plan.lanes = candidate.lanes;
                    plan.element_type = element_bucket;
                    plan.vector_type = candidate.vector_type;
                    plan.anchor = anchor;
                    plan.members = std::move(members);
                    for (auto *member : plan.members) {
                        member->consumed = true;
                    }
                    plans.emplace_back(std::move(plan));
                }
            }
        }
        run_begin = run_end;
    }
}

void apply_byte_plan(
    Module *module, const ByteChainPlan &plan,
    LoadStoreVectorizerInfo &info) noexcept {
    XIRBuilder builder;
    builder.set_insertion_point(plan.anchor->prev());
    auto *first = plan.members.front();
    if (plan.is_load) {
        auto *first_read = static_cast<ResourceReadInst *>(first->inst);
        luisa::vector<Value *> operands;
        operands.reserve(first_read->operand_count());
        for (size_t i = 0u; i < first_read->operand_count(); ++i) {
            operands.emplace_back(first_read->operand(i));
        }
        auto *vector_read = builder.call(
            plan.vector_type, first_read->op(),
            luisa::span<Value *const>{operands.data(), operands.size()},
            first_read->bindless_access());
        for (uint32_t lane = 0u; lane < plan.lanes; ++lane) {
            auto *member = plan.members[lane];
            auto *orig = static_cast<ResourceReadInst *>(member->inst);
            auto lane_value = lane;
            auto *lane_index = module->create_constant(
                Type::of<uint32_t>(), &lane_value);
            auto *extract = builder.call(
                plan.element_type, ArithmeticOp::EXTRACT,
                {vector_read, lane_index});
            Value *replacement = extract;
            if (member->element_type != plan.element_type) {
                replacement = builder.cast_(
                    member->element_type, CastOp::BITWISE_CAST, extract);
            }
            for (auto *metadata : orig->metadata_list()) {
                replacement->metadata_list().push_front(metadata->clone());
            }
            orig->replace_all_uses_with(replacement);
        }
        for (auto *member : plan.members) {
            static_cast<void>(
                static_cast<ResourceReadInst *>(member->inst)->remove_self());
        }
        info.vectorized_load_group_count++;
        info.merged_load_count += plan.lanes;
    } else {
        auto *first_write = static_cast<ResourceWriteInst *>(first->inst);
        auto prefix_count = first_write->operand_count() - 1u;
        luisa::vector<Value *> values;
        values.reserve(plan.lanes);
        for (auto *member : plan.members) {
            auto *write =
                static_cast<ResourceWriteInst *>(member->inst);
            auto *value = write->operand(write->operand_count() - 1u);
            if (member->element_type != plan.element_type) {
                value = builder.cast_(
                    plan.element_type, CastOp::BITWISE_CAST, value);
            }
            values.emplace_back(value);
        }
        auto *aggregate = builder.call(
            plan.vector_type, ArithmeticOp::AGGREGATE, values);
        luisa::vector<Value *> operands;
        operands.reserve(prefix_count + 1u);
        for (size_t i = 0u; i < prefix_count; ++i) {
            operands.emplace_back(first_write->operand(i));
        }
        operands.emplace_back(aggregate);
        builder.call(
            first_write->op(),
            luisa::span<Value *const>{operands.data(), operands.size()},
            first_write->bindless_access());
        for (auto *member : plan.members) {
            static_cast<void>(
                static_cast<ResourceWriteInst *>(member->inst)->remove_self());
        }
        info.vectorized_store_group_count++;
        info.merged_store_count += plan.lanes;
    }
}

void vectorize_byte_block(
    Module *module, BasicBlock *block,
    const AlignmentAnalysis &alignment,
    const LoadStoreVectorizerOptions &options,
    const FunctionAttrsAnalysis *attrs,
    LoadStoreVectorizerInfo &info) noexcept {
    // Re-scan if a load chain used a fallback anchor (moving a definition
    // later in the block), so no sibling plan in the same batch can hoist a
    // user ahead of the moved definition.
    for (uint32_t round = 0u; round < 32u; ++round) {
        luisa::vector<Instruction *> instructions;
        luisa::unordered_map<const Instruction *, uint32_t> positions;
        for (auto *inst : block->instructions()) {
            positions.emplace(inst, static_cast<uint32_t>(instructions.size()));
            instructions.emplace_back(inst);
        }
        if (instructions.size() < 2u) { return; }
        luisa::vector<ByteAccessRecord> records;
        collect_byte_records(instructions, options, records);
        if (records.size() < 2u) { return; }
        luisa::vector<ByteChainPlan> plans;
          collect_group_plans(
              records, instructions, block, positions,
              alignment, options, false, plans, attrs);
          collect_group_plans(
              records, instructions, block, positions,
              alignment, options, true, plans, attrs);
        if (plans.empty()) { return; }
        auto fallback_index = plans.size();
        for (size_t i = 0u; i < plans.size(); ++i) {
            if (plans[i].used_fallback_anchor) {
                fallback_index = i;
                break;
            }
        }
        if (fallback_index < plans.size()) {
            apply_byte_plan(module, plans[fallback_index], info);
            continue;
        }
        for (auto &&plan : plans) {
            apply_byte_plan(module, plan, info);
        }
        return;
    }
}

// ---------------------------------------------------------------------------
// SHARED / LOCAL flat array promotion
// ---------------------------------------------------------------------------

struct AllocaAccessRecord {
    Instruction *inst{nullptr};
    bool is_load{false};
    GEPInst *gep{nullptr};
    Value *index{nullptr};
    const Type *index_type{nullptr};
    AffineForm index_form;
    int64_t index_offset{0};
    const BasicBlock *block{nullptr};
    uint32_t pos{0};
    bool consumed{false};
};

struct AllocaChainPlan {
    bool is_load{false};
    uint32_t lanes{0u};
    const Type *element_type{nullptr};
    const Type *vector_type{nullptr};
    Instruction *anchor{nullptr};
    luisa::vector<AllocaAccessRecord *> members;
};

struct FunctionBlockSnapshots {
    luisa::vector<const BasicBlock *> blocks;
    luisa::unordered_map<const BasicBlock *, uint32_t> block_index;
    luisa::vector<luisa::vector<Instruction *>> instructions;
    luisa::vector<luisa::unordered_map<const Instruction *, uint32_t>> positions;
};

void build_block_snapshots(
    FunctionDefinition *def, FunctionBlockSnapshots &snapshots) noexcept {
    for (auto *block : def->basic_blocks()) {
        auto index = static_cast<uint32_t>(snapshots.blocks.size());
        snapshots.block_index.emplace(block, index);
        snapshots.blocks.emplace_back(block);
        luisa::vector<Instruction *> instructions;
        luisa::unordered_map<const Instruction *, uint32_t> positions;
        for (auto *inst : block->instructions()) {
            positions.emplace(inst, static_cast<uint32_t>(instructions.size()));
            instructions.emplace_back(inst);
        }
        snapshots.instructions.emplace_back(std::move(instructions));
        snapshots.positions.emplace_back(std::move(positions));
    }
}

[[nodiscard]] bool function_has_coro_ops(FunctionDefinition *def) noexcept {
    for (auto *block : def->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CORO_SUSPEND:
                case DerivedInstructionTag::CORO_RESUME:
                case DerivedInstructionTag::CORO_TERMINATE:
                    return true;
                default: break;
            }
        }
    }
    return false;
}

[[nodiscard]] bool collect_alloca_accesses(
    AllocaInst *alloca, const Type *element_type,
    const FunctionBlockSnapshots &snapshots,
    luisa::vector<AllocaAccessRecord> &records) noexcept {
    luisa::vector<GEPInst *> geps;
    for (auto *use : alloca->use_list()) {
        if (use == nullptr) { return false; }
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *inst = static_cast<Instruction *>(user);
        if (!inst->isa<GEPInst>()) { return false; }
        auto *gep = static_cast<GEPInst *>(inst);
        if (gep->base() != alloca || gep->index_count() != 1u ||
            gep->type() != element_type) {
            return false;
        }
        geps.emplace_back(gep);
    }
    if (geps.empty()) { return false; }
    for (auto *gep : geps) {
        if (gep->use_list().empty()) { return false; }
        auto *index = gep->index(0u);
        uint32_t width = 0u;
        bool signed_type = false;
        if (index == nullptr ||
            !is_offset_integer_type(index->type(), width, signed_type)) {
            return false;
        }
        AffineForm form;
        int64_t offset = 0;
        if (!build_offset_form(index, form, offset)) { return false; }
        for (auto *use : gep->use_list()) {
            if (use == nullptr) { return false; }
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { return false; }
            auto *user_inst = static_cast<Instruction *>(user);
            auto is_load = false;
            if (user_inst->isa<LoadInst>()) {
                auto *load = static_cast<LoadInst *>(user_inst);
                if (load->variable() != gep || load->type() != element_type) {
                    return false;
                }
                is_load = true;
            } else if (user_inst->isa<StoreInst>()) {
                auto *store = static_cast<StoreInst *>(user_inst);
                if (store->variable() != gep ||
                    store->value() == nullptr ||
                    store->value()->type() != element_type ||
                    !store->metadata_list().empty()) {
                    return false;
                }
            } else {
                return false;
            }
            auto *block = user_inst->parent_block();
            if (block == nullptr) { return false; }
            auto block_iter = snapshots.block_index.find(block);
            if (block_iter == snapshots.block_index.end()) { return false; }
            auto block_id = block_iter->second;
            auto pos_iter =
                snapshots.positions[block_id].find(user_inst);
            if (pos_iter == snapshots.positions[block_id].end()) {
                return false;
            }
            AllocaAccessRecord record{};
            record.inst = user_inst;
            record.is_load = is_load;
            record.gep = gep;
            record.index = index;
            record.index_type = index->type();
            record.index_form = form;
            record.index_offset = offset;
            record.block = block;
            record.pos = pos_iter->second;
            records.emplace_back(std::move(record));
        }
    }
    return !records.empty();
}

[[nodiscard]] bool plan_alloca_for_k(
    const Type *element_type, size_t array_size, uint32_t lanes,
    const Type *vector_type,
    luisa::vector<AllocaAccessRecord> &mutable_records,
    const FunctionBlockSnapshots &snapshots,
    const AlignmentAnalysis &alignment,
    luisa::vector<AllocaChainPlan> &plans,
    const FunctionAttrsAnalysis *attrs) noexcept {
    struct Entry {
        const BasicBlock *block;
        bool is_load;
        const Type *index_type;
        luisa::vector<AffineTerm> terms;
        uint32_t record_index;
        int64_t offset;
        uint32_t pos;
    };
    luisa::vector<Entry> entries;
    entries.reserve(mutable_records.size());
    for (uint32_t i = 0u; i < mutable_records.size(); ++i) {
        auto &&record = mutable_records[i];
        entries.emplace_back(Entry{
            .block = record.block,
            .is_load = record.is_load,
            .index_type = record.index_type,
            .terms = record.index_form.terms,
            .record_index = i,
            .offset = record.index_offset,
            .pos = record.pos});
    }
    auto ptr_less = [](const void *lhs, const void *rhs) noexcept {
        return std::less<const void *>{}(lhs, rhs);
    };
    auto entry_less = [&](const Entry &a, const Entry &b) noexcept {
        if (a.block != b.block) { return ptr_less(a.block, b.block); }
        if (a.is_load != b.is_load) { return a.is_load < b.is_load; }
        if (a.index_type != b.index_type) {
            return ptr_less(a.index_type, b.index_type);
        }
        if (a.terms.size() != b.terms.size()) {
            return a.terms.size() < b.terms.size();
        }
        for (size_t i = 0u; i < a.terms.size(); ++i) {
            if (a.terms[i].atom != b.terms[i].atom) {
                return ptr_less(a.terms[i].atom, b.terms[i].atom);
            }
            if (a.terms[i].coefficient != b.terms[i].coefficient) {
                return a.terms[i].coefficient < b.terms[i].coefficient;
            }
        }
        if (a.offset != b.offset) { return a.offset < b.offset; }
        return a.pos < b.pos;
    };
    auto entry_key_equal = [](const Entry &a, const Entry &b) noexcept {
        if (a.block != b.block || a.is_load != b.is_load ||
            a.index_type != b.index_type ||
            a.terms.size() != b.terms.size()) {
            return false;
        }
        for (size_t i = 0u; i < a.terms.size(); ++i) {
            if (a.terms[i].atom != b.terms[i].atom ||
                a.terms[i].coefficient != b.terms[i].coefficient) {
                return false;
            }
        }
        return true;
    };
    std::sort(entries.begin(), entries.end(), entry_less);
    size_t run_begin = 0u;
    while (run_begin < entries.size()) {
        size_t run_end = run_begin + 1u;
        while (run_end < entries.size() &&
               entry_key_equal(entries[run_begin], entries[run_end])) {
            ++run_end;
        }
        if (run_end - run_begin >= lanes) {
            auto run_block = entries[run_begin].block;
            auto run_is_load = entries[run_begin].is_load;
            auto run_index_type = entries[run_begin].index_type;
            auto block_iter = snapshots.block_index.find(run_block);
            if (block_iter == snapshots.block_index.end()) {
                return false;
            }
            auto block_id = block_iter->second;
            auto &&block_instructions = snapshots.instructions[block_id];
            auto &&positions = snapshots.positions[block_id];
            for (size_t start = run_begin; start < run_end; ++start) {
                auto start_record_index = entries[start].record_index;
                auto &&start_record = mutable_records[start_record_index];
                if (start_record.consumed) { continue; }
                auto base_offset = entries[start].offset;
                if (base_offset >
                    std::numeric_limits<int64_t>::max() -
                        static_cast<int64_t>(lanes - 1u)) {
                    continue;
                }
                luisa::vector<AllocaAccessRecord *> members;
                members.reserve(lanes);
                members.emplace_back(&mutable_records[start_record_index]);
                auto found_all = true;
                for (uint32_t lane = 1u; lane < lanes; ++lane) {
                    auto target = base_offset + static_cast<int64_t>(lane);
                    AllocaAccessRecord *found = nullptr;
                    for (size_t t = run_begin; t < run_end; ++t) {
                        auto record_index = entries[t].record_index;
                        auto &&maybe = mutable_records[record_index];
                        if (maybe.consumed) { continue; }
                        if (entries[t].offset != target) { continue; }
                        found = &maybe;
                        break;
                    }
                    if (found == nullptr) {
                        found_all = false;
                        break;
                    }
                    members.emplace_back(found);
                }
                if (!found_all) { continue; }
                auto *first = members.front();
                if (!is_affine_index_aligned_and_nowrap(
                        first->index_form, first->index_offset,
                        run_index_type, lanes, array_size,
                        first->inst, alignment)) {
                    continue;
                }
                luisa::vector<const Instruction *> member_insts;
                member_insts.reserve(members.size());
                uint32_t lo = std::numeric_limits<uint32_t>::max();
                uint32_t hi = 0u;
                auto min_pos_member = size_t{0u};
                auto max_pos_member = size_t{0u};
                for (size_t i = 0u; i < members.size(); ++i) {
                    member_insts.emplace_back(
                        static_cast<const Instruction *>(members[i]->inst));
                    if (members[i]->pos < lo) {
                        lo = members[i]->pos;
                        min_pos_member = i;
                    }
                    if (members[i]->pos >= hi) {
                        hi = members[i]->pos;
                        max_pos_member = i;
                    }
                }
                  if (!check_intervening_hazards(
                          block_instructions, lo, hi, member_insts,
                          run_is_load, attrs)) {
                      continue;
                  }
                Instruction *anchor = nullptr;
                if (run_is_load) {
                    auto first_index = static_cast<const Value *>(
                        first->gep->index(0u));
                    auto alloca_value =
                        static_cast<const Value *>(first->gep->base());
                    if (value_available_before(
                            alloca_value, run_block, positions, lo,
                            member_insts) &&
                        value_available_before(
                            first_index, run_block, positions, lo,
                            member_insts)) {
                        anchor = members[min_pos_member]->inst;
                    } else {
                        auto anchor_pos = positions.find(
                            members.front()->inst);
                        if (anchor_pos == positions.end() ||
                            !value_available_before(
                                alloca_value, run_block, positions,
                                anchor_pos->second, member_insts) ||
                            !value_available_before(
                                first_index, run_block, positions,
                                anchor_pos->second, member_insts) ||
                            !no_user_before(
                                member_insts, run_block, positions,
                                anchor_pos->second)) {
                            continue;
                        }
                        anchor = members.front()->inst;
                    }
                } else {
                    anchor = members[max_pos_member]->inst;
                    auto alloca_value =
                        static_cast<const Value *>(first->gep->base());
                    auto first_index = static_cast<const Value *>(
                        first->gep->index(0u));
                    auto available = value_available_before(
                        alloca_value, run_block, positions, hi, member_insts) &&
                                     value_available_before(
                                         first_index, run_block, positions,
                                         hi, member_insts);
                    if (available) {
                        for (auto *member : members) {
                            auto *store =
                                static_cast<StoreInst *>(member->inst);
                            if (!value_available_before(
                                    store->value(), run_block, positions,
                                    hi, member_insts)) {
                                available = false;
                                break;
                            }
                        }
                    }
                    if (!available) { continue; }
                }
                if (anchor == nullptr) { continue; }
                AllocaChainPlan plan;
                plan.is_load = run_is_load;
                plan.lanes = lanes;
                plan.element_type = element_type;
                plan.vector_type = vector_type;
                plan.anchor = anchor;
                plan.members = std::move(members);
                for (auto *member : plan.members) {
                    member->consumed = true;
                }
                plans.emplace_back(std::move(plan));
            }
        }
        run_begin = run_end;
    }
    for (auto &&record : mutable_records) {
        if (!record.consumed) { return false; }
    }
    return true;
}

void apply_alloca_promotion(
    Module *module, AllocaInst *old_alloca,
    const Type *vector_type, size_t new_count,
    const luisa::vector<AllocaChainPlan> &plans,
    LoadStoreVectorizerInfo &info) noexcept {
    XIRBuilder builder;
    builder.set_insertion_point(old_alloca->prev());
    auto *new_array_type = Type::array(vector_type, new_count);
    auto *new_alloca = builder.alloca_(new_array_type, old_alloca->op());
    if (new_alloca == nullptr) { return; }
    new_alloca->set_coro_return_selector(
        old_alloca->coro_return_selector());
    new_alloca->set_coro_dedicated_slot_kind(
        old_alloca->coro_dedicated_slot_kind());
    for (auto *metadata : old_alloca->metadata_list()) {
        new_alloca->metadata_list().push_front(metadata->clone());
    }
    luisa::vector<GEPInst *> old_geps;
    for (auto &&plan : plans) {
        builder.set_insertion_point(plan.anchor->prev());
        auto *first_gep = plan.members.front()->gep;
        auto *live_first_index = first_gep->index(0u);
        auto *index_type = plan.members.front()->index_type;
        Value *vector_index = nullptr;
        if (plan.members.front()->index_form.terms.empty()) {
            auto constant_index = static_cast<uint64_t>(
                plan.members.front()->index_offset /
                static_cast<int64_t>(plan.lanes));
            if (constant_index <=
                std::numeric_limits<uint32_t>::max()) {
                vector_index = create_integer_constant(
                    module, Type::of<uint32_t>(), constant_index);
            } else {
                vector_index = create_integer_constant(
                    module, Type::of<uint64_t>(), constant_index);
            }
        } else {
            auto shift_value = static_cast<uint64_t>(
                std::countr_zero(plan.lanes));
            auto *shift_constant = create_integer_constant(
                module, index_type, shift_value);
            if (shift_constant == nullptr ||
                live_first_index == nullptr) {
                continue;
            }
            vector_index = builder.call(
                index_type, ArithmeticOp::BINARY_SHIFT_RIGHT,
                {live_first_index, shift_constant});
        }
        if (vector_index == nullptr) { continue; }
        auto *new_gep = builder.gep(
            vector_type, new_alloca, {vector_index});
        if (plan.is_load) {
            auto *vector_load = builder.load(vector_type, new_gep);
            for (uint32_t lane = 0u; lane < plan.lanes; ++lane) {
                auto *member = plan.members[lane];
                auto *old_load = static_cast<LoadInst *>(member->inst);
                auto lane_value = lane;
                auto *lane_index = module->create_constant(
                    Type::of<uint32_t>(), &lane_value);
                auto *extract = builder.call(
                    plan.element_type, ArithmeticOp::EXTRACT,
                    {vector_load, lane_index});
                for (auto *metadata : old_load->metadata_list()) {
                    extract->metadata_list().push_front(
                        metadata->clone());
                }
                old_load->replace_all_uses_with(extract);
            }
            for (auto *member : plan.members) {
                old_geps.emplace_back(member->gep);
                static_cast<void>(
                    static_cast<LoadInst *>(member->inst)->remove_self());
            }
        } else {
            luisa::vector<Value *> values;
            values.reserve(plan.lanes);
            for (auto *member : plan.members) {
                auto *old_store =
                    static_cast<StoreInst *>(member->inst);
                values.emplace_back(old_store->value());
            }
            auto *aggregate = builder.call(
                vector_type, ArithmeticOp::AGGREGATE, values);
            builder.store(new_gep, aggregate);
            for (auto *member : plan.members) {
                old_geps.emplace_back(member->gep);
                static_cast<void>(
                    static_cast<StoreInst *>(member->inst)->remove_self());
            }
        }
    }
    luisa::unordered_set<const GEPInst *> removed_geps;
    for (auto *gep : old_geps) {
        if (removed_geps.emplace(gep).second &&
            gep->use_list().empty()) {
            static_cast<void>(gep->remove_self());
        }
    }
    if (old_alloca->use_list().empty()) {
        static_cast<void>(old_alloca->remove_self());
    }
    info.promoted_alloca_count++;
}

void vectorize_allocas(
    Module *module, FunctionDefinition *def,
    const DomTree *dom_ptr,
    AlignmentAnalysis &alignment,
    const LoadStoreVectorizerOptions &options,
    bool structured, bool has_coro,
    const FunctionAttrsAnalysis *attrs,
    LoadStoreVectorizerInfo &info) noexcept {
    if (structured || has_coro ||
        (!options.vectorize_shared_memory &&
         !options.vectorize_local_memory)) {
        return;
    }
    FunctionBlockSnapshots snapshots;
    build_block_snapshots(def, snapshots);
    luisa::vector<AllocaInst *> allocas;
    for (auto *block : snapshots.blocks) {
        auto &&instructions = snapshots.instructions[
            snapshots.block_index.find(block)->second];
        for (auto *inst : instructions) {
            if (inst->isa<AllocaInst>()) {
                allocas.emplace_back(static_cast<AllocaInst *>(inst));
            }
        }
    }
    for (auto *alloca : allocas) {
        if (alloca->is_shared() && !options.vectorize_shared_memory) {
            continue;
        }
        if (alloca->is_local() && !options.vectorize_local_memory) {
            continue;
        }
        auto *array_type = alloca->type();
        if (array_type == nullptr || !array_type->is_array()) { continue; }
        auto *element_type = array_type->element();
        if (element_type == nullptr ||
            !is_vectorizable_scalar_type(element_type, options)) {
            continue;
        }
        auto array_size = static_cast<size_t>(array_type->dimension());
        if (array_size < 2u) { continue; }
        if (element_type->size() == 0u) { continue; }
        luisa::vector<AllocaAccessRecord> records;
        if (!collect_alloca_accesses(
                alloca, element_type, snapshots, records)) {
            continue;
        }
        for (uint32_t lanes : {4u, 2u}) {
            if (array_size % lanes != 0u || array_size < lanes) { continue; }
            auto span = element_type->size() * static_cast<size_t>(lanes);
            if (!is_power_of_two(span) ||
                span < options.min_vector_bytes ||
                span > options.max_vector_bytes || span > 64u) {
                continue;
            }
            auto *vector_type = Type::vector(element_type, lanes);
            if (vector_type == nullptr || vector_type->size() != span ||
                vector_type->alignment() == 0u) {
                continue;
            }
            auto mutable_records = records;
            luisa::vector<AllocaChainPlan> plans;
              if (!plan_alloca_for_k(
                      element_type, array_size, lanes, vector_type,
                      mutable_records, snapshots,
                      alignment, plans, attrs)) {
                  continue;
              }
            if (plans.empty()) { continue; }
            apply_alloca_promotion(
                module, alloca, vector_type, array_size / lanes,
                plans, info);
            // Refresh block snapshots and alignment facts after mutating the
            // function so subsequent allocas never observe erased instructions.
            snapshots = FunctionBlockSnapshots{};
            build_block_snapshots(def, snapshots);
            alignment.analyze(def, dom_ptr, 64u);
            break;
        }
    }
}

void run_on_function(
    Module *module, FunctionDefinition *def,
    const LoadStoreVectorizerOptions &options,
    LoadStoreVectorizerInfo &info,
    const FunctionAttrsAnalysis *attrs_in = nullptr) noexcept {
    if (module == nullptr || def == nullptr) { return; }
    FunctionAttrsAnalysis local_attrs;
    const FunctionAttrsAnalysis *attrs = attrs_in;
    if (attrs == nullptr && function_has_any_call(def)) {
        local_attrs.analyze(module);
        attrs = &local_attrs;
    }
    auto structured = contains_structured_control_flow(def);
    DomTree dom_tree;
    const DomTree *dom_ptr = nullptr;
    if (!structured) {
        dom_tree = compute_dom_tree(def);
        dom_ptr = &dom_tree;
    }
    AlignmentAnalysis alignment;
    alignment.analyze(def, dom_ptr, 64u);
    auto before_byte_load_groups = info.vectorized_load_group_count;
    auto before_byte_store_groups = info.vectorized_store_group_count;
    for (auto *block : def->basic_blocks()) {
        vectorize_byte_block(
            module, block, alignment, options, attrs, info);
    }
    if (info.vectorized_load_group_count != before_byte_load_groups ||
        info.vectorized_store_group_count != before_byte_store_groups) {
        alignment.analyze(def, dom_ptr, 64u);
    }
    auto has_coro = function_has_coro_ops(def);
    vectorize_allocas(
        module, def, dom_ptr, alignment, options,
        structured, has_coro, attrs, info);
}

}// namespace load_store_vectorizer_detail

LoadStoreVectorizerInfo load_store_vectorizer_pass_run_on_function(
    Function *function, LoadStoreVectorizerOptions options) noexcept {
    LoadStoreVectorizerInfo info;
    if (function == nullptr) { return info; }
    if (auto *def = function->definition()) {
        load_store_vectorizer_detail::run_on_function(
            def->parent_module(), def, options, info);
    }
    return info;
}

LoadStoreVectorizerInfo load_store_vectorizer_pass_run_on_module(
    Module *module, LoadStoreVectorizerOptions options,
    PassReport *report) noexcept {
    LoadStoreVectorizerInfo info;
    if (module != nullptr) {
        FunctionAttrsAnalysis attrs;
        const FunctionAttrsAnalysis *attrs_ptr = nullptr;
        if (module_has_any_call(module)) {
            attrs.analyze(module);
            attrs_ptr = &attrs;
        }
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            if (auto *def = function->definition()) {
                load_store_vectorizer_detail::run_on_function(
                    module, def, options, info, attrs_ptr);
            }
        }
    }
    if (report != nullptr) {
        report->set("vectorized_load_group_count",
                    info.vectorized_load_group_count);
        report->set("vectorized_store_group_count",
                    info.vectorized_store_group_count);
        report->set("merged_load_count", info.merged_load_count);
        report->set("merged_store_count", info.merged_store_count);
        report->set("promoted_alloca_count", info.promoted_alloca_count);
    }
    return info;
}

}// namespace luisa::compute::xir