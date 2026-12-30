#include <luisa/xir/passes/integer_alignment.h>
#include <luisa/xir/passes/demanded_bits.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <type_traits>

#include <luisa/ast/type.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/special_register.h>

#include "../pointer_containers.h"
#include "helpers.h"

namespace luisa::compute::xir {
namespace {

class IntegerAlignmentAnalysis {

private:
    size_t _maximum_alignment;
    detail::DensePointerMap<const Value *, size_t> _cache;
    detail::DensePointerSet<const Value *> _active;

private:
    template<typename T>
    [[nodiscard]] size_t _constant_alignment(
        const Constant *constant) const noexcept {
        using U = std::make_unsigned_t<T>;
        auto bits = static_cast<U>(constant->as<T>());
        return static_cast<size_t>(
            std::gcd(static_cast<uint64_t>(bits),
                     static_cast<uint64_t>(_maximum_alignment)));
    }

    [[nodiscard]] size_t _constant_alignment(
        const Constant *constant) const noexcept {
        switch (constant->type()->tag()) {
            case Type::Tag::INT8:
                return _constant_alignment<int8_t>(constant);
            case Type::Tag::UINT8:
                return _constant_alignment<uint8_t>(constant);
            case Type::Tag::INT16:
                return _constant_alignment<int16_t>(constant);
            case Type::Tag::UINT16:
                return _constant_alignment<uint16_t>(constant);
            case Type::Tag::INT32:
                return _constant_alignment<int32_t>(constant);
            case Type::Tag::UINT32:
                return _constant_alignment<uint32_t>(constant);
            case Type::Tag::INT64:
                return _constant_alignment<int64_t>(constant);
            case Type::Tag::UINT64:
                return _constant_alignment<uint64_t>(constant);
            default: return 1u;
        }
    }

    [[nodiscard]] size_t _operand_alignment(
        const ArithmeticInst *inst, size_t index) noexcept {
        return index < inst->operand_count() ?
                   _analyze(inst->operand(index)) :
                   1u;
    }

    [[nodiscard]] size_t _product_alignment(
        size_t lhs, size_t rhs) const noexcept {
        return lhs >= _maximum_alignment / rhs ?
                   _maximum_alignment :
                   lhs * rhs;
    }

    [[nodiscard]] size_t _left_shift_alignment(
        size_t alignment, uint64_t shift) const noexcept {
        auto result = alignment;
        while (shift-- != 0u && result < _maximum_alignment) {
            result = std::min(_maximum_alignment, result * 2u);
        }
        return result;
    }

    [[nodiscard]] size_t _right_shift_alignment(
        size_t alignment, uint64_t shift) const noexcept {
        while (shift-- != 0u && alignment > 1u) {
            alignment /= 2u;
        }
        return alignment;
    }

    [[nodiscard]] size_t _analyze_arithmetic(
        const ArithmeticInst *inst) noexcept {
        auto a0 = [&]() noexcept { return _operand_alignment(inst, 0u); };
        auto a1 = [&]() noexcept { return _operand_alignment(inst, 1u); };
        auto minimum = [&](size_t count) noexcept {
            auto result = _maximum_alignment;
            for (auto i = 0u; i < count; ++i) {
                result = std::min(result, _operand_alignment(inst, i));
            }
            return result;
        };
        switch (inst->op()) {
            case ArithmeticOp::UNARY_MINUS:
            case ArithmeticOp::ABS: return a0();
            case ArithmeticOp::BINARY_ADD:
            case ArithmeticOp::BINARY_SUB:
            case ArithmeticOp::BINARY_MOD:
            case ArithmeticOp::BINARY_BIT_OR:
            case ArithmeticOp::BINARY_BIT_XOR:
            case ArithmeticOp::MIN:
            case ArithmeticOp::MAX:
                return std::min(a0(), a1());
            case ArithmeticOp::BINARY_MUL:
                return _product_alignment(a0(), a1());
            case ArithmeticOp::BINARY_BIT_AND:
                // Every low bit proved zero by either operand is zero in the
                // result, so the stronger of the two divisibility facts wins.
                return std::max(a0(), a1());
            case ArithmeticOp::BINARY_SHIFT_LEFT: {
                uint64_t shift = 0u;
                if (inst->operand_count() >= 2u &&
                    try_decode_constant_nonnegative_integer(
                        inst->operand(1u), shift)) {
                    auto bit_width = inst->type()->size() * 8u;
                    return shift < bit_width ?
                               _left_shift_alignment(a0(), shift) :
                               1u;
                }
                // A defined left shift cannot introduce a non-zero bit below
                // an already-known zero suffix.
                return a0();
            }
            case ArithmeticOp::BINARY_SHIFT_RIGHT: {
                uint64_t shift = 0u;
                if (inst->operand_count() >= 2u &&
                    try_decode_constant_nonnegative_integer(
                        inst->operand(1u), shift)) {
                    auto bit_width = inst->type()->size() * 8u;
                    return shift < bit_width ?
                               _right_shift_alignment(a0(), shift) :
                               1u;
                }
                return 1u;
            }
            case ArithmeticOp::SELECT:
                // XIR SELECT is (false_value, true_value, condition).
                return std::min(a0(), a1());
            case ArithmeticOp::CLAMP: return minimum(3u);
            default: return 1u;
        }
    }

    [[nodiscard]] size_t _analyze_cast(const CastInst *cast) noexcept {
        auto *source = cast->value();
        auto *source_type = source == nullptr ? nullptr : source->type();
        auto *target_type = cast->type();
        if (source_type == nullptr || target_type == nullptr ||
            !(source_type->is_int() || source_type->is_uint()) ||
            !(target_type->is_int() || target_type->is_uint())) {
            return 1u;
        }
        auto alignment = _analyze(source);
        // Integer conversion is reduction modulo 2^N followed by an optional
        // extension. It preserves every 2^k divisor with k <= N.
        auto target_bits = target_type->size() * 8u;
        if (target_bits < std::numeric_limits<size_t>::digits) {
            auto target_modulus = size_t{1u} << target_bits;
            alignment = std::min(alignment, target_modulus);
        }
        return alignment;
    }

    [[nodiscard]] size_t _analyze_phi(const PhiInst *phi) noexcept {
        if (phi->incoming_count() == 0u) { return 1u; }
        auto alignment = _maximum_alignment;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            alignment = std::min(
                alignment, _analyze(phi->incoming(i).value));
        }
        return alignment;
    }

    [[nodiscard]] size_t _analyze(const Value *value) noexcept {
        if (value == nullptr || value->type() == nullptr ||
            !(value->type()->is_int() || value->type()->is_uint())) {
            return 1u;
        }
        if (auto iter = _cache.find(value); iter != _cache.end()) {
            return iter->second;
        }
        // A loop-carried recurrence needs a fixed-point analysis to recover a
        // stronger invariant. Returning bottom here is deliberately
        // conservative and prevents a cyclic definition from proving itself.
        if (!_active.emplace(value).second) { return 1u; }
        auto alignment = size_t{1u};
        if (value->isa<Constant>()) {
            alignment = _constant_alignment(
                static_cast<const Constant *>(value));
        } else if (value->isa<ArithmeticInst>()) {
            alignment = _analyze_arithmetic(
                static_cast<const ArithmeticInst *>(value));
        } else if (value->isa<CastInst>()) {
            alignment = _analyze_cast(
                static_cast<const CastInst *>(value));
        } else if (value->isa<PhiInst>()) {
            alignment = _analyze_phi(
                static_cast<const PhiInst *>(value));
        }
        _active.erase(value);
        alignment = std::clamp(
            std::bit_floor(alignment), size_t{1u},
            _maximum_alignment);
        _cache.emplace(value, alignment);
        return alignment;
    }

public:
    explicit IntegerAlignmentAnalysis(size_t maximum_alignment) noexcept
        : _maximum_alignment{maximum_alignment} {}

    [[nodiscard]] size_t analyze(const Value *value) noexcept {
        return _analyze(value);
    }
};

}// namespace

namespace alignment_analysis_detail {

[[nodiscard]] bool is_scalar_integer_type(const Type *type) noexcept {
    return type != nullptr && (type->is_int() || type->is_uint());
}

[[nodiscard]] bool is_integer_candidate(const Value *value) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return false; }
    auto *inst = static_cast<const Instruction *>(value);
    if (!is_scalar_integer_type(inst->type())) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::PHI: return true;
        default: return false;
    }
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

[[nodiscard]] size_t constant_alignment_from_bits(
    uint64_t bits, size_t maximum_alignment) noexcept {
    auto result = std::gcd(bits, static_cast<uint64_t>(maximum_alignment));
    if (result == 0u) { return maximum_alignment; }
    return std::min(static_cast<size_t>(result), maximum_alignment);
}

[[nodiscard]] size_t leaf_alignment(
    const Value *value, size_t maximum_alignment) noexcept {
    if (value == nullptr || !is_scalar_integer_type(value->type())) {
        return 1u;
    }
    if (value->isa<Constant>()) {
        uint64_t bits = 0u;
        if (decode_constant_bits(value, bits)) {
            return constant_alignment_from_bits(bits, maximum_alignment);
        }
    }
    return 1u;
}

[[nodiscard]] size_t known_bits_alignment(
    const KnownBits &known, size_t maximum_alignment) noexcept {
    if (known.bit_width == 0u) { return 1u; }
    auto trailing_zeros = known.count_min_trailing_zeros();
    if (trailing_zeros == 0u) { return 1u; }
    if (trailing_zeros >= known.bit_width || trailing_zeros >= 63u) {
        return maximum_alignment;
    }
    auto alignment = size_t{1u} << trailing_zeros;
    return std::min(maximum_alignment, alignment);
}

[[nodiscard]] size_t product_alignment(
    size_t lhs, size_t rhs, size_t maximum_alignment) noexcept {
    if (lhs == 0u || rhs == 0u) { return 1u; }
    if (lhs >= maximum_alignment || rhs >= maximum_alignment) {
        return maximum_alignment;
    }
    if (lhs >= maximum_alignment / rhs) { return maximum_alignment; }
    return std::min(maximum_alignment, lhs * rhs);
}

[[nodiscard]] size_t left_shift_alignment(
    size_t alignment, uint64_t shift, size_t maximum_alignment) noexcept {
    auto result = alignment;
    while (shift-- != 0u && result < maximum_alignment) {
        if (result > maximum_alignment / 2u) {
            result = maximum_alignment;
        } else {
            result *= 2u;
        }
    }
    return result;
}

[[nodiscard]] size_t right_shift_alignment(
    size_t alignment, uint64_t shift, size_t maximum_alignment) noexcept {
    while (shift-- != 0u && alignment > 1u) {
        alignment /= 2u;
    }
    return std::min(alignment, maximum_alignment);
}

template<typename OperandAlignment>
[[nodiscard]] size_t transfer_arithmetic(
    const ArithmeticInst *inst, OperandAlignment &&operand_alignment,
    size_t maximum_alignment) noexcept {
    auto operand = [&](size_t index) noexcept -> size_t {
        if (index >= inst->operand_count()) { return 1u; }
        return std::min(operand_alignment(inst->operand(index)),
                        maximum_alignment);
    };
    auto a0 = [&]() noexcept { return operand(0u); };
    auto a1 = [&]() noexcept { return operand(1u); };
    auto minimum = [&](size_t count) noexcept {
        auto result = maximum_alignment;
        for (auto i = 0u; i < count; ++i) {
            result = std::min(result, operand(i));
        }
        return result;
    };
    switch (inst->op()) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::ABS: return a0();
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MOD:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
            return std::min(a0(), a1());
        case ArithmeticOp::BINARY_MUL:
            return product_alignment(a0(), a1(), maximum_alignment);
        case ArithmeticOp::BINARY_BIT_AND:
            return std::max(a0(), a1());
        case ArithmeticOp::BINARY_SHIFT_LEFT: {
            uint64_t shift = 0u;
            if (inst->operand_count() >= 2u &&
                try_decode_constant_nonnegative_integer(
                    inst->operand(1u), shift)) {
                auto bit_width = inst->type()->size() * 8u;
                return shift < bit_width ?
                           left_shift_alignment(a0(), shift, maximum_alignment) :
                           1u;
            }
            return a0();
        }
        case ArithmeticOp::BINARY_SHIFT_RIGHT: {
            uint64_t shift = 0u;
            if (inst->operand_count() >= 2u &&
                try_decode_constant_nonnegative_integer(
                    inst->operand(1u), shift)) {
                auto bit_width = inst->type()->size() * 8u;
                return shift < bit_width ?
                           right_shift_alignment(a0(), shift, maximum_alignment) :
                           1u;
            }
            return 1u;
        }
        case ArithmeticOp::SELECT:
            // XIR SELECT is (false_value, true_value, condition).
            return std::min(a0(), a1());
        case ArithmeticOp::CLAMP: return minimum(3u);
        default: return 1u;
    }
}

template<typename OperandAlignment>
[[nodiscard]] size_t transfer_cast(
    const CastInst *cast, OperandAlignment &&operand_alignment,
    size_t maximum_alignment) noexcept {
    auto *source = cast->value();
    auto *source_type = source == nullptr ? nullptr : source->type();
    auto *target_type = cast->type();
    if (!is_scalar_integer_type(source_type) ||
        !is_scalar_integer_type(target_type)) {
        return 1u;
    }
    auto alignment = std::min(operand_alignment(source), maximum_alignment);
    auto target_bits = target_type->size() * 8u;
    if (target_bits < std::numeric_limits<size_t>::digits) {
        auto target_modulus = size_t{1u} << target_bits;
        alignment = std::min(alignment, target_modulus);
    }
    return alignment;
}

template<typename OperandAlignment>
[[nodiscard]] size_t transfer_instruction(
    const Instruction *inst, OperandAlignment &&operand_alignment,
    size_t maximum_alignment) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
            return transfer_arithmetic(
                static_cast<const ArithmeticInst *>(inst),
                operand_alignment, maximum_alignment);
        case DerivedInstructionTag::CAST:
            return transfer_cast(
                static_cast<const CastInst *>(inst),
                operand_alignment, maximum_alignment);
        default: return 1u;
    }
}

template<typename Visit>
void for_each_value_operand(const Instruction *inst, Visit &&visit) noexcept {
    if (inst == nullptr) { return; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC: {
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                visit(inst->operand(i));
            }
            break;
        }
        case DerivedInstructionTag::CAST:
            visit(static_cast<const CastInst *>(inst)->value());
            break;
        case DerivedInstructionTag::PHI: {
            auto *phi = static_cast<const PhiInst *>(inst);
            for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                visit(phi->incoming(i).value);
            }
            break;
        }
        default: break;
    }
}

[[nodiscard]] bool value_depends_on_phi(
    const Value *value, const Value *target,
    luisa::unordered_set<const Value *> &visited) noexcept {
    if (value == nullptr) { return false; }
    if (value == target) { return true; }
    if (!value->isa<Instruction>()) { return false; }
    auto *inst = static_cast<const Instruction *>(value);
    if (!is_scalar_integer_type(inst->type())) { return false; }
    if (!visited.emplace(value).second) { return false; }
    auto found = false;
    for_each_value_operand(inst, [&](const Value *operand) noexcept {
        if (!found && value_depends_on_phi(operand, target, visited)) {
            found = true;
        }
    });
    return found;
}

void append_assume_fact(
    luisa::vector<AlignmentAnalysis::AssumeFact> &facts,
    const Instruction *assume, const Value *value,
    size_t alignment, size_t maximum_alignment) noexcept {
    alignment = std::clamp(std::bit_floor(alignment),
                           size_t{1u}, maximum_alignment);
    if (alignment <= 1u || value == nullptr) { return; }
    for (auto &fact : facts) {
        if (fact.assume == assume && fact.value == value) {
            fact.alignment = std::max(fact.alignment, alignment);
            return;
        }
    }
    facts.emplace_back(AlignmentAnalysis::AssumeFact{
        .assume = assume,
        .value = value,
        .alignment = alignment});
}

void try_extract_mask_fact(
    const Instruction *assume, const Value *masked_value,
    const Value *constant_value, size_t maximum_alignment,
    luisa::vector<AlignmentAnalysis::AssumeFact> &facts) noexcept {
    if (masked_value == nullptr || !masked_value->isa<ArithmeticInst>()) {
        return;
    }
    auto *bit_and = static_cast<const ArithmeticInst *>(masked_value);
    if (bit_and->op() != ArithmeticOp::BINARY_BIT_AND ||
        bit_and->operand_count() != 2u) {
        return;
    }
    uint64_t c_bits = 0u;
    if (!decode_constant_bits(constant_value, c_bits)) { return; }
    auto *value = static_cast<const Value *>(nullptr);
    uint64_t mask_bits = 0u;
    auto *op0 = bit_and->operand(0u);
    auto *op1 = bit_and->operand(1u);
    if (op0 != nullptr && op0->isa<Constant>()) {
        if (!decode_constant_bits(op0, mask_bits)) { return; }
        value = op1;
    } else if (op1 != nullptr && op1->isa<Constant>()) {
        if (!decode_constant_bits(op1, mask_bits)) { return; }
        value = op0;
    } else {
        return;
    }
    if (!is_scalar_integer_type(value == nullptr ? nullptr : value->type())) {
        return;
    }
    auto width = static_cast<uint32_t>(value->type()->size() * 8u);
    if (width == 0u) { return; }
    auto mask_width = static_cast<uint32_t>(
        static_cast<const Constant *>(op0->isa<Constant>() ? op0 : op1)
            ->type()
            ->size() *
        8u);
    if (mask_width != width) { return; }
    auto width_mask = width >= 64u ?
                          ~uint64_t{0u} :
                          ((uint64_t{1u} << width) - 1u);
    mask_bits &= width_mask;
    c_bits &= width_mask;
    uint32_t low_ones = 0u;
    while (low_ones < width && low_ones < 64u &&
           ((mask_bits >> low_ones) & 1u) != 0u) {
        ++low_ones;
    }
    if (low_ones == 0u) { return; }
    auto low_mask = low_ones >= 64u ?
                        ~uint64_t{0u} :
                        ((uint64_t{1u} << low_ones) - 1u);
    if ((c_bits & low_mask) != 0u) { return; }
    auto alignment = low_ones >= 63u ?
                         maximum_alignment :
                         std::min(maximum_alignment,
                                  size_t{1u} << low_ones);
    append_assume_fact(facts, assume, value, alignment, maximum_alignment);
}

void try_extract_mod_fact(
    const Instruction *assume, const Value *mod_value,
    const Value *zero_value, size_t maximum_alignment,
    luisa::vector<AlignmentAnalysis::AssumeFact> &facts) noexcept {
    if (mod_value == nullptr || !mod_value->isa<ArithmeticInst>()) {
        return;
    }
    uint64_t zero_bits = 0u;
    if (!decode_constant_bits(zero_value, zero_bits) || zero_bits != 0u) {
        return;
    }
    auto *mod = static_cast<const ArithmeticInst *>(mod_value);
    if (mod->op() != ArithmeticOp::BINARY_MOD || mod->operand_count() != 2u) {
        return;
    }
    auto *value = mod->operand(0u);
    auto *divisor = mod->operand(1u);
    if (!is_scalar_integer_type(value == nullptr ? nullptr : value->type())) {
        return;
    }
    uint64_t divisor_bits = 0u;
    if (!decode_constant_bits(divisor, divisor_bits) || divisor_bits == 0u ||
        (divisor_bits & (divisor_bits - 1u)) != 0u) {
        return;
    }
    auto alignment = divisor_bits >= static_cast<uint64_t>(maximum_alignment) ?
                         maximum_alignment :
                         static_cast<size_t>(divisor_bits);
    append_assume_fact(facts, assume, value, alignment, maximum_alignment);
}

void collect_assume_facts_recursive(
    const AssumeInst *assume, const Value *condition,
    size_t maximum_alignment,
    luisa::vector<AlignmentAnalysis::AssumeFact> &facts,
    int depth) noexcept {
    if (condition == nullptr) { return; }
    static constexpr int kMaxConjunctionDepth = 16;
    if (depth < kMaxConjunctionDepth &&
        condition->isa<Instruction>()) {
        auto *inst = static_cast<const Instruction *>(condition);
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<const ArithmeticInst *>(inst);
            if (arith->op() == ArithmeticOp::BINARY_BIT_AND &&
                arith->operand_count() == 2u) {
                auto is_scalar_bool = [](const Value *value) noexcept {
                    return value != nullptr && value->type() != nullptr &&
                           value->type()->is_scalar() &&
                           value->type()->is_bool();
                };
                auto *op0 = arith->operand(0u);
                auto *op1 = arith->operand(1u);
                if (is_scalar_bool(op0) && is_scalar_bool(op1)) {
                    collect_assume_facts_recursive(
                        assume, op0, maximum_alignment, facts, depth + 1);
                    collect_assume_facts_recursive(
                        assume, op1, maximum_alignment, facts, depth + 1);
                    return;
                }
            }
        }
    }
    if (!condition->isa<ArithmeticInst>()) { return; }
    auto *cmp = static_cast<const ArithmeticInst *>(condition);
    if (cmp->op() != ArithmeticOp::BINARY_EQUAL || cmp->operand_count() != 2u) {
        return;
    }
    auto *lhs = cmp->operand(0u);
    auto *rhs = cmp->operand(1u);
    try_extract_mask_fact(assume, lhs, rhs, maximum_alignment, facts);
    try_extract_mask_fact(assume, rhs, lhs, maximum_alignment, facts);
    try_extract_mod_fact(assume, lhs, rhs, maximum_alignment, facts);
    try_extract_mod_fact(assume, rhs, lhs, maximum_alignment, facts);
}

void collect_assume_facts(
    const AssumeInst *assume, size_t maximum_alignment,
    luisa::vector<AlignmentAnalysis::AssumeFact> &facts) noexcept {
    if (assume == nullptr) { return; }
    collect_assume_facts_recursive(
        assume, assume->condition(), maximum_alignment, facts, 0);
}

[[nodiscard]] size_t max_value_for_offset_type(
    const Type *offset_type, bool &valid) noexcept {
    valid = true;
    if (offset_type == nullptr) {
        return static_cast<size_t>(std::numeric_limits<int64_t>::max());
    }
    if (!is_scalar_integer_type(offset_type)) {
        valid = false;
        return 0u;
    }
    auto width = static_cast<uint32_t>(offset_type->size() * 8u);
    if (offset_type->is_int()) {
        if (width >= 64u) {
            return static_cast<size_t>(std::numeric_limits<int64_t>::max());
        }
        return static_cast<size_t>((uint64_t{1u} << (width - 1u)) - 1u);
    }
    if (width >= 64u) {
        // `int64_t` const offsets cannot represent more than INT64_MAX.
        return static_cast<size_t>(std::numeric_limits<int64_t>::max());
    }
    return static_cast<size_t>((uint64_t{1u} << width) - 1u);
}

}// namespace alignment_analysis_detail

size_t integer_value_guaranteed_alignment(
    const Value *value, size_t maximum_alignment) noexcept {
    maximum_alignment = std::bit_floor(maximum_alignment);
    if (maximum_alignment == 0u) { maximum_alignment = 1u; }
    auto alignment = IntegerAlignmentAnalysis{maximum_alignment}.analyze(value);
    if (value == nullptr || value->type() == nullptr ||
        !(value->type()->is_int() || value->type()->is_uint())) {
        return alignment;
    }
    // KnownBits trailing zeros strengthen the alignment proof for values such
    // as `(x | 1) + (x | 1)` where the carry chain forces low result bits to
    // zero even though the modular transfer rules alone only prove 1.
    auto known = compute_known_bits(value);
    if (known.bit_width > 0u) {
        auto trailing_zeros = known.count_min_trailing_zeros();
        size_t known_alignment = 1u;
        if (trailing_zeros >= known.bit_width ||
            trailing_zeros >= std::numeric_limits<size_t>::digits) {
            // Every bit is known zero (or the guaranteed suffix exceeds the
            // host word), so the value is divisible by the maximum cap.
            known_alignment = maximum_alignment;
        } else if (trailing_zeros > 0u) {
            known_alignment = std::min(
                size_t{1u} << trailing_zeros, maximum_alignment);
        }
        alignment = std::max(alignment, known_alignment);
    }
    return alignment;
}

void AlignmentAnalysis::analyze(
    const FunctionDefinition *def, size_t maximum_alignment) noexcept {
    analyze(def, nullptr, maximum_alignment);
}

void AlignmentAnalysis::analyze(
    const FunctionDefinition *def, const DomTree *dom_tree,
    size_t maximum_alignment) noexcept {
    using namespace alignment_analysis_detail;
    _definition = def;
    _dom_tree = nullptr;
    _maximum_alignment = std::bit_floor(maximum_alignment);
    if (_maximum_alignment == 0u) { _maximum_alignment = 1u; }
    _analyzed = false;
    _owned_dom_tree = DomTree{};
    _base_alignment.clear();
    _known_bits_alignment.clear();
    _ungrounded_phis.clear();
    _instruction_positions.clear();
    _assume_facts.clear();
    if (def == nullptr || def->body_block() == nullptr) { return; }
    _analyzed = true;

    if (dom_tree != nullptr) {
        _dom_tree = dom_tree;
    } else if (!contains_structured_control_flow(
                   const_cast<FunctionDefinition *>(def))) {
        _owned_dom_tree = compute_dom_tree(
            const_cast<FunctionDefinition *>(def));
        _dom_tree = &_owned_dom_tree;
    }

    luisa::vector<const Instruction *> candidates;
    luisa::unordered_map<const Instruction *, uint32_t> candidate_index;
    for (auto *block : def->basic_blocks()) {
        uint32_t position = 0u;
        for (auto *inst : block->instructions()) {
            _instruction_positions.emplace(inst, position++);
            if (alignment_analysis_detail::is_scalar_integer_type(inst->type())) {
                switch (inst->derived_instruction_tag()) {
                    case DerivedInstructionTag::ARITHMETIC:
                    case DerivedInstructionTag::CAST:
                    case DerivedInstructionTag::PHI: {
                        auto index = static_cast<uint32_t>(candidates.size());
                        candidate_index.emplace(inst, index);
                        candidates.emplace_back(inst);
                        break;
                    }
                    default: break;
                }
            }
            if (inst->isa<AssumeInst>()) {
                collect_assume_facts(
                    static_cast<const AssumeInst *>(inst),
                    _maximum_alignment, _assume_facts);
            }
        }
    }

    // A PHI recurrence is only grounded when at least one incoming value does
    // not depend back on the PHI through the integer value graph. A pure
    // self-cycle (or a cycle of mutually recursive PHIs with no entry value)
    // has no inductive base case and conservatively stays at alignment one.
    for (auto *inst : candidates) {
        if (inst->derived_instruction_tag() !=
            DerivedInstructionTag::PHI) {
            continue;
        }
        auto *phi = static_cast<const PhiInst *>(inst);
        auto grounded = false;
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            luisa::unordered_set<const Value *> visited;
            if (!value_depends_on_phi(
                    phi->incoming(i).value, phi, visited)) {
                grounded = true;
                break;
            }
        }
        if (!grounded) { _ungrounded_phis.emplace(phi); }
    }

    luisa::vector<size_t> current_alignment(
        candidates.size(), _maximum_alignment);
    luisa::vector<luisa::vector<uint32_t>> users(candidates.size());
    for (size_t i = 0u; i < candidates.size(); ++i) {
        auto *inst = candidates[i];
        auto known = _known_bits_alignment_of(inst, _maximum_alignment);
        _known_bits_alignment.emplace(inst, known);
        if (_ungrounded_phis.find(inst) != _ungrounded_phis.end()) {
            current_alignment[i] = 1u;
        }
        for_each_value_operand(inst, [&](const Value *operand) noexcept {
            if (operand != nullptr && operand->isa<Instruction>()) {
                auto iter = candidate_index.find(
                    static_cast<const Instruction *>(operand));
                if (iter != candidate_index.end()) {
                    users[iter->second].emplace_back(
                        static_cast<uint32_t>(i));
                }
            }
        });
    }

    auto operand_alignment = [&](const Value *operand) noexcept -> size_t {
        if (operand != nullptr && operand->isa<Instruction>()) {
            auto iter = candidate_index.find(
                static_cast<const Instruction *>(operand));
            if (iter != candidate_index.end()) {
                return current_alignment[iter->second];
            }
        }
        return leaf_alignment(operand, _maximum_alignment);
    };
    auto evaluate = [&](size_t index) noexcept -> size_t {
        auto *inst = candidates[index];
        auto structural = size_t{1u};
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::PHI: {
                auto *phi = static_cast<const PhiInst *>(inst);
                if (_ungrounded_phis.find(inst) != _ungrounded_phis.end() ||
                    phi->incoming_count() == 0u) {
                    structural = 1u;
                } else {
                    structural = _maximum_alignment;
                    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                        structural = std::min(
                            structural,
                            operand_alignment(phi->incoming(i).value));
                    }
                }
                break;
            }
            case DerivedInstructionTag::ARITHMETIC:
                structural = transfer_instruction(
                    inst, operand_alignment, _maximum_alignment);
                break;
            case DerivedInstructionTag::CAST:
                structural = transfer_instruction(
                    inst, operand_alignment, _maximum_alignment);
                break;
            default: break;
        }
        auto known = size_t{1u};
        if (auto iter = _known_bits_alignment.find(inst);
            iter != _known_bits_alignment.end()) {
            known = iter->second;
        }
        auto result = std::min(
            _maximum_alignment, std::max(structural, known));
        return std::clamp(std::bit_floor(result),
                          size_t{1u}, _maximum_alignment);
    };

    luisa::vector<uint8_t> in_queue(candidates.size(), 1u);
    luisa::vector<uint32_t> queue;
    queue.reserve(candidates.size());
    for (size_t i = 0u; i < candidates.size(); ++i) {
        queue.emplace_back(static_cast<uint32_t>(i));
    }
    auto head = size_t{0u};
    while (head < queue.size()) {
        auto index = static_cast<size_t>(queue[head++]);
        in_queue[index] = 0u;
        auto updated = evaluate(index);
        if (updated < current_alignment[index]) {
            current_alignment[index] = updated;
            for (auto user : users[index]) {
                if (in_queue[user] == 0u) {
                    in_queue[user] = 1u;
                    queue.emplace_back(user);
                }
            }
        }
    }
    for (size_t i = 0u; i < candidates.size(); ++i) {
        _base_alignment.emplace(candidates[i], current_alignment[i]);
    }
}

bool AlignmentAnalysis::_assume_applies(
    const Instruction *assume, const Instruction *context) const noexcept {
    if (_definition == nullptr || assume == nullptr) { return false; }
    auto *fact_block = assume->parent_block();
    if (fact_block == nullptr) { return false; }
    auto *entry = _definition->body_block();
    auto *context_block = static_cast<const BasicBlock *>(nullptr);
    auto context_position = uint32_t{0u};
    auto has_context_position = false;
    auto virtual_entry_end = false;
    if (context == nullptr) {
        virtual_entry_end = true;
        context_block = entry;
    } else {
        context_block = context->parent_block();
        if (context_block == nullptr) {
            virtual_entry_end = true;
            context_block = entry;
        } else if (auto iter = _instruction_positions.find(context);
                   iter != _instruction_positions.end()) {
            context_position = iter->second;
            has_context_position = true;
        }
    }
    if (context_block == nullptr) { return false; }
    if (fact_block == context_block) {
        if (virtual_entry_end) { return true; }
        if (!has_context_position) { return false; }
        auto iter = _instruction_positions.find(assume);
        if (iter == _instruction_positions.end()) { return false; }
        return iter->second < context_position;
    }
    if (_dom_tree != nullptr) {
        return _dom_tree->strictly_dominates(
            const_cast<BasicBlock *>(fact_block),
            const_cast<BasicBlock *>(context_block));
    }
    return false;
}

size_t AlignmentAnalysis::_known_bits_alignment_of(
    const Value *value, size_t maximum_alignment) const noexcept {
    using namespace alignment_analysis_detail;
    if (!alignment_analysis_detail::is_scalar_integer_type(value == nullptr ? nullptr : value->type())) {
        return 1u;
    }
    auto known = compute_known_bits(value);
    return known_bits_alignment(known, maximum_alignment);
}

size_t AlignmentAnalysis::_base_alignment_of(
    const Value *value, size_t maximum_alignment) const noexcept {
    using namespace alignment_analysis_detail;
    if (!alignment_analysis_detail::is_scalar_integer_type(value == nullptr ? nullptr : value->type())) {
        return 1u;
    }
    if (value->isa<Constant>()) {
        return leaf_alignment(value, maximum_alignment);
    }
    if (value->isa<Instruction>()) {
        if (auto iter = _base_alignment.find(value);
            iter != _base_alignment.end()) {
            return std::min(iter->second, maximum_alignment);
        }
        if (is_integer_candidate(value)) {
            auto stateless = integer_value_guaranteed_alignment(
                value, maximum_alignment);
            return std::min(stateless, maximum_alignment);
        }
    }
    return 1u;
}

size_t AlignmentAnalysis::_guaranteed_alignment_with_facts(
    const Value *value, const Instruction *context,
    size_t maximum_alignment) const noexcept {
    using namespace alignment_analysis_detail;
    luisa::unordered_map<const Value *, size_t> assumed;
    for (auto &&fact : _assume_facts) {
        if (!_assume_applies(fact.assume, context)) { continue; }
        auto alignment = std::min(fact.alignment, maximum_alignment);
        if (auto iter = assumed.find(fact.value); iter != assumed.end()) {
            iter->second = std::max(iter->second, alignment);
        } else {
            assumed.emplace(fact.value, alignment);
        }
    }
    auto assumed_alignment = [&](const Value *candidate) noexcept -> size_t {
        if (auto iter = assumed.find(candidate); iter != assumed.end()) {
            return iter->second;
        }
        return 1u;
    };
    auto effective_leaf = [&](const Value *leaf) noexcept -> size_t {
        auto base = _base_alignment_of(leaf, maximum_alignment);
        return std::max(base, assumed_alignment(leaf));
    };
    if (!is_integer_candidate(value)) {
        return std::min(maximum_alignment, effective_leaf(value));
    }

    constexpr uint32_t max_local_values = 256u;
    luisa::vector<const Instruction *> local;
    luisa::unordered_map<const Instruction *, uint32_t> local_index;
    luisa::vector<const Instruction *> stack;
    stack.emplace_back(static_cast<const Instruction *>(value));
    while (!stack.empty()) {
        auto *inst = stack.back();
        stack.pop_back();
        if (local_index.find(inst) != local_index.end()) { continue; }
        if (local.size() >= max_local_values) {
            return std::min(maximum_alignment,
                            _base_alignment_of(value, maximum_alignment));
        }
        auto index = static_cast<uint32_t>(local.size());
        local_index.emplace(inst, index);
        local.emplace_back(inst);
        for_each_value_operand(inst, [&](const Value *operand) noexcept {
            if (is_integer_candidate(operand)) {
                auto *operand_inst =
                    static_cast<const Instruction *>(operand);
                if (local_index.find(operand_inst) == local_index.end()) {
                    stack.emplace_back(operand_inst);
                }
            }
        });
    }
    auto value_index = local_index.find(
        static_cast<const Instruction *>(value));
    if (value_index == local_index.end()) {
        return std::min(maximum_alignment,
                        _base_alignment_of(value, maximum_alignment));
    }

    luisa::vector<size_t> local_alignment(
        local.size(), maximum_alignment);
    luisa::vector<luisa::vector<uint32_t>> local_users(local.size());
    for (size_t i = 0u; i < local.size(); ++i) {
        for_each_value_operand(local[i], [&](const Value *operand) noexcept {
            if (is_integer_candidate(operand)) {
                auto *operand_inst =
                    static_cast<const Instruction *>(operand);
                if (auto iter = local_index.find(operand_inst);
                    iter != local_index.end()) {
                    local_users[iter->second].emplace_back(
                        static_cast<uint32_t>(i));
                }
            }
        });
    }

    auto operand_value = [&](const Value *operand) noexcept -> size_t {
        if (is_integer_candidate(operand)) {
            auto *operand_inst = static_cast<const Instruction *>(operand);
            if (auto iter = local_index.find(operand_inst);
                iter != local_index.end()) {
                return local_alignment[iter->second];
            }
        }
        return effective_leaf(operand);
    };
    auto evaluate = [&](size_t index) noexcept -> size_t {
        auto *inst = local[index];
        auto structural = size_t{1u};
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::PHI: {
                auto *phi = static_cast<const PhiInst *>(inst);
                if (_ungrounded_phis.find(inst) != _ungrounded_phis.end() ||
                    phi->incoming_count() == 0u) {
                    structural = 1u;
                } else {
                    structural = maximum_alignment;
                    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                        structural = std::min(
                            structural,
                            operand_value(phi->incoming(i).value));
                    }
                }
                break;
            }
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
                structural = transfer_instruction(
                    inst, operand_value, maximum_alignment);
                break;
            default: break;
        }
        auto known = size_t{1u};
        if (auto iter = _known_bits_alignment.find(inst);
            iter != _known_bits_alignment.end()) {
            known = std::min(iter->second, maximum_alignment);
        } else {
            known = _known_bits_alignment_of(inst, maximum_alignment);
        }
        auto result = std::min(
            maximum_alignment,
            std::max({structural, known, assumed_alignment(inst)}));
        return std::clamp(std::bit_floor(result),
                          size_t{1u}, maximum_alignment);
    };

    luisa::vector<uint8_t> in_queue(local.size(), 1u);
    luisa::vector<uint32_t> queue;
    queue.reserve(local.size());
    for (size_t i = 0u; i < local.size(); ++i) {
        queue.emplace_back(static_cast<uint32_t>(i));
    }
    auto head = size_t{0u};
    auto steps = uint64_t{0u};
    auto max_steps = uint64_t{64u} * (local.size() + 1u) + 256u;
    while (head < queue.size()) {
        if (++steps > max_steps) {
            return std::min(maximum_alignment,
                            _base_alignment_of(value, maximum_alignment));
        }
        auto index = static_cast<size_t>(queue[head++]);
        in_queue[index] = 0u;
        auto updated = evaluate(index);
        if (updated < local_alignment[index]) {
            local_alignment[index] = updated;
            for (auto user : local_users[index]) {
                if (in_queue[user] == 0u) {
                    in_queue[user] = 1u;
                    queue.emplace_back(user);
                }
            }
        }
    }
    return local_alignment[value_index->second];
}

size_t AlignmentAnalysis::guaranteed_alignment(
    const Value *value, const Instruction *context,
    size_t maximum_alignment) const noexcept {
    using namespace alignment_analysis_detail;
    maximum_alignment = std::bit_floor(maximum_alignment);
    if (maximum_alignment == 0u) { maximum_alignment = 1u; }
    if (!alignment_analysis_detail::is_scalar_integer_type(value == nullptr ? nullptr : value->type())) {
        return 1u;
    }
    if (!_analyzed || _definition == nullptr) {
        return integer_value_guaranteed_alignment(value, maximum_alignment);
    }
    auto query_maximum = std::min(maximum_alignment, _maximum_alignment);
    if (query_maximum <= 1u) { return 1u; }
    if (_assume_facts.empty()) {
        return std::min(query_maximum,
                        _base_alignment_of(value, query_maximum));
    }
    return _guaranteed_alignment_with_facts(
        value, context, query_maximum);
}

bool AlignmentAnalysis::is_aligned_and_nowrap_span(
    const Value *base, int64_t const_offset,
    size_t span_bytes, size_t required_align,
    const Instruction *context) const noexcept {
    return is_aligned_and_nowrap_span(
        base, const_offset, span_bytes, required_align,
        static_cast<const Type *>(nullptr), context);
}

bool AlignmentAnalysis::is_aligned_and_nowrap_span(
    const Value *base, int64_t const_offset,
    size_t span_bytes, size_t required_align,
    const Type *offset_type,
    const Instruction *context) const noexcept {
    using namespace alignment_analysis_detail;
    if (span_bytes == 0u || required_align == 0u ||
        (required_align & (required_align - 1u)) != 0u) {
        return false;
    }
    auto valid_type = false;
    auto max_value = max_value_for_offset_type(offset_type, valid_type);
    if (!valid_type) { return false; }
    auto width = offset_type == nullptr ?
                     64u :
                     static_cast<uint32_t>(offset_type->size() * 8u);
    if (base == nullptr) {
        if (const_offset < 0) { return false; }
        auto c = static_cast<uint64_t>(const_offset);
        if (c > max_value) { return false; }
        if (span_bytes - 1u > max_value - static_cast<size_t>(c)) {
            return false;
        }
        return (c % required_align) == 0u;
    }
    auto span_alignment = std::bit_ceil(span_bytes);
    if (span_alignment == 0u) { return false; }
    auto required = std::max(required_align, span_alignment);
    if (static_cast<uint32_t>(std::countr_zero(required)) > width) {
        return false;
    }
    auto c = static_cast<uint64_t>(const_offset);
    if ((c & (required - 1u)) != 0u) { return false; }
    auto alignment = guaranteed_alignment(base, context, required);
    return alignment >= required;
}

}// namespace luisa::compute::xir
