#include <luisa/xir/passes/demanded_bits.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/use.h>
#include <luisa/xir/user.h>

#include <algorithm>
#include <bit>
#include <cstring>

#include "../pointer_containers.h"
#include "helpers.h"

namespace luisa::compute::xir {
namespace demanded_bits_detail {

struct IntTypeInfo {
    uint32_t width{0u};
    uint32_t lanes{1u};
    const Type *element{nullptr};
    bool is_signed{false};
    bool is_bool{false};
    bool is_vector{false};
};

[[nodiscard]] bool get_int_type_info(const Type *type, IntTypeInfo &info) noexcept {
    info = {};
    if (type == nullptr) { return false; }
    const Type *element = type;
    bool is_vector = false;
    if (type->is_vector()) {
        is_vector = true;
        element = type->element();
        if (element == nullptr) { return false; }
    } else if (!type->is_scalar()) {
        return false;
    }
    if (element == nullptr || !element->is_scalar()) { return false; }
    uint32_t width = 0u;
    bool is_signed = false;
    bool is_bool = false;
    switch (element->tag()) {
        case Type::Tag::BOOL:
            width = 1u;
            is_bool = true;
            break;
        case Type::Tag::INT8:
            width = 8u;
            is_signed = true;
            break;
        case Type::Tag::UINT8: width = 8u; break;
        case Type::Tag::INT16:
            width = 16u;
            is_signed = true;
            break;
        case Type::Tag::UINT16: width = 16u; break;
        case Type::Tag::INT32:
            width = 32u;
            is_signed = true;
            break;
        case Type::Tag::UINT32: width = 32u; break;
        case Type::Tag::INT64:
            width = 64u;
            is_signed = true;
            break;
        case Type::Tag::UINT64: width = 64u; break;
        default: return false;
    }
    info.width = width;
    info.is_signed = is_signed;
    info.is_bool = is_bool;
    info.is_vector = is_vector;
    info.lanes = is_vector ? static_cast<uint32_t>(type->dimension()) : 1u;
    if (info.lanes == 0u) { return false; }
    info.element = element;
    return true;
}

[[nodiscard]] uint64_t low_bits_set(uint32_t width, uint32_t count) noexcept {
    if (width == 0u || count == 0u) { return 0u; }
    if (count >= width) { return KnownBits::mask_for_width(width); }
    return (uint64_t{1u} << count) - 1u;
}

[[nodiscard]] uint64_t high_bits_set(uint32_t width, uint32_t count) noexcept {
    if (width == 0u || count == 0u) { return 0u; }
    if (count >= width) { return KnownBits::mask_for_width(width); }
    return KnownBits::mask_for_width(width) & ~low_bits_set(width, width - count);
}

[[nodiscard]] uint64_t reverse_bits(uint64_t value, uint32_t width) noexcept {
    value &= KnownBits::mask_for_width(width);
    uint64_t result = 0u;
    for (uint32_t i = 0u; i < width; ++i) {
        result = (result << 1u) | ((value >> i) & 1u);
    }
    return result;
}

[[nodiscard]] uint64_t rotate_left_bits(uint64_t value, uint32_t shift, uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    auto mask = KnownBits::mask_for_width(width);
    value &= mask;
    if (shift == 0u) { return value; }
    if (width == 64u) {
        return (value << shift) | (value >> (64u - shift));
    }
    return ((value << shift) | (value >> (width - shift))) & mask;
}

[[nodiscard]] uint64_t rotate_right_bits(uint64_t value, uint32_t shift, uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    auto mask = KnownBits::mask_for_width(width);
    value &= mask;
    if (shift == 0u) { return value; }
    if (width == 64u) {
        return (value >> shift) | (value << (64u - shift));
    }
    return ((value >> shift) | (value << (width - shift))) & mask;
}

[[nodiscard]] uint32_t count_max_leading_zeros(uint64_t one_mask, uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    auto bits = one_mask & KnownBits::mask_for_width(width);
    if (width < 64u) { bits <<= (64u - width); }
    auto count = static_cast<uint32_t>(std::countl_zero(bits));
    return std::min(width, count);
}

[[nodiscard]] uint32_t count_max_trailing_zeros(uint64_t one_mask, uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    auto bits = one_mask & KnownBits::mask_for_width(width);
    auto count = static_cast<uint32_t>(std::countr_zero(bits));
    return std::min(width, count);
}

[[nodiscard]] uint64_t load_constant_lane_bits(
    const Constant *constant, const IntTypeInfo &info, uint32_t lane, bool &valid) noexcept {
    valid = true;
    auto *bytes = static_cast<const std::byte *>(constant->data());
    if (bytes == nullptr || info.element == nullptr) {
        valid = false;
        return 0u;
    }
    auto *lane_ptr = bytes + static_cast<size_t>(lane) * info.element->size();
    if (info.is_bool) {
        uint8_t value = 0u;
        std::memcpy(&value, lane_ptr, sizeof(value));
        if (value > 1u) {
            valid = false;
            return 0u;
        }
        return value;
    }
    switch (info.width) {
        case 8u: {
            uint8_t value = 0u;
            std::memcpy(&value, lane_ptr, sizeof(value));
            return value;
        }
        case 16u: {
            uint16_t value = 0u;
            std::memcpy(&value, lane_ptr, sizeof(value));
            return value;
        }
        case 32u: {
            uint32_t value = 0u;
            std::memcpy(&value, lane_ptr, sizeof(value));
            return value;
        }
        case 64u: {
            uint64_t value = 0u;
            std::memcpy(&value, lane_ptr, sizeof(value));
            return value;
        }
        default:
            valid = false;
            return 0u;
    }
}

[[nodiscard]] bool decode_uniform_nonnegative_integer(
    const Value *value, uint64_t &result) noexcept {
    if (value == nullptr || !value->isa<Constant>() || value->type() == nullptr) {
        return false;
    }
    IntTypeInfo info;
    if (!get_int_type_info(value->type(), info)) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto mask = KnownBits::mask_for_width(info.width);
    bool valid = true;
    auto first = load_constant_lane_bits(constant, info, 0u, valid) & mask;
    if (!valid) { return false; }
    for (uint32_t i = 1u; i < info.lanes; ++i) {
        auto lane = load_constant_lane_bits(constant, info, i, valid) & mask;
        if (!valid || lane != first) { return false; }
    }
    if (info.is_signed) {
        auto sign_bit = uint64_t{1u} << (info.width - 1u);
        if ((first & sign_bit) != 0u) { return false; }
    }
    result = first;
    return true;
}

[[nodiscard]] bool decode_uniform_bool_constant(
    const Value *value, bool &result) noexcept {
    if (value == nullptr || !value->isa<Constant>() || value->type() == nullptr) {
        return false;
    }
    IntTypeInfo info;
    if (!get_int_type_info(value->type(), info) || !info.is_bool) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    bool valid = true;
    auto first = load_constant_lane_bits(constant, info, 0u, valid);
    if (!valid) { return false; }
    for (uint32_t i = 1u; i < info.lanes; ++i) {
        auto lane = load_constant_lane_bits(constant, info, i, valid);
        if (!valid || lane != first) { return false; }
    }
    result = first != 0u;
    return true;
}

[[nodiscard]] KnownBits known_bits_of_constant(
    const Constant *constant, const IntTypeInfo &info) noexcept {
    auto width = info.width;
    if (width == 0u) { return KnownBits::make_unknown(0u); }
    auto mask = KnownBits::mask_for_width(width);
    uint64_t zero = mask;
    uint64_t one = mask;
    for (uint32_t i = 0u; i < info.lanes; ++i) {
        bool valid = true;
        auto bits = load_constant_lane_bits(constant, info, i, valid) & mask;
        if (!valid) { return KnownBits::make_unknown(width); }
        auto lane = KnownBits::make_constant(width, bits);
        zero &= lane.zero;
        one &= lane.one;
    }
    return KnownBits{zero & mask, one & mask, width};
}

[[nodiscard]] KnownBits compute_add_sub_known_bits(
    KnownBits lhs, KnownBits rhs, bool is_add) noexcept {
    auto width = lhs.bit_width;
    auto mask = KnownBits::mask_for_width(width);
    if (width == 0u || rhs.bit_width != width) {
        return KnownBits::make_unknown(width);
    }
    lhs.zero &= mask;
    lhs.one &= mask;
    rhs.zero &= mask;
    rhs.one &= mask;
    if (lhs.is_unknown() || rhs.is_unknown()) {
        return KnownBits::make_unknown(width);
    }
    if (!is_add) {
        std::swap(rhs.zero, rhs.one);
    }
    auto extra = is_add ? uint64_t{0u} : uint64_t{1u};
    auto possible_sum_zero = ((~lhs.zero & mask) + (~rhs.zero & mask) + extra) & mask;
    auto possible_sum_one = ((lhs.one & mask) + (rhs.one & mask) + extra) & mask;
    auto carry_known_zero = ~(possible_sum_zero ^ lhs.zero ^ rhs.zero) & mask;
    auto carry_known_one = (possible_sum_one ^ lhs.one ^ rhs.one) & mask;
    auto lhs_known = (lhs.zero | lhs.one) & mask;
    auto rhs_known = (rhs.zero | rhs.one) & mask;
    auto carry_known = carry_known_zero | carry_known_one;
    auto known = lhs_known & rhs_known & carry_known;
    KnownBits out = KnownBits::make_unknown(width);
    out.zero = (~possible_sum_zero) & known & mask;
    out.one = possible_sum_one & known & mask;
    return out;
}

[[nodiscard]] KnownBits compute_mul_known_bits(
    const KnownBits &lhs, const KnownBits &rhs) noexcept {
    auto width = lhs.bit_width;
    if (width == 0u || rhs.bit_width != width) {
        return KnownBits::make_unknown(width);
    }
    auto tz_lhs = std::min(width, lhs.count_min_trailing_zeros());
    auto tz_rhs = std::min(width, rhs.count_min_trailing_zeros());
    auto tz = std::min<uint32_t>(width, tz_lhs + tz_rhs);
    KnownBits out = KnownBits::make_unknown(width);
    out.zero = low_bits_set(width, tz);
    return out;
}

struct ActiveValueStack {
    static constexpr uint32_t capacity = 64u;
    const Value *values[capacity]{};
    uint32_t count{0u};
    uint32_t cycle_hits{0u};

    [[nodiscard]] bool contains(const Value *value) const noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            if (values[i] == value) { return true; }
        }
        return false;
    }
    void push(const Value *value) noexcept {
        if (count < capacity) { values[count++] = value; }
    }
    void pop() noexcept {
        if (count > 0u) { --count; }
    }
};

[[nodiscard]] KnownBits compute_known_bits_impl(
    const Value *value, uint32_t depth, uint32_t max_depth,
    ActiveValueStack &active, KnownBitsCache *cache) noexcept;

[[nodiscard]] KnownBits known_bits_of_cast(
    const CastInst *cast, const IntTypeInfo &dst_info,
    uint32_t depth, uint32_t max_depth, ActiveValueStack &active,
    KnownBitsCache *cache) noexcept {
    auto dst_width = dst_info.width;
    auto unknown = KnownBits::make_unknown(dst_width);
    auto *source = cast->value();
    if (source == nullptr || source->type() == nullptr) { return unknown; }
    IntTypeInfo src_info;
    if (!get_int_type_info(source->type(), src_info)) { return unknown; }
    if (src_info.lanes != dst_info.lanes) { return unknown; }
    if (cast->op() == CastOp::BITWISE_CAST) {
        if (src_info.width != dst_width) { return unknown; }
        auto kb = compute_known_bits_impl(source, depth, max_depth, active, cache);
        if (kb.bit_width != dst_width) { return unknown; }
        auto mask = KnownBits::mask_for_width(dst_width);
        return KnownBits{kb.zero & mask, kb.one & mask, dst_width};
    }
    if (cast->op() != CastOp::STATIC_CAST) { return unknown; }
    auto src_width = src_info.width;
    auto dst_mask = KnownBits::mask_for_width(dst_width);
    if (dst_info.is_bool) {
        if (src_info.is_bool) {
            auto kb = compute_known_bits_impl(source, depth, max_depth, active, cache);
            if (kb.bit_width != 1u) { return unknown; }
            return KnownBits{kb.zero & 1u, kb.one & 1u, 1u};
        }
        // Integer to bool is a truthiness conversion: zero maps to false and
        // any known-one bit proves true.
        auto kb = compute_known_bits_impl(source, depth, max_depth, active, cache);
        if (kb.bit_width != src_width) { return unknown; }
        if (kb.is_zero()) { return KnownBits::make_constant(1u, 0u); }
        if ((kb.one & kb.width_mask()) != 0u) {
            return KnownBits::make_constant(1u, 1u);
        }
        return unknown;
    }
    if (src_info.is_bool) {
        // bool value is 0 or 1; conversion to an integer zero-extends it.
        auto kb = compute_known_bits_impl(source, depth, max_depth, active, cache);
        if (kb.bit_width != 1u) { kb = KnownBits::make_unknown(1u); }
        KnownBits out = KnownBits::make_unknown(dst_width);
        out.zero = (kb.zero & 1u) | (dst_mask & ~uint64_t{1u});
        out.one = kb.one & 1u;
        return out;
    }
    auto kb = compute_known_bits_impl(source, depth, max_depth, active, cache);
    if (kb.bit_width != src_width) { return unknown; }
    auto src_mask = KnownBits::mask_for_width(src_width);
    if (dst_width <= src_width) {
        // Truncation (or same-width conversion) keeps the low destination bits.
        return KnownBits{kb.zero & dst_mask, kb.one & dst_mask, dst_width};
    }
    // Widening conversion.
    KnownBits out = KnownBits::make_unknown(dst_width);
    out.zero = kb.zero & src_mask;
    out.one = kb.one & src_mask;
    auto high_mask = dst_mask & ~src_mask;
    if (src_info.is_signed) {
        auto sign_bit = uint64_t{1u} << (src_width - 1u);
        if ((kb.zero & sign_bit) != 0u) {
            out.zero |= high_mask;
        } else if ((kb.one & sign_bit) != 0u) {
            out.one |= high_mask;
        }
    } else {
        out.zero |= high_mask;
    }
    return out;
}

[[nodiscard]] KnownBits known_bits_of_phi(
    const PhiInst *phi, const IntTypeInfo &info,
    uint32_t depth, uint32_t max_depth, ActiveValueStack &active,
    KnownBitsCache *cache) noexcept {
    auto width = info.width;
    auto mask = KnownBits::mask_for_width(width);
    auto unknown = KnownBits::make_unknown(width);
    if (phi->incoming_count() == 0u) { return unknown; }
    uint64_t zero = mask;
    uint64_t one = mask;
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        auto incoming = phi->incoming(i).value;
        if (incoming == nullptr || incoming->type() == nullptr) { return unknown; }
        IntTypeInfo incoming_info;
        if (!get_int_type_info(incoming->type(), incoming_info) ||
            incoming_info.width != width || incoming_info.lanes != info.lanes) {
            return unknown;
        }
        auto kb = compute_known_bits_impl(incoming, depth, max_depth, active, cache);
        if (kb.bit_width != width) { return unknown; }
        zero &= kb.zero;
        one &= kb.one;
        if ((zero & mask) == 0u && (one & mask) == 0u) { return unknown; }
    }
    return KnownBits{zero & mask, one & mask, width};
}

[[nodiscard]] KnownBits known_bits_of_arithmetic(
    const ArithmeticInst *inst, const IntTypeInfo &info,
    uint32_t depth, uint32_t max_depth, ActiveValueStack &active,
    KnownBitsCache *cache) noexcept {
    auto width = info.width;
    auto mask = KnownBits::mask_for_width(width);
    auto unknown = KnownBits::make_unknown(width);
    auto operand_kb = [&](size_t index, uint32_t expected_width) noexcept -> KnownBits {
        if (index >= inst->operand_count()) {
            return KnownBits::make_unknown(expected_width);
        }
        auto *operand = inst->operand(index);
        if (operand == nullptr || operand->type() == nullptr) {
            return KnownBits::make_unknown(expected_width);
        }
        IntTypeInfo operand_info;
        if (!get_int_type_info(operand->type(), operand_info) ||
            operand_info.width != expected_width ||
            operand_info.lanes != info.lanes) {
            return KnownBits::make_unknown(expected_width);
        }
        auto kb = compute_known_bits_impl(operand, depth, max_depth, active, cache);
        if (kb.bit_width != expected_width) {
            return KnownBits::make_unknown(expected_width);
        }
        auto expected_mask = KnownBits::mask_for_width(expected_width);
        kb.zero &= expected_mask;
        kb.one &= expected_mask;
        return kb;
    };
    switch (inst->op()) {
        case ArithmeticOp::UNARY_BIT_NOT: {
            if (inst->operand_count() != 1u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            return KnownBits{lhs.one & mask, lhs.zero & mask, width};
        }
        case ArithmeticOp::UNARY_MINUS: {
            if (info.is_bool || inst->operand_count() != 1u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto zero = KnownBits::make_constant(width, 0u);
            return compute_add_sub_known_bits(zero, lhs, false);
        }
        case ArithmeticOp::BINARY_ADD: {
            if (inst->operand_count() != 2u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto rhs = operand_kb(1u, width);
            if (info.is_bool) {
                // bool + bool is logical OR in XIR.
                return KnownBits{(lhs.zero & rhs.zero) & mask,
                                 (lhs.one | rhs.one) & mask, width};
            }
            return compute_add_sub_known_bits(lhs, rhs, true);
        }
        case ArithmeticOp::BINARY_SUB: {
            if (info.is_bool || inst->operand_count() != 2u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto rhs = operand_kb(1u, width);
            return compute_add_sub_known_bits(lhs, rhs, false);
        }
        case ArithmeticOp::BINARY_MUL: {
            if (info.is_bool || inst->operand_count() != 2u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto rhs = operand_kb(1u, width);
            return compute_mul_known_bits(lhs, rhs);
        }
        case ArithmeticOp::BINARY_BIT_AND: {
            if (inst->operand_count() != 2u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto rhs = operand_kb(1u, width);
            return KnownBits{(lhs.zero | rhs.zero) & mask,
                             (lhs.one & rhs.one) & mask, width};
        }
        case ArithmeticOp::BINARY_BIT_OR: {
            if (inst->operand_count() != 2u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto rhs = operand_kb(1u, width);
            return KnownBits{(lhs.zero & rhs.zero) & mask,
                             (lhs.one | rhs.one) & mask, width};
        }
        case ArithmeticOp::BINARY_BIT_XOR: {
            if (inst->operand_count() != 2u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto rhs = operand_kb(1u, width);
            auto zero = ((lhs.zero & rhs.zero) | (lhs.one & rhs.one)) & mask;
            auto one = ((lhs.zero & rhs.one) | (lhs.one & rhs.zero)) & mask;
            return KnownBits{zero, one, width};
        }
        case ArithmeticOp::BINARY_SHIFT_LEFT: {
            if (inst->operand_count() != 2u) { return unknown; }
            uint64_t amount = 0u;
            if (!decode_uniform_nonnegative_integer(inst->operand(1), amount) ||
                amount >= width) {
                return unknown;
            }
            auto shift = static_cast<uint32_t>(amount);
            auto lhs = operand_kb(0u, width);
            auto zero = ((lhs.zero << shift) | low_bits_set(width, shift)) & mask;
            auto one = (lhs.one << shift) & mask;
            return KnownBits{zero, one, width};
        }
        case ArithmeticOp::BINARY_SHIFT_RIGHT: {
            if (inst->operand_count() != 2u) { return unknown; }
            uint64_t amount = 0u;
            if (!decode_uniform_nonnegative_integer(inst->operand(1), amount) ||
                amount >= width) {
                return unknown;
            }
            auto shift = static_cast<uint32_t>(amount);
            auto lhs = operand_kb(0u, width);
            auto zero = (lhs.zero >> shift) & mask;
            auto one = (lhs.one >> shift) & mask;
            if (info.is_signed) {
                auto sign_bit = uint64_t{1u} << (width - 1u);
                auto fill = high_bits_set(width, shift);
                if ((lhs.zero & sign_bit) != 0u) {
                    zero |= fill;
                } else if ((lhs.one & sign_bit) != 0u) {
                    one |= fill;
                }
            } else {
                zero |= high_bits_set(width, shift);
            }
            return KnownBits{zero & mask, one & mask, width};
        }
        case ArithmeticOp::BINARY_ROTATE_LEFT:
        case ArithmeticOp::BINARY_ROTATE_RIGHT: {
            if (inst->operand_count() != 2u) { return unknown; }
            uint64_t amount = 0u;
            if (!decode_uniform_nonnegative_integer(inst->operand(1), amount) ||
                amount >= width) {
                return unknown;
            }
            auto shift = static_cast<uint32_t>(amount);
            auto lhs = operand_kb(0u, width);
            auto rotate = [&](uint64_t bits) noexcept {
                return inst->op() == ArithmeticOp::BINARY_ROTATE_LEFT ?
                           rotate_left_bits(bits & mask, shift, width) :
                           rotate_right_bits(bits & mask, shift, width);
            };
            return KnownBits{rotate(lhs.zero), rotate(lhs.one), width};
        }
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX: {
            if (inst->operand_count() < 2u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            auto rhs = operand_kb(1u, width);
            return KnownBits{lhs.zero & rhs.zero, lhs.one & rhs.one, width};
        }
        case ArithmeticOp::SELECT: {
            if (inst->operand_count() != 3u) { return unknown; }
            // XIR SELECT operand order: (false_value, true_value, condition).
            bool condition = false;
            if (decode_uniform_bool_constant(inst->operand(2), condition)) {
                return operand_kb(condition ? 1u : 0u, width);
            }
            auto false_kb = operand_kb(0u, width);
            auto true_kb = operand_kb(1u, width);
            return KnownBits{false_kb.zero & true_kb.zero,
                             false_kb.one & true_kb.one, width};
        }
        case ArithmeticOp::CLZ:
        case ArithmeticOp::CTZ:
        case ArithmeticOp::POPCOUNT: {
            if (inst->operand_count() != 1u) { return unknown; }
            auto *operand = inst->operand(0u);
            IntTypeInfo operand_info;
            if (operand == nullptr || operand->type() == nullptr ||
                !get_int_type_info(operand->type(), operand_info) ||
                operand_info.lanes != info.lanes || operand_info.width < 2u) {
                return unknown;
            }
            // Count results are bounded by the operand bit width. The number of
            // bits needed to represent that bound is zeroed at the top.
            uint32_t required_bits = 0u;
            for (auto bound = operand_info.width; bound != 0u; bound >>= 1u) {
                ++required_bits;
            }
            if (width > required_bits) {
                return KnownBits{high_bits_set(width, width - required_bits), 0u, width};
            }
            return unknown;
        }
        case ArithmeticOp::REVERSE: {
            if (inst->operand_count() != 1u) { return unknown; }
            auto lhs = operand_kb(0u, width);
            return KnownBits{reverse_bits(lhs.zero, width),
                             reverse_bits(lhs.one, width), width};
        }
        case ArithmeticOp::ABS: {
            if (inst->operand_count() != 1u) { return unknown; }
            if (info.is_bool) { return unknown; }
            auto lhs = operand_kb(0u, width);
            if (!info.is_signed || lhs.is_non_negative()) { return lhs; }
            return unknown;
        }
        default: return unknown;
    }
}

[[nodiscard]] KnownBits compute_known_bits_impl(
    const Value *value, uint32_t depth, uint32_t max_depth,
    ActiveValueStack &active, KnownBitsCache *cache) noexcept {
    IntTypeInfo info;
    if (value == nullptr || !get_int_type_info(value->type(), info)) {
        return KnownBits::make_unknown(0u);
    }
    auto width = info.width;
    auto unknown = KnownBits::make_unknown(width);
    if (value->isa<Constant>()) {
        return known_bits_of_constant(static_cast<const Constant *>(value), info);
    }
    if (value->isa<SpecialRegister>()) {
        auto *register_value = static_cast<const SpecialRegister *>(value);
        if (register_value->derived_special_register_tag() ==
                DerivedSpecialRegisterTag::WARP_LANE_ID &&
            !info.is_vector && width == 32u) {
            // Warp lane index is conservatively below 128 across supported
            // GPU targets, so bits 7..31 are known zero.
            return KnownBits{KnownBits::mask_for_width(32u) & ~uint64_t{0x7Fu},
                             0u, 32u};
        }
        return unknown;
    }
    if (!value->isa<Instruction>() || depth >= max_depth) {
        return unknown;
    }
    if (active.contains(value)) {
        ++active.cycle_hits;
        return unknown;
    }
    auto remaining_depth = static_cast<uint32_t>(max_depth - depth);
    if (cache != nullptr) {
        if (auto iter = cache->entries.find(value);
            iter != cache->entries.end() &&
            iter->second.remaining_depth >= remaining_depth) {
            return iter->second.bits;
        }
    }
    auto cycle_hits_before = active.cycle_hits;
    active.push(value);
    auto *inst = static_cast<const Instruction *>(value);
    KnownBits result = unknown;
    if (inst->isa<CastInst>()) {
        result = known_bits_of_cast(
            static_cast<const CastInst *>(inst), info,
            depth + 1u, max_depth, active, cache);
    } else if (inst->isa<ArithmeticInst>()) {
        result = known_bits_of_arithmetic(
            static_cast<const ArithmeticInst *>(inst), info,
            depth + 1u, max_depth, active, cache);
    } else if (inst->isa<PhiInst>()) {
        result = known_bits_of_phi(
            static_cast<const PhiInst *>(inst), info,
            depth + 1u, max_depth, active, cache);
    }
    active.pop();
    result.bit_width = width;
    auto mask = KnownBits::mask_for_width(width);
    result.zero &= mask;
    result.one &= mask & ~result.zero;
    if (cache != nullptr && active.cycle_hits == cycle_hits_before) {
        auto iter = cache->entries.find(value);
        if (iter == cache->entries.end() ||
            iter->second.remaining_depth < remaining_depth) {
            cache->entries.insert_or_assign(
                value, KnownBitsCache::Entry{result, remaining_depth});
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Demand transfer functions
// ---------------------------------------------------------------------------

struct DemandQuery {
    const Instruction *user{nullptr};
    size_t operand_index{0u};
    const Value *operand{nullptr};
    uint64_t aout{0u};
    IntTypeInfo user_info{};
    IntTypeInfo operand_info{};
    bool user_is_int{false};
    bool known_computed{false};
    KnownBits known0{};
    KnownBits known1{};
};

void ensure_operand_known_bits(DemandQuery &query) noexcept {
    if (query.known_computed) { return; }
    query.known_computed = true;
    auto width = query.user_info.width;
    auto unknown = KnownBits::make_unknown(width);
    query.known0 = unknown;
    query.known1 = unknown;
    if (!query.user_is_int || width == 0u) { return; }
    auto read_known = [&](size_t index) noexcept -> KnownBits {
        if (index >= query.user->operand_count()) { return unknown; }
        auto *operand = query.user->operand(index);
        if (operand == nullptr || operand->type() == nullptr) { return unknown; }
        IntTypeInfo info;
        if (!get_int_type_info(operand->type(), info) ||
            info.width != width ||
            info.lanes != query.user_info.lanes) {
            return unknown;
        }
        auto kb = compute_known_bits(operand, 6u);
        if (kb.bit_width != width) { return unknown; }
        return kb;
    };
    query.known0 = read_known(0u);
    query.known1 = read_known(1u);
}

[[nodiscard]] uint64_t determine_live_operand_bits_add_carry(
    unsigned operand_no, uint64_t aout,
    KnownBits lhs, KnownBits rhs, uint64_t extra) noexcept {
    auto width = lhs.bit_width;
    auto mask = KnownBits::mask_for_width(width);
    lhs.zero &= mask;
    lhs.one &= mask;
    rhs.zero &= mask;
    rhs.one &= mask;
    // Boundary bits' carry out is unaffected by their carry in.
    auto bound = (lhs.zero & rhs.zero) | (lhs.one & rhs.one);
    auto rbound = reverse_bits(bound, width);
    auto raout = reverse_bits(aout & mask, width);
    auto rprop = (raout + (raout | (~rbound & mask))) & mask;
    auto racarry = rprop ^ (~rbound & mask);
    auto acarry = reverse_bits(racarry & mask, width);
    uint64_t needed_zero = 0u;
    uint64_t needed_one = 0u;
    if (operand_no == 0u) {
        needed_zero = lhs.zero | (~rhs.zero & mask);
        needed_one = lhs.one | (~rhs.one & mask);
    } else {
        needed_zero = rhs.zero | (~lhs.zero & mask);
        needed_one = rhs.one | (~lhs.one & mask);
    }
    auto possible_sum_zero =
        ((~lhs.zero & mask) + (~rhs.zero & mask) + extra) & mask;
    auto possible_sum_one =
        ((lhs.one & mask) + (rhs.one & mask) + extra) & mask;
    auto needed = ((~possible_sum_zero & mask) | needed_zero) &
                  (possible_sum_one | needed_one) & mask;
    return (aout | (acarry & needed)) & mask;
}

[[nodiscard]] uint64_t determine_live_operand_bits(DemandQuery &query) noexcept {
    auto width = query.operand_info.width;
    auto mask = KnownBits::mask_for_width(width);
    auto aout = query.aout;
    uint64_t ab = mask;
    if (!query.user_is_int) {
        // Non-integer users demand all bits of any integer operand.
        return ab;
    }
    auto output_width = query.user_info.width;
    auto same_width = width == output_width;
    if (query.user->isa<ArithmeticInst>()) {
        auto *arith = static_cast<const ArithmeticInst *>(query.user);
        auto op = arith->op();
        auto operand_count = arith->operand_count();
        auto index = query.operand_index;
        auto ensure = [&]() noexcept { ensure_operand_known_bits(query); };
        switch (op) {
            case ArithmeticOp::BINARY_BIT_AND: {
                if (operand_count < 2u || index > 1u || !same_width) { break; }
                ensure();
                if (index == 0u) {
                    ab = aout & ~query.known1.zero & mask;
                } else {
                    ab = aout & ~(query.known0.zero & ~query.known1.zero) & mask;
                }
                break;
            }
            case ArithmeticOp::BINARY_BIT_OR: {
                if (operand_count < 2u || index > 1u || !same_width) { break; }
                ensure();
                if (index == 0u) {
                    ab = aout & ~query.known1.one & mask;
                } else {
                    ab = aout & ~(query.known0.one & ~query.known1.one) & mask;
                }
                break;
            }
            case ArithmeticOp::BINARY_BIT_XOR: {
                if (operand_count < 2u || index > 1u || !same_width) { break; }
                ab = aout & mask;
                break;
            }
            case ArithmeticOp::UNARY_BIT_NOT: {
                if (operand_count != 1u || index != 0u || !same_width) { break; }
                ab = aout & mask;
                break;
            }
            case ArithmeticOp::BINARY_ADD:
            case ArithmeticOp::BINARY_SUB: {
                if (query.user_info.is_bool || operand_count < 2u ||
                    index > 1u || !same_width) {
                    break;
                }
                ensure();
                auto lhs = query.known0;
                auto rhs = query.known1;
                lhs.bit_width = width;
                rhs.bit_width = width;
                auto extra = op == ArithmeticOp::BINARY_ADD ? uint64_t{0u} : uint64_t{1u};
                if (op == ArithmeticOp::BINARY_SUB) {
                    std::swap(rhs.zero, rhs.one);
                }
                ab = determine_live_operand_bits_add_carry(
                    static_cast<unsigned>(index), aout & mask, lhs, rhs, extra);
                break;
            }
            case ArithmeticOp::BINARY_MUL: {
                if (operand_count < 2u || index > 1u || !same_width) { break; }
                auto masked = aout & mask;
                uint32_t active_bits = masked == 0u ?
                                           0u :
                                           static_cast<uint32_t>(64u - std::countl_zero(masked));
                if (active_bits > width) { active_bits = width; }
                ab = low_bits_set(width, active_bits);
                break;
            }
            case ArithmeticOp::BINARY_SHIFT_LEFT: {
                if (operand_count < 2u || index != 0u || !same_width) { break; }
                uint64_t amount = 0u;
                if (decode_uniform_nonnegative_integer(arith->operand(1), amount) &&
                    amount < width) {
                    ab = (aout >> amount) & mask;
                }
                break;
            }
            case ArithmeticOp::BINARY_SHIFT_RIGHT: {
                if (operand_count < 2u || index != 0u || !same_width) { break; }
                uint64_t amount = 0u;
                if (decode_uniform_nonnegative_integer(arith->operand(1), amount) &&
                    amount < width) {
                    auto shift = static_cast<uint32_t>(amount);
                    auto shifted = (aout << shift) & mask;
                    if (query.user_info.is_signed) {
                        // High result bits replicate the input sign bit.
                        auto high = high_bits_set(width, shift);
                        if ((aout & high) != 0u) {
                            shifted |= uint64_t{1u} << (width - 1u);
                        }
                    }
                    ab = shifted;
                }
                break;
            }
            case ArithmeticOp::BINARY_ROTATE_LEFT:
            case ArithmeticOp::BINARY_ROTATE_RIGHT: {
                if (operand_count < 2u || index != 0u || !same_width) { break; }
                uint64_t amount = 0u;
                if (decode_uniform_nonnegative_integer(arith->operand(1), amount) &&
                    amount < width) {
                    auto shift = static_cast<uint32_t>(amount);
                    ab = op == ArithmeticOp::BINARY_ROTATE_LEFT ?
                             rotate_right_bits(aout & mask, shift, width) :
                             rotate_left_bits(aout & mask, shift, width);
                }
                break;
            }
            case ArithmeticOp::SELECT: {
                if (operand_count != 3u) { break; }
                if (index == 2u) {
                    // The condition bit is always demanded by a live select.
                    ab = mask;
                } else if (index <= 1u && same_width) {
                    ab = aout & mask;
                }
                break;
            }
            case ArithmeticOp::MIN:
            case ArithmeticOp::MAX: {
                if (operand_count < 2u || index > 1u || !same_width) { break; }
                auto masked = aout & mask;
                if (masked != 0u) {
                    auto lowest = static_cast<uint32_t>(std::countr_zero(masked));
                    if (lowest < width) {
                        ab = mask & ~low_bits_set(width, lowest);
                    }
                }
                break;
            }
            case ArithmeticOp::CLZ:
            case ArithmeticOp::CTZ: {
                if (operand_count != 1u || index != 0u || !same_width) { break; }
                ensure();
                if (op == ArithmeticOp::CLZ) {
                    auto max_lz = count_max_leading_zeros(query.known0.one, width);
                    auto bits = std::min(width, max_lz + 1u);
                    ab = high_bits_set(width, bits);
                } else {
                    auto max_tz = count_max_trailing_zeros(query.known0.one, width);
                    auto bits = std::min(width, max_tz + 1u);
                    ab = low_bits_set(width, bits);
                }
                break;
            }
            case ArithmeticOp::REVERSE: {
                if (operand_count != 1u || index != 0u || !same_width) { break; }
                ab = reverse_bits(aout & mask, width);
                break;
            }
            default: break;
        }
        return ab & mask;
    }
    if (query.user->isa<CastInst>()) {
        auto *cast = static_cast<const CastInst *>(query.user);
        if (query.operand_index != 0u) { return mask; }
        if (cast->op() == CastOp::BITWISE_CAST) {
            if (same_width) { ab = aout & mask; }
            return ab & mask;
        }
        if (cast->op() != CastOp::STATIC_CAST) { return mask; }
        if (query.user_info.is_bool) {
            // Truthiness conversion: all source bits can affect "nonzero".
            return mask;
        }
        if (query.operand_info.is_bool) {
            // bool value is 0 or 1 and zero-extends; only source bit 0 maps.
            ab = aout & mask;
            return ab & mask;
        }
        if (output_width < width) {
            // Truncation: only the low destination bits are used.
            ab = aout & low_bits_set(width, output_width);
            return ab & mask;
        }
        if (same_width) {
            ab = aout & mask;
            return ab;
        }
        // Widening conversion.
        auto low_demand = aout & mask;
        if (query.operand_info.is_signed) {
            // High destination bits replicate the sign bit.
            auto high_out = high_bits_set(output_width, output_width - width);
            if ((aout & high_out) != 0u) {
                low_demand |= uint64_t{1u} << (width - 1u);
            }
        }
        return low_demand & mask;
    }
    if (query.user->isa<PhiInst>()) {
        if (same_width) { ab = aout & mask; }
        return ab & mask;
    }
    return ab;
}

}// namespace demanded_bits_detail

KnownBits compute_known_bits(const Value *value, uint32_t max_depth) noexcept {
    KnownBitsCache local_cache;
    return compute_known_bits(value, &local_cache, max_depth);
}

KnownBits compute_known_bits(const Value *value, KnownBitsCache *cache,
                             uint32_t max_depth) noexcept {
    using namespace demanded_bits_detail;
    IntTypeInfo info;
    if (value == nullptr || !get_int_type_info(value->type(), info)) {
        return KnownBits::make_unknown(0u);
    }
    if (max_depth > ActiveValueStack::capacity) {
        max_depth = ActiveValueStack::capacity;
    }
    ActiveValueStack active;
    return compute_known_bits_impl(value, 0u, max_depth, active, cache);
}

bool DemandedBitsAnalysis::is_always_live(const Instruction *inst) const noexcept {
    if (inst == nullptr) { return false; }
    if (inst->is_terminator()) { return true; }
    return !get_memory_info(const_cast<Instruction *>(inst)).is_removable_if_unused();
}

void DemandedBitsAnalysis::analyze(FunctionDefinition *def) noexcept {
    using namespace demanded_bits_detail;
    _definition = def;
    _analyzed = def != nullptr;
    _alive_bits.clear();
    _analyzed_insts.clear();
    _visited.clear();
    _dead_uses.clear();
    _known_bits_cache.clear();
    if (def == nullptr || def->body_block() == nullptr) { return; }

    luisa::vector<Instruction *> worklist;
    detail::DensePointerSet<const Instruction *> queued;
    auto push = [&](const Instruction *inst) noexcept {
        if (inst != nullptr && queued.emplace(inst).second) {
            worklist.emplace_back(const_cast<Instruction *>(inst));
        }
    };

    luisa::vector<Instruction *> instructions;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst != nullptr) {
            instructions.emplace_back(inst);
            _analyzed_insts.emplace(inst);
        }
    });

    // Root seeding: always-live instructions (terminators and side-effecting
    // instructions) are the roots of backward demand propagation.
    for (auto *inst : instructions) {
        if (!is_always_live(inst)) { continue; }
        IntTypeInfo info;
        if (get_int_type_info(inst->type(), info)) {
            _alive_bits.try_emplace(inst, 0u);
            push(inst);
        } else {
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *use = inst->operand_use(i);
                auto *value = use != nullptr ? use->value() : nullptr;
                if (value == nullptr || !value->isa<Instruction>()) { continue; }
                auto *operand_inst = static_cast<Instruction *>(value);
                IntTypeInfo operand_info;
                if (get_int_type_info(value->type(), operand_info)) {
                    _alive_bits[operand_inst] = KnownBits::mask_for_width(operand_info.width);
                    push(operand_inst);
                } else {
                    _visited.emplace(operand_inst);
                    push(operand_inst);
                }
            }
        }
    }

    while (!worklist.empty()) {
        auto *user = worklist.back();
        worklist.pop_back();
        queued.erase(user);

        IntTypeInfo user_info;
        auto user_is_int = get_int_type_info(user->type(), user_info);
        uint64_t aout = 0u;
        bool input_known_dead = false;
        if (user_is_int) {
            if (auto iter = _alive_bits.find(user); iter != _alive_bits.end()) {
                aout = iter->second;
            }
            input_known_dead = aout == 0u && !is_always_live(user);
        }

        bool known_computed = false;
        KnownBits known0{};
        KnownBits known1{};
        for (size_t i = 0u; i < user->operand_count(); ++i) {
            auto *use = user->operand_use(i);
            auto *value = use != nullptr ? use->value() : nullptr;
            if (value == nullptr) { continue; }
            auto *operand_inst = value->isa<Instruction>() ?
                                     static_cast<Instruction *>(value) :
                                     nullptr;
            auto is_argument = value->isa<Argument>();
            auto is_special_reg = value->isa<SpecialRegister>();
            if (operand_inst == nullptr && !is_argument && !is_special_reg) { continue; }

            IntTypeInfo operand_info;
            if (!get_int_type_info(value->type(), operand_info)) {
                if (operand_inst != nullptr && _visited.emplace(operand_inst).second) {
                    push(operand_inst);
                }
                continue;
            }

            auto width = operand_info.width;
            auto mask = KnownBits::mask_for_width(width);
            uint64_t ab = mask;
            if (input_known_dead) {
                ab = 0u;
            } else if (!user_is_int || is_always_live(user)) {
                ab = mask;
            } else {
                DemandQuery query{
                    .user = user,
                    .operand_index = i,
                    .operand = value,
                    .aout = aout,
                    .user_info = user_info,
                    .operand_info = operand_info,
                    .user_is_int = user_is_int,
                    .known_computed = known_computed,
                    .known0 = known0,
                    .known1 = known1,
                };
                ab = determine_live_operand_bits(query) & mask;
                known_computed = query.known_computed;
                known0 = query.known0;
                known1 = query.known1;
                if (ab == 0u) {
                    _dead_uses.emplace(use);
                } else {
                    _dead_uses.erase(use);
                }
            }
            if (operand_inst != nullptr) {
                auto [iter, inserted] = _alive_bits.try_emplace(operand_inst, 0u);
                auto merged = iter->second | ab;
                if (inserted || merged != iter->second) {
                    iter->second = merged;
                    push(operand_inst);
                }
            }
        }
    }
}

KnownBits DemandedBitsAnalysis::get_known_bits(const Value *value) const noexcept {
    return compute_known_bits(value, &_known_bits_cache, 6u);
}

uint64_t DemandedBitsAnalysis::get_demanded_bits(const Instruction *inst) const noexcept {
    using namespace demanded_bits_detail;
    if (inst == nullptr) { return 0u; }
    IntTypeInfo info;
    if (!get_int_type_info(inst->type(), info)) { return ~uint64_t{0u}; }
    auto mask = KnownBits::mask_for_width(info.width);
    if (auto iter = _alive_bits.find(inst); iter != _alive_bits.end()) {
        return iter->second & mask;
    }
    if (_analyzed_insts.contains(inst)) {
        // Analyzed but never demanded (e.g. dead instruction): zero bits.
        return 0u;
    }
    return mask;
}

uint64_t DemandedBitsAnalysis::get_demanded_bits(const Use *use) const noexcept {
    using namespace demanded_bits_detail;
    if (use == nullptr) { return 0u; }
    auto *value = use->value();
    if (value == nullptr || value->type() == nullptr) { return 0u; }
    IntTypeInfo operand_info;
    if (!get_int_type_info(value->type(), operand_info)) {
        return ~uint64_t{0u};
    }
    auto mask = KnownBits::mask_for_width(operand_info.width);
    if (is_use_dead(use)) { return 0u; }
    auto *user = use->user();
    if (user == nullptr || !user->isa<Instruction>()) { return mask; }
    auto *user_inst = static_cast<const Instruction *>(user);
    IntTypeInfo user_info;
    auto user_is_int = get_int_type_info(user_inst->type(), user_info);
    if (!user_is_int) { return mask; }
    size_t operand_index = user_inst->operand_count();
    for (size_t i = 0u; i < user_inst->operand_count(); ++i) {
        if (user_inst->operand_use(i) == use) {
            operand_index = i;
            break;
        }
    }
    if (operand_index >= user_inst->operand_count()) { return mask; }
    DemandQuery query{
        .user = user_inst,
        .operand_index = operand_index,
        .operand = value,
        .aout = get_demanded_bits(user_inst),
        .user_info = user_info,
        .operand_info = operand_info,
        .user_is_int = true,
        .known_computed = false,
        .known0 = KnownBits::make_unknown(user_info.width),
        .known1 = KnownBits::make_unknown(user_info.width),
    };
    return determine_live_operand_bits(query) & mask;
}

bool DemandedBitsAnalysis::is_instruction_dead(const Instruction *inst) const noexcept {
    if (inst == nullptr || !_analyzed) { return false; }
    if (is_always_live(inst)) { return false; }
    if (_visited.contains(inst)) { return false; }
    if (_alive_bits.contains(inst)) { return false; }
    return true;
}

bool DemandedBitsAnalysis::is_use_dead(const Use *use) const noexcept {
    using namespace demanded_bits_detail;
    if (use == nullptr || !_analyzed) { return false; }
    auto *value = use->value();
    if (value == nullptr || value->type() == nullptr) { return false; }
    IntTypeInfo operand_info;
    if (!get_int_type_info(value->type(), operand_info)) { return false; }
    auto *user = use->user();
    if (user == nullptr || !user->isa<Instruction>()) { return false; }
    auto *user_inst = static_cast<const Instruction *>(user);
    if (is_always_live(user_inst)) { return false; }
    if (_dead_uses.contains(use)) { return true; }
    IntTypeInfo user_info;
    if (get_int_type_info(user_inst->type(), user_info)) {
        if (auto iter = _alive_bits.find(user_inst); iter != _alive_bits.end() &&
                                                      iter->second == 0u) {
            return true;
        }
    }
    return false;
}

}// namespace luisa::compute::xir
