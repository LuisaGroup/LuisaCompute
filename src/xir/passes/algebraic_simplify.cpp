#include <luisa/xir/passes/algebraic_simplify.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/undefined.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/optional.h>

#include "helpers.h"

#include <cmath>
#include <limits>
#include <bit>
#include <cstring>

namespace luisa::compute::xir {

namespace detail {

namespace simplify_algebraic_detail {
template<typename T>
[[nodiscard]] static T load_constant_scalar(const void *data) noexcept {
    T value;
    std::memcpy(&value, data, sizeof(T));
    return value;
}

}  // namespace simplify_algebraic_detail
// Check if a Constant has a specific value
[[nodiscard]] static bool is_const_value(const Value *v, int32_t expected) noexcept {
    if (!v->isa<Constant>()) return false;
    auto c = static_cast<const Constant *>(v);
    auto t = c->type();
    auto check_scalar = [expected](const Type *st, const void *data) noexcept {
        if (st->is_int32()) {
            return simplify_algebraic_detail::load_constant_scalar<int32_t>(data) == expected;
        }
        if (st->is_uint32()) {
            return static_cast<int32_t>(
                       simplify_algebraic_detail::load_constant_scalar<uint32_t>(data)) == expected;
        }
        if (st->is_float32()) {
            return simplify_algebraic_detail::load_constant_scalar<float>(data) ==
                   static_cast<float>(expected);
        }
        return false;
    };
    if (t->is_scalar()) return check_scalar(t, c->data());
    if (t->is_vector()) {
        auto elem = t->element();
        auto stride = elem->size();
        auto base = static_cast<const std::byte *>(c->data());
        for (size_t i = 0; i < t->dimension(); ++i) {
            if (!check_scalar(elem, base + i * stride)) return false;
        }
        return true;
    }
    return false;
}

[[nodiscard]] static bool is_const_zero(const Value *v) noexcept { return is_const_value(v, 0); }
[[nodiscard]] static bool is_const_one(const Value *v) noexcept { return is_const_value(v, 1); }

// Unlike equality with zero, this distinguishes +0 from -0. The identity
// x - (+0) == x preserves signed zero, while x - (-0) does not.
namespace simplify_algebraic_detail {
[[nodiscard]] static bool is_const_positive_float_zero(const Value *v) noexcept {
    if (!v->isa<Constant>()) return false;
    auto c = static_cast<const Constant *>(v);
    auto t = c->type();
    auto check_scalar = [](const Type *st, const void *data) noexcept {
        if (st->is_float32()) {
            auto x = load_constant_scalar<float>(data);
            return x == 0.0f && !std::signbit(x);
        }
        if (st->is_float64()) {
            auto x = load_constant_scalar<double>(data);
            return x == 0.0 && !std::signbit(x);
        }
        return false;
    };
    if (t->is_scalar()) return check_scalar(t, c->data());
    if (t->is_vector()) {
        auto elem = t->element();
        auto stride = elem->size();
        auto base = static_cast<const std::byte *>(c->data());
        for (size_t i = 0; i < t->dimension(); ++i) {
            if (!check_scalar(elem, base + i * stride)) return false;
        }
        return true;
    }
    return false;
}

}  // namespace simplify_algebraic_detail
[[nodiscard]] static bool is_float_like(const Type *type) noexcept {
    return type != nullptr &&
           (type->is_float_or_float_vector() ||
            (type->is_matrix() && type->element()->is_float()));
}

[[nodiscard]] static luisa::optional<size_t> decode_constant_index(const Value *value) noexcept {
    uint64_t index = 0u;
    if (!try_decode_constant_nonnegative_integer(value, index)) {
        return luisa::nullopt;
    }
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
        if (index > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return luisa::nullopt;
        }
    }
    return static_cast<size_t>(index);
}

[[nodiscard]] static bool indices_equal(Value *a, Value *b) noexcept {
    if (a == nullptr || b == nullptr) { return false; }
    if (a == b && !a->isa<Constant>()) {
        return a->type() != nullptr && (a->type()->is_int() || a->type()->is_uint());
    }
    auto lhs = decode_constant_index(a);
    auto rhs = decode_constant_index(b);
    return lhs.has_value() && rhs.has_value() && *lhs == *rhs;
}

[[nodiscard]] static bool is_power_of_two(uint64_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

[[nodiscard]] static uint64_t floor_log2(uint64_t v) noexcept {
    return std::bit_width(v) - 1u;
}

[[nodiscard]] static bool is_unsigned_integer_type(const Type *type) noexcept {
    if (type == nullptr) return false;
    if (type->is_uint32() || type->is_uint64()) return true;
    if (type->is_vector()) {
        auto *elem = type->element();
        return elem != nullptr && (elem->is_uint32() || elem->is_uint64());
    }
    return false;
}

[[nodiscard]] static bool decode_uniform_unsigned_constant(
    const Value *value, uint64_t &result) noexcept {
    if (value == nullptr || !value->isa<Constant>() ||
        !is_unsigned_integer_type(value->type())) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = value->type();
    auto decode_lane = [](const Type *lane_type,
                          const std::byte *data) noexcept -> uint64_t {
        if (lane_type->is_uint32()) {
            uint32_t lane = 0u;
            std::memcpy(&lane, data, sizeof(lane));
            return lane;
        }
        uint64_t lane = 0u;
        std::memcpy(&lane, data, sizeof(lane));
        return lane;
    };
    if (type->is_scalar()) {
        result = decode_lane(
            type, static_cast<const std::byte *>(constant->data()));
        return true;
    }
    auto *element = type->element();
    auto *bytes = static_cast<const std::byte *>(constant->data());
    auto first = decode_lane(element, bytes);
    for (auto lane = 1u; lane < type->dimension(); ++lane) {
        if (decode_lane(element, bytes + lane * element->size()) != first) {
            return false;
        }
    }
    result = first;
    return true;
}

[[nodiscard]] static bool is_proven_nonzero_integer_constant(
    const Value *value) noexcept {
    if (value == nullptr || !value->isa<Constant>() ||
        value->type() == nullptr) {
        return false;
    }
    auto *type = value->type();
    auto *element = type->is_vector() ? type->element() : type;
    if (element == nullptr ||
        !(element->is_int() || element->is_uint())) {
        return false;
    }
    auto lane_count = type->is_vector() ? type->dimension() : 1u;
    auto lane_size = element->size();
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(value)->data());
    for (auto lane = 0u; lane < lane_count; ++lane) {
        auto nonzero = false;
        for (auto byte = 0u; byte < lane_size; ++byte) {
            nonzero |= bytes[lane * lane_size + byte] != std::byte{0};
        }
        if (!nonzero) { return false; }
    }
    return true;
}

// Create a scalar or vector constant where all elements have the same numeric value.
// The created constant has the same type as `like_type` (unsigned integer
// scalar/vector). Typed host values, rather than hand-written little-endian
// bytes, preserve the Constant ABI on every supported host byte order.
[[nodiscard]] static Constant *create_broadcast_constant(
    Module *module, const Type *like_type, uint64_t value) noexcept {
    if (like_type->is_scalar()) {
        if (like_type->is_uint32()) {
            auto lane = static_cast<uint32_t>(value);
            return module->create_constant(like_type, &lane);
        }
        if (like_type->is_uint64()) {
            return module->create_constant(like_type, &value);
        }
        return nullptr;
    }
    if (like_type->is_vector()) {
        auto dim = like_type->dimension();
        auto *element = like_type->element();
        if (element == nullptr ||
            !(element->is_uint32() || element->is_uint64())) {
            return nullptr;
        }
        auto elem_size = element->size();
        luisa::vector<std::byte> elem_data(elem_size, std::byte{0});
        if (element->is_uint32()) {
            auto lane = static_cast<uint32_t>(value);
            std::memcpy(elem_data.data(), &lane, sizeof(lane));
        } else {
            std::memcpy(elem_data.data(), &value, sizeof(value));
        }
        luisa::vector<std::byte> data(dim * elem_size);
        for (size_t i = 0u; i < dim; ++i) {
            std::memcpy(data.data() + i * elem_size, elem_data.data(), elem_size);
        }
        return module->create_constant(like_type, data.data());
    }
    return nullptr;
}

[[nodiscard]] static bool indices_provably_different(Value *a, Value *b) noexcept {
    auto lhs = decode_constant_index(a);
    auto rhs = decode_constant_index(b);
    return lhs.has_value() && rhs.has_value() && *lhs != *rhs;
}

namespace simplify_algebraic_detail {
[[nodiscard]] static Value *try_simplify(
    ArithmeticInst *inst, Module *module, XIRBuilder &builder,
    AlgebraicSimplifyOptions options, bool &changed_in_place) noexcept {
    changed_in_place = false;
    auto op = inst->op();
    auto type = inst->type();
    if (type == nullptr) return nullptr;

    switch (op) {
        case ArithmeticOp::BINARY_ADD: {
            if (!is_float_like(type)) {
                if (is_const_zero(inst->operand(1))) return inst->operand(0);
                if (is_const_zero(inst->operand(0))) return inst->operand(1);
            }
            break;
        }
        case ArithmeticOp::BINARY_SUB: {
            if ((!is_float_like(type) && is_const_zero(inst->operand(1))) ||
                (is_float_like(type) && is_const_positive_float_zero(inst->operand(1)))) {
                return inst->operand(0);
            }
            if (inst->operand(0) == inst->operand(1) &&
                (!is_float_like(type) || options.enable_fast_math)) {
                return module->create_constant_zero(type);
            }
            break;
        }
        case ArithmeticOp::BINARY_MUL: {
            if (is_const_one(inst->operand(1))) return inst->operand(0);
            if (is_const_one(inst->operand(0))) return inst->operand(1);
            if (!is_float_like(type) && (is_const_zero(inst->operand(0)) || is_const_zero(inst->operand(1)))) {
                return module->create_constant_zero(type);
            }
            break;
        }
        case ArithmeticOp::BINARY_DIV: {
            if (is_const_one(inst->operand(1))) return inst->operand(0);
            if (!is_float_like(type) && is_const_zero(inst->operand(0))) {
                if (is_proven_nonzero_integer_constant(
                        inst->operand(1))) {
                    return module->create_constant_zero(type);
                }
            }
            // Unsigned integer division by power-of-two constant:
            //   x / pow2 → x >> log2(pow2)
            if (is_unsigned_integer_type(type)) {
                uint64_t divisor = 0u;
                if (decode_uniform_unsigned_constant(
                        inst->operand(1), divisor) &&
                    divisor > 0u && is_power_of_two(divisor)) {
                    auto shift = floor_log2(divisor);
                    builder.set_insertion_point(inst);
                    auto *shift_const = create_broadcast_constant(
                        module, inst->operand(0)->type(), shift);
                    if (shift_const != nullptr) {
                        return builder.call(
                            type, ArithmeticOp::BINARY_SHIFT_RIGHT,
                            {inst->operand(0), shift_const});
                    }
                }
            }
            break;
        }
        case ArithmeticOp::BINARY_MOD: {
            // Unsigned integer modulo by power-of-two constant:
            //   x % pow2 → x & (pow2 - 1)
            if (is_unsigned_integer_type(type)) {
                uint64_t divisor = 0u;
                if (decode_uniform_unsigned_constant(
                        inst->operand(1), divisor) &&
                    divisor > 0u && is_power_of_two(divisor)) {
                    auto mask = divisor - 1u;
                    builder.set_insertion_point(inst);
                    auto *mask_const = create_broadcast_constant(
                        module, inst->operand(0)->type(), mask);
                    if (mask_const != nullptr) {
                        return builder.call(
                            type, ArithmeticOp::BINARY_BIT_AND,
                            {inst->operand(0), mask_const});
                    }
                }
            }
            break;
        }
        case ArithmeticOp::BINARY_BIT_AND: {
            // x & 0 → 0
            if (is_const_zero(inst->operand(0)) || is_const_zero(inst->operand(1)))
                return module->create_constant_zero(type);
            // x & -1 (all bits) → x (for uint32: 0xFFFFFFFF)
            break;
        }
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR: {
            if (is_const_zero(inst->operand(1))) return inst->operand(0);
            if (is_const_zero(inst->operand(0))) return inst->operand(1);
            break;
        }
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT: {
            // x << 0 → x, x >> 0 → x
            if (is_const_zero(inst->operand(1))) return inst->operand(0);
            break;
        }
        case ArithmeticOp::UNARY_MINUS: {
            // -0 → 0 (for non-float)
            if (is_const_zero(inst->operand(0)) && !is_float_like(type))
                return inst->operand(0);
            break;
        }
        case ArithmeticOp::EXTRACT: {
            auto idx = inst->operand(1);
            auto idx_val = decode_constant_index(idx);
            if (!idx_val.has_value()) break;
            auto src = inst->operand(0);
            while (src->isa<Instruction>()) {
                auto src_inst = static_cast<Instruction *>(src);
                if (!src_inst->isa<ArithmeticInst>()) break;
                auto src_arith = static_cast<ArithmeticInst *>(src_inst);
                if (src_arith->op() == ArithmeticOp::AGGREGATE) {
                    if (inst->operand_count() == 2u && *idx_val < src_arith->operand_count()) {
                        return src_arith->operand(*idx_val);
                    }
                    break;
                }
                if (src_arith->op() == ArithmeticOp::INSERT) {
                    auto extract_index_count = inst->operand_count() - 1u;
                    auto insert_index_count = src_arith->operand_count() - 2u;
                    auto index_count = std::min(extract_index_count, insert_index_count);
                    auto all_indices_match = extract_index_count == insert_index_count;
                    auto indices_differ = false;
                    for (size_t i = 0u; i < index_count; ++i) {
                        auto extract_index = inst->operand(i + 1u);
                        auto insert_index = src_arith->operand(i + 2u);
                        all_indices_match &= indices_equal(extract_index, insert_index);
                        indices_differ |= indices_provably_different(extract_index, insert_index);
                        if (indices_differ) { break; }
                    }
                    if (all_indices_match) {
                        return src_arith->operand(1);
                    }
                    if (!indices_differ) { break; }
                    src = src_arith->operand(0);
                    continue;
                }
                break;
            }
            if (src != inst->operand(0)) {
                inst->set_operand(0, src);
                changed_in_place = true;
            }
            break;
        }
        case ArithmeticOp::SELECT: {
            auto cond = inst->operand(2);
            if (cond->isa<Constant>()) {
                auto c = static_cast<const Constant *>(cond);
                if (c->type()->is_bool()) {
                    return c->as<bool>() ? inst->operand(1) : inst->operand(0);
                }
            }
            if (inst->operand(0) == inst->operand(1)) return inst->operand(0);
            break;
        }
        case ArithmeticOp::AGGREGATE: {
            if (inst->operand_count() == 0) break;
            if (!inst->type()->is_vector()) break;
            auto first_op = inst->operand(0);
            if (!first_op->isa<Instruction>()) break;
            auto first_inst = static_cast<Instruction *>(first_op);
            if (!first_inst->isa<ArithmeticInst>()) break;
            auto first_arith = static_cast<ArithmeticInst *>(first_inst);
            if (first_arith->op() != ArithmeticOp::EXTRACT) break;
            if (first_arith->operand_count() < 2) break;
            auto common_src = first_arith->operand(0);
            if (!common_src->type()->is_vector()) break;
            if (common_src->type()->element() != inst->type()->element()) break;
            auto first_idx = first_arith->operand(1);
            auto src_dim = common_src->type()->dimension();
            luisa::vector<Value *> shuffle_operands;
            shuffle_operands.reserve(inst->operand_count() + 1);
            shuffle_operands.emplace_back(common_src);
            auto first_idx_val = decode_constant_index(first_idx);
            if (!first_idx_val.has_value() || *first_idx_val >= src_dim) break;
            shuffle_operands.emplace_back(first_idx);
            bool all_match = true;
            bool identity = common_src->type() == inst->type() && *first_idx_val == 0u;
            for (size_t i = 1; i < inst->operand_count(); ++i) {
                auto op_i = inst->operand(i);
                if (!op_i->isa<Instruction>()) {
                    all_match = false;
                    break;
                }
                auto op_inst = static_cast<Instruction *>(op_i);
                if (!op_inst->isa<ArithmeticInst>()) {
                    all_match = false;
                    break;
                }
                auto op_arith = static_cast<ArithmeticInst *>(op_inst);
                if (op_arith->op() != ArithmeticOp::EXTRACT) {
                    all_match = false;
                    break;
                }
                if (op_arith->operand(0) != common_src) {
                    all_match = false;
                    break;
                }
                auto op_idx = op_arith->operand(1);
                auto op_idx_val = decode_constant_index(op_idx);
                if (!op_idx_val.has_value() || *op_idx_val >= src_dim) {
                    all_match = false;
                    break;
                }
                identity &= *op_idx_val == i;
                shuffle_operands.emplace_back(op_idx);
            }
            if (all_match) {
                if (identity) return common_src;
                builder.set_insertion_point(inst);
                return builder.call(inst->type(), ArithmeticOp::SHUFFLE, shuffle_operands);
            }
            break;
        }
        case ArithmeticOp::INSERT: {
            auto base = inst->operand(0);
            auto val = inst->operand(1);
            auto idx = inst->operand(2);
            auto idx_val = decode_constant_index(idx);
            if (!idx_val.has_value()) break;
            if (base->isa<Instruction>()) {
                auto base_inst = static_cast<Instruction *>(base);
                if (base_inst->isa<ArithmeticInst>()) {
                    auto base_arith = static_cast<ArithmeticInst *>(base_inst);
                    if (base_arith->op() == ArithmeticOp::AGGREGATE &&
                        inst->operand_count() == 3u && *idx_val < base_arith->operand_count()) {
                        luisa::vector<Value *> elems;
                        elems.reserve(base_arith->operand_count());
                        for (size_t i = 0; i < base_arith->operand_count(); ++i) {
                            elems.emplace_back(i == *idx_val ? val : base_arith->operand(i));
                        }
                        builder.set_insertion_point(inst);
                        return builder.call(inst->type(), ArithmeticOp::AGGREGATE, elems);
                    }
                    if (base_arith->op() == ArithmeticOp::INSERT) {
                        bool all_indices_match = inst->operand_count() == base_arith->operand_count();
                        for (size_t i = 2; all_indices_match && i < inst->operand_count(); ++i) {
                            auto outer_idx = inst->operand(i);
                            auto inner_idx = base_arith->operand(i);
                            if (!indices_equal(outer_idx, inner_idx)) {
                                all_indices_match = false;
                                break;
                            }
                        }
                        if (all_indices_match) {
                            inst->set_operand(0, base_arith->operand(0));
                            changed_in_place = true;
                            return nullptr;
                        }
                    }
                }
            }
            if (inst->operand_count() == 3u && inst->type() != nullptr &&
                (inst->type()->is_vector() || inst->type()->is_array())) {
                auto dim = inst->type()->dimension();
                // Zero-sized arrays are valid XIR types but have no valid
                // INSERT index. Guard the subtraction and element access even
                // for malformed input so the pass remains a conservative
                // no-op instead of indexing an empty reconstruction vector.
                if (dim != 0u && *idx_val < dim &&
                    *idx_val == dim - 1u) {
                    luisa::vector<Value *> elems(dim, nullptr);
                    elems[*idx_val] = val;
                    auto cur = base;
                    bool valid = true;
                    for (auto slot = static_cast<int32_t>(dim) - 2; slot >= 0; --slot) {
                        if (cur->isa<Undefined>()) {
                            valid = false;
                            break;
                        }
                        if (!cur->isa<Instruction>()) {
                            valid = false;
                            break;
                        }
                        auto cur_inst = static_cast<Instruction *>(cur);
                        if (!cur_inst->isa<ArithmeticInst>()) {
                            valid = false;
                            break;
                        }
                        auto cur_arith = static_cast<ArithmeticInst *>(cur_inst);
                        if (cur_arith->op() != ArithmeticOp::INSERT || cur_arith->operand_count() != 3u) {
                            valid = false;
                            break;
                        }
                        auto ci = cur_arith->operand(2);
                        auto ci_val = decode_constant_index(ci);
                        if (!ci_val.has_value() || *ci_val != static_cast<size_t>(slot)) {
                            valid = false;
                            break;
                        }
                        elems[slot] = cur_arith->operand(1);
                        cur = cur_arith->operand(0);
                    }
                    if (valid && cur->isa<Undefined>()) {
                        bool all_filled = true;
                        for (auto e : elems) {
                            if (!e) {
                                all_filled = false;
                                break;
                            }
                        }
                        if (all_filled) {
                            builder.set_insertion_point(inst);
                            return builder.call(inst->type(), ArithmeticOp::AGGREGATE, elems);
                        }
                    }
                }
            }
            break;
        }
        default:
            break;
    }
    return nullptr;
}

}  // namespace simplify_algebraic_detail

// ---------------------------------------------------------------------------
// Float2Int: rewrite `cast<int>(float_tree_of_int_leaves)` into the equivalent
// integer expression.
//
// The rewrite is exact only when every intermediate floating-point value is an
// integer that is representable without rounding in the source float type:
// `|v| <= 2^24` for `float32` (24-bit significand) and `|v| <= 2^53` for
// `float64`. Under that bound, floating-point +, -, * and negation on integers
// agree with infinite-precision integer arithmetic, so the same expression
// computed in `int32`/`uint32` (`float32` source) or `int64`/`uint64`
// (`float64` source) yields exactly the same bits. Any leaf whose integer range
// is not provably inside the bound (a full 32-bit `uint`, for instance, where
// `16777217` must round to `16777216`) makes the whole rewrite fail closed.
// ---------------------------------------------------------------------------

namespace simplify_float2int_detail {

struct IntRange {
    int64_t lo{0};
    int64_t hi{0};
};

[[nodiscard]] static bool read_scalar_int_constant(
    const Constant *constant, int64_t &out) noexcept {
    if (constant == nullptr) { return false; }
    auto *type = constant->type();
    if (type == nullptr || !type->is_scalar()) { return false; }
    auto *data = constant->data();
    if (type->is_int8()) {
        int8_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = v;
        return true;
    }
    if (type->is_uint8()) {
        uint8_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = v;
        return true;
    }
    if (type->is_int16()) {
        int16_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = v;
        return true;
    }
    if (type->is_uint16()) {
        uint16_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = v;
        return true;
    }
    if (type->is_int32()) {
        int32_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = v;
        return true;
    }
    if (type->is_uint32()) {
        uint32_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = v;
        return true;
    }
    if (type->is_int64()) {
        int64_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = v;
        return true;
    }
    if (type->is_uint64()) {
        uint64_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(v);
        return true;
    }
    return false;
}

// The full representable range of a scalar integer type, expressed in
// `int64_t`. `uint64_t` has no such representation and therefore fails: an
// interval that does not fit in `int64_t` is never inferred.
[[nodiscard]] static bool int_type_limits(const Type *type, IntRange &range) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    if (type->is_int8()) {
        range = IntRange{-128, 127};
        return true;
    }
    if (type->is_uint8()) {
        range = IntRange{0, 255};
        return true;
    }
    if (type->is_int16()) {
        range = IntRange{-32768, 32767};
        return true;
    }
    if (type->is_uint16()) {
        range = IntRange{0, 65535};
        return true;
    }
    if (type->is_int32()) {
        range = IntRange{std::numeric_limits<int32_t>::min(),
                         std::numeric_limits<int32_t>::max()};
        return true;
    }
    if (type->is_uint32()) {
        range = IntRange{0, std::numeric_limits<uint32_t>::max()};
        return true;
    }
    if (type->is_int64()) {
        range = IntRange{std::numeric_limits<int64_t>::min(),
                         std::numeric_limits<int64_t>::max()};
        return true;
    }
    return false;
}

[[nodiscard]] static bool range_within(const IntRange &range, const IntRange &limits) noexcept {
    return range.lo >= limits.lo && range.hi <= limits.hi;
}

// Destination types additionally accept `uint64_t`, whose full range does not
// fit in `int64_t` but whose accepted results are bounded by +/- 2^53 anyway.
[[nodiscard]] static bool dst_type_limits(const Type *type, IntRange &range) noexcept {
    if (int_type_limits(type, range)) { return true; }
    if (type != nullptr && type->is_scalar() && type->is_uint64()) {
        range = IntRange{0, std::numeric_limits<int64_t>::max()};
        return true;
    }
    return false;
}

[[nodiscard]] static bool range_within_limit(const IntRange &range, int64_t limit) noexcept {
    return range.lo >= -limit && range.hi <= limit;
}

[[nodiscard]] static bool is_constant_scalar_int(const Value *value) noexcept {
    return value != nullptr && value->isa<Constant>() &&
           value->type() != nullptr && value->type()->is_scalar() &&
           (value->type()->is_int() || value->type()->is_uint());
}

// Interval of an SSA integer value, inferred from the operators that are known
// to bound their result without any data-flow input. Returns nothing when no
// `int64_t`-representable bound can be proven.
[[nodiscard]] static luisa::optional<IntRange> infer_exact_int_range(
    const Value *value, int depth) noexcept {
    if (value == nullptr || depth > 8) { return luisa::nullopt; }
    auto *type = value->type();
    IntRange limits;
    if (!int_type_limits(type, limits)) { return luisa::nullopt; }
    if (value->isa<Constant>()) {
        int64_t constant = 0;
        if (!read_scalar_int_constant(static_cast<const Constant *>(value), constant)) {
            return luisa::nullopt;
        }
        return IntRange{constant, constant};
    }
    auto *inst = value->isa<Instruction>()
                     ? static_cast<const Instruction *>(value)
                     : nullptr;
    if (inst != nullptr) {
        auto constant_operand = [](const Value *candidate) noexcept -> const Constant * {
            if (candidate == nullptr || !candidate->isa<Constant>()) { return nullptr; }
            auto *constant = static_cast<const Constant *>(candidate);
            int64_t ignored = 0;
            return read_scalar_int_constant(constant, ignored) ? constant : nullptr;
        };
        if (inst->isa<CastInst>()) {
            auto *cast = static_cast<const CastInst *>(inst);
            if (cast->op() == CastOp::STATIC_CAST && cast->value() != nullptr) {
                IntRange src_limits;
                if (int_type_limits(cast->value()->type(), src_limits) &&
                    range_within(src_limits, limits)) {
                    // Widening (or same-width) integer cast of a value whose
                    // range already fits the destination domain is exact.
                    if (auto inner = infer_exact_int_range(cast->value(), depth + 1)) {
                        if (range_within(*inner, limits)) { return inner; }
                    }
                }
            }
        } else if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<const ArithmeticInst *>(inst);
            auto count = arith->operand_count();
            switch (arith->op()) {
                case ArithmeticOp::BINARY_BIT_AND: {
                    if (count != 2u) { break; }
                    const Value *other = nullptr;
                    const Constant *mask = nullptr;
                    if ((mask = constant_operand(arith->operand(1))) != nullptr) {
                        other = arith->operand(0);
                    } else if ((mask = constant_operand(arith->operand(0))) != nullptr) {
                        other = arith->operand(1);
                    }
                    if (mask == nullptr) { break; }
                    int64_t mask_value = 0;
                    if (!read_scalar_int_constant(mask, mask_value)) { break; }
                    if (type->is_uint()) {
                        if (mask_value < 0) { break; }
                        auto hi = mask_value;
                        if (auto other_range = infer_exact_int_range(other, depth + 1);
                            other_range.has_value() && other_range->lo >= 0 &&
                            other_range->hi < hi) {
                            hi = other_range->hi;
                        }
                        return IntRange{0, hi};
                    }
                    if (mask_value >= 0) { return IntRange{0, mask_value}; }
                    break;
                }
                case ArithmeticOp::BINARY_SHIFT_RIGHT: {
                    if (count != 2u || !type->is_uint()) { break; }
                    if (!is_constant_scalar_int(arith->operand(1))) { break; }
                    int64_t shift = 0;
                    if (!read_scalar_int_constant(
                            static_cast<const Constant *>(arith->operand(1)), shift)) {
                        break;
                    }
                    if (shift < 0 || shift >= 64) { break; }
                    auto hi = limits.hi >> shift;
                    if (auto other_range = infer_exact_int_range(arith->operand(0), depth + 1);
                        other_range.has_value() && other_range->lo >= 0 &&
                        (other_range->hi >> shift) < hi) {
                        hi = other_range->hi >> shift;
                    }
                    return IntRange{0, hi};
                }
                case ArithmeticOp::BINARY_MOD: {
                    if (count != 2u || !type->is_uint()) { break; }
                    if (!is_constant_scalar_int(arith->operand(1))) { break; }
                    int64_t divisor = 0;
                    if (!read_scalar_int_constant(
                            static_cast<const Constant *>(arith->operand(1)), divisor)) {
                        break;
                    }
                    if (divisor <= 0) { break; }
                    return IntRange{0, divisor - 1};
                }
                case ArithmeticOp::MIN:
                case ArithmeticOp::MAX: {
                    if (count != 2u) { break; }
                    const Value *other = nullptr;
                    const Constant *constant = nullptr;
                    if ((constant = constant_operand(arith->operand(1))) != nullptr) {
                        other = arith->operand(0);
                    } else if ((constant = constant_operand(arith->operand(0))) != nullptr) {
                        other = arith->operand(1);
                    }
                    if (constant == nullptr) { break; }
                    int64_t bound = 0;
                    if (!read_scalar_int_constant(constant, bound)) { break; }
                    auto base = limits;
                    if (auto other_range = infer_exact_int_range(other, depth + 1)) {
                        base = *other_range;
                    }
                    if (arith->op() == ArithmeticOp::MIN) {
                        return IntRange{std::min(base.lo, bound), std::min(base.hi, bound)};
                    }
                    return IntRange{std::max(base.lo, bound), std::max(base.hi, bound)};
                }
                case ArithmeticOp::SELECT: {
                    if (count != 3u) { break; }
                    auto a = infer_exact_int_range(arith->operand(0), depth + 1);
                    auto b = infer_exact_int_range(arith->operand(1), depth + 1);
                    if (!a.has_value() || !b.has_value()) { break; }
                    return IntRange{std::min(a->lo, b->lo), std::max(a->hi, b->hi)};
                }
                default: break;
            }
        }
    }
    // Everything else falls back to the type's own full range, which is always
    // a sound over-approximation.
    return limits;
}

struct FloatTreeAnalysis {
    const Type *fp_type{nullptr};
    int64_t exact_limit{0};
    size_t node_budget{32u};
    bool saw_int_leaf{false};
    int64_t min_lo{std::numeric_limits<int64_t>::max()};
    // Analysis order: an operand is always recorded before its parent, so a
    // reversed sweep peels the dead tree from the root downwards.
    luisa::vector<const Value *> order;
    luisa::unordered_map<const Value *, luisa::optional<IntRange>> memo;
};

[[nodiscard]] static luisa::optional<IntRange> decode_float_constant(
    const Constant *constant, const FloatTreeAnalysis &ctx) noexcept {
    if (constant == nullptr) { return luisa::nullopt; }
    double value = 0.0;
    if (ctx.fp_type->is_float32()) {
        float v = 0.0f;
        std::memcpy(&v, constant->data(), sizeof(v));
        value = static_cast<double>(v);
    } else if (ctx.fp_type->is_float64()) {
        double v = 0.0;
        std::memcpy(&v, constant->data(), sizeof(v));
        value = v;
    } else {
        return luisa::nullopt;
    }
    if (!std::isfinite(value) || std::trunc(value) != value) { return luisa::nullopt; }
    auto limit = static_cast<double>(ctx.exact_limit);
    if (value < -limit || value > limit) { return luisa::nullopt; }
    auto integer = static_cast<int64_t>(value);
    return IntRange{integer, integer};
}

[[nodiscard]] static luisa::optional<IntRange> analyze_float_node(
    const Value *value, FloatTreeAnalysis &ctx, int depth) noexcept;

[[nodiscard]] static luisa::optional<IntRange> analyze_float_arith(
    const ArithmeticInst *arith, FloatTreeAnalysis &ctx, int depth) noexcept {
    if (arith == nullptr || !arith->metadata_list().empty()) { return luisa::nullopt; }
    auto op = arith->op();
    auto count = arith->operand_count();
    if (op == ArithmeticOp::UNARY_MINUS) {
        if (count != 1u) { return luisa::nullopt; }
        auto operand = analyze_float_node(arith->operand(0), ctx, depth + 1);
        if (!operand.has_value()) { return luisa::nullopt; }
        IntRange result{-operand->hi, -operand->lo};
        if (!range_within_limit(result, ctx.exact_limit)) { return luisa::nullopt; }
        return result;
    }
    if (op != ArithmeticOp::BINARY_ADD && op != ArithmeticOp::BINARY_SUB &&
        op != ArithmeticOp::BINARY_MUL) {
        return luisa::nullopt;
    }
    if (count != 2u) { return luisa::nullopt; }
    auto lhs = analyze_float_node(arith->operand(0), ctx, depth + 1);
    if (!lhs.has_value()) { return luisa::nullopt; }
    auto rhs = analyze_float_node(arith->operand(1), ctx, depth + 1);
    if (!rhs.has_value()) { return luisa::nullopt; }
    IntRange result;
    if (op == ArithmeticOp::BINARY_ADD) {
        result = IntRange{lhs->lo + rhs->lo, lhs->hi + rhs->hi};
    } else if (op == ArithmeticOp::BINARY_SUB) {
        result = IntRange{lhs->lo - rhs->hi, lhs->hi - rhs->lo};
    } else {
        // Bounded multiplies: reject as soon as one product can exceed the
        // exactness limit, so `int64_t` never overflows.
        auto limit = ctx.exact_limit;
        auto checked_mul = [limit](int64_t a, int64_t b, int64_t &out) noexcept {
            if (a == 0 || b == 0) {
                out = 0;
                return true;
            }
            auto ma = a < 0 ? -a : a;
            auto mb = b < 0 ? -b : b;
            if (ma > limit / mb) { return false; }
            out = a * b;
            return true;
        };
        int64_t p0 = 0;
        int64_t p1 = 0;
        int64_t p2 = 0;
        int64_t p3 = 0;
        if (!checked_mul(lhs->lo, rhs->lo, p0) ||
            !checked_mul(lhs->lo, rhs->hi, p1) ||
            !checked_mul(lhs->hi, rhs->lo, p2) ||
            !checked_mul(lhs->hi, rhs->hi, p3)) {
            return luisa::nullopt;
        }
        result = IntRange{std::min(std::min(p0, p1), std::min(p2, p3)),
                          std::max(std::max(p0, p1), std::max(p2, p3))};
    }
    if (!range_within_limit(result, ctx.exact_limit)) { return luisa::nullopt; }
    return result;
}

[[nodiscard]] static luisa::optional<IntRange> analyze_float_node(
    const Value *value, FloatTreeAnalysis &ctx, int depth) noexcept {
    if (value == nullptr || depth > 16 || ctx.node_budget == 0u ||
        ctx.fp_type == nullptr) {
        return luisa::nullopt;
    }
    if (auto iter = ctx.memo.find(value); iter != ctx.memo.end()) {
        return iter->second;
    }
    ctx.node_budget--;
    luisa::optional<IntRange> result = luisa::nullopt;
    if (value->type() == ctx.fp_type) {
        if (value->isa<Constant>()) {
            result = decode_float_constant(static_cast<const Constant *>(value), ctx);
        } else if (value->isa<Instruction>()) {
            auto *inst = static_cast<const Instruction *>(value);
            if (inst->isa<CastInst>()) {
                auto *cast = static_cast<const CastInst *>(inst);
                if (cast->op() == CastOp::STATIC_CAST && cast->value() != nullptr) {
                    if (auto leaf = infer_exact_int_range(cast->value(), 0)) {
                        if (range_within_limit(*leaf, ctx.exact_limit)) {
                            ctx.saw_int_leaf = true;
                            result = leaf;
                        }
                    }
                }
            } else if (inst->isa<ArithmeticInst>()) {
                result = analyze_float_arith(
                    static_cast<const ArithmeticInst *>(inst), ctx, depth);
            }
        }
    }
    if (result.has_value() && result->lo < ctx.min_lo) {
        ctx.min_lo = result->lo;
    }
    ctx.order.push_back(value);
    ctx.memo.insert_or_assign(value, result);
    return result;
}

[[nodiscard]] static Constant *create_int_constant(
    Module *module, const Type *type, int64_t value) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    std::byte buffer[sizeof(uint64_t)] = {};
    if (type->is_int8()) {
        auto v = static_cast<int8_t>(value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_uint8()) {
        auto v = static_cast<uint8_t>(value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_int16()) {
        auto v = static_cast<int16_t>(value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_uint16()) {
        auto v = static_cast<uint16_t>(value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_int32()) {
        auto v = static_cast<int32_t>(value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_uint32()) {
        auto v = static_cast<uint32_t>(value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_int64()) {
        std::memcpy(buffer, &value, sizeof(value));
    } else if (type->is_uint64()) {
        auto v = static_cast<uint64_t>(value);
        std::memcpy(buffer, &v, sizeof(v));
    } else {
        return nullptr;
    }
    return module->create_constant(type, buffer);
}

struct Float2IntRebuild {
    Module *module{nullptr};
    XIRBuilder *builder{nullptr};
    const Type *work_type{nullptr};
    luisa::unordered_map<const Value *, Value *> memo;
};

[[nodiscard]] static Value *rebuild_int_node(
    const Value *value, Float2IntRebuild &ctx) noexcept {
    if (value == nullptr || ctx.work_type == nullptr) { return nullptr; }
    if (auto iter = ctx.memo.find(value); iter != ctx.memo.end()) {
        return iter->second;
    }
    Value *result = nullptr;
    if (value->isa<Constant>()) {
        auto *constant = static_cast<const Constant *>(value);
        auto *type = constant->type();
        if (type == ctx.work_type) {
            result = const_cast<Constant *>(constant);
        } else if (type != nullptr && (type->is_float32() || type->is_float64())) {
            double data = 0.0;
            if (type->is_float32()) {
                float v = 0.0f;
                std::memcpy(&v, constant->data(), sizeof(v));
                data = static_cast<double>(v);
            } else {
                std::memcpy(&data, constant->data(), sizeof(data));
            }
            result = create_int_constant(ctx.module, ctx.work_type, static_cast<int64_t>(data));
        }
    } else if (value->isa<CastInst>()) {
        auto *cast = static_cast<const CastInst *>(value);
        auto *source = cast->value();
        if (source != nullptr && source->type() != nullptr) {
            if (source->type() == ctx.work_type) {
                result = const_cast<Value *>(source);
            } else {
                result = ctx.builder->cast_(ctx.work_type, CastOp::STATIC_CAST,
                                            const_cast<Value *>(source));
            }
        }
    } else if (value->isa<ArithmeticInst>()) {
        auto *arith = static_cast<const ArithmeticInst *>(value);
        auto op = arith->op();
        if (op == ArithmeticOp::UNARY_MINUS && arith->operand_count() == 1u) {
            auto *operand = rebuild_int_node(arith->operand(0), ctx);
            if (operand != nullptr) {
                result = ctx.builder->call(ctx.work_type, op, {operand});
            }
        } else if (arith->operand_count() == 2u) {
            auto *lhs = rebuild_int_node(arith->operand(0), ctx);
            auto *rhs = lhs == nullptr ? nullptr : rebuild_int_node(arith->operand(1), ctx);
            if (lhs != nullptr && rhs != nullptr) {
                result = ctx.builder->call(ctx.work_type, op, {lhs, rhs});
            }
        }
    }
    if (result != nullptr) {
        ctx.memo.insert_or_assign(value, result);
    }
    return result;
}

// `cast<dst_int>(float_tree)` -> integer expression of the same value.
[[nodiscard]] static bool rewrite_float2int_cast(
    CastInst *cast, Module *module, XIRBuilder &builder,
    luisa::vector<ManagedPtr<Instruction>> &removed_storage) noexcept {
    if (cast == nullptr || module == nullptr) { return false; }
    if (cast->op() != CastOp::STATIC_CAST) { return false; }
    // An annotated cast has a unique metadata owner; there is no valid owner for
    // the replacement tree.
    if (!cast->metadata_list().empty()) { return false; }
    auto *dst_type = cast->type();
    IntRange dst_limits;
    if (!dst_type_limits(dst_type, dst_limits)) { return false; }
    auto *source = cast->value();
    if (source == nullptr || source->type() == nullptr) { return false; }
    auto *fp_type = source->type();
    int64_t exact_limit = 0;
    if (fp_type->is_float32()) {
        exact_limit = int64_t{1} << 24;
    } else if (fp_type->is_float64()) {
        exact_limit = int64_t{1} << 53;
    } else {
        // float16/bfloat16/float8, vectors, matrices and everything else: the
        // reduction to `int32_t`/`int64_t` arithmetic below would be inexact.
        return false;
    }
    FloatTreeAnalysis analysis;
    analysis.fp_type = fp_type;
    analysis.exact_limit = exact_limit;
    auto root = analyze_float_node(source, analysis, 0);
    if (!root.has_value()) { return false; }
    // Pure floating-point constant trees are constant-folded elsewhere.
    if (!analysis.saw_int_leaf) { return false; }
    if (!range_within(*root, dst_limits)) { return false; }
    const Type *work_type = nullptr;
    if (fp_type->is_float32()) {
        if (dst_type->is_uint32() && analysis.min_lo >= 0) {
            work_type = Type::of<uint32_t>();
        } else {
            work_type = Type::of<int32_t>();
        }
    } else {
        if (dst_type->is_uint64() && analysis.min_lo >= 0) {
            work_type = Type::of<uint64_t>();
        } else {
            work_type = Type::of<int64_t>();
        }
    }
    if (work_type == nullptr) { return false; }
    Float2IntRebuild rebuild;
    rebuild.module = module;
    rebuild.builder = &builder;
    rebuild.work_type = work_type;
    builder.set_insertion_point(cast->prev());
    auto *rebuilt = rebuild_int_node(source, rebuild);
    if (rebuilt == nullptr) { return false; }
    if (rebuilt->type() != dst_type) {
        rebuilt = builder.cast_(dst_type, CastOp::STATIC_CAST, rebuilt);
    }
    if (rebuilt == nullptr) { return false; }
    cast->replace_all_uses_with(rebuilt);
    removed_storage.emplace_back(cast->remove_self());
    // Peel the now dead floating-point tree. Nodes that are still shared keep
    // their uses; annotated nodes keep their unique metadata owner.
    luisa::unordered_map<const Value *, bool> removed;
    auto progress = true;
    while (progress) {
        progress = false;
        for (auto iter = analysis.order.rbegin(); iter != analysis.order.rend(); ++iter) {
            auto *node = *iter;
            if (node == nullptr || removed.contains(node)) { continue; }
            auto *inst = node->isa<Instruction>()
                             ? const_cast<Instruction *>(static_cast<const Instruction *>(node))
                             : nullptr;
            if (inst == nullptr || !inst->is_linked()) { continue; }
            if (!inst->metadata_list().empty()) {
                removed.insert_or_assign(node, true);
                continue;
            }
            if (inst->use_list().empty()) {
                removed.insert_or_assign(node, true);
                removed_storage.emplace_back(inst->remove_self());
                progress = true;
            }
        }
    }
    return true;
}

}  // namespace simplify_float2int_detail

static void algebraic_simplify_on_function(Function *function, AlgebraicSimplifyInfo &info, AlgebraicSimplifyOptions options) noexcept {
    if (function == nullptr) { return; }
    auto def = function->definition();
    if (def == nullptr || def->body_block() == nullptr) { return; }
    auto module = function->parent_module();
    XIRBuilder builder;

    luisa::vector<Instruction *> to_simplify;
    traverse_local_instructions(def, [&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>() || inst->isa<CastInst>()) {
            to_simplify.push_back(inst);
        }
    });

    // Keep erased instructions alive until the traversal finishes so peeling a
    // dead Float2Int producer tree never invalidates later entries in `to_simplify`.
    luisa::vector<ManagedPtr<Instruction>> removed_storage;
    for (auto inst : to_simplify) {
        if (inst == nullptr || !inst->is_linked()) { continue; }
        // try_simplify may either return a shared operand/pooled constant or
        // create a new instruction. Without a uniform unique replacement
        // owner, preserve annotated instructions conservatively in place.
        if (!inst->metadata_list().empty()) { continue; }
        if (inst->isa<CastInst>()) {
            if (simplify_float2int_detail::rewrite_float2int_cast(
                    static_cast<CastInst *>(inst), module, builder, removed_storage)) {
                info.simplified_inst_count++;
            }
            continue;
        }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        auto changed_in_place = false;
        auto replacement = simplify_algebraic_detail::try_simplify(
            arith, module, builder, options, changed_in_place);
        if (replacement != nullptr) {
            arith->replace_all_uses_with(replacement);
            removed_storage.emplace_back(arith->remove_self());
            info.simplified_inst_count++;
        } else if (changed_in_place) {
            info.simplified_inst_count++;
        }
    }
}

}// namespace detail

AlgebraicSimplifyInfo algebraic_simplify_pass_run_on_function(Function *function, AlgebraicSimplifyOptions options) noexcept {
    AlgebraicSimplifyInfo info;
    detail::algebraic_simplify_on_function(function, info, options);
    return info;
}

AlgebraicSimplifyInfo algebraic_simplify_pass_run_on_module(Module *module, AlgebraicSimplifyOptions options, PassReport *report) noexcept {
    AlgebraicSimplifyInfo info;
    if (module == nullptr) {
        if (report != nullptr) { report->set("simplified_inst", 0u); }
        return info;
    }
    for (auto f : module->function_list()) {
        detail::algebraic_simplify_on_function(f, info, options);
    }
    if (report != nullptr) {
        report->set("simplified_inst", info.simplified_inst_count);
    }
    return info;
}

}// namespace luisa::compute::xir
