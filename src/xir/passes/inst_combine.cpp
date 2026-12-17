#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>

#include "helpers.h"
#include "inst_combine_internal.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace luisa::compute::xir::inst_combine_detail {

namespace {

[[nodiscard]] uint32_t supported_int_width(const Type *element) noexcept {
    if (element == nullptr || !element->is_scalar()) {
        return 0u;
    }
    if (element->is_int8() || element->is_uint8()) {
        return 8u;
    }
    if (element->is_int16() || element->is_uint16()) {
        return 16u;
    }
    if (element->is_int32() || element->is_uint32()) {
        return 32u;
    }
    if (element->is_int64() || element->is_uint64()) {
        return 64u;
    }
    return 0u;
}

[[nodiscard]] uint32_t supported_float_width(const Type *element) noexcept {
    if (element == nullptr || !element->is_scalar()) {
        return 0u;
    }
    if (element->is_float16()) {
        return 16u;
    }
    if (element->is_float32()) {
        return 32u;
    }
    if (element->is_float64()) {
        return 64u;
    }
    return 0u;
}

[[nodiscard]] uint64_t load_int_lane(const std::byte *lane, uint32_t width) noexcept {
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

void store_int_lane(std::byte *lane, uint32_t width, uint64_t bits) noexcept {
    switch (width) {
        case 8u: {
            auto value = static_cast<uint8_t>(bits);
            std::memcpy(lane, &value, sizeof(value));
            break;
        }
        case 16u: {
            auto value = static_cast<uint16_t>(bits);
            std::memcpy(lane, &value, sizeof(value));
            break;
        }
        case 32u: {
            auto value = static_cast<uint32_t>(bits);
            std::memcpy(lane, &value, sizeof(value));
            break;
        }
        case 64u: {
            auto value = static_cast<uint64_t>(bits);
            std::memcpy(lane, &value, sizeof(value));
            break;
        }
        default: break;
    }
}

[[nodiscard]] uint64_t load_float_bits(const std::byte *lane, uint32_t width) noexcept {
    switch (width) {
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

void store_float_bits(std::byte *lane, uint32_t width, uint64_t bits) noexcept {
    switch (width) {
        case 16u: {
            auto value = static_cast<uint16_t>(bits);
            std::memcpy(lane, &value, sizeof(value));
            break;
        }
        case 32u: {
            auto value = static_cast<uint32_t>(bits);
            std::memcpy(lane, &value, sizeof(value));
            break;
        }
        case 64u: {
            auto value = static_cast<uint64_t>(bits);
            std::memcpy(lane, &value, sizeof(value));
            break;
        }
        default: break;
    }
}

[[nodiscard]] bool is_power_of_two_u64(uint64_t value) noexcept {
    return value != 0u && (value & (value - 1u)) == 0u;
}

[[nodiscard]] uint32_t trailing_zeros_u64(uint64_t value) noexcept {
    uint32_t count = 0u;
    while (value != 0u && (value & 1u) == 0u) {
        value >>= 1u;
        ++count;
    }
    return count;
}

}// namespace

bool is_supported_int_elem_type(const Type *type) noexcept {
    return supported_int_width(type) != 0u;
}

bool is_int_arith_type(const Type *type) noexcept {
    if (type == nullptr || (!type->is_scalar() && !type->is_vector())) {
        return false;
    }
    return supported_int_width(element_type_of(type)) != 0u;
}

bool is_signed_int_arith_type(const Type *type) noexcept {
    if (!is_int_arith_type(type)) { return false; }
    return element_type_of(type)->is_int();
}

bool is_unsigned_int_arith_type(const Type *type) noexcept {
    if (!is_int_arith_type(type)) { return false; }
    return element_type_of(type)->is_uint();
}

bool is_float_arith_type(const Type *type) noexcept {
    if (type == nullptr || (!type->is_scalar() && !type->is_vector())) {
        return false;
    }
    return supported_float_width(element_type_of(type)) != 0u;
}

bool is_bool_arith_type(const Type *type) noexcept {
    if (type == nullptr || (!type->is_scalar() && !type->is_vector())) {
        return false;
    }
    auto *element = element_type_of(type);
    return element != nullptr && element->is_bool();
}

bool is_uint32_or_uint64_type(const Type *type) noexcept {
    if (type == nullptr || (!type->is_scalar() && !type->is_vector())) {
        return false;
    }
    auto *element = element_type_of(type);
    return element != nullptr && (element->is_uint32() || element->is_uint64());
}

uint32_t int_element_bits(const Type *type) noexcept {
    if (type == nullptr) { return 0u; }
    return supported_int_width(element_type_of(type));
}

uint64_t int_width_mask(uint32_t width) noexcept {
    if (width >= 64u) { return ~uint64_t{0u}; }
    if (width == 0u) { return 0u; }
    return (uint64_t{1u} << width) - 1u;
}

const Type *element_type_of(const Type *type) noexcept {
    if (type == nullptr) { return nullptr; }
    return type->is_vector() ? type->element() : type;
}

uint32_t shape_dimension_of(const Type *type) noexcept {
    if (type == nullptr) { return 0u; }
    return type->is_vector() ? type->dimension() : 1u;
}

bool decode_uniform_int_constant(
    const Value *value, uint64_t &bits,
    uint32_t *width_out, bool *is_signed_out) noexcept {
    if (value == nullptr || !value->isa<Constant>() || value->type() == nullptr) {
        return false;
    }
    auto *type = value->type();
    if (!type->is_scalar() && !type->is_vector()) { return false; }
    auto *element = element_type_of(type);
    auto width = supported_int_width(element);
    if (width == 0u) { return false; }
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(value)->data());
    auto mask = int_width_mask(width);
    auto first = load_int_lane(bytes, width) & mask;
    for (uint32_t i = 1u; i < lanes; ++i) {
        if ((load_int_lane(bytes + i * stride, width) & mask) != first) {
            return false;
        }
    }
    bits = first;
    if (width_out != nullptr) { *width_out = width; }
    if (is_signed_out != nullptr) { *is_signed_out = element->is_int(); }
    return true;
}

bool decode_uniform_int_nonnegative(
    const Value *value, uint64_t &value_out) noexcept {
    uint64_t bits = 0u;
    uint32_t width = 0u;
    bool is_signed = false;
    if (!decode_uniform_int_constant(value, bits, &width, &is_signed)) {
        return false;
    }
    if (is_signed) {
        auto sign_bit = uint64_t{1u} << (width - 1u);
        if ((bits & sign_bit) != 0u) { return false; }
    }
    value_out = bits;
    return true;
}

bool int_constant_all_zero(const Value *value) noexcept {
    uint64_t bits = 0u;
    return decode_uniform_int_constant(value, bits) && bits == 0u;
}

bool int_constant_all_ones(const Value *value) noexcept {
    uint64_t bits = 0u;
    uint32_t width = 0u;
    if (!decode_uniform_int_constant(value, bits, &width)) {
        return false;
    }
    return bits == int_width_mask(width);
}

bool int_constant_all_nonnegative(const Value *value) noexcept {
    uint64_t bits = 0u;
    uint32_t width = 0u;
    bool is_signed = false;
    if (!decode_uniform_int_constant(value, bits, &width, &is_signed)) {
        return false;
    }
    if (!is_signed) { return true; }
    return (bits & (uint64_t{1u} << (width - 1u))) == 0u;
}

bool int_constant_all_positive_signed(const Value *value) noexcept {
    uint64_t bits = 0u;
    uint32_t width = 0u;
    bool is_signed = false;
    if (!decode_uniform_int_constant(value, bits, &width, &is_signed)) {
        return false;
    }
    if (!is_signed || bits == 0u) { return false; }
    return (bits & (uint64_t{1u} << (width - 1u))) == 0u;
}

bool decode_uniform_bool_constant(
    const Value *value, bool &result) noexcept {
    if (value == nullptr || !value->isa<Constant>() || value->type() == nullptr) {
        return false;
    }
    auto *type = value->type();
    if (!type->is_bool() && !type->is_bool_vector()) { return false; }
    auto lanes = shape_dimension_of(type);
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(value)->data());
    uint8_t first = 0u;
    std::memcpy(&first, bytes, sizeof(first));
    if (first > 1u) { return false; }
    for (uint32_t i = 1u; i < lanes; ++i) {
        uint8_t lane = 0u;
        std::memcpy(&lane, bytes + i, sizeof(lane));
        if (lane > 1u || lane != first) { return false; }
    }
    result = first != 0u;
    return true;
}

namespace {

template<typename Visit>
[[nodiscard]] bool visit_float_constant_lanes(
    const Value *value, Visit &&visit) noexcept {
    if (value == nullptr || !value->isa<Constant>() || value->type() == nullptr) {
        return false;
    }
    auto *type = value->type();
    if (!type->is_scalar() && !type->is_vector()) { return false; }
    auto *element = element_type_of(type);
    auto width = supported_float_width(element);
    if (width == 0u) { return false; }
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(value)->data());
    for (uint32_t i = 0u; i < lanes; ++i) {
        if (!visit(load_float_bits(bytes + i * stride, width), width)) {
            return false;
        }
    }
    return true;
}

}// namespace

bool is_float_constant_one(const Value *value) noexcept {
    return visit_float_constant_lanes(
        value, [](uint64_t bits, uint32_t width) noexcept {
            switch (width) {
                case 16u: return (bits & 0xFFFFu) == 0x3C00u;
                case 32u: return (bits & 0xFFFFFFFFu) == 0x3F800000u;
                case 64u: return bits == 0x3FF0000000000000ull;
                default: return false;
            }
        });
}

bool is_float_constant_positive_zero(const Value *value) noexcept {
    return visit_float_constant_lanes(
        value, [](uint64_t bits, uint32_t width) noexcept {
            auto mask = int_width_mask(width);
            return (bits & mask) == 0u;
        });
}

bool is_float_constant_zero_any_sign(const Value *value) noexcept {
    return visit_float_constant_lanes(
        value, [](uint64_t bits, uint32_t width) noexcept {
            auto sign_bit = uint64_t{1u} << (width - 1u);
            return (bits & ~sign_bit) == 0u;
        });
}

Constant *create_uniform_int_constant(
    Module *module, const Type *type, uint64_t bits) noexcept {
    if (module == nullptr || !is_int_arith_type(type)) { return nullptr; }
    auto *element = element_type_of(type);
    auto width = supported_int_width(element);
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    bits &= int_width_mask(width);
    luisa::vector<std::byte> data(type->size(), std::byte{0});
    for (uint32_t i = 0u; i < lanes; ++i) {
        store_int_lane(data.data() + i * stride, width, bits);
    }
    return module->create_constant(type, data.data());
}

Constant *create_uniform_bool_constant(
    Module *module, const Type *type, bool value) noexcept {
    if (module == nullptr || !is_bool_arith_type(type)) { return nullptr; }
    auto lanes = shape_dimension_of(type);
    luisa::vector<std::byte> data(type->size(), std::byte{0});
    auto lane = static_cast<uint8_t>(value ? 1u : 0u);
    for (uint32_t i = 0u; i < lanes; ++i) {
        std::memcpy(data.data() + i, &lane, sizeof(lane));
    }
    return module->create_constant(type, data.data());
}

Constant *create_scalar_index_constant(
    Module *module, size_t index) noexcept {
    if (module == nullptr ||
        index > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return nullptr;
    }
    auto value = static_cast<uint32_t>(index);
    return module->create_constant(Type::of<uint32_t>(), &value);
}

Constant *combine_int_constants(
    Module *module, ArithmeticOp op,
    const Value *lhs, const Value *rhs, const Type *result_type) noexcept {
    if (module == nullptr || lhs == nullptr || rhs == nullptr ||
        result_type == nullptr || !lhs->isa<Constant>() || !rhs->isa<Constant>()) {
        return nullptr;
    }
    if (lhs->type() != result_type || rhs->type() != result_type) {
        return nullptr;
    }
    if (is_bool_arith_type(result_type)) {
        if (op != ArithmeticOp::BINARY_BIT_AND &&
            op != ArithmeticOp::BINARY_BIT_OR &&
            op != ArithmeticOp::BINARY_BIT_XOR) {
            return nullptr;
        }
        auto lanes = shape_dimension_of(result_type);
        auto *lhs_bytes = static_cast<const std::byte *>(
            static_cast<const Constant *>(lhs)->data());
        auto *rhs_bytes = static_cast<const std::byte *>(
            static_cast<const Constant *>(rhs)->data());
        luisa::vector<std::byte> data(result_type->size(), std::byte{0});
        for (uint32_t i = 0u; i < lanes; ++i) {
            uint8_t a = 0u, b = 0u;
            std::memcpy(&a, lhs_bytes + i, sizeof(a));
            std::memcpy(&b, rhs_bytes + i, sizeof(b));
            if (a > 1u || b > 1u) { return nullptr; }
            bool av = a != 0u;
            bool bv = b != 0u;
            bool rv = op == ArithmeticOp::BINARY_BIT_AND ? (av && bv) :
                      op == ArithmeticOp::BINARY_BIT_OR ? (av || bv) :
                                                          (av != bv);
            auto lane = static_cast<uint8_t>(rv ? 1u : 0u);
            std::memcpy(data.data() + i, &lane, sizeof(lane));
        }
        return module->create_constant(result_type, data.data());
    }
    if (!is_int_arith_type(result_type)) { return nullptr; }
    switch (op) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR: break;
        default: return nullptr;
    }
    auto *element = element_type_of(result_type);
    auto width = supported_int_width(element);
    if (width == 0u) { return nullptr; }
    auto lanes = shape_dimension_of(result_type);
    auto stride = element->size();
    auto mask = int_width_mask(width);
    auto *lhs_bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(lhs)->data());
    auto *rhs_bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(rhs)->data());
    luisa::vector<std::byte> data(result_type->size(), std::byte{0});
    for (uint32_t i = 0u; i < lanes; ++i) {
        auto a = load_int_lane(lhs_bytes + i * stride, width) & mask;
        auto b = load_int_lane(rhs_bytes + i * stride, width) & mask;
        uint64_t result = 0u;
        switch (op) {
            case ArithmeticOp::BINARY_ADD: result = (a + b) & mask; break;
            case ArithmeticOp::BINARY_SUB: result = (a - b) & mask; break;
            case ArithmeticOp::BINARY_MUL: result = (a * b) & mask; break;
            case ArithmeticOp::BINARY_BIT_AND: result = a & b; break;
            case ArithmeticOp::BINARY_BIT_OR: result = a | b; break;
            case ArithmeticOp::BINARY_BIT_XOR: result = a ^ b; break;
            default: return nullptr;
        }
        store_int_lane(data.data() + i * stride, width, result);
    }
    return module->create_constant(result_type, data.data());
}

Constant *negate_int_constant(
    Module *module, const Value *constant) noexcept {
    if (module == nullptr || constant == nullptr || !constant->isa<Constant>()) {
        return nullptr;
    }
    auto *type = constant->type();
    if (!is_int_arith_type(type)) { return nullptr; }
    auto *element = element_type_of(type);
    auto width = supported_int_width(element);
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    auto mask = int_width_mask(width);
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(constant)->data());
    luisa::vector<std::byte> data(type->size(), std::byte{0});
    for (uint32_t i = 0u; i < lanes; ++i) {
        auto a = load_int_lane(bytes + i * stride, width) & mask;
        store_int_lane(data.data() + i * stride, width, (uint64_t{0u} - a) & mask);
    }
    return module->create_constant(type, data.data());
}

Constant *truncate_int_constant(
    Module *module, const Value *constant, const Type *narrow_type) noexcept {
    if (module == nullptr || constant == nullptr || !constant->isa<Constant>() ||
        narrow_type == nullptr || !is_int_arith_type(narrow_type)) {
        return nullptr;
    }
    auto *wide_type = constant->type();
    if (!is_int_arith_type(wide_type) ||
        shape_dimension_of(wide_type) != shape_dimension_of(narrow_type)) {
        return nullptr;
    }
    auto *wide_element = element_type_of(wide_type);
    auto *narrow_element = element_type_of(narrow_type);
    auto wide_width = supported_int_width(wide_element);
    auto narrow_width = supported_int_width(narrow_element);
    if (wide_width == 0u || narrow_width == 0u || narrow_width >= wide_width) {
        return nullptr;
    }
    auto lanes = shape_dimension_of(narrow_type);
    auto narrow_stride = narrow_element->size();
    auto wide_stride = wide_element->size();
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(constant)->data());
    auto narrow_mask = int_width_mask(narrow_width);
    luisa::vector<std::byte> data(narrow_type->size(), std::byte{0});
    for (uint32_t i = 0u; i < lanes; ++i) {
        auto bits = load_int_lane(bytes + i * wide_stride, wide_width);
        store_int_lane(data.data() + i * narrow_stride, narrow_width,
                       bits & narrow_mask);
    }
    return module->create_constant(narrow_type, data.data());
}

Constant *negate_float_constant(
    Module *module, const Value *constant, const Type *type) noexcept {
    if (module == nullptr || constant == nullptr || !constant->isa<Constant>() ||
        type == nullptr || !is_float_arith_type(type) ||
        constant->type() != type) {
        return nullptr;
    }
    auto *element = element_type_of(type);
    auto width = supported_float_width(element);
    if (width == 0u) { return nullptr; }
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    auto sign_bit = uint64_t{1u} << (width - 1u);
    auto mask = int_width_mask(width);
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(constant)->data());
    luisa::vector<std::byte> data(type->size(), std::byte{0});
    for (uint32_t i = 0u; i < lanes; ++i) {
        auto bits = load_float_bits(bytes + i * stride, width) & mask;
        store_float_bits(data.data() + i * stride, width, bits ^ sign_bit);
    }
    return module->create_constant(type, data.data());
}

Constant *combine_float_constants(
    Module *module, ArithmeticOp op,
    const Value *lhs, const Value *rhs, const Type *type) noexcept {
    if (module == nullptr || lhs == nullptr || rhs == nullptr || type == nullptr ||
        !lhs->isa<Constant>() || !rhs->isa<Constant>() ||
        !is_float_arith_type(type) || lhs->type() != type || rhs->type() != type) {
        return nullptr;
    }
    if (op != ArithmeticOp::BINARY_ADD &&
        op != ArithmeticOp::BINARY_SUB &&
        op != ArithmeticOp::BINARY_MUL) {
        return nullptr;
    }
    auto *element = element_type_of(type);
    auto width = supported_float_width(element);
    if (width != 32u && width != 64u) { return nullptr; }
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    auto *lhs_bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(lhs)->data());
    auto *rhs_bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(rhs)->data());
    luisa::vector<std::byte> data(type->size(), std::byte{0});
    for (uint32_t i = 0u; i < lanes; ++i) {
        auto a_bits = load_float_bits(lhs_bytes + i * stride, width);
        auto b_bits = load_float_bits(rhs_bytes + i * stride, width);
        uint64_t result_bits = 0u;
        if (width == 32u) {
            auto a = luisa::bit_cast<float>(static_cast<uint32_t>(a_bits));
            auto b = luisa::bit_cast<float>(static_cast<uint32_t>(b_bits));
            auto r = op == ArithmeticOp::BINARY_ADD ? (a + b) :
                     op == ArithmeticOp::BINARY_SUB ? (a - b) : (a * b);
            if (!std::isfinite(r) || (r != 0.0f && !std::isnormal(r))) {
                return nullptr;
            }
            result_bits = luisa::bit_cast<uint32_t>(r);
        } else {
            auto a = luisa::bit_cast<double>(a_bits);
            auto b = luisa::bit_cast<double>(b_bits);
            auto r = op == ArithmeticOp::BINARY_ADD ? (a + b) :
                     op == ArithmeticOp::BINARY_SUB ? (a - b) : (a * b);
            if (!std::isfinite(r) || (r != 0.0 && !std::isnormal(r))) {
                return nullptr;
            }
            result_bits = luisa::bit_cast<uint64_t>(r);
        }
        store_float_bits(data.data() + i * stride, width, result_bits);
    }
    return module->create_constant(type, data.data());
}

Constant *build_div_reciprocal_float_constant(
    Module *module, const Value *divisor, const Type *type,
    bool enable_fast_math, bool &used_approximate) noexcept {
    used_approximate = false;
    if (module == nullptr || divisor == nullptr || !divisor->isa<Constant>() ||
        type == nullptr || !is_float_arith_type(type) || divisor->type() != type) {
        return nullptr;
    }
    auto *element = element_type_of(type);
    auto width = supported_float_width(element);
    if (width == 0u) { return nullptr; }
    auto lanes = shape_dimension_of(type);
    auto stride = element->size();
    auto *bytes = static_cast<const std::byte *>(
        static_cast<const Constant *>(divisor)->data());
    luisa::vector<std::byte> data(type->size(), std::byte{0});
    bool approximate = false;
    for (uint32_t i = 0u; i < lanes; ++i) {
        auto bits = load_float_bits(bytes + i * stride, width);
        uint64_t recip_bits = 0u;
        bool lane_ok = false;
        bool lane_approximate = false;
        if (width == 16u) {
            auto raw = static_cast<uint16_t>(bits);
            auto sign = static_cast<uint16_t>(raw & 0x8000u);
            auto exp = static_cast<uint32_t>((raw >> 10u) & 0x1Fu);
            auto mant = static_cast<uint32_t>(raw & 0x03FFu);
            if (mant == 0u && exp >= 1u && exp <= 29u) {
                auto new_exp = 30u - exp;
                recip_bits = static_cast<uint16_t>(
                    sign | static_cast<uint16_t>(new_exp << 10u));
                lane_ok = true;
            }
        } else if (width == 32u) {
            auto raw = static_cast<uint32_t>(bits);
            auto sign = raw & 0x80000000u;
            auto exp = (raw >> 23u) & 0xFFu;
            auto mant = raw & 0x007FFFFFu;
            if (mant == 0u && exp >= 1u && exp <= 253u) {
                auto new_exp = 254u - exp;
                recip_bits = sign | (new_exp << 23u);
                lane_ok = true;
            } else if (enable_fast_math) {
                auto value = luisa::bit_cast<float>(raw);
                if (std::isnormal(value)) {
                    auto recip = 1.0f / value;
                    if (std::isnormal(recip)) {
                        recip_bits = luisa::bit_cast<uint32_t>(recip);
                        lane_ok = true;
                        lane_approximate = true;
                    }
                }
            }
        } else if (width == 64u) {
            auto raw = bits;
            auto sign = raw & 0x8000000000000000ull;
            auto exp = (raw >> 52u) & 0x7FFu;
            auto mant = raw & 0x000FFFFFFFFFFFFFull;
            if (mant == 0u && exp >= 1u && exp <= 2045u) {
                auto new_exp = 2046u - exp;
                recip_bits = sign | (new_exp << 52u);
                lane_ok = true;
            } else if (enable_fast_math) {
                auto value = luisa::bit_cast<double>(raw);
                if (std::isnormal(value)) {
                    auto recip = 1.0 / value;
                    if (std::isnormal(recip)) {
                        recip_bits = luisa::bit_cast<uint64_t>(recip);
                        lane_ok = true;
                        lane_approximate = true;
                    }
                }
            }
        }
        if (!lane_ok) { return nullptr; }
        approximate |= lane_approximate;
        store_float_bits(data.data() + i * stride, width, recip_bits);
    }
    used_approximate = approximate;
    return module->create_constant(type, data.data());
}

bool decode_constant_index(const Value *value, size_t &index) noexcept {
    uint64_t decoded = 0u;
    if (!try_decode_constant_nonnegative_integer(value, decoded)) {
        return false;
    }
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
        if (decoded > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }
    }
    index = static_cast<size_t>(decoded);
    return true;
}

bool indices_equal(Value *a, Value *b) noexcept {
    if (a == nullptr || b == nullptr) { return false; }
    if (a == b) {
        auto *type = a->type();
        return type != nullptr && (type->is_int() || type->is_uint());
    }
    size_t lhs = 0u, rhs = 0u;
    return decode_constant_index(a, lhs) &&
           decode_constant_index(b, rhs) && lhs == rhs;
}

bool indices_provably_different(Value *a, Value *b) noexcept {
    size_t lhs = 0u, rhs = 0u;
    return decode_constant_index(a, lhs) &&
           decode_constant_index(b, rhs) && lhs != rhs;
}

bool is_identity_matrix_value(const Value *value) noexcept {
    if (value == nullptr || value->type() == nullptr) { return false; }
    auto *matrix_type = value->type();
    if (!matrix_type->is_matrix()) { return false; }
    auto *element = matrix_type->element();
    if (element == nullptr || !element->is_float32()) { return false; }
    auto dim = matrix_type->dimension();
    if (dim < 2u || dim > 4u) { return false; }
    auto is_one_bits = [](uint32_t bits) noexcept {
        return bits == 0x3F800000u;
    };
    auto is_zero_bits = [](uint32_t bits) noexcept {
        return bits == 0x00000000u;
    };
    auto col_type = Type::vector(element, dim);
    auto col_size = col_type->size();
    if (matrix_type->size() < col_size * dim) { return false; }
    if (value->isa<Constant>()) {
        auto *bytes = static_cast<const std::byte *>(
            static_cast<const Constant *>(value)->data());
        for (uint32_t c = 0u; c < dim; ++c) {
            for (uint32_t r = 0u; r < dim; ++r) {
                uint32_t bits = 0u;
                std::memcpy(&bits, bytes + c * col_size + r * sizeof(float),
                            sizeof(bits));
                if (c == r ? !is_one_bits(bits) : !is_zero_bits(bits)) {
                    return false;
                }
            }
        }
        return true;
    }
    if (value->isa<Instruction>()) {
        auto *inst = static_cast<const Instruction *>(value);
        if (!inst->isa<ArithmeticInst>()) { return false; }
        auto *aggregate = static_cast<const ArithmeticInst *>(inst);
        if (aggregate->op() != ArithmeticOp::AGGREGATE ||
            aggregate->operand_count() != dim) {
            return false;
        }
        auto lane_stride = element->size();
        for (uint32_t c = 0u; c < dim; ++c) {
            auto *column = aggregate->operand(c);
            if (column == nullptr || !column->isa<Constant>() ||
                column->type() != col_type) {
                return false;
            }
            auto *bytes = static_cast<const std::byte *>(
                static_cast<const Constant *>(column)->data());
            for (uint32_t r = 0u; r < dim; ++r) {
                uint32_t bits = 0u;
                std::memcpy(&bits, bytes + r * lane_stride, sizeof(bits));
                if (c == r ? !is_one_bits(bits) : !is_zero_bits(bits)) {
                    return false;
                }
            }
        }
        return true;
    }
    return false;
}

void clone_metadata(const Instruction *from, Instruction *to) noexcept {
    if (from == nullptr || to == nullptr) { return; }
    for (auto *metadata : from->metadata_list()) {
        if (metadata != nullptr) {
            to->metadata_list().push_front(metadata->clone());
        }
    }
}

void Context::push(Value *value) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return; }
    auto *inst = static_cast<Instruction *>(value);
    if (!inst->is_linked() || inst->is_terminator()) { return; }
    if (in_worklist.emplace(inst).second) {
        worklist.emplace_back(inst);
    }
}

void Context::push_users(Value *value) noexcept {
    if (value == nullptr) { return; }
    for (auto *use : value->use_list()) {
        if (auto *user = use->user();
            user != nullptr && user->isa<Instruction>()) {
            push(static_cast<Instruction *>(user));
        }
    }
}

void Context::note_change(CombineKind kind, size_t count) noexcept {
    info.combined_inst_count += count;
    switch (kind) {
        case CombineKind::COMBINED: break;
        case CombineKind::FMA: info.fma_contracted_count += count; break;
        case CombineKind::DIV_MOD: info.div_mod_reduced_count += count; break;
        case CombineKind::CAST: info.cast_eliminated_count += count; break;
        case CombineKind::VECTOR_AGG: info.vector_agg_folded_count += count; break;
        case CombineKind::CMP_SELECT: info.cmp_select_folded_count += count; break;
        case CombineKind::BITFIELD_ROTATE: info.bitfield_rotate_folded_count += count; break;
        case CombineKind::GEP: info.gep_folded_count += count; break;
        case CombineKind::NARROWED: info.narrowed_inst_count += count; break;
    }
}

void Context::note_in_place(Instruction *inst, CombineKind kind) noexcept {
    note_change(kind, 1u);
    push(inst);
    push_users(inst);
}

void Context::notify_use_decreased(Value *value) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return; }
    auto *inst = static_cast<Instruction *>(value);
    if (!inst->is_linked()) { return; }
    if (inst->use_list().empty()) {
        cleanup_dead_operand(inst);
    } else if (has_single_use(inst)) {
        auto *use = inst->use_list().front();
        if (use != nullptr && use->user() != nullptr &&
            use->user()->isa<Instruction>()) {
            auto *user = static_cast<Instruction *>(use->user());
            if (!user->is_terminator()) { push(user); }
        }
    }
}

void Context::cleanup_dead_operand(Instruction *value) noexcept {
    luisa::vector<Instruction *> stack;
    if (value != nullptr) { stack.emplace_back(value); }
    while (!stack.empty()) {
        auto *inst = stack.back();
        stack.pop_back();
        if (inst == nullptr || !inst->is_linked()) { continue; }
        if (!inst->use_list().empty()) { continue; }
        if (!inst->metadata_list().empty()) { continue; }
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP: break;
            default: continue;
        }
        if (!get_memory_info(inst).is_removable_if_unused()) { continue; }
        luisa::vector<Instruction *> operands;
        for (auto *use : inst->operand_uses()) {
            auto *operand = use->value();
            if (operand != nullptr && operand->isa<Instruction>()) {
                auto *operand_inst = static_cast<Instruction *>(operand);
                if (std::find(operands.begin(), operands.end(), operand_inst) ==
                    operands.end()) {
                    operands.emplace_back(operand_inst);
                }
            }
        }
        auto removed = inst->remove_self();
        if (removed != nullptr) {
            removed_storage.emplace_back(std::move(removed));
        }
        for (auto *operand : operands) {
            if (operand == nullptr || !operand->is_linked()) { continue; }
            if (operand->use_list().empty()) {
                stack.emplace_back(operand);
            } else if (has_single_use(operand)) {
                auto *use = operand->use_list().front();
                if (use != nullptr && use->user() != nullptr &&
                    use->user()->isa<Instruction>()) {
                    auto *user = static_cast<Instruction *>(use->user());
                    if (!user->is_terminator()) { push(user); }
                }
            }
        }
    }
}

void Context::erase_instruction(Instruction *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return; }
    luisa::vector<Instruction *> operands;
    for (auto *use : inst->operand_uses()) {
        auto *operand = use->value();
        if (operand != nullptr && operand->isa<Instruction>()) {
            auto *operand_inst = static_cast<Instruction *>(operand);
            if (std::find(operands.begin(), operands.end(), operand_inst) ==
                operands.end()) {
                operands.emplace_back(operand_inst);
            }
        }
    }
    auto removed = inst->remove_self();
    if (removed != nullptr) {
        removed_storage.emplace_back(std::move(removed));
    }
    for (auto *operand : operands) {
        notify_use_decreased(operand);
    }
}

uint32_t Context::value_order(const Value *value) noexcept {
    if (value == nullptr) { return 0u; }
    auto [it, inserted] = def_order.emplace(value, next_def_order);
    if (inserted) { ++next_def_order; }
    return it->second;
}

bool Context::collapse_to_value(
    Instruction *inst, Value *replacement, CombineKind kind) noexcept {
    if (inst == nullptr || replacement == nullptr || inst == replacement) {
        return false;
    }
    if (!inst->is_linked() || !inst->metadata_list().empty()) {
        return false;
    }
    if (replacement->type() != inst->type()) {
        return false;
    }
    if (!get_memory_info(inst).is_removable_if_unused()) {
        return false;
    }
    luisa::vector<Instruction *> old_users;
    for (auto *use : inst->use_list()) {
        if (auto *user = use->user();
            user != nullptr && user->isa<Instruction>()) {
            auto *user_inst = static_cast<Instruction *>(user);
            if (!user_inst->is_terminator()) {
                old_users.emplace_back(user_inst);
            }
        }
    }
    auto replacement_is_instruction = replacement->isa<Instruction>();
    auto replacement_had_multiple_uses =
        replacement_is_instruction && !has_at_most_one_use(replacement);
    inst->replace_all_uses_with(replacement);
    for (auto *user : old_users) { push(user); }
    erase_instruction(inst);
    if (replacement_is_instruction &&
        replacement_had_multiple_uses &&
        has_single_use(replacement)) {
        push(replacement);
    }
    note_change(kind, 1u);
    return true;
}

bool Context::replace_with_new_inst(
    Instruction *inst, Instruction *replacement, CombineKind kind) noexcept {
    if (inst == nullptr || replacement == nullptr || inst == replacement) {
        return false;
    }
    if (!inst->is_linked() || !replacement->is_linked()) {
        return false;
    }
    if (replacement->type() != inst->type()) {
        return false;
    }
    if (!get_memory_info(inst).is_removable_if_unused()) {
        return false;
    }
    clone_metadata(inst, replacement);
    inst->replace_all_uses_with(replacement);
    push(replacement);
    push_users(replacement);
    erase_instruction(inst);
    note_change(kind, 1u);
    return true;
}

void dispatch_instruction(Context &ctx, Instruction *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC: {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (simplify_bitfield_arith(ctx, arith)) { return; }
            if (!arith->is_linked()) { return; }
            if (simplify_arith_core(ctx, arith)) { return; }
            if (!arith->is_linked()) { return; }
            if (simplify_vector_agg_arith(ctx, arith)) { return; }
            if (!arith->is_linked()) { return; }
            if (ctx.options.aggressive_narrowing) {
                static_cast<void>(try_aggressive_narrow(ctx, arith));
            }
            break;
        }
        case DerivedInstructionTag::CAST:
            static_cast<void>(simplify_cast(
                ctx, static_cast<CastInst *>(inst)));
            break;
        case DerivedInstructionTag::GEP:
            if (ctx.options.fold_gep_arithmetic) {
                static_cast<void>(simplify_gep(
                    ctx, static_cast<GEPInst *>(inst)));
            }
            break;
        default: break;
    }
}

namespace inst_combine_driver_detail {

void accumulate_info(InstCombineInfo &total,
                     const InstCombineInfo &part) noexcept {
    total.combined_inst_count += part.combined_inst_count;
    total.fma_contracted_count += part.fma_contracted_count;
    total.div_mod_reduced_count += part.div_mod_reduced_count;
    total.cast_eliminated_count += part.cast_eliminated_count;
    total.vector_agg_folded_count += part.vector_agg_folded_count;
    total.cmp_select_folded_count += part.cmp_select_folded_count;
    total.bitfield_rotate_folded_count += part.bitfield_rotate_folded_count;
    total.gep_folded_count += part.gep_folded_count;
    total.narrowed_inst_count += part.narrowed_inst_count;
}

void publish_report(PassReport *report, const InstCombineInfo &info) noexcept {
    if (report == nullptr) { return; }
    report->set("combined_inst", info.combined_inst_count);
    report->set("fma_contracted", info.fma_contracted_count);
    report->set("div_mod_reduced", info.div_mod_reduced_count);
    report->set("cast_eliminated", info.cast_eliminated_count);
    report->set("vector_agg_folded", info.vector_agg_folded_count);
    report->set("cmp_select_folded", info.cmp_select_folded_count);
    report->set("bitfield_rotate_folded", info.bitfield_rotate_folded_count);
    report->set("gep_folded", info.gep_folded_count);
    report->set("narrowed_inst", info.narrowed_inst_count);
}

void inst_combine_on_definition(
    Function *function, FunctionDefinition *definition,
    InstCombineOptions options, InstCombineInfo &total) noexcept {
    if (function == nullptr || definition == nullptr ||
        definition->body_block() == nullptr) {
        return;
    }
    auto *module = function->parent_module();
    if (module == nullptr) { return; }

    Context ctx;
    ctx.module = module;
    ctx.definition = definition;
    ctx.options = options;

    // Assign deterministic value ordinals (arguments first, then RPO
    // instructions) so commutative canonicalization never depends on heap
    // pointer addresses.
    for (auto *arg : definition->arguments()) {
        if (arg != nullptr) { static_cast<void>(ctx.value_order(arg)); }
    }

    // Reverse-post-order initial population visits definitions before uses.
    definition->traverse_basic_blocks(
        BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&ctx](BasicBlock *block) noexcept {
            for (auto *inst : block->instructions()) {
                if (inst == nullptr) { continue; }
                static_cast<void>(ctx.value_order(inst));
                switch (inst->derived_instruction_tag()) {
                    case DerivedInstructionTag::ARITHMETIC:
                    case DerivedInstructionTag::CAST:
                    case DerivedInstructionTag::GEP:
                        ctx.push(inst);
                        break;
                    default: break;
                }
            }
        });

    while (ctx.worklist_head < ctx.worklist.size()) {
        if (ctx.steps >= options.max_worklist_steps) {
            ctx.hit_step_limit = true;
            break;
        }
        if (ctx.worklist_head >= 4096u &&
            ctx.worklist_head * 2u >= ctx.worklist.size()) {
            ctx.worklist.erase(
                ctx.worklist.begin(),
                ctx.worklist.begin() +
                    static_cast<std::ptrdiff_t>(ctx.worklist_head));
            ctx.worklist_head = 0u;
        }
        auto *inst = ctx.worklist[ctx.worklist_head++];
        ctx.in_worklist.erase(inst);
        if (inst == nullptr || !inst->is_linked()) { continue; }
        ++ctx.steps;
        dispatch_instruction(ctx, inst);
    }

    accumulate_info(total, ctx.info);
}

}// namespace inst_combine_driver_detail

}// namespace luisa::compute::xir::inst_combine_detail

namespace luisa::compute::xir {

InstCombineInfo inst_combine_pass_run_on_function(
    Function *function, InstCombineOptions options) noexcept {
    InstCombineInfo info;
    if (function == nullptr || !function->is_definition()) {
        return info;
    }
    inst_combine_detail::inst_combine_driver_detail::inst_combine_on_definition(
        function, function->definition(), options, info);
    return info;
}

InstCombineInfo inst_combine_pass_run_on_module(
    Module *module, InstCombineOptions options, PassReport *report) noexcept {
    InstCombineInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr || !function->is_definition()) {
                continue;
            }
            inst_combine_detail::inst_combine_driver_detail::inst_combine_on_definition(
                function, function->definition(), options, info);
        }
    }
    inst_combine_detail::inst_combine_driver_detail::publish_report(report, info);
    return info;
}

}// namespace luisa::compute::xir
