#include <luisa/xir/passes/const_fold.h>
#include "helpers.h"
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/constant.h>
#include <luisa/core/stl/memory.h>

#include <cmath>
#include <algorithm>
#include <cfenv>
#include <cstring>
#include <limits>
#include <type_traits>

namespace luisa::compute::xir {

namespace {

class ScopedNearestRounding {
private:
    std::fenv_t _saved_environment{};
    bool _saved{false};
    bool _ready{true};

public:
    explicit ScopedNearestRounding(bool required) noexcept {
        if (!required) { return; }
        _saved = std::fegetenv(&_saved_environment) == 0;
        _ready = _saved && std::fesetround(FE_TONEAREST) == 0;
    }
    ~ScopedNearestRounding() noexcept {
        if (_saved) {
            static_cast<void>(std::fesetenv(&_saved_environment));
        }
    }
    [[nodiscard]] bool ready() const noexcept { return _ready; }
};

[[nodiscard]] bool arithmetic_uses_floating_point(
    const ArithmeticInst *inst) noexcept {
    if (auto *type = inst->type();
        type != nullptr && type->is_float_or_float_vector()) {
        return true;
    }
    for (size_t i = 0u; i < inst->operand_count(); ++i) {
        if (auto *type = inst->operand(i)->type();
            type != nullptr && type->is_float_or_float_vector()) {
            return true;
        }
    }
    return false;
}

template<typename T>
[[nodiscard]] bool is_nonportable_float_constant(
    const void *data, bool reject_nan) noexcept {
    T value{};
    std::memcpy(&value, data, sizeof(T));
    return std::fpclassify(value) == FP_SUBNORMAL ||
           (reject_nan && std::isnan(value));
}

// Target-neutral XIR cannot choose a denormal mode on behalf of CUDA, HIP,
// Vulkan, or the fallback target. In addition, a NaN manufactured by ordinary
// arithmetic has a target-specific payload that becomes observable after a
// bitwise cast. Reject either case instead of baking the host CPU's FP mode or
// NaN payload into the module.
[[nodiscard]] bool contains_nonportable_float_constant(
    const Type *type, const void *data, bool reject_nan = true) noexcept {
    if (type == nullptr || data == nullptr) { return false; }
    auto *element = type;
    auto dimension = 1u;
    if (type->is_vector()) {
        element = type->element();
        dimension = type->dimension();
    }
    if (element == nullptr ||
        (!element->is_float32() && !element->is_float64())) {
        return false;
    }
    auto element_size = element->size();
    for (auto i = 0u; i < dimension; ++i) {
        auto *component =
            static_cast<const std::byte *>(data) + i * element_size;
        if (element->is_float32() ?
                is_nonportable_float_constant<float>(
                    component, reject_nan) :
                is_nonportable_float_constant<double>(
                    component, reject_nan)) {
            return true;
        }
    }
    return false;
}

// These operations are implemented by target math libraries or extended
// instruction sets whose accuracy and exceptional-value contracts are not
// identical across CUDA libdevice, OCML, HLSL, GLSL.std.450, and the fallback
// LLVM path. Evaluating them with the host C library would choose one target's
// result before a target has even been selected.
[[nodiscard]] bool is_target_dependent_float_operation(
    ArithmeticOp op) noexcept {
    switch (op) {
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
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::LERP:
        case ArithmeticOp::SMOOTHSTEP:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::EXPM1:
        // Cyclic trig: target-dependent sin/cos of an angle in turns;
        // never evaluate with host libm, the target owns the lowering.
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::SINCOS_2PI:
        case ArithmeticOp::LDEXP:
            return true;
        default: return false;
    }
}

template<typename T>
[[nodiscard]] T eval_round_even(T value) noexcept {
    if (!std::isfinite(value) || value == T{0}) { return value; }
    auto lower = std::floor(value);
    auto fraction = value - lower;
    auto result = lower;
    if (fraction > T{0.5} ||
        (fraction == T{0.5} && std::fmod(std::abs(lower), T{2}) != T{0})) {
        result = lower + T{1};
    }
    return result == T{0} ? std::copysign(T{0}, value) : result;
}

template<typename T>
[[nodiscard]] T eval_pow_int(T base, uint64_t magnitude,
                             bool negative) noexcept {
    auto result = T{1};
    auto factor = base;
    while (magnitude != 0u) {
        if ((magnitude & 1u) != 0u) { result *= factor; }
        magnitude >>= 1u;
        if (magnitude != 0u) { factor *= factor; }
    }
    return negative ? T{1} / result : result;
}

template<typename T>
[[nodiscard]] bool decode_integer_exponent_value(
    const void *data, uint64_t &magnitude, bool &negative) noexcept {
    T value{};
    std::memcpy(&value, data, sizeof(T));
    if constexpr (std::is_signed_v<T>) {
        using U = std::make_unsigned_t<T>;
        negative = value < 0;
        auto bits = static_cast<U>(value);
        magnitude = negative ?
                        static_cast<uint64_t>(static_cast<U>(U{0} - bits)) :
                        static_cast<uint64_t>(bits);
    } else {
        negative = false;
        magnitude = static_cast<uint64_t>(value);
    }
    return true;
}

[[nodiscard]] bool decode_integer_exponent(
    const Type *type, const void *data,
    uint64_t &magnitude, bool &negative) noexcept {
    if (type == nullptr || data == nullptr) { return false; }
    switch (type->tag()) {
        case Type::Tag::INT8:
            return decode_integer_exponent_value<int8_t>(
                data, magnitude, negative);
        case Type::Tag::UINT8:
            return decode_integer_exponent_value<uint8_t>(
                data, magnitude, negative);
        case Type::Tag::INT16:
            return decode_integer_exponent_value<int16_t>(
                data, magnitude, negative);
        case Type::Tag::UINT16:
            return decode_integer_exponent_value<uint16_t>(
                data, magnitude, negative);
        case Type::Tag::INT32:
            return decode_integer_exponent_value<int32_t>(
                data, magnitude, negative);
        case Type::Tag::UINT32:
            return decode_integer_exponent_value<uint32_t>(
                data, magnitude, negative);
        case Type::Tag::INT64:
            return decode_integer_exponent_value<int64_t>(
                data, magnitude, negative);
        case Type::Tag::UINT64:
            return decode_integer_exponent_value<uint64_t>(
                data, magnitude, negative);
        default: return false;
    }
}

[[nodiscard]] bool decode_nonnegative_integer(
    const Type *type, const void *data, uint64_t &value) noexcept {
    bool negative = false;
    if (!decode_integer_exponent(type, data, value, negative) || negative) {
        return false;
    }
    return true;
}

[[nodiscard]] bool eval_typed_pow_int(
    const Type *result_type, const Type *exponent_type,
    void *data, const void *base_data,
    const void *exponent_data) noexcept {
    uint64_t magnitude{};
    bool negative{};
    if (!decode_integer_exponent(
            exponent_type, exponent_data, magnitude, negative)) {
        return false;
    }
    if (result_type->is_float32()) {
        *static_cast<float *>(data) = eval_pow_int(
            *static_cast<const float *>(base_data), magnitude, negative);
        return true;
    }
    if (result_type->is_float64()) {
        *static_cast<double *>(data) = eval_pow_int(
            *static_cast<const double *>(base_data), magnitude, negative);
        return true;
    }
    return false;
}

}// namespace

bool eval_pow_int_op(const Type *result_type,
                     const Type *exponent_type,
                     void *data,
                     const void *base_data,
                     const void *exponent_data) noexcept {
    return eval_typed_pow_int(result_type, exponent_type, data,
                              base_data, exponent_data);
}

[[nodiscard]] bool eval_scalar_op(const Type *type, ArithmeticOp op,
                                  void *data,
                                  const void *op0_data,
                                  const Type *op1_type,
                                  const void *op1_data,
                                  const void *op2_data) noexcept {

    auto tag = type->tag();

    switch (op) {
        case ArithmeticOp::UNARY_MINUS: {
            switch (tag) {
                case Type::Tag::FLOAT32:
                    *static_cast<float *>(data) = -*static_cast<const float *>(op0_data);
                    return true;
                case Type::Tag::FLOAT64:
                    *static_cast<double *>(data) = -*static_cast<const double *>(op0_data);
                    return true;
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = luisa::bit_cast<int32_t>(
                        uint32_t{0} - luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op0_data)));
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = uint32_t{0} - *static_cast<const uint32_t *>(op0_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::UNARY_BIT_NOT: {
            switch (tag) {
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = ~*static_cast<const int32_t *>(op0_data);
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = ~*static_cast<const uint32_t *>(op0_data);
                    return true;
                case Type::Tag::BOOL:
                    *static_cast<bool *>(data) = !*static_cast<const bool *>(op0_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_ADD: {
            switch (tag) {
                case Type::Tag::FLOAT32:
                    *static_cast<float *>(data) = *static_cast<const float *>(op0_data) + *static_cast<const float *>(op1_data);
                    return true;
                case Type::Tag::FLOAT64:
                    *static_cast<double *>(data) = *static_cast<const double *>(op0_data) + *static_cast<const double *>(op1_data);
                    return true;
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = luisa::bit_cast<int32_t>(
                        luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op0_data)) +
                        luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op1_data)));
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) + *static_cast<const uint32_t *>(op1_data);
                    return true;
                case Type::Tag::BOOL:
                    *static_cast<bool *>(data) = *static_cast<const bool *>(op0_data) || *static_cast<const bool *>(op1_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_SUB: {
            switch (tag) {
                case Type::Tag::FLOAT32:
                    *static_cast<float *>(data) = *static_cast<const float *>(op0_data) - *static_cast<const float *>(op1_data);
                    return true;
                case Type::Tag::FLOAT64:
                    *static_cast<double *>(data) = *static_cast<const double *>(op0_data) - *static_cast<const double *>(op1_data);
                    return true;
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = luisa::bit_cast<int32_t>(
                        luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op0_data)) -
                        luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op1_data)));
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) - *static_cast<const uint32_t *>(op1_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_MUL: {
            switch (tag) {
                case Type::Tag::FLOAT32:
                    *static_cast<float *>(data) = *static_cast<const float *>(op0_data) * *static_cast<const float *>(op1_data);
                    return true;
                case Type::Tag::FLOAT64:
                    *static_cast<double *>(data) = *static_cast<const double *>(op0_data) * *static_cast<const double *>(op1_data);
                    return true;
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = luisa::bit_cast<int32_t>(
                        luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op0_data)) *
                        luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op1_data)));
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) * *static_cast<const uint32_t *>(op1_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_DIV: {
            switch (tag) {
                case Type::Tag::FLOAT32:
                    *static_cast<float *>(data) = *static_cast<const float *>(op0_data) / *static_cast<const float *>(op1_data);
                    return true;
                case Type::Tag::FLOAT64:
                    *static_cast<double *>(data) = *static_cast<const double *>(op0_data) / *static_cast<const double *>(op1_data);
                    return true;
                case Type::Tag::INT32: {
                    auto dividend = *static_cast<const int32_t *>(op0_data);
                    auto divisor = *static_cast<const int32_t *>(op1_data);
                    if (divisor == 0 ||
                        (dividend == std::numeric_limits<int32_t>::min() && divisor == -1)) {
                        return false;
                    }
                    *static_cast<int32_t *>(data) = dividend / divisor;
                    return true;
                }
                case Type::Tag::UINT32: {
                    auto divisor = *static_cast<const uint32_t *>(op1_data);
                    if (divisor == 0) return false;
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) / divisor;
                    return true;
                }
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_MOD: {
            switch (tag) {
                case Type::Tag::FLOAT32:
                    *static_cast<float *>(data) = std::fmod(*static_cast<const float *>(op0_data), *static_cast<const float *>(op1_data));
                    return true;
                case Type::Tag::FLOAT64:
                    *static_cast<double *>(data) = std::fmod(*static_cast<const double *>(op0_data), *static_cast<const double *>(op1_data));
                    return true;
                case Type::Tag::INT32: {
                    auto dividend = *static_cast<const int32_t *>(op0_data);
                    auto divisor = *static_cast<const int32_t *>(op1_data);
                    if (divisor == 0 ||
                        (dividend == std::numeric_limits<int32_t>::min() && divisor == -1)) {
                        return false;
                    }
                    *static_cast<int32_t *>(data) = dividend % divisor;
                    return true;
                }
                case Type::Tag::UINT32: {
                    auto divisor = *static_cast<const uint32_t *>(op1_data);
                    if (divisor == 0) return false;
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) % divisor;
                    return true;
                }
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_BIT_AND: {
            switch (tag) {
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = *static_cast<const int32_t *>(op0_data) & *static_cast<const int32_t *>(op1_data);
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) & *static_cast<const uint32_t *>(op1_data);
                    return true;
                case Type::Tag::BOOL:
                    *static_cast<bool *>(data) = *static_cast<const bool *>(op0_data) && *static_cast<const bool *>(op1_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_BIT_OR: {
            switch (tag) {
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = *static_cast<const int32_t *>(op0_data) | *static_cast<const int32_t *>(op1_data);
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) | *static_cast<const uint32_t *>(op1_data);
                    return true;
                case Type::Tag::BOOL:
                    *static_cast<bool *>(data) = *static_cast<const bool *>(op0_data) || *static_cast<const bool *>(op1_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_BIT_XOR: {
            switch (tag) {
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = *static_cast<const int32_t *>(op0_data) ^ *static_cast<const int32_t *>(op1_data);
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) ^ *static_cast<const uint32_t *>(op1_data);
                    return true;
                case Type::Tag::BOOL:
                    *static_cast<bool *>(data) = *static_cast<const bool *>(op0_data) != *static_cast<const bool *>(op1_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_SHIFT_LEFT: {
            uint64_t decoded_shift = 0u;
            if (!decode_nonnegative_integer(
                    op1_type, op1_data, decoded_shift) ||
                decoded_shift >= 32u) {
                return false;
            }
            auto shift = static_cast<uint32_t>(decoded_shift);
            switch (tag) {
                case Type::Tag::INT32: {
                    auto value = luisa::bit_cast<uint32_t>(*static_cast<const int32_t *>(op0_data));
                    *static_cast<int32_t *>(data) = luisa::bit_cast<int32_t>(value << shift);
                    return true;
                }
                case Type::Tag::UINT32: {
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) << shift;
                    return true;
                }
                default: return false;
            }
        }
        case ArithmeticOp::BINARY_SHIFT_RIGHT: {
            uint64_t decoded_shift = 0u;
            if (!decode_nonnegative_integer(
                    op1_type, op1_data, decoded_shift) ||
                decoded_shift >= 32u) {
                return false;
            }
            auto shift = static_cast<uint32_t>(decoded_shift);
            switch (tag) {
                case Type::Tag::INT32: {
                    auto signed_value = *static_cast<const int32_t *>(op0_data);
                    auto value = luisa::bit_cast<uint32_t>(signed_value);
                    auto shifted = value >> shift;
                    if (signed_value < 0 && shift != 0) {
                        shifted |= ~uint32_t{0} << (32u - shift);
                    }
                    *static_cast<int32_t *>(data) = luisa::bit_cast<int32_t>(shifted);
                    return true;
                }
                case Type::Tag::UINT32: {
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data) >> shift;
                    return true;
                }
                default: return false;
            }
        }
        case ArithmeticOp::ABS: {
            switch (tag) {
                case Type::Tag::FLOAT32:
                    *static_cast<float *>(data) = std::abs(*static_cast<const float *>(op0_data));
                    return true;
                case Type::Tag::FLOAT64:
                    *static_cast<double *>(data) = std::abs(*static_cast<const double *>(op0_data));
                    return true;
                case Type::Tag::INT32: {
                    auto value = *static_cast<const int32_t *>(op0_data);
                    auto bits = luisa::bit_cast<uint32_t>(value);
                    *static_cast<int32_t *>(data) = value < 0 ?
                                                        luisa::bit_cast<int32_t>(uint32_t{0} - bits) :
                                                        value;
                    return true;
                }
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = *static_cast<const uint32_t *>(op0_data);
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::MIN: {
            switch (tag) {
                case Type::Tag::FLOAT32: {
                    auto a = *static_cast<const float *>(op0_data);
                    auto b = *static_cast<const float *>(op1_data);
                    if (std::isnan(a) || std::isnan(b) ||
                        (a == 0.0f && b == 0.0f && std::signbit(a) != std::signbit(b))) {
                        return false;
                    }
                    *static_cast<float *>(data) = std::min(a, b);
                    return true;
                }
                case Type::Tag::FLOAT64: {
                    auto a = *static_cast<const double *>(op0_data);
                    auto b = *static_cast<const double *>(op1_data);
                    if (std::isnan(a) || std::isnan(b) ||
                        (a == 0.0 && b == 0.0 && std::signbit(a) != std::signbit(b))) {
                        return false;
                    }
                    *static_cast<double *>(data) = std::min(a, b);
                    return true;
                }
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = std::min(*static_cast<const int32_t *>(op0_data), *static_cast<const int32_t *>(op1_data));
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = std::min(*static_cast<const uint32_t *>(op0_data), *static_cast<const uint32_t *>(op1_data));
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::MAX: {
            switch (tag) {
                case Type::Tag::FLOAT32: {
                    auto a = *static_cast<const float *>(op0_data);
                    auto b = *static_cast<const float *>(op1_data);
                    if (std::isnan(a) || std::isnan(b) ||
                        (a == 0.0f && b == 0.0f && std::signbit(a) != std::signbit(b))) {
                        return false;
                    }
                    *static_cast<float *>(data) = std::max(a, b);
                    return true;
                }
                case Type::Tag::FLOAT64: {
                    auto a = *static_cast<const double *>(op0_data);
                    auto b = *static_cast<const double *>(op1_data);
                    if (std::isnan(a) || std::isnan(b) ||
                        (a == 0.0 && b == 0.0 && std::signbit(a) != std::signbit(b))) {
                        return false;
                    }
                    *static_cast<double *>(data) = std::max(a, b);
                    return true;
                }
                case Type::Tag::INT32:
                    *static_cast<int32_t *>(data) = std::max(*static_cast<const int32_t *>(op0_data), *static_cast<const int32_t *>(op1_data));
                    return true;
                case Type::Tag::UINT32:
                    *static_cast<uint32_t *>(data) = std::max(*static_cast<const uint32_t *>(op0_data), *static_cast<const uint32_t *>(op1_data));
                    return true;
                default: return false;
            }
        }
        case ArithmeticOp::CLAMP: {
            switch (tag) {
                case Type::Tag::FLOAT32: {
                    auto x = *static_cast<const float *>(op0_data);
                    auto lo = *static_cast<const float *>(op1_data);
                    auto hi = *static_cast<const float *>(op2_data);
                    if (std::isnan(x) || std::isnan(lo) || std::isnan(hi) || hi < lo ||
                        x == 0.0f ||
                        (lo == 0.0f && hi == 0.0f && std::signbit(lo) != std::signbit(hi))) {
                        return false;
                    }
                    *static_cast<float *>(data) = std::clamp(x, lo, hi);
                    return true;
                }
                case Type::Tag::FLOAT64: {
                    auto x = *static_cast<const double *>(op0_data);
                    auto lo = *static_cast<const double *>(op1_data);
                    auto hi = *static_cast<const double *>(op2_data);
                    if (std::isnan(x) || std::isnan(lo) || std::isnan(hi) || hi < lo ||
                        x == 0.0 ||
                        (lo == 0.0 && hi == 0.0 && std::signbit(lo) != std::signbit(hi))) {
                        return false;
                    }
                    *static_cast<double *>(data) = std::clamp(x, lo, hi);
                    return true;
                }
                case Type::Tag::INT32: {
                    auto x = *static_cast<const int32_t *>(op0_data);
                    auto lo = *static_cast<const int32_t *>(op1_data);
                    auto hi = *static_cast<const int32_t *>(op2_data);
                    if (hi < lo) { return false; }
                    *static_cast<int32_t *>(data) = std::clamp(x, lo, hi);
                    return true;
                }
                case Type::Tag::UINT32: {
                    auto x = *static_cast<const uint32_t *>(op0_data);
                    auto lo = *static_cast<const uint32_t *>(op1_data);
                    auto hi = *static_cast<const uint32_t *>(op2_data);
                    if (hi < lo) { return false; }
                    *static_cast<uint32_t *>(data) = std::clamp(x, lo, hi);
                    return true;
                }
                default: return false;
            }
        }
        case ArithmeticOp::SATURATE: {
            switch (tag) {
                case Type::Tag::FLOAT32: {
                    auto x = *static_cast<const float *>(op0_data);
                    if (std::isnan(x) || x == 0.0f) { return false; }
                    *static_cast<float *>(data) = std::clamp(x, 0.0f, 1.0f);
                    return true;
                }
                case Type::Tag::FLOAT64: {
                    auto x = *static_cast<const double *>(op0_data);
                    if (std::isnan(x) || x == 0.0) { return false; }
                    *static_cast<double *>(data) = std::clamp(x, 0.0, 1.0);
                    return true;
                }
                default: return false;
            }
        }
        // LERP is intentionally not folded here. Backends may implement it as
        // a fused multiply-add (for example, fma(t, y - x, x)); evaluating a
        // different host expression changes overflow, rounding, NaN, and
        // signed-zero behavior under strict floating-point semantics.
        case ArithmeticOp::LERP: return false;
        case ArithmeticOp::STEP: {
            // STEP(edge, x) = x >= edge ? 1 : 0.
            // op0 = edge, op1 = x.
            switch (tag) {
                case Type::Tag::FLOAT32: {
                    auto edge = *static_cast<const float *>(op0_data);
                    auto x = *static_cast<const float *>(op1_data);
                    // Backends currently disagree on unordered STEP comparisons.
                    if (std::isnan(edge) || std::isnan(x)) { return false; }
                    *static_cast<float *>(data) = x >= edge ? 1.0f : 0.0f;
                    return true;
                }
                case Type::Tag::FLOAT64: {
                    auto edge = *static_cast<const double *>(op0_data);
                    auto x = *static_cast<const double *>(op1_data);
                    if (std::isnan(edge) || std::isnan(x)) { return false; }
                    *static_cast<double *>(data) = x >= edge ? 1.0 : 0.0;
                    return true;
                }
                default: return false;
            }
        }
        // Backends use target intrinsics/FMA for SMOOTHSTEP, so a host formula
        // is not a strict constant-folding implementation.
        case ArithmeticOp::SMOOTHSTEP: return false;

        // Float unary math
        case ArithmeticOp::ACOS:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::acos(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::acos(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::ACOSH:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::acosh(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::acosh(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::ASIN:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::asin(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::asin(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::ASINH:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::asinh(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::asinh(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::ATAN:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::atan(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::atan(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::ATANH:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::atanh(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::atanh(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::COS:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::cos(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::cos(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::COSH:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::cosh(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::cosh(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::SIN:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::sin(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::sin(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::SINH:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::sinh(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::sinh(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::TAN:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::tan(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::tan(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::TANH:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::tanh(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::tanh(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::EXP:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::exp(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::exp(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::EXP2:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::exp2(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::exp2(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::LOG:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::log(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::log(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::LOG2:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::log2(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::log2(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::SQRT:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::sqrt(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::sqrt(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::RSQRT:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = 1.0f / std::sqrt(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = 1.0 / std::sqrt(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::CEIL:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::ceil(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::ceil(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::FLOOR:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::floor(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::floor(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::TRUNC:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::trunc(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::trunc(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::RINT:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = eval_round_even(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = eval_round_even(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::FRACT:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = *static_cast<const float *>(op0_data) - std::floor(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = *static_cast<const double *>(op0_data) - std::floor(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::ROUND:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::round(*static_cast<const float *>(op0_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::round(*static_cast<const double *>(op0_data));
                return true;
            }
            return false;
        case ArithmeticOp::ATAN2:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::atan2(*static_cast<const float *>(op0_data), *static_cast<const float *>(op1_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::atan2(*static_cast<const double *>(op0_data), *static_cast<const double *>(op1_data));
                return true;
            }
            return false;
        case ArithmeticOp::POW:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::pow(*static_cast<const float *>(op0_data), *static_cast<const float *>(op1_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::pow(*static_cast<const double *>(op0_data), *static_cast<const double *>(op1_data));
                return true;
            }
            return false;
        case ArithmeticOp::POW_INT:
            return false;
        case ArithmeticOp::FMA:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::fma(*static_cast<const float *>(op0_data), *static_cast<const float *>(op1_data), *static_cast<const float *>(op2_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::fma(*static_cast<const double *>(op0_data), *static_cast<const double *>(op1_data), *static_cast<const double *>(op2_data));
                return true;
            }
            return false;
        case ArithmeticOp::COPYSIGN:
            if (tag == Type::Tag::FLOAT32) {
                *static_cast<float *>(data) = std::copysign(*static_cast<const float *>(op0_data), *static_cast<const float *>(op1_data));
                return true;
            }
            if (tag == Type::Tag::FLOAT64) {
                *static_cast<double *>(data) = std::copysign(*static_cast<const double *>(op0_data), *static_cast<const double *>(op1_data));
                return true;
            }
            return false;

        case ArithmeticOp::ISINF: [[fallthrough]];
        case ArithmeticOp::ISNAN:
            // Handled in try_fold_scalar/try_fold_vector
            break;
        default:
            break;
    }
    return false;
}

namespace detail {

// Try to fold a scalar arithmetic instruction
[[nodiscard]] static Constant *try_fold_scalar(Module *module, const ArithmeticInst *inst) noexcept {
    auto type = inst->type();
    auto op = inst->op();

    // All operands must be Constant
    for (size_t i = 0; i < inst->operand_count(); ++i) {
        if (!inst->operand(i)->isa<Constant>()) { return nullptr; }
    }

    // ISINF/ISNAN: operand is float, result is bool
    if (op == ArithmeticOp::ISINF || op == ArithmeticOp::ISNAN) {
        auto op_type = inst->operand(0)->type();
        auto op_data = static_cast<const Constant *>(inst->operand(0))->data();
        bool result = false;
        if (op_type->is_float32()) {
            auto v = *static_cast<const float *>(op_data);
            result = (op == ArithmeticOp::ISINF) ? std::isinf(v) : std::isnan(v);
        } else if (op_type->is_float64()) {
            auto v = *static_cast<const double *>(op_data);
            result = (op == ArithmeticOp::ISINF) ? std::isinf(v) : std::isnan(v);
        } else {
            return nullptr;
        }
        return module->create_constant(Type::of<bool>(), &result);
    }

    // Comparisons: operand types may differ from result type (bool)
    if (op == ArithmeticOp::BINARY_LESS || op == ArithmeticOp::BINARY_GREATER ||
        op == ArithmeticOp::BINARY_LESS_EQUAL || op == ArithmeticOp::BINARY_GREATER_EQUAL ||
        op == ArithmeticOp::BINARY_EQUAL || op == ArithmeticOp::BINARY_NOT_EQUAL) {
        auto op_type = inst->operand(0)->type();
        auto op0_data = static_cast<const Constant *>(inst->operand(0))->data();
        auto op1_data = static_cast<const Constant *>(inst->operand(1))->data();
        bool result = false;
        if (op_type->is_float32()) {
            auto a = *static_cast<const float *>(op0_data);
            auto b = *static_cast<const float *>(op1_data);
            // XIR backends do not yet agree whether NOT_EQUAL is ordered or
            // unordered. Keep all unordered comparisons in the IR until the
            // target-independent comparison contract is made explicit.
            if (std::isnan(a) || std::isnan(b)) { return nullptr; }
            switch (op) {
                case ArithmeticOp::BINARY_LESS: result = a < b; break;
                case ArithmeticOp::BINARY_GREATER: result = a > b; break;
                case ArithmeticOp::BINARY_LESS_EQUAL: result = a <= b; break;
                case ArithmeticOp::BINARY_GREATER_EQUAL: result = a >= b; break;
                case ArithmeticOp::BINARY_EQUAL: result = a == b; break;
                case ArithmeticOp::BINARY_NOT_EQUAL: result = a != b; break;
                default: break;
            }
        } else if (op_type->is_float64()) {
            auto a = *static_cast<const double *>(op0_data);
            auto b = *static_cast<const double *>(op1_data);
            if (std::isnan(a) || std::isnan(b)) { return nullptr; }
            switch (op) {
                case ArithmeticOp::BINARY_LESS: result = a < b; break;
                case ArithmeticOp::BINARY_GREATER: result = a > b; break;
                case ArithmeticOp::BINARY_LESS_EQUAL: result = a <= b; break;
                case ArithmeticOp::BINARY_GREATER_EQUAL: result = a >= b; break;
                case ArithmeticOp::BINARY_EQUAL: result = a == b; break;
                case ArithmeticOp::BINARY_NOT_EQUAL: result = a != b; break;
                default: break;
            }
        } else if (op_type->is_int32()) {
            auto a = *static_cast<const int32_t *>(op0_data);
            auto b = *static_cast<const int32_t *>(op1_data);
            switch (op) {
                case ArithmeticOp::BINARY_LESS: result = a < b; break;
                case ArithmeticOp::BINARY_GREATER: result = a > b; break;
                case ArithmeticOp::BINARY_LESS_EQUAL: result = a <= b; break;
                case ArithmeticOp::BINARY_GREATER_EQUAL: result = a >= b; break;
                case ArithmeticOp::BINARY_EQUAL: result = a == b; break;
                case ArithmeticOp::BINARY_NOT_EQUAL: result = a != b; break;
                default: break;
            }
        } else if (op_type->is_uint32()) {
            auto a = *static_cast<const uint32_t *>(op0_data);
            auto b = *static_cast<const uint32_t *>(op1_data);
            switch (op) {
                case ArithmeticOp::BINARY_LESS: result = a < b; break;
                case ArithmeticOp::BINARY_GREATER: result = a > b; break;
                case ArithmeticOp::BINARY_LESS_EQUAL: result = a <= b; break;
                case ArithmeticOp::BINARY_GREATER_EQUAL: result = a >= b; break;
                case ArithmeticOp::BINARY_EQUAL: result = a == b; break;
                case ArithmeticOp::BINARY_NOT_EQUAL: result = a != b; break;
                default: break;
            }
        } else {
            return nullptr;
        }
        return module->create_constant(Type::of<bool>(), &result);
    }

    auto get_data = [&](size_t i) -> const void * {
        if (i >= inst->operand_count()) return nullptr;
        return static_cast<const Constant *>(inst->operand(i))->data();
    };

    auto size = type->size();
    luisa::vector<std::byte> result_data(size);
    std::memset(result_data.data(), 0, size);

    auto ok = op == ArithmeticOp::POW_INT ?
                  eval_pow_int_op(
                      type, inst->operand(1)->type(), result_data.data(),
                      get_data(0), get_data(1)) :
                  eval_scalar_op(type, op,
                                 result_data.data(),
                                 get_data(0),
                                 inst->operand_count() > 1u ?
                                     inst->operand(1u)->type() :
                                     nullptr,
                                 get_data(1),
                                 get_data(2));
    if (!ok) { return nullptr; }
    if (contains_nonportable_float_constant(
            type, result_data.data())) {
        return nullptr;
    }
    return module->create_constant(type, result_data.data());
}

// Try to fold a vector arithmetic instruction element-wise
[[nodiscard]] static Constant *try_fold_vector(Module *module, const ArithmeticInst *inst) noexcept {
    auto type = inst->type();
    auto elem_type = type->element();
    auto dim = type->dimension();
    auto op = inst->op();

    // All operands must be Constant
    for (size_t i = 0; i < inst->operand_count(); ++i) {
        if (!inst->operand(i)->isa<Constant>()) { return nullptr; }
    }

    // ISINF/ISNAN: operand is float vector, result is bool vector
    if (op == ArithmeticOp::ISINF || op == ArithmeticOp::ISNAN) {
        auto op_type = inst->operand(0)->type();
        auto op_data = static_cast<const Constant *>(inst->operand(0))->data();
        auto op_elem_type = op_type->element();
        auto op_elem_size = op_elem_type->size();
        luisa::vector<std::byte> result_data(type->size());
        for (uint32_t i = 0; i < dim; ++i) {
            auto elem_data = static_cast<const std::byte *>(op_data) + i * op_elem_size;
            bool v = false;
            if (op_elem_type->is_float32()) {
                auto f = *static_cast<const float *>(static_cast<const void *>(elem_data));
                v = (op == ArithmeticOp::ISINF) ? std::isinf(f) : std::isnan(f);
            } else if (op_elem_type->is_float64()) {
                auto d = *static_cast<const double *>(static_cast<const void *>(elem_data));
                v = (op == ArithmeticOp::ISINF) ? std::isinf(d) : std::isnan(d);
            } else {
                return nullptr;
            }
            std::memcpy(result_data.data() + i, &v, 1);
        }
        return module->create_constant(type, result_data.data());
    }

    // Comparison ops: operand is float/int vector, result is bool vector
    if (op == ArithmeticOp::BINARY_LESS || op == ArithmeticOp::BINARY_GREATER ||
        op == ArithmeticOp::BINARY_LESS_EQUAL || op == ArithmeticOp::BINARY_GREATER_EQUAL ||
        op == ArithmeticOp::BINARY_EQUAL || op == ArithmeticOp::BINARY_NOT_EQUAL) {
        auto op_type = inst->operand(0)->type();
        auto op_elem_type = op_type->element();
        auto op_elem_size = op_elem_type->size();
        auto op0_data = static_cast<const Constant *>(inst->operand(0))->data();
        auto op1 = inst->operand(1);
        auto op1_type = op1->type();
        auto op1_data = static_cast<const Constant *>(op1)->data();
        luisa::vector<std::byte> result_data(type->size());
        for (uint32_t i = 0; i < dim; ++i) {
            auto elem0 = static_cast<const std::byte *>(op0_data) + i * op_elem_size;
            auto elem1 = op1_type->is_scalar() ? static_cast<const std::byte *>(op1_data) : static_cast<const std::byte *>(op1_data) + i * op_elem_size;
            bool v = false;
            if (op_elem_type->is_float32()) {
                auto a = *static_cast<const float *>(static_cast<const void *>(elem0));
                auto b = *static_cast<const float *>(static_cast<const void *>(elem1));
                if (std::isnan(a) || std::isnan(b)) { return nullptr; }
                switch (op) {
                    case ArithmeticOp::BINARY_LESS: v = a < b; break;
                    case ArithmeticOp::BINARY_GREATER: v = a > b; break;
                    case ArithmeticOp::BINARY_LESS_EQUAL: v = a <= b; break;
                    case ArithmeticOp::BINARY_GREATER_EQUAL: v = a >= b; break;
                    case ArithmeticOp::BINARY_EQUAL: v = a == b; break;
                    case ArithmeticOp::BINARY_NOT_EQUAL: v = a != b; break;
                    default: break;
                }
            } else if (op_elem_type->is_int32()) {
                auto a = *static_cast<const int32_t *>(static_cast<const void *>(elem0));
                auto b = *static_cast<const int32_t *>(static_cast<const void *>(elem1));
                switch (op) {
                    case ArithmeticOp::BINARY_LESS: v = a < b; break;
                    case ArithmeticOp::BINARY_GREATER: v = a > b; break;
                    case ArithmeticOp::BINARY_LESS_EQUAL: v = a <= b; break;
                    case ArithmeticOp::BINARY_GREATER_EQUAL: v = a >= b; break;
                    case ArithmeticOp::BINARY_EQUAL: v = a == b; break;
                    case ArithmeticOp::BINARY_NOT_EQUAL: v = a != b; break;
                    default: break;
                }
            } else if (op_elem_type->is_uint32()) {
                auto a = *static_cast<const uint32_t *>(static_cast<const void *>(elem0));
                auto b = *static_cast<const uint32_t *>(static_cast<const void *>(elem1));
                switch (op) {
                    case ArithmeticOp::BINARY_LESS: v = a < b; break;
                    case ArithmeticOp::BINARY_GREATER: v = a > b; break;
                    case ArithmeticOp::BINARY_LESS_EQUAL: v = a <= b; break;
                    case ArithmeticOp::BINARY_GREATER_EQUAL: v = a >= b; break;
                    case ArithmeticOp::BINARY_EQUAL: v = a == b; break;
                    case ArithmeticOp::BINARY_NOT_EQUAL: v = a != b; break;
                    default: break;
                }
            } else {
                return nullptr;
            }
            std::memcpy(result_data.data() + i, &v, 1);
        }
        return module->create_constant(type, result_data.data());
    }

    auto elem_size = elem_type->size();
    luisa::vector<std::byte> result_data(type->size());
    std::memset(result_data.data(), 0, type->size());

    // Get element data for a given operand index and component index
    // Scalars broadcast to all components
    auto get_elem = [&](size_t op_idx, uint32_t comp_idx) -> const void * {
        auto op = inst->operand(op_idx);
        auto op_type = op->type();
        auto op_data = static_cast<const Constant *>(op)->data();
        if (op_type->is_scalar()) {
            return op_data;// scalar broadcast
        }
        auto op_elem_size = op_type->element()->size();
        return static_cast<const std::byte *>(op_data) + comp_idx * op_elem_size;
    };

    for (uint32_t i = 0; i < dim; ++i) {
        auto dst = result_data.data() + i * elem_size;
        auto exponent_type = inst->operand_count() > 1u ?
                                 inst->operand(1)->type() :
                                 nullptr;
        if (exponent_type != nullptr && exponent_type->is_vector()) {
            exponent_type = exponent_type->element();
        }
        auto ok = op == ArithmeticOp::POW_INT ?
                      eval_pow_int_op(
                          elem_type, exponent_type, dst,
                          get_elem(0, i), get_elem(1, i)) :
                      eval_scalar_op(
                          elem_type, op, dst,
                          inst->operand_count() > 0 ? get_elem(0, i) : nullptr,
                          exponent_type,
                          inst->operand_count() > 1 ? get_elem(1, i) : nullptr,
                          inst->operand_count() > 2 ? get_elem(2, i) : nullptr);
        if (!ok) { return nullptr; }
    }
    if (contains_nonportable_float_constant(
            type, result_data.data())) {
        return nullptr;
    }
    return module->create_constant(type, result_data.data());
}

// Try to fold arithmetic with all constant operands
[[nodiscard]] static Constant *try_fold_arithmetic(Module *module, const ArithmeticInst *inst) noexcept {
    auto type = inst->type();
    if (type == nullptr) { return nullptr; }
    // EXPECT may fold as soon as its value operand is constant; the expected
    // operand is only metadata and is never the result.
    if (inst->op() == ArithmeticOp::EXPECT) {
        if (inst->operand_count() == 2u && inst->operand(0u)->isa<Constant>() &&
            inst->operand(0u)->type() == type) {
                          return const_cast<Constant *>(
                  static_cast<const Constant *>(inst->operand(0u)));
        }
        return nullptr;
    }

    if (is_target_dependent_float_operation(inst->op())) {
        return nullptr;
    }

    // ISINF/ISNAN classify the input without manufacturing or transporting a
    // floating result, so their answers are independent of denormal handling
    // and NaN payload selection. Ordinary floating operations are not.
    if (inst->op() != ArithmeticOp::ISINF &&
        inst->op() != ArithmeticOp::ISNAN) {
        for (auto i = size_t{0u}; i < inst->operand_count(); ++i) {
            auto *operand = inst->operand(i);
            if (operand->isa<Constant>() &&
                contains_nonportable_float_constant(
                    operand->type(),
                    static_cast<const Constant *>(operand)->data())) {
                return nullptr;
            }
        }
    }

    // Don't fold aggregate/shuffle/extract/insert, reductions, matrix ops, cross/dot etc.
    switch (inst->op()) {
        case ArithmeticOp::AGGREGATE:
        case ArithmeticOp::SHUFFLE:
        case ArithmeticOp::INSERT:
        case ArithmeticOp::EXTRACT:
        case ArithmeticOp::ALL:
        case ArithmeticOp::ANY:
        case ArithmeticOp::REDUCE_SUM:
        case ArithmeticOp::REDUCE_PRODUCT:
        case ArithmeticOp::REDUCE_MIN:
        case ArithmeticOp::REDUCE_MAX:
        case ArithmeticOp::OUTER_PRODUCT:
        case ArithmeticOp::MATRIX_COMP_NEG:
        case ArithmeticOp::MATRIX_COMP_ADD:
        case ArithmeticOp::MATRIX_COMP_SUB:
        case ArithmeticOp::MATRIX_COMP_MUL:
        case ArithmeticOp::MATRIX_COMP_DIV:
        case ArithmeticOp::MATRIX_LINALG_MUL:
        case ArithmeticOp::MATRIX_DETERMINANT:
        case ArithmeticOp::MATRIX_TRANSPOSE:
        case ArithmeticOp::MATRIX_INVERSE:
        case ArithmeticOp::CROSS:
        case ArithmeticOp::DOT:
        // DOT2ADD mixes half products with a float accumulator; the fused
        // VALVE form and the unfused fallback round differently, so host
        // evaluation would pick one target's numerics before a target exists.
        case ArithmeticOp::DOT2ADD:
        // The DP4A family is exact in 32-bit integer arithmetic, so folding it
        // would be value-correct, but it would also erase the one opcode the
        // backends lower to OpSDot/OpUDot/OpSDotSU or __dp4a. Keep the
        // intrinsic in the IR and let the target own the decomposition.
        case ArithmeticOp::DOT4X8:
        case ArithmeticOp::DOT4X8_U:
        case ArithmeticOp::DOT4X8_SU:
        // Cyclic trig: target-dependent semantics (native 2pi form or the
        // sin/cos(2*pi*x) fallback); keep the opcode for the target to lower.
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::SINCOS_2PI:
        case ArithmeticOp::LENGTH:
        case ArithmeticOp::LENGTH_SQUARED:
        case ArithmeticOp::NORMALIZE:
        case ArithmeticOp::FACEFORWARD:
        case ArithmeticOp::REFLECT:
        case ArithmeticOp::SELECT:
            return nullptr;
        default:
            break;
    }

    // No type means void or no result
    if (type == nullptr) { return nullptr; }

    // Constant folding is part of compilation and must not depend on the
    // embedding application's thread-local floating-point environment. Shader
    // arithmetic uses the default round-to-nearest mode; preserve and restore
    // the caller's environment around host evaluation. If the environment
    // cannot be controlled, fail closed instead of emitting a host-dependent
    // constant.
    ScopedNearestRounding rounding{
        arithmetic_uses_floating_point(inst)};
    if (!rounding.ready()) { return nullptr; }

    if (type->is_scalar()) {
        return try_fold_scalar(module, inst);
    }
    if (type->is_vector()) {
        return try_fold_vector(module, inst);
    }
    return nullptr;
}

static void const_fold_pass_on_function(Function *function, ConstFoldInfo &info) noexcept {
    if (function == nullptr) { return; }
    auto def = function->definition();
    if (def == nullptr || def->body_block() == nullptr) { return; }
    auto module = function->parent_module();

    luisa::vector<ArithmeticInst *> to_fold;
    traverse_local_instructions(def, [&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>()) {
            auto *ari = static_cast<ArithmeticInst *>(inst);
            // Constants are module-uniqued and therefore cannot own
            // instruction-local metadata for one folded use.
            if (!ari->metadata_list().empty()) { return; }
              if (ari->type() != nullptr) {
                  // EXPECT may fold as soon as operand(0) (the value) is a
                  // constant; every other arithmetic op requires all operands
                  // to be constants.
                  if (ari->op() == ArithmeticOp::EXPECT) {
                      if (ari->operand_count() == 2u &&
                          ari->operand(0u)->isa<Constant>()) {
                          to_fold.push_back(ari);
                      }
                      return;
                  }
                  // Check all operands are constants
                  bool all_const = true;
                for (size_t i = 0; i < ari->operand_count(); ++i) {
                    if (!ari->operand(i)->isa<Constant>()) {
                        all_const = false;
                        break;
                    }
                }
                if (all_const && ari->operand_count() > 0) {
                    to_fold.push_back(ari);
                }
            }
        }
    });

    for (auto inst : to_fold) {
        auto folded = try_fold_arithmetic(module, inst);
        if (folded != nullptr) {
            inst->replace_all_uses_with(folded);
            inst->remove_self();
            info.folded_inst_count++;
        }
    }
}

}// namespace detail

ConstFoldInfo const_fold_pass_run_on_function(Function *function) noexcept {
    ConstFoldInfo info;
    detail::const_fold_pass_on_function(function, info);
    return info;
}

ConstFoldInfo const_fold_pass_run_on_module(Module *module, PassReport *report) noexcept {
    ConstFoldInfo info;
    if (module == nullptr) {
        if (report != nullptr) { report->set("folded_inst", 0u); }
        return info;
    }
    for (auto f : module->function_list()) {
        detail::const_fold_pass_on_function(f, info);
    }
    if (report != nullptr) {
        report->set("folded_inst", info.folded_inst_count);
    }
    return info;
}

}// namespace luisa::compute::xir
