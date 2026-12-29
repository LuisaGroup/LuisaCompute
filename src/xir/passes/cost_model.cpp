#include <luisa/xir/passes/cost_model.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/op.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/uniformity_analysis.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir::cost_detail {

using namespace luisa;
using namespace luisa::compute;

static constexpr uint8_t kClassFp32Simple = static_cast<uint8_t>(XirOpClass::Fp32Simple);
static constexpr uint8_t kClassFp32Fma = static_cast<uint8_t>(XirOpClass::Fp32Fma);
static constexpr uint8_t kClassFp32DivFast = static_cast<uint8_t>(XirOpClass::Fp32DivFast);
static constexpr uint8_t kClassFp32DivStrict = static_cast<uint8_t>(XirOpClass::Fp32DivStrict);
static constexpr uint8_t kClassFp16Simple = static_cast<uint8_t>(XirOpClass::Fp16Simple);
static constexpr uint8_t kClassFp16Fma = static_cast<uint8_t>(XirOpClass::Fp16Fma);
static constexpr uint8_t kClassFp16Div = static_cast<uint8_t>(XirOpClass::Fp16Div);
static constexpr uint8_t kClassFp16Sfu = static_cast<uint8_t>(XirOpClass::Fp16Sfu);
static constexpr uint8_t kClassFp64Simple = static_cast<uint8_t>(XirOpClass::Fp64Simple);
static constexpr uint8_t kClassFp64Fma = static_cast<uint8_t>(XirOpClass::Fp64Fma);
static constexpr uint8_t kClassFp64Div = static_cast<uint8_t>(XirOpClass::Fp64Div);
static constexpr uint8_t kClassFp64Sfu = static_cast<uint8_t>(XirOpClass::Fp64Sfu);
static constexpr uint8_t kClassInt16Simple = static_cast<uint8_t>(XirOpClass::Int16Simple);
static constexpr uint8_t kClassInt16Mul = static_cast<uint8_t>(XirOpClass::Int16Mul);
static constexpr uint8_t kClassInt16DivRem = static_cast<uint8_t>(XirOpClass::Int16DivRem);
static constexpr uint8_t kClassInt32Simple = static_cast<uint8_t>(XirOpClass::Int32Simple);
static constexpr uint8_t kClassInt32Mul = static_cast<uint8_t>(XirOpClass::Int32Mul);
static constexpr uint8_t kClassInt32DivRem = static_cast<uint8_t>(XirOpClass::Int32DivRem);
static constexpr uint8_t kClassInt64Simple = static_cast<uint8_t>(XirOpClass::Int64Simple);
static constexpr uint8_t kClassInt64Mul = static_cast<uint8_t>(XirOpClass::Int64Mul);
static constexpr uint8_t kClassInt64DivRem = static_cast<uint8_t>(XirOpClass::Int64DivRem);
static constexpr uint8_t kClassSfu = static_cast<uint8_t>(XirOpClass::SfuFp32);
static constexpr uint8_t kClassCompoundFp16 = static_cast<uint8_t>(XirOpClass::CompoundMathFp16);
static constexpr uint8_t kClassCompoundFp32 = static_cast<uint8_t>(XirOpClass::CompoundMathFp32);
static constexpr uint8_t kClassCompoundFp64 = static_cast<uint8_t>(XirOpClass::CompoundMathFp64);
static constexpr uint8_t kClassPackedDot = static_cast<uint8_t>(XirOpClass::PackedDot);
static constexpr uint8_t kClassConvFp16 = static_cast<uint8_t>(XirOpClass::ConvFp16);
static constexpr uint8_t kClassConvFp32 = static_cast<uint8_t>(XirOpClass::ConvFp32);
static constexpr uint8_t kClassConvFp64 = static_cast<uint8_t>(XirOpClass::ConvFp64);
static constexpr uint8_t kClassConvInt32 = static_cast<uint8_t>(XirOpClass::ConvInt32);
static constexpr uint8_t kClassConvInt64 = static_cast<uint8_t>(XirOpClass::ConvInt64);
static constexpr uint8_t kClassBitcast = static_cast<uint8_t>(XirOpClass::BitcastNoop);
static constexpr uint8_t kClassShuffle = static_cast<uint8_t>(XirOpClass::ShuffleExtractConst);

static double baseline_weight(uint8_t cls) noexcept {
    switch (static_cast<XirOpClass>(cls)) {
        case XirOpClass::Fp32Simple: return 1.0;
        case XirOpClass::Fp32Fma: return 1.0;
        case XirOpClass::Fp32DivFast: return 4.0;
        case XirOpClass::Fp32DivStrict: return 10.0;
        case XirOpClass::Fp16Simple: return 0.5;
        case XirOpClass::Fp16Fma: return 0.5;
        case XirOpClass::Fp16Div: return 2.0;
        case XirOpClass::Fp16Sfu: return 2.0;
        case XirOpClass::Fp64Simple: return 16.0;
        case XirOpClass::Fp64Fma: return 16.0;
        case XirOpClass::Fp64Div: return 32.0;
        case XirOpClass::Fp64Sfu: return 32.0;
        case XirOpClass::Int16Simple: return 0.5;
        case XirOpClass::Int16Mul: return 1.0;
        case XirOpClass::Int16DivRem: return 8.0;
        case XirOpClass::Int32Simple: return 1.0;
        case XirOpClass::Int32Mul: return 1.5;
        case XirOpClass::Int32DivRem: return 14.0;
        case XirOpClass::Int64Simple: return 2.0;
        case XirOpClass::Int64Mul: return 4.0;
        case XirOpClass::Int64DivRem: return 32.0;
        case XirOpClass::SfuFp32: return 4.0;
        case XirOpClass::CompoundMathFp16: return 6.0;
        case XirOpClass::CompoundMathFp32: return 12.0;
        case XirOpClass::CompoundMathFp64: return 64.0;
        case XirOpClass::PackedDot: return 1.0;
        case XirOpClass::ConvFp16: return 0.5;
        case XirOpClass::ConvFp32: return 1.0;
        case XirOpClass::ConvFp64: return 4.0;
        case XirOpClass::ConvInt32: return 0.5;
        case XirOpClass::ConvInt64: return 1.0;
        case XirOpClass::BitcastNoop: return 0.0;
        case XirOpClass::ShuffleExtractConst: return 0.125;
    }
    return 0.0;
}

static const Type *scalar_type(const Type *t) noexcept {
    if (t == nullptr) { return nullptr; }
    if (t->is_vector() || t->is_matrix()) { return t->element(); }
    return t;
}

static double type_lanes(const Type *t) noexcept {
    if (t == nullptr) { return 1.0; }
    if (t->is_vector()) { return static_cast<double>(t->dimension()); }
    if (t->is_matrix()) {
        auto d = static_cast<double>(t->dimension());
        return d * d;
    }
    return 1.0;
}

static bool is_float_scalar(const Type *t) noexcept {
    auto s = scalar_type(t);
    return s != nullptr && (s->is_float16() || s->is_bfloat16() || s->is_float32() || s->is_float64());
}

static bool is_f16_scalar(const Type *t) noexcept {
    auto s = scalar_type(t);
    return s != nullptr && (s->is_float16() || s->is_bfloat16());
}

static bool is_f64_scalar(const Type *t) noexcept {
    auto s = scalar_type(t);
    return s != nullptr && s->is_float64();
}

static bool is_int_scalar(const Type *t) noexcept {
    auto s = scalar_type(t);
    return s != nullptr && (s->is_int() || s->is_uint() || s->is_bool());
}

static bool is_int64_scalar(const Type *t) noexcept {
    auto s = scalar_type(t);
    return s != nullptr && (s->is_int64() || s->is_uint64());
}

static bool is_int16_scalar(const Type *t) noexcept {
    auto s = scalar_type(t);
    return s != nullptr && (s->is_int8() || s->is_uint8() || s->is_int16() || s->is_uint16());
}

static bool is_subgroup_op(ThreadGroupOp op) noexcept {
    switch (op) {
        case ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
        case ThreadGroupOp::WARP_ACTIVE_BIT_AND:
        case ThreadGroupOp::WARP_ACTIVE_BIT_OR:
        case ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
        case ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
        case ThreadGroupOp::WARP_ACTIVE_MAX:
        case ThreadGroupOp::WARP_ACTIVE_MIN:
        case ThreadGroupOp::WARP_ACTIVE_PRODUCT:
        case ThreadGroupOp::WARP_ACTIVE_SUM:
        case ThreadGroupOp::WARP_ACTIVE_ALL:
        case ThreadGroupOp::WARP_ACTIVE_ANY:
        case ThreadGroupOp::WARP_ACTIVE_BIT_MASK:
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_PREFIX_SUM:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_READ_LANE:
        case ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BROADCAST:
        case ThreadGroupOp::WARP_SHUFFLE_XOR:
        case ThreadGroupOp::WARP_SHUFFLE_UP:
        case ThreadGroupOp::WARP_SHUFFLE_DOWN:
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
        case ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BALLOT_FIND_MSB:
        case ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT:
        case ThreadGroupOp::WARP_INVERSE_BALLOT:
        case ThreadGroupOp::WARP_MATCH_ANY:
        case ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_CLUSTERED_SUM:
        case ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case ThreadGroupOp::WARP_CLUSTERED_MIN:
        case ThreadGroupOp::WARP_CLUSTERED_MAX:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
        case ThreadGroupOp::QUAD_READ_LANE_AT:
        case ThreadGroupOp::QUAD_SWAP_X:
        case ThreadGroupOp::QUAD_SWAP_Y:
        case ThreadGroupOp::QUAD_SWAP_DIAGONAL:
        case ThreadGroupOp::QUAD_ALL:
        case ThreadGroupOp::QUAD_ANY:
        case ThreadGroupOp::WARP_ROTATE: return true;
        default: return false;
    }
}

template<typename Emit>
static void classify_arithmetic(const ArithmeticInst *inst, bool fast_math, Emit &&emit) noexcept {
    auto op = inst->op();
    auto operand_type = inst->operand_count() > 0u && inst->operand(0u) != nullptr ?
                            inst->operand(0u)->type() :
                            inst->type();
    auto result_type = inst->type();
    auto lanes = type_lanes(operand_type);
    auto result_lanes = type_lanes(result_type);

    auto simple = [&](double l) noexcept {
        if (is_f16_scalar(operand_type)) { emit(kClassFp16Simple, l); }
        else if (is_f64_scalar(operand_type)) { emit(kClassFp64Simple, l); }
        else if (is_int64_scalar(operand_type)) { emit(kClassInt64Simple, l); }
        else if (is_int16_scalar(operand_type)) { emit(kClassInt16Simple, l); }
        else if (is_int_scalar(operand_type)) { emit(kClassInt32Simple, l); }
        else if (is_float_scalar(operand_type)) { emit(kClassFp32Simple, l); }
        else if (result_type != nullptr && result_type->is_bool() && operand_type == nullptr) { emit(kClassInt32Simple, l); }
        else { emit(kClassFp32Simple, l); }
    };
    auto mul = [&](double l) noexcept {
        if (is_int64_scalar(operand_type)) { emit(kClassInt64Mul, l); }
        else if (is_int16_scalar(operand_type)) { emit(kClassInt16Mul, l); }
        else if (is_int_scalar(operand_type)) { emit(kClassInt32Mul, l); }
        else if (is_f16_scalar(operand_type)) { emit(kClassFp16Simple, l); }
        else if (is_f64_scalar(operand_type)) { emit(kClassFp64Simple, l); }
        else { emit(kClassFp32Simple, l); }
    };
    auto fma = [&](double l) noexcept {
        if (is_f16_scalar(operand_type)) { emit(kClassFp16Fma, l); }
        else if (is_f64_scalar(operand_type)) { emit(kClassFp64Fma, l); }
        else if (is_int64_scalar(operand_type)) { emit(kClassInt64Mul, l); }
        else if (is_int16_scalar(operand_type)) { emit(kClassInt16Mul, l); }
        else if (is_int_scalar(operand_type)) { emit(kClassInt32Mul, l); }
        else { emit(kClassFp32Fma, l); }
    };
    auto div = [&](double l) noexcept {
        if (is_int64_scalar(operand_type)) { emit(kClassInt64DivRem, l); }
        else if (is_int16_scalar(operand_type)) { emit(kClassInt16DivRem, l); }
        else if (is_int_scalar(operand_type)) { emit(kClassInt32DivRem, l); }
        else if (is_f16_scalar(operand_type)) { emit(kClassFp16Div, l); }
        else if (is_f64_scalar(operand_type)) { emit(kClassFp64Div, l); }
        else { emit(fast_math ? kClassFp32DivFast : kClassFp32DivStrict, l); }
    };
    auto sfu = [&](double l) noexcept {
        if (is_f16_scalar(operand_type)) { emit(kClassFp16Sfu, l); }
        else if (is_f64_scalar(operand_type)) { emit(kClassFp64Sfu, l); }
        else { emit(kClassSfu, l); }
    };
    auto compound = [&](double l) noexcept {
        if (is_f16_scalar(operand_type)) { emit(kClassCompoundFp16, l); }
        else if (is_f64_scalar(operand_type)) { emit(kClassCompoundFp64, l); }
        else { emit(kClassCompoundFp32, l); }
    };

    switch (op) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::UNARY_BIT_NOT:
            simple(lanes);
            break;
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT:
        case ArithmeticOp::BINARY_ROTATE_LEFT:
        case ArithmeticOp::BINARY_ROTATE_RIGHT:
            simple(lanes);
            break;
        case ArithmeticOp::BINARY_MUL:
            mul(lanes);
            break;
        case ArithmeticOp::BINARY_DIV:
        case ArithmeticOp::BINARY_MOD:
            div(lanes);
            break;
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            simple(lanes);
            break;
        case ArithmeticOp::ALL:
        case ArithmeticOp::ANY:
            emit(kClassInt32Simple, lanes);
            break;
        case ArithmeticOp::SELECT:
        case ArithmeticOp::SATURATE:
        case ArithmeticOp::STEP:
        case ArithmeticOp::ABS:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
        case ArithmeticOp::COPYSIGN:
        case ArithmeticOp::CEIL:
        case ArithmeticOp::FLOOR:
        case ArithmeticOp::FRACT:
        case ArithmeticOp::TRUNC:
        case ArithmeticOp::ROUND:
        case ArithmeticOp::RINT:
        case ArithmeticOp::ISINF:
        case ArithmeticOp::ISNAN:
            simple(lanes);
            break;
        case ArithmeticOp::CLAMP:
            simple(lanes * 2.0);
            break;
        case ArithmeticOp::LERP:
            simple(lanes);
            fma(lanes);
            break;
        case ArithmeticOp::SMOOTHSTEP:
            // t = clamp((x - e0) / (e1 - e0), 0, 1); t * t * (3 - 2 * t)
            simple(lanes * 4.0);
            fma(lanes);
            div(lanes);
            break;
        case ArithmeticOp::CLZ:
        case ArithmeticOp::CTZ:
        case ArithmeticOp::POPCOUNT:
        case ArithmeticOp::REVERSE:
            simple(lanes);
            break;
        case ArithmeticOp::FMA:
            fma(lanes);
            break;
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
        case ArithmeticOp::EXP10:
        case ArithmeticOp::LOG:
        case ArithmeticOp::LOG10:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::EXPM1:
        case ArithmeticOp::LDEXP:
        // Cyclic trig: same compound transcendent tier as sin/cos.
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
            compound(lanes);
            break;
        case ArithmeticOp::SINCOS_2PI:
            // Produces two result lanes (sin and cos) from one scalar input.
            compound(result_lanes);
            break;
        case ArithmeticOp::EXP2:
        case ArithmeticOp::LOG2:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
            sfu(lanes);
            break;
        case ArithmeticOp::DOT: {
            double w = lanes;
            if (w < 1.0) { w = 4.0; }
            if (is_f16_scalar(operand_type)) { emit(kClassFp16Simple, 1.0); emit(kClassFp16Fma, w - 1.0); }
            else if (is_f64_scalar(operand_type)) { emit(kClassFp64Simple, 1.0); emit(kClassFp64Fma, w - 1.0); }
            else { emit(kClassFp32Simple, 1.0); emit(kClassFp32Fma, w - 1.0); }
            break;
        }
        case ArithmeticOp::DOT2ADD:
        case ArithmeticOp::DOT4X8:
        case ArithmeticOp::DOT4X8_U:
        case ArithmeticOp::DOT4X8_SU:
            emit(kClassPackedDot, 1.0);
            break;
        case ArithmeticOp::CROSS:
            simple(type_lanes(operand_type) * 3.0);
            break;
        case ArithmeticOp::LENGTH_SQUARED: {
            double w = std::max(1.0, type_lanes(operand_type));
            simple(1.0);
            if (w > 1.0) { fma(w - 1.0); }
            break;
        }
        case ArithmeticOp::LENGTH: {
            double w = std::max(1.0, type_lanes(operand_type));
            simple(1.0);
            if (w > 1.0) { fma(w - 1.0); }
            sfu(1.0);
            break;
        }
        case ArithmeticOp::NORMALIZE: {
            double w = std::max(1.0, type_lanes(operand_type));
            simple(1.0);
            if (w > 1.0) { fma(w - 1.0); }
            sfu(1.0);
            simple(w);
            break;
        }
        case ArithmeticOp::FACEFORWARD: {
            double w = std::max(1.0, type_lanes(operand_type));
            simple(1.0);
            if (w > 1.0) { fma(w - 1.0); }
            simple(w);
            break;
        }
        case ArithmeticOp::REFLECT: {
            double w = std::max(1.0, type_lanes(operand_type));
            simple(1.0);
            if (w > 1.0) { fma(w - 1.0); }
            simple(1.0);
            fma(w);
            break;
        }
        case ArithmeticOp::REDUCE_SUM:
        case ArithmeticOp::REDUCE_PRODUCT:
        case ArithmeticOp::REDUCE_MIN:
        case ArithmeticOp::REDUCE_MAX: {
            double w = type_lanes(operand_type);
            simple(std::max(1.0, w - 1.0));
            break;
        }
        case ArithmeticOp::OUTER_PRODUCT:
            simple(lanes > 1.0 ? lanes : result_lanes);
            break;
        case ArithmeticOp::MATRIX_COMP_NEG:
        case ArithmeticOp::MATRIX_COMP_ADD:
        case ArithmeticOp::MATRIX_COMP_SUB:
        case ArithmeticOp::MATRIX_COMP_MUL:
            simple(lanes);
            break;
        case ArithmeticOp::MATRIX_COMP_DIV:
            div(lanes);
            break;
        case ArithmeticOp::MATRIX_LINALG_MUL: {
            auto l = result_lanes;
            if (l <= 1.0) {
                auto dim = static_cast<double>(std::max<size_t>(1u, result_type != nullptr && result_type->is_vector() ? result_type->dimension() : 1u));
                auto mat_dim = operand_type != nullptr && operand_type->is_matrix() ? static_cast<double>(operand_type->dimension()) : dim;
                l = mat_dim * dim;
            } else {
                auto d = static_cast<double>(result_type->dimension());
                l = d * d * d;
            }
            fma(l);
            break;
        }
        case ArithmeticOp::MATRIX_DETERMINANT: {
            auto dim = operand_type != nullptr && operand_type->is_matrix() ?
                           operand_type->dimension() :
                           2u;
            if (dim <= 2u) {
                simple(1.0);
                fma(1.0);
            } else if (dim == 3u) {
                simple(5.0);
                fma(9.0);
            } else {
                simple(12.0);
                fma(28.0);
            }
            break;
        }
        case ArithmeticOp::MATRIX_INVERSE:
            compound(std::max(1.0, lanes));
            break;
        case ArithmeticOp::MATRIX_TRANSPOSE:
            emit(kClassShuffle, std::max(1.0, lanes));
            break;
        case ArithmeticOp::SHUFFLE:
        case ArithmeticOp::INSERT:
        case ArithmeticOp::EXTRACT:
        case ArithmeticOp::AGGREGATE:
            emit(kClassShuffle, 1.0);
            break;
    }
}

template<typename Emit>
static void classify_cast(const CastInst *inst, Emit &&emit) noexcept {
    if (inst->op() == CastOp::BITWISE_CAST) {
        emit(kClassBitcast, 1.0);
        return;
    }
    auto target_scalar = scalar_type(inst->type());
    auto lanes = std::max(type_lanes(inst->value()->type()), type_lanes(inst->type()));
    if (target_scalar != nullptr && (target_scalar->is_float16() || target_scalar->is_bfloat16())) {
        emit(kClassConvFp16, lanes);
    } else if (target_scalar != nullptr && target_scalar->is_float64()) {
        emit(kClassConvFp64, lanes);
    } else if (target_scalar != nullptr && target_scalar->is_int64()) {
        emit(kClassConvInt64, lanes);
    } else if (target_scalar != nullptr && target_scalar->is_uint64()) {
        emit(kClassConvInt64, lanes);
    } else if (target_scalar != nullptr && target_scalar->is_float32()) {
        emit(kClassConvFp32, lanes);
    } else {
        emit(kClassConvInt32, lanes);
    }
}

static void collect_successors(BasicBlock *block, luisa::vector<BasicBlock *> &out) noexcept {
    out.clear();
    if (block == nullptr || !block->is_terminated()) { return; }
    auto *term = block->terminator();
    auto add = [&](BasicBlock *b) noexcept {
        if (b != nullptr) {
            for (auto *x : out) {
                if (x == b) { return; }
            }
            out.emplace_back(b);
        }
    };
    switch (term->derived_instruction_tag()) {
        case DerivedInstructionTag::IF:
        case DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *cb = static_cast<ConditionalBranchTerminatorInstruction *>(term);
            add(cb->true_block());
            add(cb->false_block());
            break;
        }
        case DerivedInstructionTag::BRANCH:
        case DerivedInstructionTag::BREAK:
        case DerivedInstructionTag::CONTINUE: {
            auto *br = static_cast<BranchTerminatorInstruction *>(term);
            add(br->target_block());
            break;
        }
        case DerivedInstructionTag::SWITCH:
        case DerivedInstructionTag::INDEXED_BRANCH: {
            auto *ib = static_cast<IndexedBranchTerminatorInstruction *>(term);
            add(ib->default_block());
            for (auto i = 0u; i < ib->case_count(); ++i) { add(ib->case_block(i)); }
            break;
        }
        case DerivedInstructionTag::LOOP: {
            auto *loop = static_cast<LoopInst *>(term);
            add(loop->prepare_block());
            break;
        }
        case DerivedInstructionTag::SIMPLE_LOOP: {
            auto *loop = static_cast<SimpleLoopInst *>(term);
            add(loop->body_block());
            break;
        }
        case DerivedInstructionTag::RETURN:
        case DerivedInstructionTag::UNREACHABLE:
        case DerivedInstructionTag::RASTER_DISCARD:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_TERMINATE:
            break;
        default:
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept { add(succ); });
            break;
    }
}

static void collect_edges(BasicBlock *block, const UniformityAnalysis &uniformity,
                          const XirCostOptions &options, bool is_loop_header,
                          luisa::vector<std::pair<BasicBlock *, double>> &out) noexcept {
    out.clear();
    if (block == nullptr || !block->is_terminated()) { return; }
    auto *term = block->terminator();
    auto add = [&](BasicBlock *b, double factor) noexcept {
        if (b != nullptr) { out.emplace_back(b, factor); }
    };
    switch (term->derived_instruction_tag()) {
        case DerivedInstructionTag::IF:
        case DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *cb = static_cast<ConditionalBranchTerminatorInstruction *>(term);
            auto cond = cb->condition();
            bool uniform = cond == nullptr || uniformity.is_uniform(cond);
            // Loop headers are counted through their loop trip weight; their
            // conditional edges must not discount the loop entry/exit arms.
            double factor = is_loop_header ? 1.0 :
                            (uniform ? options.uniform_branch_arm_factor
                                     : options.divergent_branch_arm_factor);
            add(cb->true_block(), factor);
            add(cb->false_block(), factor);
            break;
        }
        case DerivedInstructionTag::BRANCH:
        case DerivedInstructionTag::BREAK:
        case DerivedInstructionTag::CONTINUE: {
            auto *br = static_cast<BranchTerminatorInstruction *>(term);
            add(br->target_block(), 1.0);
            break;
        }
        case DerivedInstructionTag::SWITCH:
        case DerivedInstructionTag::INDEXED_BRANCH: {
            auto *ib = static_cast<IndexedBranchTerminatorInstruction *>(term);
            auto *val = static_cast<IndexedBranchTerminatorInstruction *>(term)->value();
            bool uniform = val == nullptr || uniformity.is_uniform(val);
            auto count = 1u + ib->case_count();
            double factor = is_loop_header ? 1.0 :
                            (uniform ? 1.0 / static_cast<double>(count)
                                     : options.divergent_branch_arm_factor);
            add(ib->default_block(), factor);
            for (auto i = 0u; i < ib->case_count(); ++i) { add(ib->case_block(i), factor); }
            break;
        }
        case DerivedInstructionTag::LOOP: {
            auto *loop = static_cast<LoopInst *>(term);
            add(loop->prepare_block(), 1.0);
            break;
        }
        case DerivedInstructionTag::SIMPLE_LOOP: {
            auto *loop = static_cast<SimpleLoopInst *>(term);
            add(loop->body_block(), 1.0);
            break;
        }
        case DerivedInstructionTag::RETURN:
        case DerivedInstructionTag::UNREACHABLE:
        case DerivedInstructionTag::RASTER_DISCARD:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_TERMINATE:
            break;
        default:
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept { add(succ, 1.0); });
            break;
    }
}

static bool decode_constant_int(const Value *value, int64_t &out) noexcept {
    if (value == nullptr) { return false; }
    while (auto *cast = value->isa<CastInst>() ? static_cast<const CastInst *>(value) : nullptr) {
        if (cast->op() != CastOp::STATIC_CAST) { return false; }
        value = cast->value();
        if (value == nullptr) { return false; }
    }
    if (!value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = value->type();
    if (type == nullptr) { return false; }
    switch (type->tag()) {
        case Type::Tag::BOOL: out = constant->as<uint8_t>() != 0u ? 1 : 0; return true;
        case Type::Tag::INT8: out = constant->as<int8_t>(); return true;
        case Type::Tag::UINT8: out = constant->as<uint8_t>(); return true;
        case Type::Tag::INT16: out = constant->as<int16_t>(); return true;
        case Type::Tag::UINT16: out = constant->as<uint16_t>(); return true;
        case Type::Tag::INT32: out = constant->as<int32_t>(); return true;
        case Type::Tag::UINT32: out = constant->as<uint32_t>(); return true;
        case Type::Tag::INT64: out = constant->as<int64_t>(); return true;
        case Type::Tag::UINT64: out = static_cast<int64_t>(constant->as<uint64_t>()); return true;
        default: return false;
    }
}

static const Value *strip_casts_const(const Value *v) noexcept {
    while (v != nullptr && v->isa<CastInst>()) {
        auto *c = static_cast<const CastInst *>(v);
        if (c->op() != CastOp::STATIC_CAST) { break; }
        v = c->value();
    }
    return v;
}

static Value *strip_casts(Value *v) noexcept {
    while (v != nullptr && v->isa<CastInst>()) {
        auto *c = static_cast<CastInst *>(v);
        if (c->op() != CastOp::STATIC_CAST) { break; }
        v = c->value();
    }
    return v;
}

static AllocaInst *load_alloca(Value *v) noexcept {
    v = strip_casts(v);
    if (v == nullptr || !v->isa<LoadInst>()) { return nullptr; }
    auto *load = static_cast<LoadInst *>(v);
    auto *ptr = load->variable();
    while (ptr != nullptr && ptr->isa<GEPInst>()) {
        ptr = static_cast<GEPInst *>(ptr)->base();
    }
    if (ptr != nullptr && ptr->isa<AllocaInst>()) {
        auto *alloca = static_cast<AllocaInst *>(ptr);
        if (alloca->is_local()) { return alloca; }
    }
    return nullptr;
}

  static bool resolve_loop_constant(
      Value *value, luisa::span<BasicBlock *const> rpo_blocks,
      const luisa::unordered_set<const BasicBlock *> &region,
      int64_t &out) noexcept {
      if (decode_constant_int(value, out)) { return true; }
      value = strip_casts(value);
      if (value == nullptr || !value->isa<LoadInst>()) { return false; }
      auto *load = static_cast<LoadInst *>(value);
      Value *ptr = load->variable();
      while (ptr != nullptr && ptr->isa<GEPInst>()) {
          ptr = static_cast<GEPInst *>(ptr)->base();
      }
      if (ptr == nullptr) { return false; }
      for (auto *block : rpo_blocks) {
          if (block == nullptr || region.contains(block)) { continue; }
          for (auto *inst : block->instructions()) {
              if (!inst->isa<StoreInst>()) { continue; }
              auto *store = static_cast<StoreInst *>(inst);
              Value *var = store->variable();
              while (var != nullptr && var->isa<GEPInst>()) {
                  var = static_cast<GEPInst *>(var)->base();
              }
              if (var != ptr) { continue; }
              int64_t v = 0;
              if (decode_constant_int(store->value(), v)) {
                  out = v;
                  return true;
              }
          }
      }
      return false;
  }
  static bool analyze_structured_loop_trip(LoopInst *loop, FunctionDefinition *def,
                                         luisa::span<BasicBlock *const> rpo_blocks,
                                         const luisa::unordered_set<const BasicBlock *> &region,
                                         uint64_t &trip_out, bool &known_out) noexcept {
    known_out = false;
    trip_out = 0u;
    (void)def;
    if (loop == nullptr || loop->prepare_block() == nullptr ||
        loop->body_block() == nullptr || loop->update_block() == nullptr) {
        return false;
    }
    auto *prep = loop->prepare_block();
    auto *body = loop->body_block();
    if (!prep->is_terminated() || !body->is_terminated()) { return false; }
    auto *term = prep->terminator();
    Value *cond = nullptr;
    bool body_condition = false;
    bool continue_on_true = true;
    auto arm_status = [&](BasicBlock *arm) noexcept -> int {
        // 1 = continue arm, 0 = break/exit arm, -1 = unknown
        if (arm == nullptr) { return -1; }
        if (arm == loop->update_block()) { return 1; }
        if (arm == loop->merge_block()) { return 0; }
        if (!arm->is_terminated()) { return -1; }
        auto *at = arm->terminator();
        if (at->isa<ContinueInst>()) { return 1; }
        if (at->isa<BreakInst>()) { return 0; }
        if (at->isa<BranchInst>()) {
            auto *br = static_cast<BranchInst *>(at);
            if (br->target_block() == loop->update_block()) { return 1; }
            if (br->target_block() == loop->merge_block()) { return 0; }
        }
        return -1;
    };
    if (term->isa<ConditionalBranchInst>()) {
        auto *cb = static_cast<ConditionalBranchInst *>(term);
        cond = cb->condition();
        if (cb->true_block() == body) {
            continue_on_true = true;
        } else if (cb->false_block() == body) {
            continue_on_true = false;
        } else {
            return false;
        }
    } else if (term->isa<BranchInst>() &&
               static_cast<BranchInst *>(term)->target_block() == body) {
        // Rotated / canonicalized structured loop: the loop condition lives in
        // the body block terminator and guards continue (update) vs break.
        body_condition = true;
        auto *bt = body->terminator();
        if (bt->isa<IfInst>() || bt->isa<ConditionalBranchInst>()) {
            auto *cbi = static_cast<ConditionalBranchTerminatorInstruction *>(bt);
            cond = cbi->condition();
            int ts = arm_status(cbi->true_block());
            int fs = arm_status(cbi->false_block());
            if (ts == 1 && fs == 0) {
                continue_on_true = true;
            } else if (ts == 0 && fs == 1) {
                continue_on_true = false;
            } else {
                return false;
            }
        } else {
            return false;
        }
    } else {
        return false;
    }
    if (cond == nullptr) { return false; }
    Value *cond_value = strip_casts(cond);
    if (cond_value == nullptr || !cond_value->isa<ArithmeticInst>()) { return false; }
    auto *cmp = static_cast<ArithmeticInst *>(cond_value);
    auto cmp_op = cmp->op();
    if (cmp_op != ArithmeticOp::BINARY_LESS && cmp_op != ArithmeticOp::BINARY_GREATER &&
        cmp_op != ArithmeticOp::BINARY_LESS_EQUAL && cmp_op != ArithmeticOp::BINARY_GREATER_EQUAL &&
        cmp_op != ArithmeticOp::BINARY_EQUAL && cmp_op != ArithmeticOp::BINARY_NOT_EQUAL) {
        return false;
    }
    if (cmp->operand_count() < 2u) { return false; }
    Value *lhs = strip_casts(cmp->operand(0u));
    Value *rhs = strip_casts(cmp->operand(1u));
    AllocaInst *iv_alloca = nullptr;
    PhiInst *iv_phi = nullptr;
    auto match_operand = [&](Value *v, int64_t &next_step, bool &is_next) noexcept -> bool {
        is_next = false;
        next_step = 0;
        Value *x = strip_casts(v);
        if (x == nullptr) { return false; }
        auto is_induction = [&](Value *y) noexcept -> bool {
            if (y == nullptr) { return false; }
            if (auto *a = load_alloca(y)) {
                if (iv_phi != nullptr) { return false; }
                if (iv_alloca != nullptr && iv_alloca != a) { return false; }
                iv_alloca = a;
                return true;
            }
            if (y->isa<PhiInst>()) {
                auto *p = static_cast<PhiInst *>(y);
                if (p->parent_block() != prep) { return false; }
                if (iv_alloca != nullptr) { return false; }
                if (iv_phi != nullptr && iv_phi != p) { return false; }
                iv_phi = p;
                return true;
            }
            return false;
        };
        if (is_induction(x)) { return true; }
        if (x->isa<ArithmeticInst>()) {
            auto *add = static_cast<ArithmeticInst *>(x);
            if (add->op() == ArithmeticOp::BINARY_ADD && add->operand_count() >= 2u) {
                Value *a = strip_casts(add->operand(0u));
                Value *b = strip_casts(add->operand(1u));
                int64_t st = 0;
                if (is_induction(a) && decode_constant_int(b, st)) {
                    is_next = true;
                    next_step = st;
                    return true;
                }
                if (is_induction(b) && decode_constant_int(a, st)) {
                    is_next = true;
                    next_step = st;
                    return true;
                }
            }
        }
        return false;
    };
    bool lhs_is_induction = true;
    bool compare_uses_next = false;
    int64_t compare_next_step = 0;
    Value *bound_value = nullptr;
    if (match_operand(lhs, compare_next_step, compare_uses_next)) {
        lhs_is_induction = true;
        bound_value = rhs;
    } else {
        if (iv_alloca != nullptr || iv_phi != nullptr) {
            // partial match on lhs leaves state; reset and try rhs
            iv_alloca = nullptr;
            iv_phi = nullptr;
        }
        if (match_operand(rhs, compare_next_step, compare_uses_next)) {
            lhs_is_induction = false;
            bound_value = lhs;
        } else {
            return false;
        }
    }
    if (iv_alloca == nullptr && iv_phi == nullptr) { return false; }
    int64_t bound = 0;
    if (!resolve_loop_constant(bound_value, rpo_blocks, region, bound)) {
        return false;
    }

    // Find the induction update.
    int64_t step = 0;
    bool found_update = false;
    if (iv_alloca != nullptr) {
        auto *update = loop->update_block();
        for (auto *inst : update->instructions()) {
            if (!inst->isa<StoreInst>()) { continue; }
            auto *store = static_cast<StoreInst *>(inst);
            auto *var = strip_casts(store->variable());
            if (var != iv_alloca) { continue; }
            auto *val = strip_casts(store->value());
            if (val == nullptr || !val->isa<ArithmeticInst>()) { continue; }
            auto *add = static_cast<ArithmeticInst *>(val);
            if (add->op() != ArithmeticOp::BINARY_ADD || add->operand_count() < 2u) { continue; }
            Value *a = strip_casts(add->operand(0u));
            Value *b = strip_casts(add->operand(1u));
            if (load_alloca(a) == iv_alloca) {
                if (decode_constant_int(b, step)) { found_update = true; }
            } else if (load_alloca(b) == iv_alloca) {
                if (decode_constant_int(a, step)) { found_update = true; }
            }
            if (found_update) { break; }
        }
    } else {
        // SSA Phi induction variable (structured loop after mem2reg):
        // phi(start_outside, add(phi, step)).
        for (size_t i = 0u; i < iv_phi->incoming_count(); ++i) {
            auto incoming = iv_phi->incoming(i);
            Value *val = strip_casts(incoming.value);
            if (val == nullptr || !val->isa<ArithmeticInst>()) { continue; }
            auto *add = static_cast<ArithmeticInst *>(val);
            if (add->op() != ArithmeticOp::BINARY_ADD || add->operand_count() < 2u) { continue; }
            Value *a = strip_casts(add->operand(0u));
            Value *b = strip_casts(add->operand(1u));
            if (a == iv_phi) {
                if (decode_constant_int(b, step)) { found_update = true; break; }
            } else if (b == iv_phi) {
                if (decode_constant_int(a, step)) { found_update = true; break; }
            }
        }
    }
    if (!found_update && compare_uses_next) {
        step = compare_next_step;
        found_update = step != 0;
    }
    if (!found_update || step == 0) { return false; }

    // Find the initial value outside the loop region.
    int64_t start = 0;
    bool found_start = false;
    if (iv_alloca != nullptr) {
        for (auto *block : rpo_blocks) {
            if (block == nullptr || region.contains(block)) { continue; }
            for (auto *inst : block->instructions()) {
                if (!inst->isa<StoreInst>()) { continue; }
                auto *store = static_cast<StoreInst *>(inst);
                if (strip_casts(store->variable()) != iv_alloca) { continue; }
                int64_t v = 0;
                if (decode_constant_int(store->value(), v)) {
                    start = v;
                    found_start = true;
                }
            }
        }
    } else {
        for (size_t i = 0u; i < iv_phi->incoming_count(); ++i) {
            auto incoming = iv_phi->incoming(i);
            if (incoming.block != nullptr && region.contains(incoming.block)) { continue; }
            int64_t v = 0;
            if (decode_constant_int(incoming.value, v)) {
                start = v;
                found_start = true;
                break;
            }
        }
    }
    if (!found_start) { return false; }

    // Determine effective predicate after operand orientation and branch polarity.
    bool invert = !continue_on_true;
    if (!lhs_is_induction) {
        switch (cmp_op) {
            case ArithmeticOp::BINARY_LESS: cmp_op = ArithmeticOp::BINARY_GREATER; break;
            case ArithmeticOp::BINARY_GREATER: cmp_op = ArithmeticOp::BINARY_LESS; break;
            case ArithmeticOp::BINARY_LESS_EQUAL: cmp_op = ArithmeticOp::BINARY_GREATER_EQUAL; break;
            case ArithmeticOp::BINARY_GREATER_EQUAL: cmp_op = ArithmeticOp::BINARY_LESS_EQUAL; break;
            default: break;
        }
    }
    if (invert) {
        switch (cmp_op) {
            case ArithmeticOp::BINARY_LESS: cmp_op = ArithmeticOp::BINARY_GREATER_EQUAL; break;
            case ArithmeticOp::BINARY_GREATER: cmp_op = ArithmeticOp::BINARY_LESS_EQUAL; break;
            case ArithmeticOp::BINARY_LESS_EQUAL: cmp_op = ArithmeticOp::BINARY_GREATER; break;
            case ArithmeticOp::BINARY_GREATER_EQUAL: cmp_op = ArithmeticOp::BINARY_LESS; break;
            case ArithmeticOp::BINARY_EQUAL: cmp_op = ArithmeticOp::BINARY_NOT_EQUAL; break;
            case ArithmeticOp::BINARY_NOT_EQUAL: cmp_op = ArithmeticOp::BINARY_EQUAL; break;
            default: break;
        }
    }

    auto canonical_count = [&](int64_t seq_start, int64_t b, int64_t st,
                               ArithmeticOp op, int64_t &out) noexcept -> bool {
        out = 0;
        switch (op) {
            case ArithmeticOp::BINARY_LESS:
                if (st > 0) {
                    out = seq_start < b ? (b - seq_start + st - 1) / st : 0;
                    return true;
                }
                return false;
            case ArithmeticOp::BINARY_LESS_EQUAL:
                if (st > 0) {
                    out = seq_start <= b ? (b - seq_start) / st + 1 : 0;
                    return true;
                }
                return false;
            case ArithmeticOp::BINARY_GREATER:
                if (st < 0) {
                    out = seq_start > b ? (seq_start - b + (-st) - 1) / (-st) : 0;
                    return true;
                }
                return false;
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                if (st < 0) {
                    out = seq_start >= b ? (seq_start - b) / (-st) + 1 : 0;
                    return true;
                }
                return false;
            case ArithmeticOp::BINARY_NOT_EQUAL:
                if (st > 0 && b >= seq_start && ((b - seq_start) % st) == 0) {
                    out = (b - seq_start) / st;
                    return true;
                }
                if (st < 0 && b <= seq_start && ((seq_start - b) % (-st)) == 0) {
                    out = (seq_start - b) / (-st);
                    return true;
                }
                return false;
            case ArithmeticOp::BINARY_EQUAL:
                if (seq_start == b) {
                    out = 0;
                    return true;
                }
                return false;
            default:
                return false;
        }
    };
    int64_t count = 0;
    if (body_condition) {
        int64_t check_start = compare_uses_next ? start + step : start;
        int64_t checks = 0;
        if (!canonical_count(check_start, bound, step, cmp_op, checks)) { return false; }
        count = checks + 1;
    } else {
        int64_t check_start = compare_uses_next ? start + step : start;
        if (!canonical_count(check_start, bound, step, cmp_op, count)) { return false; }
    }
    known_out = true;
    trip_out = static_cast<uint64_t>(std::max<int64_t>(0, count));
    return true;
}

static bool match_shift_sign_extend(const ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::BINARY_SHIFT_RIGHT || inst->operand_count() < 2u) { return false; }
    auto *lhs = strip_casts_const(inst->operand(0u));
    if (lhs == nullptr || !lhs->isa<ArithmeticInst>()) { return false; }
    auto *shl = static_cast<const ArithmeticInst *>(lhs);
    if (shl->op() != ArithmeticOp::BINARY_SHIFT_LEFT || shl->operand_count() < 2u) { return false; }
    int64_t sr = 0, sl = 0;
    if (!decode_constant_int(inst->operand(1u), sr) || !decode_constant_int(shl->operand(1u), sl)) { return false; }
    return sr == sl && sr > 0;
}

static bool match_xor_half_minus_half(const ArithmeticInst *inst) noexcept {
    if (inst->op() != ArithmeticOp::BINARY_SUB || inst->operand_count() < 2u) { return false; }
    if (!inst->operand(1u)->isa<Constant>()) { return false; }
    auto *lhs = strip_casts_const(inst->operand(0u));
    if (lhs == nullptr || !lhs->isa<ArithmeticInst>()) { return false; }
    auto *xor_inst = static_cast<const ArithmeticInst *>(lhs);
    if (xor_inst->op() != ArithmeticOp::BINARY_BIT_XOR || xor_inst->operand_count() < 2u) { return false; }
    for (auto i = 0u; i < 2u; ++i) {
        auto *op = strip_casts_const(xor_inst->operand(i));
        if (op != nullptr && op->isa<ArithmeticInst>()) {
            auto *and_inst = static_cast<const ArithmeticInst *>(op);
            if (and_inst->op() == ArithmeticOp::BINARY_BIT_AND) {
                for (auto j = 0u; j < and_inst->operand_count(); ++j) {
                    auto *inner = strip_casts_const(and_inst->operand(j));
                    if (inner != nullptr && inner->isa<ArithmeticInst>() &&
                        static_cast<const ArithmeticInst *>(inner)->op() == ArithmeticOp::BINARY_SHIFT_RIGHT) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

static uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    return h;
}

static uint64_t pure_expr_hash(const Instruction *inst) noexcept {
    uint64_t h = 0u;
    h = mix_u64(h, static_cast<uint64_t>(inst->derived_instruction_tag()));
    h = mix_u64(h, reinterpret_cast<uint64_t>(inst->type()));
    h = mix_u64(h, static_cast<uint64_t>(inst->operand_count()));
    for (auto i = 0u; i < inst->operand_count(); ++i) {
        h = mix_u64(h, reinterpret_cast<uint64_t>(inst->operand(i)));
    }
    if (inst->isa<ArithmeticInst>()) {
        h = mix_u64(h, static_cast<uint64_t>(static_cast<const ArithmeticInst *>(inst)->op()));
    } else if (inst->isa<CastInst>()) {
        h = mix_u64(h, static_cast<uint64_t>(static_cast<const CastInst *>(inst)->op()));
    }
    return h;
}

static bool same_pure_expr(const Instruction *a, const Instruction *b) noexcept {
    if (a == b) { return true; }
    if (a->derived_instruction_tag() != b->derived_instruction_tag()) { return false; }
    if (a->type() != b->type()) { return false; }
    if (a->operand_count() != b->operand_count()) { return false; }
    for (auto i = 0u; i < a->operand_count(); ++i) {
        if (a->operand(i) != b->operand(i)) { return false; }
    }
    if (a->isa<ArithmeticInst>() && b->isa<ArithmeticInst>()) {
        return static_cast<const ArithmeticInst *>(a)->op() ==
               static_cast<const ArithmeticInst *>(b)->op();
    }
    if (a->isa<CastInst>() && b->isa<CastInst>()) {
        return static_cast<const CastInst *>(a)->op() ==
               static_cast<const CastInst *>(b)->op();
    }
    return true;
}

static bool is_tracked_value(const Value *v) noexcept {
    if (v == nullptr || v->type() == nullptr) { return false; }
    auto tag = v->derived_value_tag();
    return tag == DerivedValueTag::INSTRUCTION || tag == DerivedValueTag::ARGUMENT;
}

  static size_t safe_type_size(const Type *type) noexcept {
      if (type == nullptr || type->is_resource() || type->is_custom() ||
          type->is_cooperative_vector_ref() ||
          type->is_cooperative_matrix_ref()) {
          return 0u;
      }
      return type->size();
  }
  static uint32_t value_slots(const Value *v) noexcept {
      if (v == nullptr || v->type() == nullptr) { return 0u; }
      auto size = safe_type_size(v->type());
      auto slots = static_cast<uint32_t>((size + 3u) / 4u);
      return slots == 0u ? 1u : slots;
  }

struct LoopInfo {
    uint32_t id{0u};
    uint32_t depth{0u};
    BasicBlock *header{nullptr};
    luisa::vector<uint32_t> block_indices;
    luisa::unordered_set<const BasicBlock *> block_set;
    uint64_t known_trip{0u};
    bool trip_known{false};
    double weight{1.0};
    uint32_t invariant_ops{0u};
};

static void analyze_function(FunctionDefinition *def,
                             const UniformityAnalysis &uniformity,
                             const XirCostOptions &options,
                             XirModuleCostMetrics &metrics,
                             uint32_t &next_loop_id) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }

    // Build RPO reachable block ordering.
    luisa::vector<BasicBlock *> post_order;
    luisa::unordered_set<BasicBlock *> visited;
    struct Frame {
        BasicBlock *block;
        luisa::vector<BasicBlock *> succ;
        size_t next{0u};
    };
    auto gather_succ = [](BasicBlock *b) noexcept {
        luisa::vector<BasicBlock *> s;
        collect_successors(b, s);
        return s;
    };
    {
        luisa::vector<Frame> stack;
        visited.emplace(def->body_block());
        stack.push_back(Frame{def->body_block(), gather_succ(def->body_block()), 0u});
        while (!stack.empty()) {
            auto &f = stack.back();
            if (f.next < f.succ.size()) {
                auto *to = f.succ[f.next++];
                if (visited.emplace(to).second) {
                    stack.push_back(Frame{to, gather_succ(to), 0u});
                }
            } else {
                post_order.emplace_back(f.block);
                stack.pop_back();
            }
        }
    }
    luisa::vector<BasicBlock *> rpo(post_order.rbegin(), post_order.rend());
    if (rpo.empty()) { return; }
    luisa::unordered_map<const BasicBlock *, uint32_t> block_index;
    block_index.reserve(rpo.size() * 2u + 1u);
    for (auto i = 0u; i < rpo.size(); ++i) { block_index.emplace(rpo[i], i); }

    // Discover loops.
    luisa::vector<LoopInfo> loops;
    bool structured = contains_structured_control_flow(def);
    auto add_loop = [&](BasicBlock *header, const luisa::vector<BasicBlock *> &region_blocks,
                        bool trip_known, uint64_t trip_count) {
        LoopInfo info;
        info.id = next_loop_id++;
        info.header = header;
        info.trip_known = trip_known;
        if (trip_known && trip_count > 0u) {
            info.known_trip = trip_count;
            auto v = static_cast<double>(trip_count);
            info.weight = std::min(v, options.max_loop_trip_count);
            if (info.weight < 1.0) { info.weight = 1.0; }
        } else if (trip_known && trip_count == 0u) {
            info.known_trip = 0u;
            info.weight = 1.0;
        } else {
            info.weight = options.unknown_loop_trip_count;
        }
        for (auto *b : region_blocks) {
            if (b == nullptr) { continue; }
            auto it = block_index.find(b);
            if (it == block_index.end()) { continue; }
            if (info.block_set.emplace(b).second) { info.block_indices.emplace_back(it->second); }
        }
        if (info.block_indices.empty() && header != nullptr) {
            auto it = block_index.find(header);
            if (it != block_index.end()) {
                info.block_set.emplace(header);
                info.block_indices.emplace_back(it->second);
            }
        }
        loops.emplace_back(std::move(info));
    };

    if (!structured) {
        auto dom_tree = compute_dom_tree(def);
        auto natural = discover_natural_loops(def, dom_tree);
        for (auto &nl : natural) {
            auto bounds = analyze_loop_bounds(nl);
            bool known = bounds.trip_count_is_constant;
            uint64_t trip = known ? bounds.constant_trip_count : 0u;
            luisa::vector<BasicBlock *> region;
            region.emplace_back(nl.header);
            for (auto *b : nl.body_blocks) { region.emplace_back(b); }
            add_loop(nl.header, region, known, trip);
        }
    } else {
        // Structured loops: collect LoopInst / SimpleLoopInst regions.
        for (auto *block : rpo) {
            if (!block->is_terminated()) { continue; }
            auto *term = block->terminator();
            if (term->isa<LoopInst>()) {
                auto *loop = static_cast<LoopInst *>(term);
                auto *merge = loop->merge_block();
                luisa::vector<BasicBlock *> region;
                luisa::unordered_set<BasicBlock *> loop_visited;
                luisa::vector<BasicBlock *> work{
                    loop->prepare_block(), loop->body_block(), loop->update_block()};
                while (!work.empty()) {
                    auto *b = work.back();
                    work.pop_back();
                    if (b == nullptr || b == merge || !loop_visited.emplace(b).second) { continue; }
                    region.emplace_back(b);
                    luisa::vector<BasicBlock *> succ;
                    collect_successors(b, succ);
                    for (auto *s : succ) {
                        if (s != nullptr && s != merge && !loop_visited.contains(s)) { work.emplace_back(s); }
                    }
                }
                luisa::unordered_set<const BasicBlock *> region_set;
                for (auto *b : region) { region_set.emplace(b); }
                bool known = false;
                uint64_t trip = 0u;
                analyze_structured_loop_trip(loop, def, rpo, region_set, trip, known);
                auto *header = loop->prepare_block() != nullptr ? loop->prepare_block() : loop->body_block();
                add_loop(header, region, known, trip);
            } else if (term->isa<SimpleLoopInst>()) {
                auto *loop = static_cast<SimpleLoopInst *>(term);
                auto *merge = loop->merge_block();
                luisa::vector<BasicBlock *> region;
                luisa::unordered_set<BasicBlock *> loop_visited;
                luisa::vector<BasicBlock *> work{loop->body_block()};
                while (!work.empty()) {
                    auto *b = work.back();
                    work.pop_back();
                    if (b == nullptr || b == merge || !loop_visited.emplace(b).second) { continue; }
                    region.emplace_back(b);
                    luisa::vector<BasicBlock *> succ;
                    collect_successors(b, succ);
                    for (auto *s : succ) {
                        if (s != nullptr && s != merge && !loop_visited.contains(s)) { work.emplace_back(s); }
                    }
                }
                add_loop(loop->body_block(), region, false, 0u);
            }
        }
    }

    // Loop nesting depth and per-block loop weights.
    luisa::vector<uint32_t> block_loop_depth(rpo.size(), 0u);
    luisa::vector<double> block_loop_weight(rpo.size(), 1.0);
    luisa::vector<int32_t> block_innermost_loop(rpo.size(), -1);
    for (auto &loop : loops) {
        for (auto bi : loop.block_indices) {
            block_loop_depth[bi] += 1u;
            block_loop_weight[bi] *= loop.weight;
        }
    }
    for (auto &loop : loops) {
        uint32_t header_index = 0u;
        if (loop.header != nullptr) {
            auto it = block_index.find(loop.header);
            if (it != block_index.end()) { header_index = it->second; }
        }
        loop.depth = std::max<uint32_t>(1u, block_loop_depth[header_index]);
    }
    for (auto li = 0u; li < loops.size(); ++li) {
        for (auto bi : loops[li].block_indices) {
            auto current = block_innermost_loop[bi];
            if (current < 0 || loops[li].depth >= loops[current].depth) {
                block_innermost_loop[bi] = static_cast<int32_t>(li);
            }
        }
    }

    // Build successor lists in RPO indices for liveness and frequency.
    luisa::vector<luisa::vector<uint32_t>> succs(rpo.size());
    luisa::unordered_set<uint32_t> loop_headers;
    for (const auto &loop : loops) {
        if (loop.header != nullptr) {
            auto it = block_index.find(loop.header);
            if (it != block_index.end()) { loop_headers.insert(it->second); }
        }
    }
    for (auto bi = 0u; bi < rpo.size(); ++bi) {
        luisa::vector<BasicBlock *> raw;
        collect_successors(rpo[bi], raw);
        for (auto *s : raw) {
            auto it = block_index.find(s);
            if (it != block_index.end()) { succs[bi].emplace_back(it->second); }
        }
    }

    // Block execution frequency: RPO forward propagation across non-back edges.
    luisa::vector<double> freq(rpo.size(), 0.0);
    freq[block_index[def->body_block()]] = 1.0;
    for (auto bi = 0u; bi < rpo.size(); ++bi) {
        auto f = freq[bi];
        if (!(f > 0.0)) { continue; }
        luisa::vector<std::pair<BasicBlock *, double>> edges;
        collect_edges(rpo[bi], uniformity, options, loop_headers.contains(bi), edges);
        for (auto &[target, factor] : edges) {
            auto it = block_index.find(target);
            if (it == block_index.end()) { continue; }
            auto ti = it->second;
            if (ti <= bi) { continue; }// back edge / cycle
            freq[ti] += f * factor;
        }
    }
    luisa::vector<double> block_weight(rpo.size(), 1.0);
    for (auto bi = 0u; bi < rpo.size(); ++bi) {
        auto f = freq[bi];
        // Preserve genuine branch-arm frequencies in (0, 1]. Only blocks with
        // no propagated frequency receive a tiny floor; join blocks whose
        // divergent arms over-count (e.g. 0.75 + 0.75) are capped at 1.0.
        if (!(f > 0.0)) { f = 1.0e-3; }
        if (f > 1.0) { f = 1.0; }
        block_weight[bi] = f * block_loop_weight[bi];
    }

    // Def block map and dense bitset per-block use/def sets for liveness.
    // PHI operands are edge-specific: an incoming value is live only on the
    // edge from its predecessor block, not in the PHI's own block or other
    // predecessors. Attribute PHI uses to the predecessor edge and exclude
    // them from block-local use sets.
    luisa::unordered_map<const Value *, uint32_t> def_block;
    def_block.reserve(rpo.size() * 8u + 16u);
    luisa::unordered_map<const Value *, uint32_t> value_ids;
    value_ids.reserve(rpo.size() * 12u + 16u);
    luisa::vector<uint32_t> id_slots;
    auto intern_value = [&](const Value *v) noexcept -> uint32_t {
        auto [it, inserted] = value_ids.emplace(v, static_cast<uint32_t>(id_slots.size()));
        if (inserted) { id_slots.emplace_back(value_slots(v)); }
        return it->second;
    };
    luisa::vector<luisa::vector<uint32_t>> raw_uses(rpo.size());
    luisa::vector<luisa::vector<uint32_t>> raw_defs(rpo.size());
    luisa::vector<luisa::vector<uint32_t>> raw_phi_uses(rpo.size());
    for (auto bi = 0u; bi < rpo.size(); ++bi) {
        auto *block = rpo[bi];
        luisa::unordered_set<uint32_t> defined_in_block;
        for (auto *inst : block->instructions()) {
            if (inst->isa<PhiInst>()) {
                auto *phi = static_cast<PhiInst *>(inst);
                for (auto i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming = phi->incoming(i);
                    if (!is_tracked_value(incoming.value) || incoming.block == nullptr) { continue; }
                    auto pred_it = block_index.find(incoming.block);
                    if (pred_it != block_index.end()) {
                        raw_phi_uses[pred_it->second].emplace_back(intern_value(incoming.value));
                    }
                }
            } else {
                for (auto i = 0u; i < inst->operand_count(); ++i) {
                    auto *operand = inst->operand(i);
                    if (!is_tracked_value(operand)) { continue; }
                    auto id = intern_value(operand);
                    if (!defined_in_block.contains(id)) {
                        raw_uses[bi].emplace_back(id);
                    }
                }
            }
            if (is_tracked_value(inst)) {
                auto id = intern_value(inst);
                defined_in_block.emplace(id);
                raw_defs[bi].emplace_back(id);
                def_block.emplace(inst, bi);
            }
        }
    }
    const size_t num_vals = id_slots.size();
    const size_t num_words = (num_vals + 63u) / 64u;
    luisa::vector<uint64_t> use_bits(rpo.size() * num_words, 0ull);
    luisa::vector<uint64_t> def_bits(rpo.size() * num_words, 0ull);
    luisa::vector<uint64_t> phi_bits(rpo.size() * num_words, 0ull);
    for (auto bi = 0u; bi < rpo.size(); ++bi) {
        auto base = static_cast<size_t>(bi) * num_words;
        for (auto id : raw_uses[bi]) { use_bits[base + (id >> 6u)] |= (uint64_t{1u} << (id & 63u)); }
        for (auto id : raw_defs[bi]) { def_bits[base + (id >> 6u)] |= (uint64_t{1u} << (id & 63u)); }
        for (auto id : raw_phi_uses[bi]) { phi_bits[base + (id >> 6u)] |= (uint64_t{1u} << (id & 63u)); }
    }
    luisa::vector<uint64_t> live_in(rpo.size() * num_words, 0ull);
    luisa::vector<uint64_t> live_out(rpo.size() * num_words, 0ull);
    if (num_words > 0u) {
        for (;;) {
            bool any_changed = false;
            // Backward dataflow in reverse RPO for fast convergence.
            for (size_t ri = rpo.size(); ri > 0u; --ri) {
                auto bi = static_cast<uint32_t>(ri - 1u);
                auto base = static_cast<size_t>(bi) * num_words;
                for (size_t w = 0u; w < num_words; ++w) {
                    uint64_t out_w = phi_bits[base + w];
                    for (auto s : succs[bi]) {
                        out_w |= live_in[static_cast<size_t>(s) * num_words + w];
                    }
                    uint64_t in_w = use_bits[base + w] | (out_w & ~def_bits[base + w]);
                    if (out_w != live_out[base + w] || in_w != live_in[base + w]) {
                        live_out[base + w] = out_w;
                        live_in[base + w] = in_w;
                        any_changed = true;
                    }
                }
            }
            if (!any_changed) { break; }
        }
    }
    luisa::vector<uint32_t> block_peak(rpo.size(), 0u);
    luisa::vector<double> block_alu_cycles(rpo.size(), 0.0);
    luisa::vector<std::array<double, kXirOpClassCount>> block_op_static(rpo.size());
    for (auto &hist : block_op_static) { hist.fill(0.0); }
    luisa::vector<uint32_t> block_invariant_count(rpo.size(), 0u);
    luisa::vector<uint32_t> loop_phi_max(loops.size(), 0u);
    for (auto li = 0u; li < loops.size(); ++li) {
        if (loops[li].header == nullptr) { continue; }
        auto it = block_index.find(loops[li].header);
        if (it == block_index.end()) { continue; }
        uint32_t phi_slots = 0u;
        for (auto *inst : rpo[it->second]->instructions()) {
            if (inst->isa<PhiInst>()) { phi_slots += value_slots(inst); }
        }
        loop_phi_max[li] = phi_slots;
        metrics.max_loop_carried_phis_32b = std::max(metrics.max_loop_carried_phis_32b, phi_slots);
    }

    // Intra-block liveness peaks. PHI definitions begin at block entry and
    // PHI incoming operands live on predecessor edges, so only erase PHI defs
    // here without re-adding their operands.
    luisa::vector<uint64_t> live_bits(num_words, 0ull);
    luisa::vector<Instruction *> block_insts;
    for (auto bi = 0u; bi < rpo.size(); ++bi) {
        auto *block = rpo[bi];
        auto base = static_cast<size_t>(bi) * num_words;
        uint32_t current_slots = 0u;
        for (size_t w = 0u; w < num_words; ++w) {
            uint64_t bits = live_out[base + w];
            live_bits[w] = bits;
            while (bits != 0ull) {
                auto bit = static_cast<uint32_t>(std::countr_zero(bits));
                current_slots += id_slots[static_cast<size_t>(w) * 64u + bit];
                bits &= bits - 1ull;
            }
        }
        auto peak = current_slots;
        block_insts.clear();
        for (auto *inst : block->instructions()) { block_insts.emplace_back(inst); }
        for (size_t idx = block_insts.size(); idx > 0u; --idx) {
            auto *inst = block_insts[idx - 1u];
            if (is_tracked_value(inst)) {
                auto it = value_ids.find(inst);
                if (it != value_ids.end()) {
                    auto id = it->second;
                    auto &word = live_bits[id >> 6u];
                    auto mask = uint64_t{1u} << (id & 63u);
                    if ((word & mask) != 0ull) {
                        word &= ~mask;
                        current_slots -= id_slots[id];
                    }
                }
            }
            if (!inst->isa<PhiInst>()) {
                for (auto i = 0u; i < inst->operand_count(); ++i) {
                    auto *op = inst->operand(i);
                    if (!is_tracked_value(op)) { continue; }
                    auto it = value_ids.find(op);
                    if (it != value_ids.end()) {
                        auto id = it->second;
                        auto &word = live_bits[id >> 6u];
                        auto mask = uint64_t{1u} << (id & 63u);
                        if ((word & mask) == 0ull) {
                            word |= mask;
                            current_slots += id_slots[id];
                        }
                    }
                }
            }
            peak = std::max(peak, current_slots);
        }
        block_peak[bi] = peak;
        metrics.peak_live_regs_32b = std::max(metrics.peak_live_regs_32b, peak);
        if (block_loop_depth[bi] > 0u) {
            metrics.peak_loop_live_regs_32b = std::max(metrics.peak_loop_live_regs_32b, peak);
        }
    }

    // Main instruction scan.
    luisa::unordered_set<const Value *> dynamic_local_bases;
    luisa::vector<AllocaInst *> small_local_allocas;
    luisa::unordered_map<const Value *, double> chain_costs;
    auto is_in_loop = [&](uint32_t bi, int32_t loop_index) noexcept {
        if (loop_index < 0) { return block_loop_depth[bi] > 0u; }
        return loops[loop_index].block_set.contains(rpo[bi]);
    };
    for (auto bi = 0u; bi < rpo.size(); ++bi) {
        auto *block = rpo[bi];
        metrics.total_basic_blocks += 1u;
        double weight = block_weight[bi];
        auto is_uniform_value = [&](const Value *v) noexcept {
            return v == nullptr || uniformity.is_uniform(v);
        };
        luisa::unordered_map<uint64_t, luisa::vector<const Instruction *>> seen_pure;
        for (auto *inst : block->instructions()) {
            metrics.total_instructions += 1u;

            // ALU classification & latency-weighted DAG critical path.
            double inst_weighted_cost = 0.0;
            bool is_bitcast = false;
            if (inst->isa<ArithmeticInst>()) {
                auto *arith = static_cast<ArithmeticInst *>(inst);
                classify_arithmetic(arith, options.enable_fast_math, [&](uint8_t cls, double lanes) noexcept {
                    if (!(lanes > 0.0)) { return; }
                    bool uniform = is_uniform_value(inst);
                    metrics.op_static[cls] += lanes;
                    metrics.op_dynamic[cls] += lanes * weight;
                    if (uniform) { metrics.op_uniform[cls] += lanes * weight; }
                    else { metrics.op_divergent[cls] += lanes * weight; }
                    double c = baseline_weight(cls) * lanes;
                    block_alu_cycles[bi] += c;
                    block_op_static[bi][cls] += lanes;
                    inst_weighted_cost += c;
                });
            } else if (inst->isa<CastInst>()) {
                auto *cast = static_cast<CastInst *>(inst);
                classify_cast(cast, [&](uint8_t cls, double lanes) noexcept {
                    if (cls == kClassBitcast) {
                        is_bitcast = true;
                        return;
                    }
                    if (!(lanes > 0.0)) { return; }
                    bool uniform = is_uniform_value(inst);
                    metrics.op_static[cls] += lanes;
                    metrics.op_dynamic[cls] += lanes * weight;
                    if (uniform) { metrics.op_uniform[cls] += lanes * weight; }
                    else { metrics.op_divergent[cls] += lanes * weight; }
                    double c = baseline_weight(cls) * lanes;
                    block_alu_cycles[bi] += c;
                    block_op_static[bi][cls] += lanes;
                    inst_weighted_cost += c;
                });
            }
            if (inst_weighted_cost > 0.0 || is_bitcast) {
                double dep = 0.0;
                for (auto i = 0u; i < inst->operand_count(); ++i) {
                    auto *op = inst->operand(i);
                    auto it = chain_costs.find(op);
                    if (it != chain_costs.end()) { dep = std::max(dep, it->second); }
                }
                double at = dep + inst_weighted_cost;
                if (at > 0.0) {
                    chain_costs[inst] = at;
                    metrics.critical_path_static_ops = std::max(metrics.critical_path_static_ops, at);
                }
            }

            // Memory & control classification (static counts + loop/branch-weighted dynamic counts/bytes).
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::LOAD: {
                    auto *load = static_cast<LoadInst *>(inst);
                    auto info = get_memory_info(inst);
                    auto size = safe_type_size(load->type());
                    if (info.scope == MemoryScope::SHARED) {
                        metrics.shared_loads += 1u;
                        metrics.dynamic_shared_loads += weight;
                        metrics.shared_load_bytes += size;
                        metrics.dynamic_shared_load_bytes += weight * static_cast<double>(size);
                    } else if (info.scope == MemoryScope::GLOBAL) {
                        metrics.global_loads += 1u;
                        metrics.dynamic_global_loads += weight;
                        metrics.global_load_bytes += size;
                        metrics.dynamic_global_load_bytes += weight * static_cast<double>(size);
                    } else {
                        metrics.local_alloca_loads += 1u;
                        metrics.dynamic_local_alloca_loads += weight;
                        metrics.local_alloca_load_bytes += size;
                        metrics.dynamic_local_alloca_load_bytes += weight * static_cast<double>(size);
                    }
                    if (size >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                    break;
                }
                case DerivedInstructionTag::STORE: {
                    auto *store = static_cast<StoreInst *>(inst);
                    auto info = get_memory_info(inst);
                    auto size = store->value() != nullptr ?
                                    safe_type_size(store->value()->type()) :
                                    0u;
                    if (info.scope == MemoryScope::SHARED) {
                        metrics.shared_stores += 1u;
                        metrics.dynamic_shared_stores += weight;
                        metrics.shared_store_bytes += size;
                        metrics.dynamic_shared_store_bytes += weight * static_cast<double>(size);
                    } else if (info.scope == MemoryScope::GLOBAL) {
                        metrics.global_stores += 1u;
                        metrics.dynamic_global_stores += weight;
                        metrics.global_store_bytes += size;
                        metrics.dynamic_global_store_bytes += weight * static_cast<double>(size);
                    } else {
                        metrics.local_alloca_stores += 1u;
                        metrics.dynamic_local_alloca_stores += weight;
                        metrics.local_alloca_store_bytes += size;
                        metrics.dynamic_local_alloca_store_bytes += weight * static_cast<double>(size);
                    }
                    if (size >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                    break;
                }
                case DerivedInstructionTag::ALLOCA: {
                    auto *alloca = static_cast<AllocaInst *>(inst);
                    if (alloca->is_local() && alloca->type() != nullptr) {
                        auto size = safe_type_size(alloca->type());
                        metrics.local_alloca_bytes += size;
                        if (size <= 16u) { small_local_allocas.emplace_back(alloca); }
                    }
                    break;
                }
                case DerivedInstructionTag::GEP: {
                    auto *gep = static_cast<GEPInst *>(inst);
                    auto *base = trace_pointer_base_value(gep->base());
                    if (base != nullptr && base->isa<AllocaInst>() &&
                        static_cast<AllocaInst *>(base)->is_local()) {
                        bool dynamic = false;
                        for (auto i = 0u; i < gep->index_count(); ++i) {
                            if (!gep->index(i)->isa<Constant>()) {
                                dynamic = true;
                                break;
                            }
                        }
                        if (dynamic) {
                            metrics.dynamic_local_array_accesses += 1u;
                            dynamic_local_bases.emplace(base);
                        }
                    }
                    break;
                }
                case DerivedInstructionTag::RESOURCE_READ: {
                    auto *read = static_cast<ResourceReadInst *>(inst);
                    bool texture = false;
                    switch (read->op()) {
                        case ResourceReadOp::TEXTURE2D_READ:
                        case ResourceReadOp::TEXTURE3D_READ:
                        case ResourceReadOp::BINDLESS_TEXTURE2D_READ:
                        case ResourceReadOp::BINDLESS_TEXTURE3D_READ:
                        case ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
                        case ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL:
                            texture = true;
                            break;
                        default: break;
                    }
                    auto bytes = safe_type_size(read->type());
                    if (texture) {
                        metrics.texture_ops += 1u;
                        metrics.dynamic_texture_ops += weight;
                    } else {
                        metrics.global_loads += 1u;
                        metrics.dynamic_global_loads += weight;
                        metrics.global_load_bytes += bytes;
                        metrics.dynamic_global_load_bytes += weight * static_cast<double>(bytes);
                    }
                    if (bytes >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                    break;
                }
                case DerivedInstructionTag::RESOURCE_WRITE: {
                    auto *write = static_cast<ResourceWriteInst *>(inst);
                    bool texture = false;
                    bool ray = false;
                    switch (write->op()) {
                        case ResourceWriteOp::TEXTURE2D_WRITE:
                        case ResourceWriteOp::TEXTURE3D_WRITE:
                            texture = true;
                            break;
                        case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
                        case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
                        case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
                        case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID:
                        case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX:
                        case ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT:
                            ray = true;
                            break;
                        default: break;
                    }
                    size_t last_bytes = 0u;
                    if (write->operand_count() > 0u) {
                        auto *last = write->operand(write->operand_count() - 1u);
                        if (last != nullptr) { last_bytes = safe_type_size(last->type()); }
                    }
                    if (texture) {
                        metrics.texture_ops += 1u;
                        metrics.dynamic_texture_ops += weight;
                    } else if (ray) {
                        metrics.ray_query_ops += 1u;
                        metrics.dynamic_ray_query_ops += weight;
                    } else {
                        metrics.global_stores += 1u;
                        metrics.dynamic_global_stores += weight;
                        metrics.global_store_bytes += last_bytes;
                        metrics.dynamic_global_store_bytes += weight * static_cast<double>(last_bytes);
                    }
                    if (last_bytes >= 16u) { metrics.aligned_16_mem_ops += 1u; }
                    break;
                }
                case DerivedInstructionTag::RESOURCE_QUERY: {
                    auto *query = static_cast<ResourceQueryInst *>(inst);
                    switch (query->op()) {
                        case ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM:
                        case ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
                        case ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK:
                        case ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
                        case ResourceQueryOp::RAY_TRACING_TRACE_ANY:
                        case ResourceQueryOp::RAY_TRACING_QUERY_ALL:
                        case ResourceQueryOp::RAY_TRACING_QUERY_ANY:
                        case ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX:
                        case ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_SRT:
                        case ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR:
                        case ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
                        case ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
                        case ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
                        case ResourceQueryOp::ACCEL_SIZE:
                            metrics.ray_query_ops += 1u;
                            metrics.dynamic_ray_query_ops += weight;
                            break;
                        case ResourceQueryOp::TEXTURE2D_SIZE:
                        case ResourceQueryOp::TEXTURE3D_SIZE:
                        case ResourceQueryOp::TEXTURE2D_SAMPLE:
                        case ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL:
                        case ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD:
                        case ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
                        case ResourceQueryOp::TEXTURE3D_SAMPLE:
                        case ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL:
                        case ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD:
                        case ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
                        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
                        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
                            metrics.texture_ops += 1u;
                            metrics.dynamic_texture_ops += weight;
                            break;
                        default:
                            metrics.global_loads += 1u;
                            metrics.dynamic_global_loads += weight;
                            break;
                    }
                    break;
                }
                case DerivedInstructionTag::ATOMIC:
                    metrics.atomic_ops += 1u;
                    metrics.dynamic_atomic_ops += weight;
                    break;
                case DerivedInstructionTag::THREAD_GROUP: {
                    auto *tg = static_cast<ThreadGroupInst *>(inst);
                    auto op = tg->op();
                    if (op == ThreadGroupOp::SYNCHRONIZE_BLOCK ||
                        op == ThreadGroupOp::SYNCHRONIZE_SUBGROUP ||
                        op == ThreadGroupOp::SPLIT_BARRIER_ARRIVE ||
                        op == ThreadGroupOp::SPLIT_BARRIER_WAIT) {
                        metrics.barriers += 1u;
                        metrics.dynamic_barriers += weight;
                    } else if (is_subgroup_op(op)) {
                        metrics.wave_ops += 1u;
                        metrics.dynamic_wave_ops += weight;
                    }
                    break;
                }
                case DerivedInstructionTag::CALL:
                    metrics.non_inlined_calls += 1u;
                    break;
                case DerivedInstructionTag::CONDITIONAL_BRANCH:
                case DerivedInstructionTag::IF:
                case DerivedInstructionTag::SWITCH:
                case DerivedInstructionTag::INDEXED_BRANCH:
                    metrics.conditional_branches += 1u;
                    metrics.dynamic_conditional_branches += weight;
                    break;
                default:
                    break;
            }

            // Defect signals.
            auto mem_info = get_memory_info(inst);
            bool pure = mem_info.is_pure();
            if (pure && inst->type() != nullptr && inst->use_list().empty()) {
                metrics.dead_pure_instructions += 1u;
            }
            if (inst->isa<ArithmeticInst>()) {
                auto *arith = static_cast<ArithmeticInst *>(inst);
                auto op = arith->op();
                if (op == ArithmeticOp::BINARY_DIV || op == ArithmeticOp::BINARY_MOD) {
                    if (arith->operand_count() >= 2u &&
                        arith->operand(1u) != nullptr && arith->operand(1u)->isa<Constant>()) {
                        if (is_int_scalar(arith->operand(1u)->type())) {
                            metrics.int_div_mod_by_constant += 1u;
                        } else if (options.enable_fast_math && is_float_scalar(arith->operand(1u)->type())) {
                            metrics.fp_div_by_constant += 1u;
                        }
                    }
                }
                if (options.enable_fast_math &&
                    (op == ArithmeticOp::BINARY_ADD || op == ArithmeticOp::BINARY_SUB) &&
                    is_float_scalar(inst->type())) {
                    bool found = false;
                    for (auto i = 0u; i < arith->operand_count(); ++i) {
                        auto *operand = arith->operand(i);
                        if (operand != nullptr && operand->isa<ArithmeticInst>()) {
                            auto *mul_inst = static_cast<ArithmeticInst *>(operand);
                            if (mul_inst->op() == ArithmeticOp::BINARY_MUL &&
                                mul_inst->parent_block() == arith->parent_block() &&
                                has_single_use(mul_inst)) {
                                found = true;
                                break;
                            }
                        }
                    }
                    if (found) { metrics.uncontracted_fma_candidates += 1u; }
                }
                if (match_shift_sign_extend(arith) || match_xor_half_minus_half(arith)) {
                    metrics.unfolded_bitfield_decodes += 1u;
                }
            }
            if (inst->isa<CastInst>()) {
                auto *cast = static_cast<CastInst *>(inst);
                if (cast->value() != nullptr && cast->value()->isa<CastInst>()) {
                    auto *inner = static_cast<CastInst *>(cast->value());
                    if (inner->type() != cast->type() &&
                        inner->value() != nullptr && inner->value()->type() == cast->type()) {
                        metrics.redundant_cast_roundtrips += 1u;
                    }
                }
            }
            if ((inst->isa<ArithmeticInst>() || inst->isa<CastInst>()) && pure) {
                bool all_constant = inst->operand_count() > 0u;
                for (auto i = 0u; i < inst->operand_count(); ++i) {
                    auto *operand = inst->operand(i);
                    if (operand == nullptr || !operand->isa<Constant>()) {
                        all_constant = false;
                        break;
                    }
                }
                if (all_constant) { metrics.constant_foldable_ops += 1u; }
            }
            // Same-block CSE duplicates for pure arithmetic/cast/GEP.
            if (pure && (inst->isa<ArithmeticInst>() || inst->isa<CastInst>() || inst->isa<GEPInst>())) {
                auto h = pure_expr_hash(inst);
                auto &bucket = seen_pure[h];
                bool duplicate = false;
                for (auto *prev : bucket) {
                    if (same_pure_expr(prev, inst)) {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) { metrics.same_block_cse_duplicates += 1u; }
                else { bucket.emplace_back(inst); }
            }
            // Loop-invariant pure operations.
            if (pure && !inst->isa<PhiInst>() && block_loop_depth[bi] > 0u &&
                !inst->isa<GEPInst>()) {
                bool invariant = inst->operand_count() > 0u;
                auto loop_index = block_innermost_loop[bi];
                for (auto i = 0u; i < inst->operand_count(); ++i) {
                    auto *operand = inst->operand(i);
                    if (operand == nullptr) { invariant = false; break; }
                    auto tag = operand->derived_value_tag();
                    if (tag == DerivedValueTag::CONSTANT || tag == DerivedValueTag::ARGUMENT ||
                        tag == DerivedValueTag::SPECIAL_REGISTER) {
                        continue;
                    }
                    if (tag == DerivedValueTag::INSTRUCTION) {
                        auto it = def_block.find(operand);
                        if (it != def_block.end() && is_in_loop(it->second, loop_index)) {
                            invariant = false;
                            break;
                        }
                        continue;
                    }
                    invariant = false;
                    break;
                }
                if (invariant) {
                    metrics.loop_invariant_pure_ops += 1u;
                    block_invariant_count[bi] += 1u;
                    if (loop_index >= 0) { loops[loop_index].invariant_ops += 1u; }
                }
            }
        }
    }

    // Unpromoted scalar allocas: small local allocas without dynamic indexing.
    for (auto *alloca : small_local_allocas) {
        if (!dynamic_local_bases.contains(alloca)) {
            metrics.unpromoted_scalar_allocas += 1u;
        }
    }

    // Hot loop summaries.
    for (const auto &loop : loops) {
        XirLoopCostSummary summary;
        summary.loop_id = loop.id;
        summary.depth = loop.depth;
        summary.static_trip_count = loop.trip_known ? loop.known_trip : 0u;
        summary.assumed_weight = loop.weight;
        double body = 0.0;
        uint32_t peak = 0u;
        uint32_t inv = 0u;
        for (auto bi : loop.block_indices) {
            if (bi >= block_alu_cycles.size()) { continue; }
            body += block_alu_cycles[bi];
            for (uint32_t c = 0u; c < kXirOpClassCount; ++c) {
                summary.body_op_static[c] += block_op_static[bi][c];
            }
            peak = std::max(peak, block_peak[bi]);
            inv += block_invariant_count[bi];
        }
        summary.body_alu_cycles = body;
        summary.peak_live_regs_32b = peak;
        summary.invariant_op_count = inv;
        metrics.hot_loops.emplace_back(summary);
    }
}

}// namespace luisa::compute::xir::cost_detail

namespace luisa::compute::xir {

XirModuleCostMetrics analyze_xir_module_cost(const Module *module,
                                             const XirCostOptions &options) noexcept {
    XirModuleCostMetrics metrics;
    if (module == nullptr) { return metrics; }
    uint32_t next_loop_id = 1u;
    for (auto *function : module->function_list()) {
        auto *def = const_cast<FunctionDefinition *>(function->definition());
        if (def == nullptr || def->body_block() == nullptr) { continue; }
        UniformityAnalysis uniformity;
        uniformity.analyze(static_cast<const Function *>(def));
        cost_detail::analyze_function(def, uniformity, options, metrics, next_loop_id);
    }
    return metrics;
}

}// namespace luisa::compute::xir
