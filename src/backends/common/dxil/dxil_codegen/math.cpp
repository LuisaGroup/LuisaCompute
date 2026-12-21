// Native XIR -> DXIL: floating/integer/bitwise math, rounding, transcendentals,
// special functions, vector geometry/reductions and the mixed/integer dot
// products (M2c, plan 04 §3.1-§3.5 and §4).
//
// Two design rules hold for every op in this translation unit:
//
//  1  *Lane scalarization.* No `dx.op.*` call ever carries a vector operand: the
//     DXIL core opcodes are overloaded on a scalar type (or on a fixed component
//     list, as `dx.op.dot4`), so a vector operation is emitted as one scalar
//     sequence per lane and reassembled afterwards. This is also what makes the
//     `Dot2AddHalf`/`Dot4AddPacked` component ABI expressible.
//  2  *Strict versus fast math.* Every helper that must not be contracted or
//     reassociated is emitted through `strict()`/`mark_precise()`, which attach
//     DXIL `precise` metadata only in a strict (non fast-math) compile. The exact
//     software remainder and the exact `ROUND` sequence are unconditional: they
//     are semantics, not an optimization opportunity.
//
// Nothing here is derived from an HLSL source compiler: the algorithms are the
// IEEE-754 / C library definitions and the proven native SPIR-V backend
// sequences.
//
// Documented DXIL intrinsic facts this file relies on (verified against the
// vendored `hlsl::OP` opcode-property table):
//  * `dx.op.unary(Exp)` is 2^x and `dx.op.unary(Log)` is log2(x).
//  * The `dx.op.unary`/`isSpecialFloat`/`round_*` family is overloaded for
//    binary16 and binary32 only, never binary64.
//  * `dx.op.fma` is binary64-only, `dx.op.fmad` accepts binary16/32/64.
//  * `dx.op.fabs`/`fmin`/`fmax`/`saturate` accept binary16/32/64.
//  * `dx.op.unaryBits`/`firstbit*`/`countbits`/`bfrev` accept 16/32/64-bit
//    integers, but this file works at 32 bits and splits 64-bit operands so no
//    target has to support the wide forms.
//  * `dx.op.dot2AddHalf` takes `(acc: f32, ax, ay, bx, by: f16)` and
//    `dx.op.dot4Add{I8,U8}Packed` take `(acc, a, b)` - the accumulator first.
#include "emit.h"

#include <luisa/ast/type_registry.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

#include <luisa/core/stl/format.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/arithmetic.h>

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

using Value = luisa::dxil::ValueId;
using Builder = luisa::dxil::Builder;
using OpCode = luisa::dxil::DxilOpCode;
using BinaryOp = luisa::dxil::BinaryOp;
using CastOp = luisa::dxil::CastOp;
using CmpPred = luisa::dxil::CmpPred;
using TypeId = luisa::dxil::TypeId;

[[nodiscard]] inline luisa::span<const Value> math_span_of(const Value *data, size_t size) noexcept {
    return luisa::span<const Value>{data, size};
}

// ---------------------------------------------------------------------------
// Scalar shapes
// ---------------------------------------------------------------------------

// One scalar floating-point element type: its register type, the same-width
// integer type used by the bit-level helpers, and (for binary16) the binary32
// working type that makes the exact sequences width-uniform.
struct MathFloatShape {
    const Type *element{nullptr};
    uint32_t bits{0u};
    TypeId value_type{};   // half / float / double
    TypeId bit_type{};     // i16 / i32 / i64
    TypeId bool_type{};    // i1
    TypeId work_type{};    // f32 for binary16, else value_type
    TypeId work_bit_type{};// i32 for binary16, else bit_type

    [[nodiscard]] bool valid() const noexcept { return element != nullptr && bits != 0u; }
    // True when DXIL has a native unary/binary/tertiary overload for the element
    // (`dx.op.unary`/`isSpecialFloat` accept half and float, never double).
    [[nodiscard]] bool has_native_float_op() const noexcept { return bits == 16u || bits == 32u; }
    [[nodiscard]] uint64_t sign_mask() const noexcept {
        return bits == 64u ? 0x8000000000000000ull :
               bits == 32u ? 0x80000000ull :
                             0x8000ull;
    }
    [[nodiscard]] uint64_t magnitude_mask() const noexcept {
        auto sign = sign_mask();
        return ~sign & (bits >= 64u ? ~0ull : ((1ull << bits) - 1ull));
    }
};

[[nodiscard]] MathFloatShape make_math_float_shape(Builder &builder, const Type *element) noexcept {
    MathFloatShape shape{};
    // M4d-2: `Type::is_float()` is true for `bfloat16`, but its DXIL register type is
    // `i16`, so it must never reach a shape that assumes an `f16`/`f32`/`f64`
    // overload. Every caller widens a BF16 operand to binary32 before asking for the
    // shape (see `MathEmitter`).
    if (element == nullptr || !element->is_float() || element->is_bfloat16()) { return shape; }
    shape.element = element;
    shape.bits = element->size() * 8u;
    shape.value_type = builder.make_float_type(shape.bits);
    shape.bit_type = builder.make_int_type(shape.bits);
    shape.bool_type = builder.make_bool_type();
    if (shape.bits == 16u) {
        shape.work_type = builder.make_float_type(32u);
        shape.work_bit_type = builder.make_int_type(32u);
    } else {
        shape.work_type = shape.value_type;
        shape.work_bit_type = shape.bit_type;
    }
    return shape;
}

// One scalar integer element type at its exact declared width.
//
// M4d-1: an 8-bit integer has no `i8` overload for any integer `dx.op` intrinsic
// (`dx.op.{i,u}{min,max}`, `firstbithi/lo`, `countbits` and `bfrev` only declare the
// i16/i32/i64 forms), so an 8-bit request is computed at 32 bits: `bits` stays the
// *declared* width (the rotate/reduction width the operation semantics need) while
// `value_type` is the 32-bit working type. The callers widen their operands through
// `DxilCodegenContext::widen_8bit_to_word` and narrow the result back with
// `narrow_working_to_register`.
struct MathIntShape {
    const Type *element{nullptr};
    uint32_t bits{0u};
    bool is_signed{false};
    bool is_byte{false};
    TypeId value_type{};// i16 / i32 / i64 (i32 for an 8-bit element)
    TypeId i32_type{};
    TypeId i64_type{};
    TypeId bool_type{};

    [[nodiscard]] bool valid() const noexcept { return element != nullptr && bits != 0u; }
    // Width the working type really has: the width every shift/mask constant of this
    // shape must use.
    [[nodiscard]] uint32_t work_bits() const noexcept { return is_byte ? 32u : bits; }
};

[[nodiscard]] MathIntShape make_math_int_shape(Builder &builder, const Type *element) noexcept {
    MathIntShape shape{};
    if (element == nullptr || !(element->is_int() || element->is_uint())) { return shape; }
    shape.element = element;
    shape.bits = dxil_scalar_bit_width(element);
    shape.is_signed = element->is_int();
    shape.is_byte = dxil_is_8bit_integer(element);
    shape.value_type = builder.make_int_type(shape.work_bits());
    shape.i32_type = builder.make_int_type(32u);
    shape.i64_type = builder.make_int_type(64u);
    shape.bool_type = builder.make_bool_type();
    return shape;
}

// ---------------------------------------------------------------------------
// Bit-exact scalar constants
// ---------------------------------------------------------------------------
[[nodiscard]] Value math_float_constant(Builder &builder, uint32_t bits, double value) noexcept {
    switch (bits) {
        case 16u: {
            auto converted = luisa::half{static_cast<float>(value)};
            uint16_t payload = 0u;
            std::memcpy(&payload, &converted, sizeof(payload));
            return builder.make_float16_bits_constant(payload);
        }
        case 32u: return builder.make_float_constant(static_cast<float>(value));
        case 64u: return builder.make_double_constant(value);
        default: return {};
    }
}

// Canonical quiet NaN of one width, emitted from its exact bit payload.
[[nodiscard]] Value math_nan_constant(Builder &builder, uint32_t bits) noexcept {
    switch (bits) {
        case 16u: return builder.make_float16_bits_constant(0x7e00u);
        case 32u: return builder.make_float32_bits_constant(0x7fc00000u);
        case 64u: return builder.make_float64_bits_constant(0x7ff8000000000000ull);
        default: return {};
    }
}

// ---------------------------------------------------------------------------
// Small builder conveniences (every one of them fails closed with an empty
// handle; the caller reports the diagnostic once)
// ---------------------------------------------------------------------------
struct MathEmit {
    Builder &b;
    // Optional owner: when present, `Exp`/`Log` are reported so that the module
    // can drop `fp32-denorm-mode="preserve"` (see `DxilCodegenContext::emit()`).
    DxilCodegenContext *context{nullptr};

    [[nodiscard]] Value unary(OpCode op, TypeId overload, Value x) const noexcept {
        if (context != nullptr) {
            switch (op) {
                case OpCode::Cos:
                case OpCode::Sin:
                case OpCode::Tan:
                case OpCode::Acos:
                case OpCode::Asin:
                case OpCode::Atan:
                case OpCode::Hcos:
                case OpCode::Hsin:
                case OpCode::Htan:
                case OpCode::Exp:
                case OpCode::Log:
                case OpCode::Sqrt:
                case OpCode::Rsqrt:
                    context->mark_uses_exp_or_log();
                    break;
                default: break;
            }
        }
        return b.create_dxil_op(op, overload, math_span_of(&x, 1u));
    }
    [[nodiscard]] Value binary(OpCode op, TypeId overload, Value x, Value y) const noexcept {
        std::array<Value, 2u> args{x, y};
        return b.create_dxil_op(op, overload, math_span_of(args.data(), args.size()));
    }
    [[nodiscard]] Value ternary(OpCode op, TypeId overload, Value x, Value y, Value z) const noexcept {
        std::array<Value, 3u> args{x, y, z};
        return b.create_dxil_op(op, overload, math_span_of(args.data(), args.size()));
    }
    [[nodiscard]] Value bin(BinaryOp op, Value x, Value y) const noexcept {
        return b.create_bin_op(op, x, y);
    }
    [[nodiscard]] Value bitcast(Value x, TypeId type) const noexcept {
        return b.create_cast(CastOp::BitCast, x, type);
    }
    [[nodiscard]] Value cast(CastOp op, Value x, TypeId type) const noexcept {
        return b.create_cast(op, x, type);
    }
    [[nodiscard]] Value cmp(CmpPred pred, Value x, Value y) const noexcept {
        return b.create_cmp(pred, x, y);
    }
    [[nodiscard]] Value select(Value cond, Value when_true, Value when_false) const noexcept {
        return b.create_select(cond, when_true, when_false);
    }
    [[nodiscard]] Value iconst(uint32_t bits, uint64_t value) const noexcept {
        return b.make_int_constant(bits, value);
    }
    [[nodiscard]] Value fconst(uint32_t bits, double value) const noexcept {
        return math_float_constant(b, bits, value);
    }
    [[nodiscard]] Value nan(uint32_t bits) const noexcept { return math_nan_constant(b, bits); }
    [[nodiscard]] Value fabs(uint32_t bits, TypeId overload, Value x) const noexcept {
        return unary(OpCode::FAbs, overload, x);
    }
    [[nodiscard]] Value fneg(Value x) const noexcept {
        return b.create_unary_op(luisa::dxil::UnaryOp::FNeg, x);
    }
};

// `copysign(x, y)` at the exact width: an integer sign-mask merge, so NaN sign
// bits and signed zero survive verbatim for every declared width.
[[nodiscard]] Value math_copy_sign(const MathEmit &e, uint32_t bits, Value x, Value y) noexcept {
    auto sign = bits == 64u ? 0x8000000000000000ull :
                bits == 32u ? 0x80000000ull :
                              0x8000ull;
    auto magnitude = ~sign & (bits >= 64u ? ~0ull : ((1ull << bits) - 1ull));
    auto bit_type = e.b.make_int_type(bits);
    auto result_bits = e.bin(BinaryOp::Or,
                             e.bin(BinaryOp::And, e.bitcast(x, bit_type), e.iconst(bits, magnitude)),
                             e.bin(BinaryOp::And, e.bitcast(y, bit_type), e.iconst(bits, sign)));
    return e.bitcast(result_bits, e.b.make_float_type(bits));
}

// `2^k` from an already biased exponent field, i.e. an exact power of two in the
// normal range of the declared width.
[[nodiscard]] Value math_scaled_power_of_two(const MathEmit &e, uint32_t bits, Value biased_exponent) noexcept {
    auto mantissa_bits = bits == 64u ? 52u : 23u;
    auto bit_type = e.b.make_int_type(bits);
    auto shifted = e.bin(BinaryOp::Shl,
                         e.cast(CastOp::ZExt, biased_exponent, bit_type),
                         e.iconst(bits, mantissa_bits));
    return e.bitcast(shifted, e.b.make_float_type(bits));
}

// ---------------------------------------------------------------------------
// Exact floating-point remainder (C `fmod`) for one binary32/binary64 lane.
//
// `FRem` and every reciprocal-multiply range reduction are unusable here: the
// quotient loses all significance as soon as `|x / y|` leaves the significand
// range, so they are not the C remainder even in fast-math mode. The reduction
// below is the proven SPIR-V sequence generalized to both widths:
//
//   For a finite magnitude, write |v| = sig_v * 2^(scale_v - K) with `sig_v` an
//   exact integer significand, K = 149 (binary32) / 1074 (binary64) and
//   scale_v = max(e_v - 1, 0). If |x| >= |y|, the exact remainder is therefore
//       (sig_x * 2^(scale_x - scale_y) mod sig_y) * 2^(scale_y - K),
//   i.e. a modular exponentiation of one integer significand. The shift is applied
//   in chunks that cannot overflow the working integer, driven by one compact
//   raw-CFG loop per lane (header/body/done) instead of a 32/187-step unroll: one
//   `fmod` call site stays a handful of instructions, which keeps the shader's
//   I-cache footprint bounded when it is inlined into several call sites.
//
//   The residual is re-encoded with integer bit operations only, which keeps
//   subnormal results exact and never rounds.
// ---------------------------------------------------------------------------
struct MathRemainderFormat {
    uint32_t bits{0u};
    uint32_t mantissa_bits{0u};
    uint32_t chunk{0u};
    uint64_t exponent_mask{0u};
    uint64_t fraction_mask{0u};
    uint64_t magnitude_mask{0u};
    uint64_t sign_mask{0u};
    uint64_t hidden_bit{0u};
    uint64_t infinity_bits{0u};
    uint64_t quiet_nan_bits{0u};
};

[[nodiscard]] MathRemainderFormat math_remainder_format(uint32_t bits) noexcept {
    MathRemainderFormat format{};
    format.bits = bits;
    if (bits == 32u) {
        format.mantissa_bits = 23u;
        // A 24-bit significand stays below 2^24, so a chunk of 8 bits keeps
        // `rem << 8` below 2^32; the widest exponent delta is 254.
        format.chunk = 8u;
        format.exponent_mask = 0xffu;
        format.fraction_mask = 0x007fffffu;
        format.magnitude_mask = 0x7fffffffu;
        format.sign_mask = 0x80000000u;
        format.hidden_bit = 0x00800000u;
        format.infinity_bits = 0x7f800000u;
        format.quiet_nan_bits = 0x7fc00000u;
    } else {
        format.mantissa_bits = 52u;
        // A 53-bit significand stays below 2^53, so a chunk of 11 bits keeps
        // `rem << 11` below 2^64; the widest exponent delta is 2046.
        format.chunk = 11u;
        format.exponent_mask = 0x7ffu;
        format.fraction_mask = 0x000fffffffffffffull;
        format.magnitude_mask = 0x7fffffffffffffffull;
        format.sign_mask = 0x8000000000000000ull;
        format.hidden_bit = 0x0010000000000000ull;
        format.infinity_bits = 0x7ff0000000000000ull;
        format.quiet_nan_bits = 0x7ff8000000000000ull;
    }
    return format;
}

// Leading-zero count of one 32-bit lane. DXIL `dx.op.firstbithi` reports the bit
// index counting from the *most significant* bit, i.e. it is already the leading
// zero count of an unsigned value (measured on the D3D12 device: `firstbithi(1)`
// is 31 and `firstbithi(0x80000000)` is 0); a zero lane reports 0xFFFFFFFF.
[[nodiscard]] Value math_leading_zeros32(const MathEmit &e, Value value) noexcept {
    auto i32 = e.b.make_int_type(32u);
    auto counted = e.unary(OpCode::FirstbitHi, i32, value);
    return e.select(e.cmp(CmpPred::ICmpEQ, value, e.iconst(32u, 0u)),
                    e.iconst(32u, 32u), counted);
}

// Index of the highest set bit of one unsigned lane, zero for a zero lane. The
// zero case is materialized explicitly so the `mantissa_bits - msb` shift of the
// re-encoding step can never leave the declared width.
[[nodiscard]] Value math_highest_set_bit(const MathEmit &e, const MathRemainderFormat &format, Value value) noexcept {
    if (format.bits == 32u) {
        auto i32 = e.b.make_int_type(32u);
        auto msb = e.bin(BinaryOp::Sub, e.iconst(32u, 31u), math_leading_zeros32(e, value));
        return e.select(e.cmp(CmpPred::ICmpEQ, value, e.iconst(32u, 0u)),
                        e.iconst(32u, 0u), msb);
    }
    auto i32 = e.b.make_int_type(32u);
    auto high = e.cast(CastOp::Trunc, e.bin(BinaryOp::LShr, value, e.iconst(64u, 32u)), i32);
    auto low = e.cast(CastOp::Trunc, value, i32);
    auto zeros64 = e.select(e.cmp(CmpPred::ICmpEQ, high, e.iconst(32u, 0u)),
                            e.bin(BinaryOp::Add, math_leading_zeros32(e, low),
                                  e.iconst(32u, 32u)),
                            math_leading_zeros32(e, high));
    auto combined = e.bin(BinaryOp::Sub, e.iconst(32u, 63u), zeros64);
    combined = e.select(e.cmp(CmpPred::ICmpEQ, value, e.iconst(64u, 0u)),
                        e.iconst(32u, 0u), combined);
    return e.cast(CastOp::ZExt, combined, e.b.make_int_type(64u));
}

// Exact C `fmod(x, y)` for one binary32 or binary64 lane.
[[nodiscard]] Value math_exact_remainder(const MathEmit &e, const MathRemainderFormat &format,
                                   Value x, Value y) noexcept {
    auto bits = format.bits;
    auto int_type = e.b.make_int_type(bits);
    auto mask = [&](uint64_t v) noexcept { return e.iconst(bits, v); };
    auto zero = mask(0u);
    auto one = mask(1u);
    auto exponent_shift = mask(format.mantissa_bits);

    auto x_bits = e.bitcast(x, int_type);
    auto y_bits = e.bitcast(y, int_type);
    auto x_magnitude = e.bin(BinaryOp::And, x_bits, mask(format.magnitude_mask));
    auto y_magnitude = e.bin(BinaryOp::And, y_bits, mask(format.magnitude_mask));
    auto x_exponent = e.bin(BinaryOp::And,
                            e.bin(BinaryOp::LShr, x_magnitude, exponent_shift),
                            mask(format.exponent_mask));
    auto y_exponent = e.bin(BinaryOp::And,
                            e.bin(BinaryOp::LShr, y_magnitude, exponent_shift),
                            mask(format.exponent_mask));
    auto x_is_normal = e.cmp(CmpPred::ICmpNE, x_exponent, zero);
    auto y_is_normal = e.cmp(CmpPred::ICmpNE, y_exponent, zero);
    auto hidden = mask(format.hidden_bit);
    auto x_significand = e.bin(BinaryOp::Or,
                               e.bin(BinaryOp::And, x_magnitude, mask(format.fraction_mask)),
                               e.select(x_is_normal, hidden, zero));
    auto y_significand = e.bin(BinaryOp::Or,
                               e.bin(BinaryOp::And, y_magnitude, mask(format.fraction_mask)),
                               e.select(y_is_normal, hidden, zero));
    auto x_scale = e.select(x_is_normal, e.bin(BinaryOp::Sub, x_exponent, one), zero);
    auto y_scale = e.select(y_is_normal, e.bin(BinaryOp::Sub, y_exponent, one), zero);
    auto exponent_delta = e.select(e.cmp(CmpPred::ICmpUGE, x_scale, y_scale),
                                   e.bin(BinaryOp::Sub, x_scale, y_scale), zero);
    auto infinity = mask(format.infinity_bits);
    // NaN dividend, NaN/zero/infinite divisor: the C result is a NaN. A finite
    // dividend with an infinite divisor returns the dividend unchanged.
    auto invalid = e.bin(BinaryOp::Or,
                         e.cmp(CmpPred::ICmpUGE, x_magnitude, infinity),
                         e.bin(BinaryOp::Or,
                               e.cmp(CmpPred::ICmpUGT, y_magnitude, infinity),
                               e.cmp(CmpPred::ICmpEQ, y_magnitude, zero)));
    auto compute = e.bin(BinaryOp::And,
                         e.cmp(CmpPred::ICmpULT, y_magnitude, infinity),
                         e.cmp(CmpPred::ICmpUGE, x_magnitude, y_magnitude));
    auto safe_significand = e.select(e.cmp(CmpPred::ICmpEQ, y_significand, zero),
                                     one, y_significand);
    auto remainder = e.bin(BinaryOp::URem, x_significand, safe_significand);
    auto delta = e.select(compute, exponent_delta, zero);
    // Compact chunk-reduction loop (one raw-CFG loop per scalar lane):
    //
    //   pre:    br header
    //   header: rem = phi [remainder, pre], [rem_next, body]
    //           delta = phi [delta, pre], [delta_next, body]
    //           br delta != 0 ? body : done
    //   body:   step = min(delta, chunk)
    //           rem_next = (rem << step) % sig_y
    //           delta_next = delta - step
    //           br header
    //   done:   (the re-encoding below continues here)
    //
    // A zero exponent delta skips the body entirely; every iteration removes up
    // to `chunk` bits and the residual always stays below the divisor
    // significand, so `(rem << step) % sig_y` can never overflow the working
    // integer and the loop terminates after at most 254/8 (binary32) or
    // 2046/11 (binary64) iterations.
    auto function = e.context != nullptr && e.context->current_scope() != nullptr ?
                        e.context->current_scope()->function_id :
                        luisa::dxil::FunctionId{};
    if (!function) { return {}; }
    auto pre_block = e.b.build_point();
    auto fmod_header = e.b.make_block(function, "fmod_header");
    auto fmod_body = e.b.make_block(function, "fmod_body");
    auto fmod_done = e.b.make_block(function, "fmod_done");
    if (!pre_block || !fmod_header || !fmod_body || !fmod_done) { return {}; }
    e.b.create_branch(fmod_header);
    e.b.set_build_point(fmod_header);
    auto rem_phi = e.b.create_phi(int_type, 2u, "fmod_rem");
    auto delta_phi = e.b.create_phi(int_type, 2u, "fmod_delta");
    if (!rem_phi || !delta_phi) { return {}; }
    auto has_more = e.cmp(CmpPred::ICmpNE, delta_phi, zero);
    if (!has_more) { return {}; }
    e.b.create_cond_branch(has_more, fmod_body, fmod_done);
    e.b.set_build_point(fmod_body);
    auto step = e.binary(OpCode::UMin, int_type, delta_phi, mask(format.chunk));
    auto rem_next = e.bin(BinaryOp::URem,
                          e.bin(BinaryOp::Shl, rem_phi, step), safe_significand);
    auto delta_next = e.bin(BinaryOp::Sub, delta_phi, step);
    if (!step || !rem_next || !delta_next) { return {}; }
    e.b.create_branch(fmod_header);
    e.b.add_phi_incoming(rem_phi, remainder, pre_block);
    e.b.add_phi_incoming(rem_phi, rem_next, fmod_body);
    e.b.add_phi_incoming(delta_phi, delta, pre_block);
    e.b.add_phi_incoming(delta_phi, delta_next, fmod_body);
    e.b.set_build_point(fmod_done);
    // Every read of the residual below is the loop result, which the header
    // strictly dominates.
    remainder = rem_phi;
    // Re-encode `remainder * 2^(scale_y - K)` without a floating-point operation.
    auto remainder_is_zero = e.cmp(CmpPred::ICmpEQ, remainder, zero);
    auto msb = math_highest_set_bit(e, format, remainder);
    auto exponent_sum = e.bin(BinaryOp::Add, msb, y_exponent);
    auto normal_result = e.bin(BinaryOp::And,
                               e.cmp(CmpPred::ICmpNE, remainder, zero),
                               e.cmp(CmpPred::ICmpUGE, exponent_sum,
                                     mask(format.mantissa_bits + 1u)));
    auto normalized = e.bin(BinaryOp::And,
                            e.bin(BinaryOp::Shl, remainder,
                                  e.bin(BinaryOp::Sub, mask(format.mantissa_bits), msb)),
                            mask(format.fraction_mask));
    auto normal_bits = e.bin(BinaryOp::Or,
                             e.bin(BinaryOp::Shl,
                                   e.bin(BinaryOp::Sub, exponent_sum,
                                         mask(format.mantissa_bits)),
                                   mask(format.mantissa_bits)),
                             normalized);
    auto subnormal_shift = e.select(y_is_normal,
                                    e.bin(BinaryOp::Sub, y_exponent, one), zero);
    auto clamped_shift = e.binary(OpCode::UMin, int_type, subnormal_shift,
                                  mask(format.mantissa_bits));
    auto subnormal_bits = e.bin(BinaryOp::Shl, remainder, clamped_shift);
    auto magnitude_bits = e.select(normal_result, normal_bits, subnormal_bits);
    auto signed_bits = e.bin(BinaryOp::Or, magnitude_bits,
                             e.bin(BinaryOp::And, x_bits, mask(format.sign_mask)));
    auto result_bits = e.select(invalid, mask(format.quiet_nan_bits),
                                e.select(compute, signed_bits, x_bits));
    return e.bitcast(result_bits, e.b.make_float_type(bits));
}

// ---------------------------------------------------------------------------
// Math emitter
// ---------------------------------------------------------------------------
class MathEmitter {

private:
    DxilCodegenContext &_context;
    const xir::ArithmeticInst *_instruction{nullptr};
    const xir::ArithmeticOp _op;
    const Type *_result_type{nullptr};
    const Type *_element{nullptr};
    TypeId _result_dxil_type{};
    luisa::string _error;
    // M4d-2: true when any operand or the result carries a `bfloat16` element. The
    // whole operation then computes in binary32 (`_element` is `float` and every BF16
    // operand is widened on the way in), and a BF16 result is narrowed once by
    // `emit_math_arithmetic`.
    bool _bf16{false};

    [[nodiscard]] Value operand(size_t index) noexcept {
        auto value = index < _instruction->operand_count() ?
                         _context.emit_value(_instruction->operand(index)) :
                         Value{};
        // The *declared* operand type decides whether the value is a BF16 payload
        // that has to be widened (`operand_type` already presents the working type).
        auto *type = raw_operand_type(index);
        if (_bf16 && value && dxil_has_bfloat16_element(type)) {
            // The exact widening: BF16 is a strict subset of binary32.
            return _context.emit_bf16_to_f32(value, type);
        }
        return value;
    }
    // The declared type of one operand, before any BF16 -> binary32 rewriting.
    [[nodiscard]] const Type *raw_operand_type(size_t index) const noexcept {
        return index < _instruction->operand_count() && _instruction->operand(index) != nullptr ?
                   _instruction->operand(index)->type() :
                   nullptr;
    }
    [[nodiscard]] const Type *operand_type(size_t index) const noexcept {
        auto *type = index < _instruction->operand_count() && _instruction->operand(index) != nullptr ?
                         _instruction->operand(index)->type() :
                         nullptr;
        if (_bf16 && dxil_has_bfloat16_element(type)) {
            // Present the widened working type to the binary32 emitters.
            switch (dxil_lane_count(type)) {
                case 2u: return Type::vector(Type::of<float>(), 2u);
                case 3u: return Type::vector(Type::of<float>(), 3u);
                case 4u: return Type::vector(Type::of<float>(), 4u);
                default: return Type::of<float>();
            }
        }
        return type;
    }
    [[nodiscard]] uint32_t lane_count() const noexcept { return dxil_lane_count(_result_type); }
    [[nodiscard]] uint32_t operand_lane_count(size_t index) const noexcept {
        return dxil_lane_count(operand_type(index));
    }
    [[nodiscard]] Value lane_of(Value value, const Type *type, uint32_t index) noexcept {
        if (!value) { return {}; }
        if (dxil_lane_count(type) <= 1u) { return value; }
        return _context.builder().create_extract_element(
            value, _context.builder().make_int_constant(32u, index));
    }
    // Maps `scalar_op` over every lane of the declared result shape and reassembles
    // the result. The scalar emitters only ever see scalars, which is what keeps
    // every `dx.op.*` call legal.
    template<typename ScalarOp>
    [[nodiscard]] Value map_lanes(luisa::span<const Value> operands,
                                 luisa::span<const Type *const> operand_shapes,
                                 ScalarOp &&scalar_op) noexcept {
        auto lanes = lane_count();
        if (lanes <= 1u) {
            // Every operand of a scalar result is scalar by validation, so the
            // handles can be passed straight through.
            return scalar_op(operands);
        }
        luisa::vector<Value> assembled;
        assembled.reserve(lanes);
        for (auto i = uint32_t{0u}; i < lanes; ++i) {
            luisa::vector<Value> scalars;
            scalars.reserve(operands.size());
            for (auto j = size_t{0u}; j < operands.size(); ++j) {
                auto scalar = lane_of(operands[j], operand_shapes[j], i);
                if (!scalar) { return {}; }
                scalars.emplace_back(scalar);
            }
            auto lane = scalar_op(luisa::span<const Value>{scalars.data(), scalars.size()});
            if (!lane) { return {}; }
            assembled.emplace_back(lane);
        }
        return _context.assemble_lanes(
            _result_dxil_type,
            luisa::span<const Value>{assembled.data(), assembled.size()});
    }
    // Fixed-arity conveniences.
    [[nodiscard]] Value map1(Value x, const Type *tx, auto &&scalar_op) noexcept {
        std::array<Value, 1u> operands{x};
        std::array<const Type *, 1u> shapes{tx};
        return map_lanes(math_span_of(operands.data(), 1u),
                         luisa::span<const Type *const>{shapes.data(), 1u},
                         [&](luisa::span<const Value> s) noexcept { return scalar_op(s[0]); });
    }
    [[nodiscard]] Value map2(Value x, Value y, const Type *tx, const Type *ty, auto &&scalar_op) noexcept {
        std::array<Value, 2u> operands{x, y};
        std::array<const Type *, 2u> shapes{tx, ty};
        return map_lanes(math_span_of(operands.data(), 2u),
                         luisa::span<const Type *const>{shapes.data(), 2u},
                         [&](luisa::span<const Value> s) noexcept { return scalar_op(s[0], s[1]); });
    }
    [[nodiscard]] Value map3(Value x, Value y, Value z,
                             const Type *tx, const Type *ty, const Type *tz,
                             auto &&scalar_op) noexcept {
        std::array<Value, 3u> operands{x, y, z};
        std::array<const Type *, 3u> shapes{tx, ty, tz};
        return map_lanes(math_span_of(operands.data(), 3u),
                         luisa::span<const Type *const>{shapes.data(), 3u},
                         [&](luisa::span<const Value> s) noexcept {
                             return scalar_op(s[0], s[1], s[2]);
                         });
    }

    [[nodiscard]] MathEmit helper() noexcept { return MathEmit{_context.builder(), &_context}; }

    // Reports a non-representable request and returns an empty handle.
    [[nodiscard]] Value fail(luisa::string message) noexcept {
        _error = std::move(message);
        return {};
    }
    [[nodiscard]] Value reject(luisa::string_view detail) noexcept {
        return fail(luisa::format("'{}' on '{}' is not supported by the native DXIL "
                                  "profile: {}",
                                  xir::to_string(_op),
                                  _result_type == nullptr ? "<null>" :
                                                            _result_type->description(),
                                  detail));
    }

public:
    MathEmitter(DxilCodegenContext &context, const xir::Instruction *instruction) noexcept
        : _context{context},
          _instruction{static_cast<const xir::ArithmeticInst *>(instruction)},
          _op{_instruction->op()},
          _result_type{_instruction->type()},
          _element{dxil_scalar_element(_instruction->type())} {
        // M4d-2: any `bfloat16` operand or result makes this operation a binary32
        // computation (the payload itself is only an `i16`).
        if (dxil_has_bfloat16_element(_result_type)) {
            _bf16 = true;
        } else {
            for (auto i = size_t{0u}; i < _instruction->operand_count(); ++i) {
                auto *value = _instruction->operand(i);
                if (value != nullptr && dxil_has_bfloat16_element(value->type())) {
                    _bf16 = true;
                    break;
                }
            }
        }
        if (_result_type != nullptr) {
            _result_dxil_type = _context.types().register_type(_result_type);
            if (dxil_has_bfloat16_element(_result_type)) {
                // Only widen the assembled result type when the instruction actually
                // produces a `bfloat16` (or vector of `bfloat16`): vector `ISNAN`/`ISINF`
                // on a BF16 input still produces `<N x i1>`.
                auto lanes = dxil_lane_count(_result_type);
                auto f32 = _context.builder().make_float_type(32u);
                _result_dxil_type = lanes <= 1u ?
                                        f32 :
                                        _context.builder().make_vector_type(f32, lanes);
                _element = Type::of<float>();
            }
            // M4d-1: an 8-bit result is computed in the 32-bit working form and
            // narrowed once by `emit_math_arithmetic`, so the lane assembly inside
            // `map_lanes` must use the working vector type.
            if (dxil_is_8bit_integer(_element)) {
                auto lanes = dxil_lane_count(_result_type);
                auto i32 = _context.builder().make_int_type(32u);
                _result_dxil_type = lanes <= 1u ? i32 :
                                                    _context.builder().make_vector_type(i32, lanes);
            }
        }
    }

    [[nodiscard]] Value emit() noexcept;

    // Diagnostic of the last failed emission (empty when it succeeded).
    [[nodiscard]] const luisa::string &error() const noexcept { return _error; }

private:
    [[nodiscard]] Value emit_boolean_reduction() noexcept;
    [[nodiscard]] Value emit_rotate(bool left) noexcept;
    [[nodiscard]] Value emit_bit_count() noexcept;
    [[nodiscard]] Value emit_float_classification() noexcept;
    [[nodiscard]] Value emit_copy_sign() noexcept;
    [[nodiscard]] Value emit_clamp_saturate() noexcept;
    [[nodiscard]] Value emit_lerp() noexcept;
    [[nodiscard]] Value emit_step() noexcept;
    [[nodiscard]] Value emit_smoothstep() noexcept;
    [[nodiscard]] Value emit_rounding() noexcept;
    [[nodiscard]] Value emit_fract() noexcept;
    [[nodiscard]] Value emit_fma() noexcept;
    [[nodiscard]] Value emit_sqrt(bool reciprocal) noexcept;
    [[nodiscard]] Value emit_exp_family() noexcept;
    [[nodiscard]] Value emit_log_family() noexcept;
    [[nodiscard]] Value emit_trig() noexcept;
    [[nodiscard]] Value emit_cyclic_trig() noexcept;
    [[nodiscard]] Value emit_hyperbolic() noexcept;
    [[nodiscard]] Value emit_inverse_hyperbolic() noexcept;
    [[nodiscard]] Value emit_atan2() noexcept;
    [[nodiscard]] Value emit_pow() noexcept;
    [[nodiscard]] Value emit_pow_int() noexcept;
    [[nodiscard]] Value emit_erf(bool complementary) noexcept;
    [[nodiscard]] Value emit_expm1() noexcept;
    [[nodiscard]] Value emit_ldexp() noexcept;
    [[nodiscard]] Value emit_cross() noexcept;
    [[nodiscard]] Value emit_dot() noexcept;
    [[nodiscard]] Value emit_length(bool squared) noexcept;
    [[nodiscard]] Value emit_normalize() noexcept;
    [[nodiscard]] Value emit_faceforward() noexcept;
    [[nodiscard]] Value emit_reflect() noexcept;
    [[nodiscard]] Value emit_reduce() noexcept;
    [[nodiscard]] Value emit_dot2add() noexcept;
    [[nodiscard]] Value emit_dot4x8() noexcept;

    // Ordered dot product of two equally-shaped float vectors. Strict mode uses
    // explicit products and ordered additions in the declared element type so no
    // internal fused contraction can change the rounding; fast math may use the
    // native `dx.op.dot2/3/4`.
    [[nodiscard]] Value dot_product(const MathFloatShape &shape, uint32_t lanes,
                                    Value lhs, Value rhs,
                                    const Type *lhs_type, const Type *rhs_type) noexcept;
};

namespace {

// Lane handles of one scalar-or-vector operand, in index order.
[[nodiscard]] luisa::vector<Value> math_operand_lanes(DxilCodegenContext &context,
                                                Value value, const Type *type,
                                                uint32_t lanes) noexcept {
    luisa::vector<Value> result;
    result.reserve(lanes);
    auto builder = &context.builder();
    for (auto i = uint32_t{0u}; i < lanes; ++i) {
        if (dxil_lane_count(type) <= 1u) {
            result.emplace_back(value);
            continue;
        }
        result.emplace_back(builder->create_extract_element(
            value, builder->make_int_constant(32u, i)));
    }
    return result;
}

}// namespace

Value MathEmitter::dot_product(const MathFloatShape &shape, uint32_t lanes,
                               Value lhs, Value rhs,
                               const Type *lhs_type, const Type *rhs_type) noexcept {
    auto e = helper();
    auto lhs_lanes = math_operand_lanes(_context, lhs, lhs_type, lanes);
    auto rhs_lanes = math_operand_lanes(_context, rhs, rhs_type, lanes);
    if (!_context.strict_math() && shape.has_native_float_op() && lanes >= 2u && lanes <= 4u) {
        auto op = lanes == 2u ? OpCode::Dot2 : (lanes == 3u ? OpCode::Dot3 : OpCode::Dot4);
        // `dx.op.dotN` takes the components component-major (all lanes of the
        // first vector, then all lanes of the second), not pairwise.
        std::array<Value, 8u> args{};
        auto count = size_t{0u};
        for (auto i = uint32_t{0u}; i < lanes; ++i) { args[count++] = lhs_lanes[i]; }
        for (auto i = uint32_t{0u}; i < lanes; ++i) { args[count++] = rhs_lanes[i]; }
        return _context.strict(
            _context.builder().create_dxil_op(op, shape.value_type,
                                              math_span_of(args.data(), count)));
    }
    auto sum = _context.strict(e.bin(BinaryOp::FMul, lhs_lanes[0], rhs_lanes[0]));
    for (auto i = uint32_t{1u}; i < lanes; ++i) {
        auto product = _context.strict(e.bin(BinaryOp::FMul, lhs_lanes[i], rhs_lanes[i]));
        sum = _context.strict(e.bin(BinaryOp::FAdd, sum, product));
    }
    return sum;
}

// --- boolean reductions ----------------------------------------------------
Value MathEmitter::emit_boolean_reduction() noexcept {
    auto source = operand(0u);
    auto *source_type = operand_type(0u);
    auto lanes = dxil_lane_count(source_type);
    if (!source || lanes == 0u) {
        return fail("the boolean reduction operand is not available");
    }
    auto op = _op == xir::ArithmeticOp::ALL ? BinaryOp::And : BinaryOp::Or;
    auto accumulator = lane_of(source, source_type, 0u);
    if (!accumulator) { return fail("failed to extract a boolean reduction lane"); }
    for (auto i = uint32_t{1u}; i < lanes; ++i) {
        auto lane = lane_of(source, source_type, i);
        if (!lane) { return fail("failed to extract a boolean reduction lane"); }
        accumulator = helper().bin(op, accumulator, lane);
        if (!accumulator) { return fail("failed to reduce a boolean lane"); }
    }
    return accumulator;
}

// --- bit rotations --------------------------------------------------------
Value MathEmitter::emit_rotate(bool left) noexcept {
    auto shape = make_math_int_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operand must be an integer scalar or vector");
    }
    auto e = helper();
    // An 8-bit rotation turns within the low eight bits, so the working width is 32
    // and the rotate mask is 7.
    auto width = shape.work_bits();
    auto rotate_bits = shape.bits;
    auto mask = e.iconst(width, rotate_bits - 1u);
    auto shift_shape = make_math_int_shape(_context.builder(), operand_type(1u));
    return map2(operand(0u), operand(1u), _result_type, operand_type(1u),
                [&](Value x, Value raw_shift) noexcept -> Value {
                    auto widened = x;
                    if (shape.is_byte) {
                        widened = _context.widen_8bit_to_word(x, shape.element);
                        if (!widened) { return Value{}; }
                    }
                    // Both operands of an LLVM shift must share their exact type,
                    // so the shift amount is normalized to the result width first.
                    auto shift = raw_shift;
                    if (shift_shape.valid() && shift_shape.work_bits() < width) {
                        shift = e.cast(CastOp::ZExt, shift, shape.value_type);
                    } else if (shift_shape.valid() && shift_shape.work_bits() > width) {
                        shift = e.cast(CastOp::Trunc, shift, shape.value_type);
                    }
        // `(x << r) | (x >> ((W - r) & (W - 1)))` with `r = s & (W - 1)` and
        // `W = rotate_bits` (8/16/32/64), so a zero shift never becomes a
        // full-width shift. Subtracting `r` from `mask` (`W - 1`) would be off
        // by one and shift the wrong bit into the result.
        auto amount = e.bin(BinaryOp::And, shift, mask);
        auto rotate_width = e.iconst(width, rotate_bits);
        auto complement = e.bin(BinaryOp::And,
                                e.bin(BinaryOp::Sub, rotate_width, amount), mask);
                    auto forward = left ? e.bin(BinaryOp::Shl, widened, amount) :
                                          e.bin(BinaryOp::LShr, widened, amount);
                    auto backward = left ? e.bin(BinaryOp::LShr, widened, complement) :
                                           e.bin(BinaryOp::Shl, widened, complement);
                    return e.bin(BinaryOp::Or, forward, backward);
                });
}

// --- CLZ / CTZ / POPCOUNT / REVERSE ---------------------------------------
Value MathEmitter::emit_bit_count() noexcept {
    auto shape = make_math_int_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operand must be an integer scalar or vector");
    }
    auto e = helper();
    auto width = shape.work_bits();
    auto i32 = shape.i32_type;
    // M4d-1: the 8-bit operand of a `clz`/`ctz`/`popcount`/`reverse` request is
    // widened to its canonical 32-bit image first, which is exactly the value the
    // host reference takes the 32-bit count of.
    auto *operand_element = dxil_scalar_element(operand_type(0u));
    auto operand_is_byte = dxil_is_8bit_integer(operand_element);
    auto is_clz = _op == xir::ArithmeticOp::CLZ;
    auto is_popcount = _op == xir::ArithmeticOp::POPCOUNT;
    auto is_reverse = _op == xir::ArithmeticOp::REVERSE;
    // One 32-bit count at the declared width: `FirstbitHi`/`FirstbitLo` are the
    // DXIL bit-scan ops; both report 0xFFFFFFFF for a zero input, which the
    // explicit zero select replaces with the exact width.
    auto count32 = [&](Value value) noexcept -> Value {
        auto zero = e.cmp(CmpPred::ICmpEQ, value, e.iconst(32u, 0u));
        if (is_clz) {
            // `dx.op.firstbithi` is the leading-zero count of an unsigned value.
            auto zeros = e.unary(OpCode::FirstbitHi, i32, value);
            return e.select(zero, e.iconst(32u, 32u), zeros);
        }
        auto lsb = e.unary(OpCode::FirstbitLo, i32, value);
        return e.select(zero, e.iconst(32u, 32u), lsb);
    };
    return map1(operand(0u), _result_type, [&](Value raw_x) noexcept -> Value {
        auto x = raw_x;
        if (operand_is_byte) {
            x = _context.widen_8bit_to_word(raw_x, operand_element);
            if (!x) { return Value{}; }
        }
        if (is_popcount) {
            if (width == 16u) {
                return e.cast(CastOp::Trunc,
                              e.unary(OpCode::Countbits, i32,
                                      e.cast(CastOp::ZExt, x, i32)),
                              shape.value_type);
            }
            if (width == 32u) { return e.unary(OpCode::Countbits, i32, x); }
            auto low = e.cast(CastOp::Trunc, x, i32);
            auto high = e.cast(CastOp::Trunc,
                               e.bin(BinaryOp::LShr, x, e.iconst(64u, 32u)), i32);
            auto total = e.bin(BinaryOp::Add,
                               e.unary(OpCode::Countbits, i32, low),
                               e.unary(OpCode::Countbits, i32, high));
            return e.cast(CastOp::ZExt, total, shape.i64_type);
        }
        if (is_reverse) {
            if (width == 16u) {
                return e.cast(CastOp::Trunc,
                              e.bin(BinaryOp::LShr,
                                    e.unary(OpCode::Bfrev, i32,
                                            e.cast(CastOp::ZExt, x, i32)),
                                    e.iconst(32u, 16u)),
                              shape.value_type);
            }
            if (width == 32u) { return e.unary(OpCode::Bfrev, i32, x); }
            auto low = e.cast(CastOp::Trunc, x, i32);
            auto high = e.cast(CastOp::Trunc,
                               e.bin(BinaryOp::LShr, x, e.iconst(64u, 32u)), i32);
            auto reversed_low = e.cast(CastOp::ZExt,
                                       e.unary(OpCode::Bfrev, i32, low),
                                       shape.i64_type);
            auto reversed_high = e.cast(CastOp::ZExt,
                                        e.unary(OpCode::Bfrev, i32, high),
                                        shape.i64_type);
            return e.bin(BinaryOp::Or,
                         e.bin(BinaryOp::Shl, reversed_low, e.iconst(64u, 32u)),
                         reversed_high);
        }
        if (width == 16u) {
            // The 32-bit count of a zero-extended value is exactly 16 too large
            // for CLZ and exactly the same for CTZ.
            auto widened = e.cast(CastOp::ZExt, x, i32);
            auto counted = count32(widened);
            auto adjusted = is_clz ?
                                e.bin(BinaryOp::Sub, counted, e.iconst(32u, 16u)) :
                                counted;
            return e.cast(CastOp::Trunc, adjusted, shape.value_type);
        }
        if (width == 32u) { return count32(x); }
        auto low = e.cast(CastOp::Trunc, x, i32);
        auto high = e.cast(CastOp::Trunc,
                           e.bin(BinaryOp::LShr, x, e.iconst(64u, 32u)), i32);
        auto low_count = count32(low);
        auto high_count = count32(high);
        auto high_is_zero = e.cmp(CmpPred::ICmpEQ, high, e.iconst(32u, 0u));
        auto combined = is_clz ?
                            e.select(high_is_zero,
                                     e.bin(BinaryOp::Add, e.iconst(32u, 32u), low_count),
                                     high_count) :
                            e.select(high_is_zero,
                                     e.bin(BinaryOp::Add, e.iconst(32u, 32u), high_count),
                                     low_count);
        return e.cast(CastOp::ZExt, combined, shape.i64_type);
    });
}

// --- ISNAN / ISINF --------------------------------------------------------
Value MathEmitter::emit_float_classification() noexcept {
    // The result is a bool/boolN predicate, so the *operand* type owns the shape.
    auto *operand_shape = operand_type(0u);
    auto shape = make_math_float_shape(_context.builder(),
                                      dxil_scalar_element(operand_shape));
    if (!shape.valid()) {
        return reject("the operand must be a floating-point scalar or vector");
    }
    auto operand_lane_count = dxil_lane_count(operand_shape);
    if (operand_lane_count != lane_count()) {
        return reject("the result must be a bool/bool-vector matching the operand");
    }
    auto e = helper();
    auto wants_nan = _op == xir::ArithmeticOp::ISNAN;
    if (shape.has_native_float_op()) {
        auto op = wants_nan ? OpCode::IsNaN : OpCode::IsInf;
        return map1(operand(0u), operand_shape, [&](Value x) noexcept {
            return e.unary(op, shape.value_type, x);
        });
    }
    // binary64: `dx.op.isSpecialFloat` is half/float only, so test the exact
    // IEEE-754 bit pattern instead.
    auto bits = shape.bits;
    auto infinity = e.iconst(bits, 0x7ff0000000000000ull);
    auto magnitude_mask = e.iconst(bits, 0x7fffffffffffffffull);
    return map1(operand(0u), _result_type, [&](Value x) noexcept {
        auto magnitude = e.bin(BinaryOp::And, e.bitcast(x, shape.bit_type), magnitude_mask);
        return e.cmp(wants_nan ? CmpPred::ICmpUGT : CmpPred::ICmpEQ, magnitude, infinity);
    });
}

// --- COPYSIGN -------------------------------------------------------------
Value MathEmitter::emit_copy_sign() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operands must be floating-point");
    }
    auto e = helper();
    return map2(operand(0u), operand(1u), operand_type(0u), operand_type(1u),
                [&](Value x, Value y) noexcept { return math_copy_sign(e, shape.bits, x, y); });
}

// --- CLAMP / SATURATE -----------------------------------------------------
Value MathEmitter::emit_clamp_saturate() noexcept {
    auto e = helper();
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (shape.valid()) {
        auto overload = shape.value_type;
        if (_op == xir::ArithmeticOp::SATURATE) {
            // `dx.op.unary(Saturate)` is the native clamp to [0, 1] and holds the
            // half/float/double overload.
            return map1(operand(0u), _result_type, [&](Value x) noexcept {
                return e.unary(OpCode::Saturate, overload, x);
            });
        }
        // `min(max(x, lo), hi)`, the operation order of the host `clamp`.
        return map3(operand(0u), operand(1u), operand(2u),
                    operand_type(0u), operand_type(1u), operand_type(2u),
                    [&](Value x, Value lo, Value hi) noexcept {
                        return e.binary(OpCode::FMin, overload,
                                        e.binary(OpCode::FMax, overload, x, lo), hi);
                    });
    }
    auto int_shape = make_math_int_shape(_context.builder(), _element);
    if (!int_shape.valid()) {
        return reject("the operands must be floating-point or integer");
    }
    auto overload = int_shape.value_type;
    auto min_op = int_shape.is_signed ? OpCode::IMin : OpCode::UMin;
    auto max_op = int_shape.is_signed ? OpCode::IMax : OpCode::UMax;
    auto is_byte = int_shape.is_byte;
    return map3(operand(0u), operand(1u), operand(2u),
                operand_type(0u), operand_type(1u), operand_type(2u),
                [&](Value x, Value lo, Value hi) noexcept {
                    if (!is_byte) {
                        return e.binary(min_op, overload,
                                        e.binary(max_op, overload, x, lo), hi);
                    }
                    // No `i8` overload exists, so the clamp runs at 32 bits on the
                    // canonical operands and the caller narrows the result.
                    auto wide_x = _context.widen_8bit_to_word(x, _element);
                    auto wide_lo = _context.widen_8bit_to_word(lo, _element);
                    auto wide_hi = _context.widen_8bit_to_word(hi, _element);
                    if (!wide_x || !wide_lo || !wide_hi) { return Value{}; }
                    return e.binary(min_op, overload,
                                    e.binary(max_op, overload, wide_x, wide_lo), wide_hi);
                });
}

// --- LERP -----------------------------------------------------------------
Value MathEmitter::emit_lerp() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operands must be floating-point");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto infinity = e.fconst(bits, std::numeric_limits<double>::infinity());
    // Host/DSL contract: `t * (b - a) + a`, except that an infinite endpoint
    // selects `a + b` so that `lerp(inf, b, 0)` is not a NaN.
    return map3(operand(0u), operand(1u), operand(2u),
                operand_type(0u), operand_type(1u), operand_type(2u),
                [&](Value a, Value b, Value t) noexcept {
                    auto difference = _context.strict(e.bin(BinaryOp::FSub, b, a));
                    auto value = _context.strict(
                        e.bin(BinaryOp::FAdd, e.bin(BinaryOp::FMul, t, difference), a));
                    auto is_infinite = e.bin(BinaryOp::Or,
                                             e.cmp(CmpPred::FCmpOEQ,
                                                   e.fabs(bits, overload, a), infinity),
                                             e.cmp(CmpPred::FCmpOEQ,
                                                   e.fabs(bits, overload, b), infinity));
                    return e.select(is_infinite, e.bin(BinaryOp::FAdd, a, b), value);
                });
}

// --- STEP ----------------------------------------------------------------
Value MathEmitter::emit_step() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operands must be floating-point");
    }
    auto e = helper();
    auto bits = shape.bits;
    // XIR/GLSL order: `step(edge, x) == (x < edge) ? 0 : 1`.
    return map2(operand(0u), operand(1u), operand_type(0u), operand_type(1u),
                [&](Value edge, Value x) noexcept {
                    return e.select(e.cmp(CmpPred::FCmpOLT, x, edge),
                                    e.fconst(bits, 0.0), e.fconst(bits, 1.0));
                });
}

// --- SMOOTHSTEP -----------------------------------------------------------
Value MathEmitter::emit_smoothstep() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operands must be floating-point");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    return map3(operand(0u), operand(1u), operand(2u),
                operand_type(0u), operand_type(1u), operand_type(2u),
                [&](Value edge0, Value edge1, Value x) noexcept {
                    auto zero = e.fconst(bits, 0.0);
                    auto one = e.fconst(bits, 1.0);
                    auto three = e.fconst(bits, 3.0);
                    auto two = e.fconst(bits, 2.0);
                    auto denominator = _context.strict(e.bin(BinaryOp::FSub, edge1, edge0));
                    auto ratio = _context.strict(e.bin(BinaryOp::FDiv,
                                                       e.bin(BinaryOp::FSub, x, edge0),
                                                       denominator));
                    auto t = e.binary(OpCode::FMin, overload,
                                      e.binary(OpCode::FMax, overload, ratio, zero), one);
                    auto square = _context.strict(e.bin(BinaryOp::FMul, t, t));
                    auto weight = _context.strict(
                        e.bin(BinaryOp::FSub, three, e.bin(BinaryOp::FMul, two, t)));
                    return _context.strict(e.bin(BinaryOp::FMul, square, weight));
                });
}

// --- CEIL / FLOOR / TRUNC / RINT / ROUND ----------------------------------
Value MathEmitter::emit_rounding() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operand must be floating-point");
    }
    if (!shape.has_native_float_op()) {
        return reject("DXIL has no double-precision rounding intrinsic "
                      "(`dx.op.unary` `Round_*` is half/float only); narrow the "
                      "value to binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    if (_op == xir::ArithmeticOp::ROUND) {
        // C/C++ half-away-from-zero. `trunc(x + copysign(0.5, x))` would round the
        // largest float below 0.5 up to 1, so the fractional magnitude is compared
        // against an exactly typed 0.5 and the original sign bit is restored.
        return map1(operand(0u), _result_type, [&](Value x) noexcept -> Value {
            auto magnitude = e.fabs(bits, overload, x);
            auto integral = e.unary(OpCode::Round_ni, overload, magnitude);
            auto fraction = e.bin(BinaryOp::FSub, magnitude, integral);
            auto rounded = e.select(e.cmp(CmpPred::FCmpOGE, fraction, e.fconst(bits, 0.5)),
                                    e.bin(BinaryOp::FAdd, integral, e.fconst(bits, 1.0)),
                                    integral);
            return math_copy_sign(e, bits, rounded, x);
        });
    }
    auto op = _op == xir::ArithmeticOp::CEIL ? OpCode::Round_pi :
              _op == xir::ArithmeticOp::FLOOR ? OpCode::Round_ni :
              _op == xir::ArithmeticOp::TRUNC ? OpCode::Round_z :
                                                OpCode::Round_ne;
    return map1(operand(0u), _result_type, [&](Value x) noexcept {
        return e.unary(op, overload, x);
    });
}

Value MathEmitter::emit_fract() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operand must be floating-point");
    }
    if (!shape.has_native_float_op()) {
        return reject("DXIL has no double-precision floor; narrow the value to "
                      "binary32 first");
    }
    auto e = helper();
    auto overload = shape.value_type;
    // Host/DSL contract: `x - floor(x)`. Emitted explicitly instead of the native
    // `Frc` so that `fract(-0.0)` yields the host result `+0.0`
    // (`-0.0 - (-0.0)`), not `-0.0`.
    return map1(operand(0u), _result_type, [&](Value x) noexcept {
        auto integral = e.unary(OpCode::Round_ni, overload, x);
        return _context.strict(e.bin(BinaryOp::FSub, x, integral));
    });
}

// --- FMA ------------------------------------------------------------------
Value MathEmitter::emit_fma() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid()) {
        return reject("the operands must be floating-point");
    }
    auto e = helper();
    // `dx.op.fma` is the IEEE-754 fused multiply-add and is overloaded for
    // `double` only; `dx.op.fmad` holds the half/float/double overload and is the
    // single-rounding multiply-add every D3D12 target provides.
    auto op = shape.bits == 64u ? OpCode::Fma : OpCode::FMad;
    auto overload = shape.value_type;
    return map3(operand(0u), operand(1u), operand(2u),
                operand_type(0u), operand_type(1u), operand_type(2u),
                [&](Value a, Value b, Value c) noexcept {
                    return e.ternary(op, overload, a, b, c);
                });
}

// --- SQRT / RSQRT ---------------------------------------------------------
Value MathEmitter::emit_sqrt(bool reciprocal) noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL `Sqrt`/`Rsqrt` are half/float only; narrow the value "
                      "to binary32 first");
    }
    auto e = helper();
    auto op = reciprocal ? OpCode::Rsqrt : OpCode::Sqrt;
    return map1(operand(0u), _result_type, [&](Value x) noexcept {
        return e.unary(op, shape.value_type, x);
    });
}

// --- EXP / EXP2 / EXP10 / LOG / LOG2 / LOG10 ------------------------------
// DXIL `dx.op.unary(Exp)` is `2^x` and `dx.op.unary(Log)` is `log2(x)`: the base
// conversion below is the *definition* of the other members, and both hold the
// half/float overload only.
//
// Binary16 widens to binary32 around `Exp`/`Log` (and `pow`): DXIL only carries
// `dx.fp32-denorm-mode = "preserve"`, and native `f16` transcendental hardware
// flushes binary16 subnormals (`2^-24 .. 2^-15`) to zero on D3D12 drivers. All
// binary16 subnormals are ordinary normal binary32 values, so `fpext -> f32 ->
// fptrunc` preserves them exactly and avoids binary16 intermediate rounding loss.
Value MathEmitter::emit_exp_family() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL `Exp` is half/float only; narrow the value to "
                      "binary32 first");
    }
    auto e = helper();
    auto widen = shape.bits == 16u;
    auto bits = widen ? 32u : shape.bits;
    auto overload = widen ? shape.work_type : shape.value_type;
    return map1(operand(0u), _result_type, [&](Value raw_x) noexcept -> Value {
        auto x = widen ? e.cast(CastOp::FPExt, raw_x, overload) : raw_x;
        Value result{};
        switch (_op) {
            case xir::ArithmeticOp::EXP2:
                result = e.unary(OpCode::Exp, overload, x);
                break;
            case xir::ArithmeticOp::EXP:
                result = e.unary(OpCode::Exp, overload,
                                 _context.strict(e.bin(BinaryOp::FMul, x,
                                                       e.fconst(bits, 1.4426950408889634))));
                break;
            default:
                result = e.unary(OpCode::Exp, overload,
                                 _context.strict(e.bin(BinaryOp::FMul, x,
                                                       e.fconst(bits, 3.3219280948873623))));
                break;
        }
        return widen ? e.cast(CastOp::FPTrunc, result, shape.value_type) : result;
    });
}

Value MathEmitter::emit_log_family() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL `Log` is half/float only; narrow the value to "
                      "binary32 first");
    }
    auto e = helper();
    auto widen = shape.bits == 16u;
    auto bits = widen ? 32u : shape.bits;
    auto overload = widen ? shape.work_type : shape.value_type;
    return map1(operand(0u), _result_type, [&](Value raw_x) noexcept -> Value {
        auto x = widen ? e.cast(CastOp::FPExt, raw_x, overload) : raw_x;
        auto logarithm = e.unary(OpCode::Log, overload, x);
        Value result{};
        switch (_op) {
            case xir::ArithmeticOp::LOG2:
                result = logarithm;
                break;
            case xir::ArithmeticOp::LOG:
                result = _context.strict(e.bin(BinaryOp::FMul, logarithm,
                                               e.fconst(bits, 0.6931471805599453)));
                break;
            default:
                result = _context.strict(e.bin(BinaryOp::FMul, logarithm,
                                               e.fconst(bits, 0.30102999566398120)));
                break;
        }
        return widen ? e.cast(CastOp::FPTrunc, result, shape.value_type) : result;
    });
}

// --- SIN / COS / TAN / ASIN / ACOS / ATAN ---------------------------------
Value MathEmitter::emit_trig() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL `Sin`/`Cos`/`Tan`/`Asin`/`Acos`/`Atan` are half/float "
                      "only; narrow the value to binary32 first");
    }
    auto e = helper();
    auto op = _op == xir::ArithmeticOp::SIN ? OpCode::Sin :
              _op == xir::ArithmeticOp::COS ? OpCode::Cos :
              _op == xir::ArithmeticOp::TAN ? OpCode::Tan :
              _op == xir::ArithmeticOp::ASIN ? OpCode::Asin :
              _op == xir::ArithmeticOp::ACOS ? OpCode::Acos :
                                               OpCode::Atan;
    return map1(operand(0u), _result_type, [&](Value x) noexcept {
        return e.unary(op, shape.value_type, x);
    });
}

// --- SIN_2PI / COS_2PI / SINCOS_2PI ---------------------------------------
Value MathEmitter::emit_cyclic_trig() noexcept {
    // Cyclic trig: `sin`/`cos` of an angle measured in turns. DXIL exposes no
    // 2pi unary form, so the portable lowering scales the turn count by an
    // exactly typed binary32 2*pi and evaluates the ordinary `Sin`/`Cos` on
    // it. The scale is emitted through `strict()` so a strict compile pins it
    // with `precise` metadata and the optimizer cannot contract `x * 2*pi`
    // into a later FMA, which would change the rounding the source asked for.
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL `Sin`/`Cos` are half/float only; narrow the value "
                      "to binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    if (_op == xir::ArithmeticOp::SINCOS_2PI) {
        // The scalar (float) -> float2 form: one angle, two results, emitted in
        // the declared {sin, cos} order. The operand is a scalar, so no lane
        // mapping applies: the composite is assembled from the two scalars.
        auto x = operand(0u);
        if (!x) { return {}; }
        auto angle = _context.strict(
            e.bin(BinaryOp::FMul, x, e.fconst(bits, 6.28318530717958647692)));
        auto sine = _context.strict(e.unary(OpCode::Sin, overload, angle));
        auto cosine = _context.strict(e.unary(OpCode::Cos, overload, angle));
        if (!angle || !sine || !cosine) {
            return reject("failed to emit the fused sin/cos sequence");
        }
        std::array<Value, 2u> lanes{sine, cosine};
        return _context.assemble_lanes(
            _result_dxil_type,
            math_span_of(lanes.data(), lanes.size()));
    }
    auto op = _op == xir::ArithmeticOp::COS_2PI ? OpCode::Cos : OpCode::Sin;
    return map1(operand(0u), _result_type, [&](Value x) noexcept -> Value {
        auto angle = _context.strict(
            e.bin(BinaryOp::FMul, x, e.fconst(bits, 6.28318530717958647692)));
        return _context.strict(e.unary(op, overload, angle));
    });
}
// --- SINH / COSH / TANH ---------------------------------------------------
Value MathEmitter::emit_hyperbolic() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("the DXIL `Exp` overload is half/float only; narrow the "
                      "value to binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto log2_e = e.fconst(bits, 1.4426950408889634);
    auto exponential = [&](Value x) noexcept {
        return e.unary(OpCode::Exp, overload,
                       _context.strict(e.bin(BinaryOp::FMul, x, log2_e)));
    };
    return map1(operand(0u), _result_type, [&](Value x) noexcept -> Value {
        auto positive = exponential(x);
        auto negative = exponential(e.fneg(x));
        if (_op == xir::ArithmeticOp::SINH) {
            return _context.strict(
                e.bin(BinaryOp::FMul, e.bin(BinaryOp::FSub, positive, negative),
                      e.fconst(bits, 0.5)));
        }
        if (_op == xir::ArithmeticOp::COSH) {
            return _context.strict(
                e.bin(BinaryOp::FMul, e.bin(BinaryOp::FAdd, positive, negative),
                      e.fconst(bits, 0.5)));
        }
        // tanh(x) = 1 - 2 / (e^(2x) + 1) saturates instead of overflowing like
        // (e^x - e^-x) / (e^x + e^-x) does for large |x|.
        auto doubled = exponential(_context.strict(
            e.bin(BinaryOp::FMul, x, e.fconst(bits, 2.0))));
        auto ratio = e.bin(BinaryOp::FDiv, e.fconst(bits, 2.0),
                           e.bin(BinaryOp::FAdd, doubled, e.fconst(bits, 1.0)));
        return _context.strict(e.bin(BinaryOp::FSub, e.fconst(bits, 1.0), ratio));
    });
}

// --- ASINH / ACOSH / ATANH ------------------------------------------------
Value MathEmitter::emit_inverse_hyperbolic() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("the DXIL `Sqrt`/`Log` overloads are half/float only; "
                      "narrow the value to binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto zero = e.fconst(bits, 0.0);
    auto one = e.fconst(bits, 1.0);
    auto ln2 = e.fconst(bits, 0.6931471805599453);
    // ln(x) = log2(x) * ln(2)
    auto natural_log = [&](Value x) noexcept {
        return _context.strict(e.bin(BinaryOp::FMul,
                                     e.unary(OpCode::Log, overload, x), ln2));
    };
    // `x*x` overflows binary32 once |x| passes 2^64; above that threshold the
    // `sqrt(x*x + 1)` term is `|x|` to full precision, so the reduced form
    // `log(|x|) + ln(2)` is exact.
    auto magnitude_limit = e.fconst(bits, 268435456.0);// 2^28
    return map1(operand(0u), _result_type, [&](Value x) noexcept -> Value {
        if (_op == xir::ArithmeticOp::ASINH) {
            auto magnitude = e.fabs(bits, overload, x);
            auto squared = _context.strict(e.bin(BinaryOp::FMul, magnitude, magnitude));
            auto root = e.unary(OpCode::Sqrt, overload,
                                e.bin(BinaryOp::FAdd, squared, one));
            auto small = natural_log(e.bin(BinaryOp::FAdd, magnitude, root));
            auto large = _context.strict(e.bin(BinaryOp::FAdd, natural_log(magnitude), ln2));
            return math_copy_sign(e, bits,
                             e.select(e.cmp(CmpPred::FCmpOGE, magnitude, magnitude_limit),
                                      large, small),
                             x);
        }
        if (_op == xir::ArithmeticOp::ACOSH) {
            auto squared = _context.strict(e.bin(BinaryOp::FMul, x, x));
            auto root = e.unary(OpCode::Sqrt, overload,
                                e.bin(BinaryOp::FSub, squared, one));
            auto small = natural_log(e.bin(BinaryOp::FAdd, x, root));
            auto large = _context.strict(e.bin(BinaryOp::FAdd, natural_log(x), ln2));
            return e.select(e.cmp(CmpPred::FCmpOGE, x, magnitude_limit), large, small);
        }
        // atanh(x) = 0.5 * ln((1 + x) / (1 - x))
        auto ratio = _context.strict(
            e.bin(BinaryOp::FDiv, e.bin(BinaryOp::FAdd, one, x),
                  e.bin(BinaryOp::FSub, one, x)));
        return _context.strict(e.bin(BinaryOp::FMul, natural_log(ratio),
                                     e.fconst(bits, 0.5)));
    });
}

// --- ATAN2 ---------------------------------------------------------------
Value MathEmitter::emit_atan2() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL `Atan` is half/float only; narrow the value to "
                      "binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto pi = e.fconst(bits, 3.14159265358979323846);
    auto half_pi = e.fconst(bits, 1.57079632679489661923);
    auto quarter_pi = e.fconst(bits, 0.78539816339744830962);
    auto zero = e.fconst(bits, 0.0);
    auto infinity = e.fconst(bits, std::numeric_limits<double>::infinity());
    auto sign_mask = e.iconst(bits, bits == 32u ? 0x80000000ull : 0x8000ull);
    // XIR/GLSL order: operand 0 is `y`, operand 1 is `x`.
    return map2(operand(0u), operand(1u), operand_type(0u), operand_type(1u),
                [&](Value y, Value x) noexcept -> Value {
                    auto ax = e.fabs(bits, overload, x);
                    auto ay = e.fabs(bits, overload, y);
                    auto swapped = e.cmp(CmpPred::FCmpOGT, ay, ax);
                    // `atan(larger / smaller)`-based reduction: the swapped branch
                    // evaluates `atan(ax / ay)` and complements it, which keeps
                    // `ax == 0` exact instead of producing `inf / inf`.
                    auto ratio = e.select(swapped,
                                          e.bin(BinaryOp::FDiv, ax, ay),
                                          e.bin(BinaryOp::FDiv, ay, ax));
                    auto angle = e.unary(OpCode::Atan, overload, ratio);
                    auto base = e.select(swapped,
                                         e.bin(BinaryOp::FSub, half_pi, angle), angle);
                    // Both operands zero: the limiting angle is 0.
                    base = e.select(e.bin(BinaryOp::And,
                                          e.cmp(CmpPred::FCmpOEQ, ax, zero),
                                          e.cmp(CmpPred::FCmpOEQ, ay, zero)),
                                    zero, base);
                    // Both infinite: the ratio is indeterminate but the magnitude
                    // of the angle is exactly pi/4.
                    base = e.select(e.bin(BinaryOp::And,
                                          e.cmp(CmpPred::FCmpOEQ, ax, infinity),
                                          e.cmp(CmpPred::FCmpOEQ, ay, infinity)),
                                    quarter_pi, base);
                    // A negative zero x selects the left half plane, so the sign bit
                    // decides instead of a comparison.
                    auto left_half = e.cmp(CmpPred::ICmpNE,
                                           e.bin(BinaryOp::And, e.bitcast(x, shape.bit_type),
                                                 sign_mask),
                                           e.iconst(bits, 0u));
                    auto oriented = e.select(left_half,
                                             _context.strict(e.bin(BinaryOp::FSub, pi, base)),
                                             base);
                    return math_copy_sign(e, bits, oriented, y);
                });
}

// --- POW -----------------------------------------------------------------
Value MathEmitter::emit_pow() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("the DXIL `Exp`/`Log` overloads are half/float only; narrow "
                      "the value to binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto zero = e.fconst(bits, 0.0);
    auto one = e.fconst(bits, 1.0);
    if (!_context.strict_math()) {
        // Fast math: lower to the `GLSLstd450Pow` sequence of the native SPIR-V
        // backend, `exp2(log2(x) * y)` (two SFU instructions and one multiply),
        // instead of the full IEEE-754 edge-case scaffold below. `pow(x, 0)`
        // still has to be exactly 1 (`log2(0) * 0` would be a NaN); for
        // `x == 0, y > 0` the intrinsic definition already yields 0
        // (`log2(0) = -inf`, `-inf * y = -inf`, `exp2(-inf) = 0`).
        return map2(operand(0u), operand(1u), operand_type(0u), operand_type(1u),
                    [&](Value x, Value y) noexcept -> Value {
                        auto logarithm = e.unary(OpCode::Log, overload, x);
                        auto product = e.bin(BinaryOp::FMul, logarithm, y);
                        auto power = e.unary(OpCode::Exp, overload, product);
                        return e.select(e.cmp(CmpPred::FCmpOEQ, y, zero), one, power);
                    });
    }
    auto minus_one = e.fconst(bits, -1.0);
    auto half = e.fconst(bits, 0.5);
    auto infinity = e.fconst(bits, std::numeric_limits<double>::infinity());
    // `y` is an integer, and `y / 2` is a half-integer exactly when `y` is odd.
    auto is_odd_integer = [&](Value y) noexcept {
        auto integral = e.cmp(CmpPred::FCmpOEQ, y,
                              e.unary(OpCode::Round_z, overload, y));
        auto half_value = _context.strict(e.bin(BinaryOp::FMul, y, half));
        auto odd = e.cmp(CmpPred::FCmpOEQ,
                         e.bin(BinaryOp::FSub,
                               e.fabs(bits, overload, half_value),
                               e.unary(OpCode::Round_ni, overload,
                                       e.fabs(bits, overload, half_value))),
                         half);
        return e.bin(BinaryOp::And, integral, odd);
    };
    return map2(operand(0u), operand(1u), operand_type(0u), operand_type(1u),
                [&](Value x, Value y) noexcept -> Value {
                    auto magnitude = e.fabs(bits, overload, x);
                    auto odd_y = is_odd_integer(y);
                    auto y_is_infinite = e.cmp(CmpPred::FCmpOEQ,
                                               e.fabs(bits, overload, y), infinity);
                    auto negative_base = e.cmp(CmpPred::FCmpOLT, x, zero);
                    // |x|^y from the base-2 intrinsic, then the sign rule for a
                    // negative base with an odd integral exponent.
                    auto logarithm = e.unary(OpCode::Log, overload, magnitude);
                    auto magnitude_result = e.unary(
                        OpCode::Exp, overload,
                        _context.strict(e.bin(BinaryOp::FMul, logarithm, y)));
                    auto result = e.select(e.bin(BinaryOp::And, negative_base, odd_y),
                                          e.fneg(magnitude_result),
                                          magnitude_result);
                    // Infinite exponent: |x| > 1 diverges, |x| < 1 collapses, and
                    // |x| == 1 stays exactly 1.
                    auto abs_above_one = e.cmp(CmpPred::FCmpOGT, magnitude, one);
                    auto abs_is_one = e.cmp(CmpPred::FCmpOEQ, magnitude, one);
                    auto positive_exponent = e.cmp(CmpPred::FCmpOGT, y, zero);
                    auto huge = e.select(abs_above_one, infinity, zero);
                    auto tiny = e.select(abs_above_one, zero, infinity);
                    result = e.select(y_is_infinite,
                                      e.select(abs_is_one, one,
                                               e.select(positive_exponent, huge, tiny)),
                                      result);
                    // A finite negative base with a non-integral exponent is a
                    // domain error.
                    auto non_integral_y = e.cmp(CmpPred::FCmpONE, y,
                                                e.unary(OpCode::Round_z, overload, y));
                    result = e.select(e.bin(BinaryOp::And, negative_base, non_integral_y),
                                      e.nan(bits), result);
                    // x == ±0: |x|^y is already 0 (y > 0) or +inf (y < 0); only the
                    // signed-zero / signed-infinity rule for odd integral y and the
                    // sign of the base need restoring.
                    auto x_is_zero = e.cmp(CmpPred::FCmpOEQ, magnitude, zero);
                    auto zero_positive = e.select(odd_y, math_copy_sign(e, bits, zero, x), zero);
                    auto zero_negative = e.select(odd_y, math_copy_sign(e, bits, infinity, x),
                                                  infinity);
                    result = e.select(x_is_zero,
                                      e.select(positive_exponent, zero_positive,
                                               zero_negative),
                                      result);
                    // pow(x, 0) == 1, pow(1, y) == 1 and pow(-1, ±inf) == 1 hold for
                    // every operand, NaN included.
                    result = e.select(e.cmp(CmpPred::FCmpOEQ, y, zero), one, result);
                    result = e.select(e.cmp(CmpPred::FCmpOEQ, x, one), one, result);
                    result = e.select(e.bin(BinaryOp::And,
                                            e.cmp(CmpPred::FCmpOEQ, x, minus_one),
                                            y_is_infinite),
                                      one, result);
                    // A NaN operand propagates unless a rule above proved an exact
                    // value.
                    auto is_nan = e.bin(BinaryOp::Or,
                                        e.cmp(CmpPred::FCmpUNO, x, x),
                                        e.cmp(CmpPred::FCmpUNO, y, y));
                    auto undefined = e.bin(BinaryOp::And, is_nan,
                                           e.cmp(CmpPred::FCmpUNE, y, zero));
                    return e.select(undefined, e.nan(bits), result);
                });
}

// --- POW_INT -------------------------------------------------------------
Value MathEmitter::emit_pow_int() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL has no integer-exponent power helper for binary64; "
                      "narrow the value to binary32 first");
    }
    auto exponent_type = operand_type(1u);
    auto exponent_shape = make_math_int_shape(_context.builder(), exponent_type);
    if (!exponent_shape.valid()) {
        return reject("the exponent must be a 16/32/64-bit integer");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto exponent_bits = exponent_shape.bits;
    auto is_signed = exponent_shape.is_signed;
    auto one = e.fconst(bits, 1.0);
    return map2(operand(0u), operand(1u), _result_type, exponent_type,
                [&](Value base, Value exponent) noexcept -> Value {
                    // Exponentiation by squaring over the unsigned magnitude so
                    // `INT_MIN` has no signed-overflow undefined behavior; the sign
                    // selects the reciprocal afterwards.
                    auto magnitude = exponent;
                    auto negative = Value{};
                    if (is_signed) {
                        negative = e.cmp(CmpPred::ICmpSLT, exponent,
                                         e.iconst(exponent_bits, 0u));
                        magnitude = e.select(negative,
                                             e.bin(BinaryOp::Sub,
                                                   e.iconst(exponent_bits, 0u), exponent),
                                             exponent);
                    }
                    auto result = one;
                    auto factor = base;
                    for (auto bit = uint32_t{0u}; bit < exponent_bits; ++bit) {
                        auto set = e.cmp(CmpPred::ICmpNE,
                                         e.bin(BinaryOp::And, magnitude,
                                               e.iconst(exponent_bits, 1ull << bit)),
                                         e.iconst(exponent_bits, 0u));
                        result = e.select(set,
                                          _context.strict(e.bin(BinaryOp::FMul, result, factor)),
                                          result);
                        factor = _context.strict(e.bin(BinaryOp::FMul, factor, factor));
                    }
                    if (is_signed) {
                        result = e.select(negative,
                                          _context.strict(e.bin(BinaryOp::FDiv, one, result)),
                                          result);
                    }
                    return result;
                });
}

// --- ERF / ERFC ----------------------------------------------------------
Value MathEmitter::emit_erf(bool complementary) noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("the DXIL `Exp`/`Sqrt` overloads are half/float only; narrow "
                      "the value to binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto zero = e.fconst(bits, 0.0);
    auto one = e.fconst(bits, 1.0);
    auto two = e.fconst(bits, 2.0);
    auto half = e.fconst(bits, 0.5);
    auto two_over_sqrt_pi = e.fconst(bits, 1.12837916709551257390);// 2 / sqrt(pi)
    auto log2_e = e.fconst(bits, 1.4426950408889634);
    return map1(operand(0u), _result_type, [&](Value x) noexcept -> Value {
        auto magnitude = e.fabs(bits, overload, x);
        // |x| <= 0.5: erf(x) = (2/sqrt(pi)) * x * sum_n (-x^2)^n / (n! (2n+1)).
        // With |x^2| <= 0.25 the ten-term truncation error is below 6e-15, i.e.
        // below one binary32 ulp of the result, and the leading `x` factor keeps
        // the relative accuracy for small |x|.
        auto u = e.fneg(_context.strict(e.bin(BinaryOp::FMul, x, x)));
        auto series = one;
        auto power = one;
        for (auto n = uint32_t{1u}; n < 10u; ++n) {
            power = _context.strict(
                e.bin(BinaryOp::FDiv,
                      e.bin(BinaryOp::FMul, power, u),
                      e.fconst(bits, static_cast<double>(n))));
            series = e.bin(BinaryOp::FAdd, series,
                           e.bin(BinaryOp::FDiv, power,
                                 e.fconst(bits, static_cast<double>(2u * n + 1u))));
        }
        // The series is evaluated on |x| so `magnitude_erf` is an unsigned
        // magnitude; `erf` restores the sign afterwards and `erfc` needs the
        // unsigned value.
        auto magnitude_series = one;
        auto magnitude_power = one;
        auto u_magnitude = e.fneg(_context.strict(e.bin(BinaryOp::FMul, magnitude, magnitude)));
        for (auto n = uint32_t{1u}; n < 10u; ++n) {
            magnitude_power = _context.strict(
                e.bin(BinaryOp::FDiv,
                      e.bin(BinaryOp::FMul, magnitude_power, u_magnitude),
                      e.fconst(bits, static_cast<double>(n))));
            magnitude_series = e.bin(BinaryOp::FAdd, magnitude_series,
                                     e.bin(BinaryOp::FDiv, magnitude_power,
                                           e.fconst(bits, static_cast<double>(2u * n + 1u))));
        }
        auto small_erf = _context.strict(
            e.bin(BinaryOp::FMul,
                  e.bin(BinaryOp::FMul, two_over_sqrt_pi, magnitude), magnitude_series));
        // |x| > 0.5: Abramowitz & Stegun 7.1.26 for erfc, whose absolute error is
        // below 1.5e-7 and whose result is O(1) there.
        auto t = _context.strict(e.bin(BinaryOp::FDiv, one,
                                       e.bin(BinaryOp::FAdd, one,
                                             e.bin(BinaryOp::FMul, magnitude,
                                                   e.fconst(bits, 0.3275911)))));
        auto poly = e.fconst(bits, 1.061405429);
        for (auto coefficient : {-1.453152027, 1.421413741, -0.284496736, 0.254829592}) {
            poly = _context.strict(e.bin(BinaryOp::FAdd,
                                         e.bin(BinaryOp::FMul, poly, t),
                                         e.fconst(bits, coefficient)));
        }
        poly = _context.strict(e.bin(BinaryOp::FMul, poly, t));
        auto decay = e.unary(OpCode::Exp, overload,
                             _context.strict(e.bin(BinaryOp::FMul,
                                                   e.fneg(
                                                         e.bin(BinaryOp::FMul, magnitude, magnitude)),
                                                   log2_e)));
        auto large_erfc = _context.strict(e.bin(BinaryOp::FMul, poly, decay));
        auto large_erf = _context.strict(e.bin(BinaryOp::FSub, one, large_erfc));
        auto magnitude_erf = e.select(e.cmp(CmpPred::FCmpOLE, magnitude, half),
                                      small_erf, large_erf);
        if (!complementary) {
            return e.select(e.cmp(CmpPred::FCmpOEQ, magnitude, zero), x,
                            math_copy_sign(e, bits, magnitude_erf, x));
        }
        // erfc(x) = 1 - erf(x) for x >= 0 and 2 - erfc(-x) below it.
        auto positive_erfc = _context.strict(e.bin(BinaryOp::FSub, one, magnitude_erf));
        auto negative_erfc = _context.strict(e.bin(BinaryOp::FSub, two, positive_erfc));
        return e.select(e.cmp(CmpPred::FCmpOLT, x, zero), negative_erfc, positive_erfc);
    });
}

// --- EXPM1 ---------------------------------------------------------------
Value MathEmitter::emit_expm1() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("the DXIL `Exp` overload is half/float only; narrow the "
                      "value to binary32 first");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto log2_e = e.fconst(bits, 1.4426950408889634);
    // `ln(2)` split so `x - k * ln2` is exact to well below one ulp.
    auto ln2_hi = e.fconst(bits, 0.693145751953125);
    auto ln2_lo = e.fconst(bits, 1.428606765330187045e-06);
    auto one = e.fconst(bits, 1.0);
    return map1(operand(0u), _result_type, [&](Value x) noexcept -> Value {
        // Range reduction: k = rint(x * log2(e)), r = x - k*ln2 with |r| < ln2/2.
        auto k = e.unary(OpCode::Round_ne, overload,
                         _context.strict(e.bin(BinaryOp::FMul, x, log2_e)));
        auto reduced = _context.strict(
            e.bin(BinaryOp::FSub,
                  _context.strict(e.bin(BinaryOp::FSub, x,
                                        _context.strict(e.bin(BinaryOp::FMul, k, ln2_hi)))),
                  _context.strict(e.bin(BinaryOp::FMul, k, ln2_lo))));
        // expm1(r) = r + r^2/2 + r^3/6 + ...; `term_n = term_{n-1} * r / n`.
        auto series = reduced;
        auto term = reduced;
        for (auto n = uint32_t{2u}; n <= 9u; ++n) {
            term = _context.strict(
                e.bin(BinaryOp::FDiv,
                      e.bin(BinaryOp::FMul, term, reduced),
                      e.fconst(bits, static_cast<double>(n))));
            series = e.bin(BinaryOp::FAdd, series, term);
        }
        // expm1(x) = (2^k - 1) + 2^k * expm1(r) never subtracts nearly equal O(1)
        // values, so the small-|x| regime keeps its full relative accuracy.
        auto exponent = e.unary(OpCode::Exp, overload, k);
        return _context.strict(
            e.bin(BinaryOp::FAdd,
                  e.bin(BinaryOp::FSub, exponent, one),
                  _context.strict(e.bin(BinaryOp::FMul, exponent, series))));
    });
}

// --- LDEXP ---------------------------------------------------------------
Value MathEmitter::emit_ldexp() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || !shape.has_native_float_op()) {
        return reject("DXIL has no binary64 exponent-scaling helper; narrow the "
                      "value to binary32 first");
    }
    auto exponent_type = operand_type(1u);
    auto exponent_shape = make_math_int_shape(_context.builder(),
                                              dxil_scalar_element(exponent_type));
    if (!exponent_shape.valid()) {
        return reject("the exponent must be a 16/32/64-bit integer");
    }
    auto e = helper();
    auto bits = shape.bits;
    auto overload = shape.value_type;
    auto zero = e.fconst(bits, 0.0);
    auto infinity = e.fconst(bits, std::numeric_limits<double>::infinity());
    auto i32 = e.b.make_int_type(32u);
    auto max_step = bits == 16u ? 15 : 127;
    auto min_step = bits == 16u ? -14 : -126;
    auto bias = bits == 16u ? 15 : 127;
    auto sat_limit = 3 * max_step;
    auto exponent_bits = exponent_shape.bits;
    auto is_signed_exponent = exponent_shape.is_signed;
    return map2(operand(0u), operand(1u), _result_type, exponent_type,
                [&](Value x, Value raw_exponent) noexcept -> Value {
                    // Saturate the exponent to `[-sat_limit, +sat_limit]` in its
                    // own width and signedness before narrowing/widening to signed
                    // i32, so large unsigned 32/64-bit exponents never wrap negative
                    // and extreme signed 64-bit exponents saturate cleanly.
                    auto exponent = raw_exponent;
                    if (exponent_bits < 32u) {
                        exponent = e.cast(is_signed_exponent ? CastOp::SExt : CastOp::ZExt,
                                          exponent, i32);
                    } else if (exponent_bits == 32u) {
                        if (!is_signed_exponent) {
                            auto hi = e.iconst(32u, static_cast<uint64_t>(sat_limit));
                            exponent = e.select(e.cmp(CmpPred::ICmpUGT, exponent, hi), hi, exponent);
                        }
                    } else {
                        auto hi = e.iconst(64u, static_cast<uint64_t>(sat_limit));
                        if (is_signed_exponent) {
                            auto lo = e.iconst(64u, static_cast<uint64_t>(static_cast<int64_t>(-sat_limit)));
                            exponent = e.select(e.cmp(CmpPred::ICmpSGT, exponent, hi), hi, exponent);
                            exponent = e.select(e.cmp(CmpPred::ICmpSLT, exponent, lo), lo, exponent);
                        } else {
                            exponent = e.select(e.cmp(CmpPred::ICmpUGT, exponent, hi), hi, exponent);
                        }
                        exponent = e.cast(CastOp::Trunc, exponent, i32);
                    }
                    auto clamped_step = [&](int32_t low_bound) noexcept {
                        auto clamped = e.binary(OpCode::IMax, i32, exponent,
                                                e.iconst(32u, static_cast<uint32_t>(low_bound)));
                        return e.binary(OpCode::IMin, i32, clamped,
                                        e.iconst(32u, static_cast<uint32_t>(max_step)));
                    };
                    // Three scaling steps whose sub-exponents stay in [min_step, max_step]
                    // (biased exponent in [1, 2*bias]) so every intermediate multiplier
                    // is a normal power of two (never biased exponent 0 == 0.0f).
                    auto step1 = clamped_step(min_step);
                    auto remaining = e.bin(BinaryOp::Sub, exponent, step1);
                    auto step2 = e.binary(OpCode::IMax, i32, remaining,
                                          e.iconst(32u, static_cast<uint32_t>(min_step)));
                    step2 = e.binary(OpCode::IMin, i32, step2,
                                     e.iconst(32u, static_cast<uint32_t>(max_step)));
                    auto step3 = e.bin(BinaryOp::Sub, remaining, step2);
                    step3 = e.binary(OpCode::IMax, i32, step3,
                                     e.iconst(32u, static_cast<uint32_t>(min_step)));
                    step3 = e.binary(OpCode::IMin, i32, step3,
                                     e.iconst(32u, static_cast<uint32_t>(max_step)));
                    auto scale = [&](Value step) noexcept {
                        return math_scaled_power_of_two(e, bits,
                                                   e.bin(BinaryOp::Add, step,
                                                         e.iconst(32u,
                                                                  static_cast<uint32_t>(bias))));
                    };
                    auto result = _context.strict(
                        e.bin(BinaryOp::FMul,
                              _context.strict(
                                  e.bin(BinaryOp::FMul,
                                        _context.strict(e.bin(BinaryOp::FMul, x, scale(step1))),
                                        scale(step2))),
                              scale(step3)));
                    // ldexp only scales a finite non-zero value: ±0, ±inf and NaN
                    // pass through unchanged.
                    auto passthrough = e.bin(BinaryOp::Or,
                                             e.cmp(CmpPred::FCmpOEQ, x, zero),
                                             e.cmp(CmpPred::FCmpUNO, x, x));
                    passthrough = e.bin(BinaryOp::Or, passthrough,
                                        e.cmp(CmpPred::FCmpOEQ,
                                              e.fabs(bits, overload, x), infinity));
                    return e.select(passthrough, x, result);
                });
}

// --- CROSS ---------------------------------------------------------------
Value MathEmitter::emit_cross() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    if (!shape.valid() || lane_count() != 3u) {
        return reject("cross requires an exact three-lane float vector");
    }
    auto e = helper();
    auto lanes = math_operand_lanes(_context, operand(0u), operand_type(0u), 3u);
    auto others = math_operand_lanes(_context, operand(1u), operand_type(1u), 3u);
    if (lanes.size() != 3u || others.size() != 3u || !lanes[0] || !others[0]) {
        return fail("the cross-product operand is not available");
    }
    auto product = [&](Value l, Value r) noexcept {
        return _context.strict(e.bin(BinaryOp::FMul, l, r));
    };
    auto difference = [&](Value l, Value r) noexcept {
        return _context.strict(e.bin(BinaryOp::FSub, l, r));
    };
    std::array<Value, 3u> components{
        difference(product(lanes[1], others[2]), product(lanes[2], others[1])),
        difference(product(lanes[2], others[0]), product(lanes[0], others[2])),
        difference(product(lanes[0], others[1]), product(lanes[1], others[0]))};
    return _context.assemble_lanes(_result_dxil_type,
                                   math_span_of(components.data(), components.size()));
}

// --- DOT / LENGTH / LENGTH_SQUARED / NORMALIZE ---------------------------
Value MathEmitter::emit_dot() noexcept {
    auto shape = make_math_float_shape(_context.builder(),
                                      dxil_scalar_element(operand_type(0u)));
    auto lanes = operand_lane_count(0u);
    if (!shape.valid() || lanes < 2u || lanes > 4u) {
        return reject("dot requires a two-, three- or four-lane float vector");
    }
    auto lhs = operand(0u);
    auto rhs = operand(1u);
    if (!lhs || !rhs) { return fail("the dot-product operand is not available"); }
    return dot_product(shape, lanes, lhs, rhs, operand_type(0u), operand_type(1u));
}

Value MathEmitter::emit_length(bool squared) noexcept {
    auto shape = make_math_float_shape(_context.builder(),
                                      dxil_scalar_element(operand_type(0u)));
    auto lanes = operand_lane_count(0u);
    if (!shape.valid() || lanes < 1u) {
        return reject("the operand must be a floating-point scalar or vector");
    }
    if (!shape.has_native_float_op()) {
        return reject("DXIL `Sqrt` is half/float only; narrow the value to "
                      "binary32 first");
    }
    auto value = operand(0u);
    if (!value) { return fail("the length operand is not available"); }
    auto *value_type = operand_type(0u);
    auto squared_value = dot_product(shape, lanes, value, value, value_type,
                                     value_type);
    if (!squared_value) { return fail("failed to emit the squared length"); }
    if (squared) { return squared_value; }
    return helper().unary(OpCode::Sqrt, shape.value_type, squared_value);
}

Value MathEmitter::emit_normalize() noexcept {
    auto shape = make_math_float_shape(_context.builder(),
                                      dxil_scalar_element(operand_type(0u)));
    auto lanes = operand_lane_count(0u);
    if (!shape.valid() || lanes < 1u) {
        return reject("the operand must be a floating-point scalar or vector");
    }
    if (!shape.has_native_float_op()) {
        return reject("DXIL `Sqrt` is half/float only; narrow the value to "
                      "binary32 first");
    }
    auto e = helper();
    auto value = operand(0u);
    if (!value) { return fail("the normalize operand is not available"); }
    auto *value_type = operand_type(0u);
    auto squared_value = dot_product(shape, lanes, value, value, value_type,
                                     value_type);
    if (!squared_value) { return fail("failed to emit the normalize length"); }
    auto length = e.unary(OpCode::Sqrt, shape.value_type, squared_value);
    auto reciprocal = _context.strict(
        e.bin(BinaryOp::FDiv, e.fconst(shape.bits, 1.0), length));
    // `v * (1 / length(v))`, the frozen dot/sqrt policy of the host `normalize`.
    return map1(value, _result_type, [&](Value component) noexcept {
        return _context.strict(e.bin(BinaryOp::FMul, component, reciprocal));
    });
}

// --- FACEFORWARD / REFLECT -----------------------------------------------
Value MathEmitter::emit_faceforward() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    auto lanes = lane_count();
    if (!shape.valid() || lanes < 2u) {
        return reject("faceforward requires a float vector");
    }
    auto e = helper();
    auto n = operand(0u);
    auto i = operand(1u);
    auto n_ref = operand(2u);
    if (!n || !i || !n_ref) { return fail("the faceforward operand is not available"); }
    // `faceforward(n, i, n_ref) == dot(n_ref, i) < 0 ? n : -n`
    auto dot = dot_product(shape, lanes, n_ref, i, operand_type(2u), operand_type(1u));
    if (!dot) { return fail("failed to emit the faceforward dot product"); }
    auto negative = e.cmp(CmpPred::FCmpOLT, dot, e.fconst(shape.bits, 0.0));
    return map1(n, _result_type, [&](Value component) noexcept {
        return e.select(negative, component, e.fneg(component));
    });
}

Value MathEmitter::emit_reflect() noexcept {
    auto shape = make_math_float_shape(_context.builder(), _element);
    auto lanes = lane_count();
    if (!shape.valid() || lanes < 2u) {
        return reject("reflect requires a float vector");
    }
    auto e = helper();
    auto i = operand(0u);
    auto n = operand(1u);
    if (!i || !n) { return fail("the reflect operand is not available"); }
    // `reflect(i, n) == i - 2 * dot(n, i) * n`
    auto dot = dot_product(shape, lanes, n, i, operand_type(1u), operand_type(0u));
    if (!dot) { return fail("failed to emit the reflect dot product"); }
    auto twice = _context.strict(e.bin(BinaryOp::FMul, e.fconst(shape.bits, 2.0), dot));
    return map2(i, n, operand_type(0u), operand_type(1u),
                [&](Value incident, Value normal) noexcept {
                    auto scaled = _context.strict(e.bin(BinaryOp::FMul, twice, normal));
                    return _context.strict(e.bin(BinaryOp::FSub, incident, scaled));
                });
}

// --- REDUCE_SUM / PRODUCT / MIN / MAX ------------------------------------
Value MathEmitter::emit_reduce() noexcept {
    // The result is the scalar element, so the lane count comes from the operand.
    auto lanes = operand_lane_count(0u);
    if (lanes == 0u) { return reject("the operand has no lane"); }
    auto e = helper();
    auto source = operand(0u);
    if (!source) { return fail("the reduction operand is not available"); }
    if (lanes == 1u) { return source; }
    auto shape = make_math_float_shape(_context.builder(), _element);
    auto int_shape = make_math_int_shape(_context.builder(), _element);
    auto *source_type = operand_type(0u);
    // An 8-bit lane is widened to its canonical 32-bit image before the
    // accumulation, so every `dx.op` reduction below keeps a legal overload.
    auto widen_lane = [&](Value value) noexcept -> Value {
        return int_shape.is_byte ?
                   _context.widen_8bit_to_word(value, int_shape.element) :
                   value;
    };
    auto accumulator = widen_lane(lane_of(source, source_type, 0u));
    if (!accumulator) { return fail("failed to extract a reduction lane"); }
    for (auto index = uint32_t{1u}; index < lanes; ++index) {
        auto lane = widen_lane(lane_of(source, source_type, index));
        if (!lane) { return fail("failed to extract a reduction lane"); }
        if (shape.valid()) {
            if (_op == xir::ArithmeticOp::REDUCE_MIN) {
                accumulator = e.binary(OpCode::FMin, shape.value_type, accumulator, lane);
            } else if (_op == xir::ArithmeticOp::REDUCE_MAX) {
                accumulator = e.binary(OpCode::FMax, shape.value_type, accumulator, lane);
            } else {
                accumulator = _context.strict(
                    e.bin(_op == xir::ArithmeticOp::REDUCE_SUM ? BinaryOp::FAdd :
                                                                 BinaryOp::FMul,
                          accumulator, lane));
            }
        } else if (int_shape.valid()) {
            auto min_op = int_shape.is_signed ? OpCode::IMin : OpCode::UMin;
            auto max_op = int_shape.is_signed ? OpCode::IMax : OpCode::UMax;
            if (_op == xir::ArithmeticOp::REDUCE_MIN) {
                accumulator = e.binary(min_op, int_shape.value_type, accumulator, lane);
            } else if (_op == xir::ArithmeticOp::REDUCE_MAX) {
                accumulator = e.binary(max_op, int_shape.value_type, accumulator, lane);
            } else {
                accumulator = e.bin(_op == xir::ArithmeticOp::REDUCE_SUM ?
                                        BinaryOp::Add :
                                        BinaryOp::Mul,
                                    accumulator, lane);
            }
        } else {
            return reject("the element type is neither floating-point nor integer");
        }
        if (!accumulator) { return fail("failed to reduce a lane"); }
    }
    return accumulator;
}

// --- DOT2ADD -------------------------------------------------------------
Value MathEmitter::emit_dot2add() noexcept {
    auto builder = &_context.builder();
    auto accumulator = operand(2u);
    auto lhs = operand(0u);
    auto rhs = operand(1u);
    if (!accumulator || !lhs || !rhs) { return fail("the dot2add operand is not available"); }
    // `dx.op.dot2AddHalf` takes the accumulator first and the four binary16
    // components of both half2 operands afterwards.
    std::array<Value, 5u> args{
        accumulator,
        builder->create_extract_element(lhs, builder->make_int_constant(32u, 0u)),
        builder->create_extract_element(lhs, builder->make_int_constant(32u, 1u)),
        builder->create_extract_element(rhs, builder->make_int_constant(32u, 0u)),
        builder->create_extract_element(rhs, builder->make_int_constant(32u, 1u))};
    auto result = builder->create_dxil_op(OpCode::Dot2AddHalf,
                                          builder->make_float_type(32u),
                                          math_span_of(args.data(), args.size()));
    // A `dx.op.dot2AddHalf` module depends on the SM 6.4 binary16 dot-product
    // capability, so the artifact advertises it.
    _context.record_required_feature(DxilTargetFeatureMask::Dot2AddHalf);
    if (!result) {
        return fail("failed to emit 'dx.op.dot2AddHalf' (it requires shader model "
                    "6.4+ and the Dot2AddHalf device feature)");
    }
    return _context.strict(result);
}

// --- DOT4X8 / DOT4X8_U / DOT4X8_SU ---------------------------------------
Value MathEmitter::emit_dot4x8() noexcept {
    auto e = helper();
    auto result_is_unsigned = _op == xir::ArithmeticOp::DOT4X8_U;
    auto mixed = _op == xir::ArithmeticOp::DOT4X8_SU;
    auto accumulator = operand(2u);
    auto lhs = operand(0u);
    auto rhs = operand(1u);
    if (!accumulator || !lhs || !rhs) { return fail("the dot4x8 operand is not available"); }
    auto i32 = e.b.make_int_type(32u);
    if (!mixed) {
        // `dx.op.dot4Add{I8,U8}Packed` take the accumulator first, then the two
        // packed 4x8-bit words.
        auto op = result_is_unsigned ? OpCode::Dot4AddU8Packed : OpCode::Dot4AddI8Packed;
        std::array<Value, 3u> args{accumulator, lhs, rhs};
        auto result = e.b.create_dxil_op(op, i32, math_span_of(args.data(), args.size()));
        // The packed `dot4Add{I8,U8}Packed` form needs the SM 6.4 packed-integer
        // dot-product capability; the software mixed form below needs nothing.
        _context.record_required_feature(DxilTargetFeatureMask::Dot4AddPacked);
        if (!result) {
            return fail("failed to emit the packed integer dot product (it requires "
                        "shader model 6.4+ and the Dot4AddPacked device feature)");
        }
        return _context.strict(result);
    }
    // No native mixed signed-by-unsigned form exists: unpack the four lanes of
    // both words, sign-extend the *a* lanes only, multiply in 32 bits and
    // accumulate with 32-bit wrapping.
    auto total = accumulator;
    for (auto lane = uint32_t{0u}; lane < 4u; ++lane) {
        auto shift = e.iconst(32u, lane * 8u);
        auto a_lane = e.cast(CastOp::Trunc, e.bin(BinaryOp::LShr, lhs, shift), i32);
        a_lane = e.bin(BinaryOp::AShr,
                       e.bin(BinaryOp::Shl, a_lane, e.iconst(32u, 24u)),
                       e.iconst(32u, 24u));
        auto b_lane = e.bin(BinaryOp::And,
                            e.bin(BinaryOp::LShr, rhs, shift), e.iconst(32u, 0xffu));
        total = e.bin(BinaryOp::Add, total, e.bin(BinaryOp::Mul, a_lane, b_lane));
        if (!total) { return fail("failed to emit the mixed integer dot product"); }
    }
    return _context.strict(total);
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------
Value MathEmitter::emit() noexcept {
    switch (_op) {
        case xir::ArithmeticOp::ALL:
        case xir::ArithmeticOp::ANY: return emit_boolean_reduction();
        case xir::ArithmeticOp::BINARY_ROTATE_LEFT: return emit_rotate(true);
        case xir::ArithmeticOp::BINARY_ROTATE_RIGHT: return emit_rotate(false);
        case xir::ArithmeticOp::CLZ:
        case xir::ArithmeticOp::CTZ:
        case xir::ArithmeticOp::POPCOUNT:
        case xir::ArithmeticOp::REVERSE: return emit_bit_count();
        case xir::ArithmeticOp::ISNAN:
        case xir::ArithmeticOp::ISINF: return emit_float_classification();
        case xir::ArithmeticOp::COPYSIGN: return emit_copy_sign();
        case xir::ArithmeticOp::CLAMP:
        case xir::ArithmeticOp::SATURATE: return emit_clamp_saturate();
        case xir::ArithmeticOp::LERP: return emit_lerp();
        case xir::ArithmeticOp::STEP: return emit_step();
        case xir::ArithmeticOp::SMOOTHSTEP: return emit_smoothstep();
        case xir::ArithmeticOp::CEIL:
        case xir::ArithmeticOp::FLOOR:
        case xir::ArithmeticOp::TRUNC:
        case xir::ArithmeticOp::RINT:
        case xir::ArithmeticOp::ROUND: return emit_rounding();
        case xir::ArithmeticOp::FRACT: return emit_fract();
        case xir::ArithmeticOp::FMA: return emit_fma();
        case xir::ArithmeticOp::SQRT: return emit_sqrt(false);
        case xir::ArithmeticOp::RSQRT: return emit_sqrt(true);
        case xir::ArithmeticOp::EXP:
        case xir::ArithmeticOp::EXP2:
        case xir::ArithmeticOp::EXP10: return emit_exp_family();
        case xir::ArithmeticOp::LOG:
        case xir::ArithmeticOp::LOG2:
        case xir::ArithmeticOp::LOG10: return emit_log_family();
        case xir::ArithmeticOp::SIN:
        case xir::ArithmeticOp::COS:
        case xir::ArithmeticOp::TAN:
        case xir::ArithmeticOp::ASIN:
        case xir::ArithmeticOp::ACOS:
        case xir::ArithmeticOp::ATAN: return emit_trig();
        case xir::ArithmeticOp::SIN_2PI:
        case xir::ArithmeticOp::COS_2PI:
        case xir::ArithmeticOp::SINCOS_2PI: return emit_cyclic_trig();
        case xir::ArithmeticOp::SINH:
        case xir::ArithmeticOp::COSH:
        case xir::ArithmeticOp::TANH: return emit_hyperbolic();
        case xir::ArithmeticOp::ASINH:
        case xir::ArithmeticOp::ACOSH:
        case xir::ArithmeticOp::ATANH: return emit_inverse_hyperbolic();
        case xir::ArithmeticOp::ATAN2: return emit_atan2();
        case xir::ArithmeticOp::POW: return emit_pow();
        case xir::ArithmeticOp::POW_INT: return emit_pow_int();
        case xir::ArithmeticOp::ERF: return emit_erf(false);
        case xir::ArithmeticOp::ERFC: return emit_erf(true);
        case xir::ArithmeticOp::EXPM1: return emit_expm1();
        case xir::ArithmeticOp::LDEXP: return emit_ldexp();
        case xir::ArithmeticOp::CROSS: return emit_cross();
        case xir::ArithmeticOp::DOT: return emit_dot();
        case xir::ArithmeticOp::LENGTH: return emit_length(false);
        case xir::ArithmeticOp::LENGTH_SQUARED: return emit_length(true);
        case xir::ArithmeticOp::NORMALIZE: return emit_normalize();
        case xir::ArithmeticOp::FACEFORWARD: return emit_faceforward();
        case xir::ArithmeticOp::REFLECT: return emit_reflect();
        case xir::ArithmeticOp::REDUCE_SUM:
        case xir::ArithmeticOp::REDUCE_PRODUCT:
        case xir::ArithmeticOp::REDUCE_MIN:
        case xir::ArithmeticOp::REDUCE_MAX: return emit_reduce();
        case xir::ArithmeticOp::DOT2ADD: return emit_dot2add();
        case xir::ArithmeticOp::DOT4X8:
        case xir::ArithmeticOp::DOT4X8_U:
        case xir::ArithmeticOp::DOT4X8_SU: return emit_dot4x8();
        default: break;
    }
    return fail(luisa::format("arithmetic op '{}' is not a math op",
                              xir::to_string(_op)));
}

}// namespace

bool DxilCodegenContext::is_math_arithmetic_op(xir::ArithmeticOp op) noexcept {
    switch (op) {
        case xir::ArithmeticOp::ALL:
        case xir::ArithmeticOp::ANY:
        case xir::ArithmeticOp::BINARY_ROTATE_LEFT:
        case xir::ArithmeticOp::BINARY_ROTATE_RIGHT:
        case xir::ArithmeticOp::CLZ:
        case xir::ArithmeticOp::CTZ:
        case xir::ArithmeticOp::POPCOUNT:
        case xir::ArithmeticOp::REVERSE:
        case xir::ArithmeticOp::ISNAN:
        case xir::ArithmeticOp::ISINF:
        case xir::ArithmeticOp::COPYSIGN:
        case xir::ArithmeticOp::CLAMP:
        case xir::ArithmeticOp::SATURATE:
        case xir::ArithmeticOp::LERP:
        case xir::ArithmeticOp::STEP:
        case xir::ArithmeticOp::SMOOTHSTEP:
        case xir::ArithmeticOp::CEIL:
        case xir::ArithmeticOp::FLOOR:
        case xir::ArithmeticOp::TRUNC:
        case xir::ArithmeticOp::RINT:
        case xir::ArithmeticOp::ROUND:
        case xir::ArithmeticOp::FRACT:
        case xir::ArithmeticOp::FMA:
        case xir::ArithmeticOp::SQRT:
        case xir::ArithmeticOp::RSQRT:
        case xir::ArithmeticOp::EXP:
        case xir::ArithmeticOp::EXP2:
        case xir::ArithmeticOp::EXP10:
        case xir::ArithmeticOp::LOG:
        case xir::ArithmeticOp::LOG2:
        case xir::ArithmeticOp::LOG10:
        case xir::ArithmeticOp::SIN:
        case xir::ArithmeticOp::COS:
        case xir::ArithmeticOp::TAN:
        case xir::ArithmeticOp::ASIN:
        case xir::ArithmeticOp::ACOS:
        case xir::ArithmeticOp::ATAN:
        case xir::ArithmeticOp::SINH:
        case xir::ArithmeticOp::COSH:
        case xir::ArithmeticOp::TANH:
        case xir::ArithmeticOp::ASINH:
        case xir::ArithmeticOp::ACOSH:
        case xir::ArithmeticOp::ATANH:
        case xir::ArithmeticOp::ATAN2:
        case xir::ArithmeticOp::POW:
        case xir::ArithmeticOp::POW_INT:
        case xir::ArithmeticOp::ERF:
        case xir::ArithmeticOp::ERFC:
        case xir::ArithmeticOp::EXPM1:
        case xir::ArithmeticOp::LDEXP:
        case xir::ArithmeticOp::CROSS:
        case xir::ArithmeticOp::DOT:
        case xir::ArithmeticOp::LENGTH:
        case xir::ArithmeticOp::LENGTH_SQUARED:
        case xir::ArithmeticOp::NORMALIZE:
        case xir::ArithmeticOp::FACEFORWARD:
        case xir::ArithmeticOp::REFLECT:
        case xir::ArithmeticOp::REDUCE_SUM:
        case xir::ArithmeticOp::REDUCE_PRODUCT:
        case xir::ArithmeticOp::REDUCE_MIN:
        case xir::ArithmeticOp::REDUCE_MAX:
        case xir::ArithmeticOp::DOT2ADD:
        case xir::ArithmeticOp::DOT4X8:
        case xir::ArithmeticOp::DOT4X8_U:
        case xir::ArithmeticOp::DOT4X8_SU: return true;
        // Cyclic trig: sin/cos of an angle measured in turns.
        case xir::ArithmeticOp::SIN_2PI:
        case xir::ArithmeticOp::COS_2PI:
        case xir::ArithmeticOp::SINCOS_2PI: return true;
        default: return false;
    }
}

luisa::dxil::ValueId DxilCodegenContext::emit_math_arithmetic(
    const xir::Instruction *instruction) noexcept {
    if (instruction == nullptr) { return {}; }
    MathEmitter emitter{*this, instruction};
    auto result = emitter.emit();
    // M4d-1: a math helper computed an 8-bit result in its 32-bit working form
    // (no `i8` intrinsic overload exists), so it is narrowed exactly once here.
    auto *result_type = instruction->type();
    if (result && dxil_is_8bit_integer(dxil_scalar_element(result_type))) {
        result = narrow_working_to_register(result, result_type);
    }
    // M4d-2: a math helper computed a BF16 result at binary32 (the payload has no
    // `f16` overload), so it is narrowed exactly once here - after the full-precision
    // sequence, never between the steps.
    if (result && dxil_has_bfloat16_element(result_type)) {
        result = emit_f32_to_bf16(result, result_type);
    }
    if (!result) {
        add_error_at(instruction,
                     emitter.error().empty() ?
                         luisa::format("failed to emit arithmetic op '{}'",
                                       xir::to_string(
                                           static_cast<const xir::ArithmeticInst *>(instruction)->op())) :
                         emitter.error());
    }
    return result;
}

luisa::dxil::ValueId DxilCodegenContext::emit_float_remainder(
    const xir::Instruction *instruction) noexcept {
    auto *arith = static_cast<const xir::ArithmeticInst *>(instruction);
    auto *type = arith->type();
    auto *element = dxil_scalar_element(type);
    // M4d-2: a BF16 remainder is computed on the exactly widened binary32 operands
    // and narrowed once at the end (the C `fmod` of two BF16 values is exactly
    // representable in binary32, so only the final narrowing rounds).
    auto bf16_result = dxil_has_bfloat16_element(type);
    auto shape = make_math_float_shape(_builder, bf16_result ? Type::of<float>() : element);
    if (!shape.valid()) {
        add_error_at(instruction, "the floating-point remainder requires a float "
                                  "scalar or vector result");
        return {};
    }
    if (arith->operand_count() < 2u) {
        add_error_at(instruction, "the floating-point remainder needs two operands");
        return {};
    }
    auto *lhs_type = arith->operand(0u) == nullptr ? nullptr : arith->operand(0u)->type();
    auto *rhs_type = arith->operand(1u) == nullptr ? nullptr : arith->operand(1u)->type();
    auto lhs = emit_value(arith->operand(0u));
    auto rhs = emit_value(arith->operand(1u));
    if (!lhs || !rhs) {
        add_error_at(instruction, "the floating-point remainder operand is not available");
        return {};
    }
    if (dxil_has_bfloat16_element(lhs_type)) { lhs = emit_bf16_to_f32(lhs, lhs_type); }
    if (dxil_has_bfloat16_element(rhs_type)) { rhs = emit_bf16_to_f32(rhs, rhs_type); }
    if (!lhs || !rhs) {
        add_error_at(instruction, "failed to widen a bfloat16 remainder operand");
        return {};
    }
    auto e = MathEmit{_builder, this};
    auto emit_scalar = [&](Value x, Value y) noexcept -> Value {
        if (shape.bits == 16u) {
            // A binary16 value and the exact remainder of two of them are both
            // exactly representable in binary32, so widening, reducing and
            // narrowing cannot round.
            auto wide_x = _builder.create_cast(CastOp::FPExt, x, shape.work_type);
            auto wide_y = _builder.create_cast(CastOp::FPExt, y, shape.work_type);
            auto wide = math_exact_remainder(e, math_remainder_format(32u), wide_x, wide_y);
            if (!wide) { return {}; }
            return _builder.create_cast(CastOp::FPTrunc, wide, shape.value_type);
        }
        return math_exact_remainder(e, math_remainder_format(shape.bits), x, y);
    };
    auto lanes = dxil_lane_count(type);
    auto work_type = bf16_result ?
                         (lanes <= 1u ?
                              _builder.make_float_type(32u) :
                              _builder.make_vector_type(_builder.make_float_type(32u), lanes)) :
                         _types.register_type(type);
    // Every scalar lane's remainder is emitted as a raw-CFG loop (header/body/
    // done) spliced into the XIR block being emitted. Record the final lane's
    // `done` continuation as the block exit so downstream XIR PHIs name the real
    // post-loop block.
    auto record_block_exit = [&]() noexcept {
        if (_current_xir_block != nullptr) {
            _block_exits.insert_or_assign(_current_xir_block, _builder.build_point());
        }
    };
    if (lanes <= 1u) {
        auto result = emit_scalar(lhs, rhs);
        if (!result) {
            add_error_at(instruction, "failed to emit the exact floating-point remainder");
            return {};
        }
        auto final_result = bf16_result ? emit_f32_to_bf16(result, type) : result;
        record_block_exit();
        return final_result;
    }
    luisa::vector<Value> assembled;
    assembled.reserve(lanes);
    for (auto i = uint32_t{0u}; i < lanes; ++i) {
        auto index = _builder.make_int_constant(32u, i);
        auto x = _builder.create_extract_element(lhs, index);
        auto y = _builder.create_extract_element(rhs, index);
        auto lane = emit_scalar(x, y);
        if (!lane) {
            add_error_at(instruction, "failed to emit the exact floating-point remainder");
            return {};
        }
        assembled.emplace_back(lane);
    }
    auto result = assemble_lanes(work_type,
                                 luisa::span<const Value>{assembled.data(), assembled.size()});
    if (!result) { return {}; }
    auto final_result = bf16_result ? emit_f32_to_bf16(result, type) : result;
    record_block_exit();
    return final_result;
}

}// namespace lc::dxil