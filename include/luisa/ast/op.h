#pragma once

#ifndef LUISA_AST_OP_H
#define LUISA_AST_OP_H

#include <bitset>

#include <luisa/core/stl/iterator.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/magic_enum.h>

namespace luisa::compute {

class Type;

/**
 * @brief Enum of unary operations.
 * 
 * Note: We deliberately support *NO* pre and postfix inc/dec operators to avoid possible abuse
 */
enum struct UnaryOp : uint32_t {
    PLUS,   // +x
    MINUS,  // -x
    NOT,    // !x
    BIT_NOT,// ~x
};

/**
 * @brief Enum of binary operations
 * 
 */
enum struct BinaryOp : uint32_t {

    // arithmetic
    ADD,
    SUB,
    MUL,
    DIV,
    MOD,
    BIT_AND,
    BIT_OR,
    BIT_XOR,
    SHL,
    SHR,
    AND,
    OR,

    // relational
    LESS,
    GREATER,
    LESS_EQUAL,
    GREATER_EQUAL,
    EQUAL,
    NOT_EQUAL
};

struct TypePromotion {
    const Type *lhs{nullptr};
    const Type *rhs{nullptr};
    const Type *result{nullptr};
};

[[nodiscard]] LUISA_AST_API TypePromotion promote_types(BinaryOp op, const Type *lhs, const Type *rhs) noexcept;

[[nodiscard]] constexpr auto is_relational(BinaryOp op) noexcept {
    return op == BinaryOp::LESS ||
           op == BinaryOp::GREATER ||
           op == BinaryOp::LESS_EQUAL ||
           op == BinaryOp::GREATER_EQUAL ||
           op == BinaryOp::EQUAL ||
           op == BinaryOp::NOT_EQUAL;
}

[[nodiscard]] constexpr auto is_logical(BinaryOp op) noexcept {
    return op == BinaryOp::AND || op == BinaryOp::OR;
}

/**
 * @brief Enum of call operations.
 * 
 */
enum struct CallOp : uint32_t {

    CUSTOM,
    EXTERNAL,

    ALL,// (boolN)
    ANY,// (boolN)

    SELECT,  // (vecN, vecN, boolN)
    CLAMP,   // (vecN, vecN, vecN)
    SATURATE,// (vecN)
    LERP,    // (vecN, vecN, vecN)

    SMOOTHSTEP,// (vecN, vecN, vecN)
    STEP,      // (x, y): (x >= y) ? 1 : 0

    ABS,// (vecN)
    MIN,// (vecN)
    MAX,// (vecN)

    CLZ,     // (uintN)
    CTZ,     // (uintN)
    POPCOUNT,// (uintN)
    REVERSE, // (uintN)

    ISINF,// (floatN)
    ISNAN,// (floatN)

    ACOS, // (floatN)
    ACOSH,// (floatN)
    ASIN, // (floatN)
    ASINH,// (floatN)
    ATAN, // (floatN)
    ATAN2,// (floatN)
    ATANH,// (floatN)

    COS, // (floatN)
    COSH,// (floatN)
    SIN, // (floatN)
    SINH,// (floatN)
    TAN, // (floatN)
    TANH,// (floatN)

    EXP,  // (floatN)
    EXP2, // (floatN)
    EXP10,// (floatN)
    LOG,  // (floatN)
    LOG2, // (floatN)
    LOG10,// (floatN)
    POW,  // (floatN)

    SQRT, // (floatN)
    RSQRT,// (floatN)

    CEIL, // (floatN)
    FLOOR,// (floatN)
    FRACT,// (floatN)
    TRUNC,// (floatN)
    ROUND,// (floatN)

    FMA,     // (a: floatN, b: floatN, c: floatN): return a * b + c
    COPYSIGN,// (floatN, floatN)

    CROSS,         // (floatN, floatN)
    DOT,           // (floatN, floatN)
    LENGTH,        // (floatN)
    LENGTH_SQUARED,// (floatN)
    NORMALIZE,     // (floatN)
    FACEFORWARD,   // (floatN, floatN, floatN)
    REFLECT,       // (floatN, floatN)

    REDUCE_SUM,    // (floatN)
    REDUCE_PRODUCT,// (floatN)
    REDUCE_MIN,    // (floatN)
    REDUCE_MAX,    // (floatN)

    OUTER_PRODUCT,                       // (floatN | floatNxN)
    MATRIX_COMPONENT_WISE_MULTIPLICATION,// (floatNxN)
    DETERMINANT,                         // (floatNxN)
    TRANSPOSE,                           // (floatNxN)
    INVERSE,                             // (floatNxN)

    SYNCHRONIZE_BLOCK,// ()

    ATOMIC_EXCHANGE,        /// [(atomic_ref, desired) -> old]: stores desired, returns old.
    ATOMIC_COMPARE_EXCHANGE,/// [(atomic_ref, expected, desired) -> old]: stores (old == expected ? desired : old), returns old.
    ATOMIC_FETCH_ADD,       /// [(atomic_ref, val) -> old]: stores (old + val), returns old.
    ATOMIC_FETCH_SUB,       /// [(atomic_ref, val) -> old]: stores (old - val), returns old.
    ATOMIC_FETCH_AND,       /// [(atomic_ref, val) -> old]: stores (old & val), returns old.
    ATOMIC_FETCH_OR,        /// [(atomic_ref, val) -> old]: stores (old | val), returns old.
    ATOMIC_FETCH_XOR,       /// [(atomic_ref, val) -> old]: stores (old ^ val), returns old.
    ATOMIC_FETCH_MIN,       /// [(atomic_ref, val) -> old]: stores min(old, val), returns old.
    ATOMIC_FETCH_MAX,       /// [(atomic_ref, val) -> old]: stores max(old, val), returns old.

    BUFFER_VOLATILE_READ, /// same as BUFFER_READ
    BUFFER_VOLATILE_WRITE,/// same as BUFFER_WRITE

    ADDRESS_OF,// (expr) -> uint64

    BUFFER_READ,   /// [(buffer, index) -> value]: reads the index-th element in buffer
    BUFFER_WRITE,  /// [(buffer, index, value) -> void]: writes value into the index-th element of buffer
    BUFFER_SIZE,   /// [(buffer) -> size]
    BUFFER_ADDRESS,/// [(buffer) -> address]

    BYTE_BUFFER_READ,          /// [(buffer, byte_index) -> value]: reads the index-th element in buffer
    BYTE_BUFFER_VOLATILE_READ, /// [(buffer, byte_index) -> value]: reads the index-th element in buffer
    BYTE_BUFFER_WRITE,         /// [(buffer, byte_index, value) -> void]: writes value into the index-th element of buffer
    BYTE_BUFFER_VOLATILE_WRITE,/// [(buffer, byte_index, value) -> void]: writes value into the index-th element of buffer
    BYTE_BUFFER_SIZE,          /// [(buffer) -> size_bytes]

    TEXTURE_READ, /// [(texture, coord) -> value]
    TEXTURE_WRITE,/// [(texture, coord, value) -> void]
    TEXTURE_SIZE, /// [(texture) -> Vector<uint, dim>]

    BINDLESS_TEXTURE2D_SAMPLE,           // (bindless_array, index: uint, uv: float2): float4
    BINDLESS_TEXTURE2D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float2, level: float): float4
    BINDLESS_TEXTURE2D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2): float4
    BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float): float4
    BINDLESS_TEXTURE3D_SAMPLE,           // (bindless_array, index: uint, uv: float3): float4
    BINDLESS_TEXTURE3D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float3, level: float): float4
    BINDLESS_TEXTURE3D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3): float4
    BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float): float4

    BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float2, filter: uint, address: uint): float4
    BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float2, level: float, filter: uint, address: uint): float4
    BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2, filter: uint, address: uint): float4
    BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float, filter: uint, address: uint): float4
    BINDLESS_TEXTURE3D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float3, filter: uint, address: uint): float4
    BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float3, level: float, filter: uint, address: uint): float4
    BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3, filter: uint, address: uint): float4
    BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float, filter: uint, address: uint): float4

    BINDLESS_TEXTURE2D_READ,      // (bindless_array, index: uint, coord: uint2): float4
    BINDLESS_TEXTURE3D_READ,      // (bindless_array, index: uint, coord: uint3): float4
    BINDLESS_TEXTURE2D_READ_LEVEL,// (bindless_array, index: uint, coord: uint2, level: uint): float4
    BINDLESS_TEXTURE3D_READ_LEVEL,// (bindless_array, index: uint, coord: uint3, level: uint): float4
    BINDLESS_TEXTURE2D_SIZE,      // (bindless_array, index: uint): uint2
    BINDLESS_TEXTURE3D_SIZE,      // (bindless_array, index: uint): uint3
    BINDLESS_TEXTURE2D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint2
    BINDLESS_TEXTURE3D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint3

    BINDLESS_BUFFER_READ,     // (bindless_array, index: uint, elem_index: uint): expr->type()
    BINDLESS_BUFFER_WRITE,    // (bindless_array, index: uint, elem_index: uint, value: expr): void
    BINDLESS_BYTE_BUFFER_READ,// (bindless_array, index: uint, offset_bytes: uint): expr->type()
    BINDLESS_BUFFER_SIZE,     // (bindless_array, index: uint, stride: uint) -> size
    BINDLESS_BUFFER_TYPE,     // (bindless_array, index: uint) -> uint64 (type id of the element); the returned value
                              // could be compared with the value of a TypeIDExpr to examine the type of the buffer
    BINDLESS_BUFFER_ADDRESS,  // (bindless_array, index: uint) -> uint64 (address of the buffer)

    // Block-uniform typed bindless
    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE,           // (bindless_array, index: uint, uv: float2): float4
    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float2, level: float): float4
    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2): float4
    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE,           // (bindless_array, index: uint, uv: float3): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float3, level: float): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float): float4

    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float2, filter: uint, address: uint): float4
    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float2, level: float, filter: uint, address: uint): float4
    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2, filter: uint, address: uint): float4
    UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float, filter: uint, address: uint): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float3, filter: uint, address: uint): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float3, level: float, filter: uint, address: uint): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3, filter: uint, address: uint): float4
    UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float, filter: uint, address: uint): float4

    UNIFORM_BINDLESS_TEXTURE2D_READ,      // (bindless_array, index: uint, coord: uint2): float4
    UNIFORM_BINDLESS_TEXTURE3D_READ,      // (bindless_array, index: uint, coord: uint3): float4
    UNIFORM_BINDLESS_TEXTURE2D_READ_LEVEL,// (bindless_array, index: uint, coord: uint2, level: uint): float4
    UNIFORM_BINDLESS_TEXTURE3D_READ_LEVEL,// (bindless_array, index: uint, coord: uint3, level: uint): float4
    UNIFORM_BINDLESS_TEXTURE2D_SIZE,      // (bindless_array, index: uint): uint2
    UNIFORM_BINDLESS_TEXTURE3D_SIZE,      // (bindless_array, index: uint): uint3
    UNIFORM_BINDLESS_TEXTURE2D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint2
    UNIFORM_BINDLESS_TEXTURE3D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint3

    UNIFORM_BINDLESS_BUFFER_READ,     // (bindless_array, index: uint, elem_index: uint): expr->type()
    UNIFORM_BINDLESS_BUFFER_WRITE,    // (bindless_array, index: uint, elem_index: uint, value: expr): void
    UNIFORM_BINDLESS_BYTE_BUFFER_READ,// (bindless_array, index: uint, offset_bytes: uint): expr->type()
    UNIFORM_BINDLESS_BUFFER_SIZE,     // (bindless_array, index: uint, stride: uint) -> size
    UNIFORM_BINDLESS_BUFFER_TYPE,     // (bindless_array, index: uint) -> uint64 (type id of the element); the returned value
    UNIFORM_BINDLESS_BUFFER_ADDRESS,  // (bindless_array, index: uint) -> uint64 (address of the buffer)

    // Block-uniform typed bindless
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE,           // (bindless_array, index: uint, uv: float2): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float2, level: float): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE,           // (bindless_array, index: uint, uv: float3): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float3, level: float): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float): float4

    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float2, filter: uint, address: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float2, level: float, filter: uint, address: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2, filter: uint, address: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float, filter: uint, address: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float3, filter: uint, address: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float3, level: float, filter: uint, address: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3, filter: uint, address: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float, filter: uint, address: uint): float4

    TYPED_UNIFORM_BINDLESS_TEXTURE2D_READ,      // (bindless_array, index: uint, coord: uint2): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_READ,      // (bindless_array, index: uint, coord: uint3): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_READ_LEVEL,// (bindless_array, index: uint, coord: uint2, level: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_READ_LEVEL,// (bindless_array, index: uint, coord: uint3, level: uint): float4
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SIZE,      // (bindless_array, index: uint): uint2
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SIZE,      // (bindless_array, index: uint): uint3
    TYPED_UNIFORM_BINDLESS_TEXTURE2D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint2
    TYPED_UNIFORM_BINDLESS_TEXTURE3D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint3

    TYPED_UNIFORM_BINDLESS_BUFFER_READ,     // (bindless_array, index: uint, elem_index: uint): expr->type()
    TYPED_UNIFORM_BINDLESS_BUFFER_WRITE,    // (bindless_array, index: uint, elem_index: uint, value: expr): void
    TYPED_UNIFORM_BINDLESS_BYTE_BUFFER_READ,// (bindless_array, index: uint, offset_bytes: uint): expr->type()
    TYPED_UNIFORM_BINDLESS_BUFFER_SIZE,     // (bindless_array, index: uint, stride: uint) -> size
    TYPED_UNIFORM_BINDLESS_BUFFER_TYPE,     // (bindless_array, index: uint) -> uint64 (type id of the element); the returned value
    TYPED_UNIFORM_BINDLESS_BUFFER_ADDRESS,  // (bindless_array, index: uint) -> uint64 (address of the buffer)

    // Non uniform typed
    TYPED_BINDLESS_TEXTURE2D_SAMPLE,           // (bindless_array, index: uint, uv: float2): float4
    TYPED_BINDLESS_TEXTURE2D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float2, level: float): float4
    TYPED_BINDLESS_TEXTURE2D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2): float4
    TYPED_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE,           // (bindless_array, index: uint, uv: float3): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE_LEVEL,     // (bindless_array, index: uint, uv: float3, level: float): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE_GRAD,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float): float4

    TYPED_BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float2, filter: uint, address: uint): float4
    TYPED_BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float2, level: float, filter: uint, address: uint): float4
    TYPED_BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2, filter: uint, address: uint): float4
    TYPED_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float, filter: uint, address: uint): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE_SAMPLER,           // (bindless_array, index: uint, uv: float3, filter: uint, address: uint): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER,     // (bindless_array, index: uint, uv: float3, level: float, filter: uint, address: uint): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER,      // (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3, filter: uint, address: uint): float4
    TYPED_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER,// (bindless_array, index: uint, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float, filter: uint, address: uint): float4

    TYPED_BINDLESS_TEXTURE2D_READ,      // (bindless_array, index: uint, coord: uint2): float4
    TYPED_BINDLESS_TEXTURE3D_READ,      // (bindless_array, index: uint, coord: uint3): float4
    TYPED_BINDLESS_TEXTURE2D_READ_LEVEL,// (bindless_array, index: uint, coord: uint2, level: uint): float4
    TYPED_BINDLESS_TEXTURE3D_READ_LEVEL,// (bindless_array, index: uint, coord: uint3, level: uint): float4
    TYPED_BINDLESS_TEXTURE2D_SIZE,      // (bindless_array, index: uint): uint2
    TYPED_BINDLESS_TEXTURE3D_SIZE,      // (bindless_array, index: uint): uint3
    TYPED_BINDLESS_TEXTURE2D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint2
    TYPED_BINDLESS_TEXTURE3D_SIZE_LEVEL,// (bindless_array, index: uint, level: uint): uint3

    TYPED_BINDLESS_BUFFER_READ,     // (bindless_array, index: uint, elem_index: uint): expr->type()
    TYPED_BINDLESS_BUFFER_WRITE,    // (bindless_array, index: uint, elem_index: uint, value: expr): void
    TYPED_BINDLESS_BYTE_BUFFER_READ,// (bindless_array, index: uint, offset_bytes: uint): expr->type()
    TYPED_BINDLESS_BUFFER_SIZE,     // (bindless_array, index: uint, stride: uint) -> size
    TYPED_BINDLESS_BUFFER_TYPE,     // (bindless_array, index: uint) -> uint64 (type id of the element); the returned value
    TYPED_BINDLESS_BUFFER_ADDRESS,  // (bindless_array, index: uint) -> uint64 (address of the buffer)

    MAKE_BOOL2, // (bool, bool2)
    MAKE_BOOL3, // (bool, bool3)
    MAKE_BOOL4, // (bool, bool4)
    MAKE_INT2,  // (scalar, vec2)
    MAKE_INT3,  // (scalar, vec3)
    MAKE_INT4,  // (scalar, vec4)
    MAKE_UINT2, // (scalar, vec2)
    MAKE_UINT3, // (scalar, vec3)
    MAKE_UINT4, // (scalar, vec4)
    MAKE_FLOAT2,// (scalar, vec2)
    MAKE_FLOAT3,// (scalar, vec3)
    MAKE_FLOAT4,// (scalar, vec4)

    MAKE_SHORT2, // (scalar, vec2)
    MAKE_SHORT3, // (scalar, vec3)
    MAKE_SHORT4, // (scalar, vec4)
    MAKE_USHORT2,// (scalar, vec2)
    MAKE_USHORT3,// (scalar, vec3)
    MAKE_USHORT4,// (scalar, vec4)
    MAKE_LONG2,  // (scalar, vec2)
    MAKE_LONG3,  // (scalar, vec3)
    MAKE_LONG4,  // (scalar, vec4)
    MAKE_ULONG2, // (scalar, vec2)
    MAKE_ULONG3, // (scalar, vec3)
    MAKE_ULONG4, // (scalar, vec4)
    MAKE_HALF2,  // (scalar, vec2)
    MAKE_HALF3,  // (scalar, vec3)
    MAKE_HALF4,  // (scalar, vec4)
    MAKE_DOUBLE2,// (scalar, vec2)
    MAKE_DOUBLE3,// (scalar, vec3)
    MAKE_DOUBLE4,// (scalar, vec4)
    MAKE_BYTE2,  // (scalar, vec2)
    MAKE_BYTE3,  // (scalar, vec3)
    MAKE_BYTE4,  // (scalar, vec4)
    MAKE_UBYTE2, // (scalar, vec2)
    MAKE_UBYTE3, // (scalar, vec3)
    MAKE_UBYTE4, // (scalar, vec4)

    MAKE_BFLOAT16_2,// (scalar, vec2)
    MAKE_BFLOAT16_3,// (scalar, vec3)
    MAKE_BFLOAT16_4,// (scalar, vec4)

    MAKE_FLOAT2X2,// (float2x2) / (float3x3) / (float4x4)
    MAKE_FLOAT3X3,// (float2x2) / (float3x3) / (float4x4)
    MAKE_FLOAT4X4,// (float2x2) / (float3x3) / (float4x4)

    // debugging
    ASSERT,// (bool) -> void

    // optimization hints
    ASSUME,     // ()
    UNREACHABLE,// ()
    FLATTEN,    // for if-statement
    BRANCH,     // for if-statement
    FORCE_CASE, // for switch-statement

    // used by the IR module
    ZERO,
    ONE,

    // Pack/unpack to array<uint, ceil(sizeof(T)/4))
    PACK,  // (T) -> array<uint, ceil(sizeof(T)/4))
    UNPACK,// (array<uint, ceil(sizeof(T)/4)) -> T

    // autodiff ops
    REQUIRES_GRADIENT,  // (expr) -> void
    GRADIENT,           // (expr) -> expr
    GRADIENT_MARKER,    // (ref, expr) -> void
    ACCUMULATE_GRADIENT,// (ref, expr) -> void
    BACKWARD,           // (expr) -> void
    DETACH,             // (expr) -> expr

    // ray tracing
    RAY_TRACING_INSTANCE_TRANSFORM,      // (Accel, uint)
    RAY_TRACING_INSTANCE_USER_ID,        // (Accel, uint)
    RAY_TRACING_INSTANCE_VISIBILITY_MASK,// (Accel, uint)

    RAY_TRACING_SET_INSTANCE_TRANSFORM, // (Accel, uint, float4x4)
    RAY_TRACING_SET_INSTANCE_VISIBILITY,// (Accel, uint, uint)
    RAY_TRACING_SET_INSTANCE_OPACITY,   // (Accel, uint, bool)
    RAY_TRACING_SET_INSTANCE_USER_ID,   // (Accel, uint, uint)

    RAY_TRACING_TRACE_CLOSEST,// (Accel, ray, mask: uint): TriangleHit
    RAY_TRACING_TRACE_ANY,    // (Accel, ray, mask: uint): bool
    RAY_TRACING_QUERY_ALL,    // (Accel, ray, mask: uint): RayQuery
    RAY_TRACING_QUERY_ANY,    // (Accel, ray, mask: uint): RayQuery

    // ray tracing with motion blur
    RAY_TRACING_INSTANCE_MOTION_MATRIX,    // (Accel, index: uint, key: uint): float4x4
    RAY_TRACING_INSTANCE_MOTION_SRT,       // (Accel, index: uint, key: uint): SRT
    RAY_TRACING_SET_INSTANCE_MOTION_MATRIX,// (Accel, index: uint, key: uint, transform: float4x4)
    RAY_TRACING_SET_INSTANCE_MOTION_SRT,   // (Accel, index: uint, key: uint, transform: SRT)

    RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR,// (Accel, ray, time: float, mask: uint): TriangleHit
    RAY_TRACING_TRACE_ANY_MOTION_BLUR,    // (Accel, ray, time: float, mask: uint): bool
    RAY_TRACING_QUERY_ALL_MOTION_BLUR,    // (Accel, ray, time: float, mask: uint): RayQuery
    RAY_TRACING_QUERY_ANY_MOTION_BLUR,    // (Accel, ray, time: float, mask: uint): RayQuery

    // ray query
    RAY_QUERY_WORLD_SPACE_RAY,         // (RayQuery): Ray
    RAY_QUERY_PROCEDURAL_CANDIDATE_HIT,// (RayQuery): ProceduralHit
    RAY_QUERY_TRIANGLE_CANDIDATE_HIT,  // (RayQuery): TriangleHit
    RAY_QUERY_COMMITTED_HIT,           // (RayQuery): CommittedHit
    RAY_QUERY_COMMIT_TRIANGLE,         // (RayQuery): void
    RAY_QUERY_COMMIT_PROCEDURAL,       // (RayQuery, float): void
    RAY_QUERY_TERMINATE,               // (RayQuery): void

    // For REAL rayquery
    RAY_QUERY_PROCEED,
    RAY_QUERY_IS_TRIANGLE_CANDIDATE,
    RAY_QUERY_IS_PROCEDURAL_CANDIDATE,

    // rasterization
    RASTER_DISCARD,    // (): void  discard-pixel (only in pixel shader)
    // set z_depth (only in pixel shader, may disable early-z)
    RASTER_SET_Z_DEPTH,// (float): void 
    // set z_depth that assumed greater or equal than origin (only in pixel shader, without disable early-z)
    RASTER_SET_Z_DEPTH_GREATER_EQUAL,// (float): void 
    // set z_depth that assumed less or equal than origin (only in pixel shader, without disable early-z)
    RASTER_SET_Z_DEPTH_LESS_EQUAL,// (float): void

    // Derivative Operations for 2x2 quad
    // partial derivative
    DDX,// (arg: float vector): float vector
    DDY,// (arg: float vector): float vector

    // Wave:
    WARP_IS_FIRST_ACTIVE_LANE,  // (): bool
    WARP_FIRST_ACTIVE_LANE,     // (): uint
    WARP_ACTIVE_ALL_EQUAL,      // (scalar/vector): boolN
    WARP_ACTIVE_BIT_AND,        // (intN): intN
    WARP_ACTIVE_BIT_OR,         // (intN): intN
    WARP_ACTIVE_BIT_XOR,        // (intN): intN
    WARP_ACTIVE_COUNT_BITS,     // (bool): uint
    WARP_ACTIVE_MAX,            // (type: scalar/vector): type
    WARP_ACTIVE_MIN,            // (type: scalar/vector): type
    WARP_ACTIVE_PRODUCT,        // (type: scalar/vector): type
    WARP_ACTIVE_SUM,            // (type: scalar/vector): type
    WARP_ACTIVE_ALL,            // (bool): bool
    WARP_ACTIVE_ANY,            // (bool): bool
    WARP_ACTIVE_BIT_MASK,       // (bool): uint4 (uint4 contained 128-bit)
    WARP_PREFIX_COUNT_BITS,     // (bool): uint (count bits before this lane)
    WARP_PREFIX_SUM,            // (type: scalar/vector): type (sum lanes before this lane)
    WARP_PREFIX_PRODUCT,        // (type: scalar/vector): type (multiply lanes before this lane)
    WARP_READ_LANE,             // (type: scalar/vector/matrix, index: uint): type (read this variable's value at this lane)
    WARP_READ_FIRST_ACTIVE_LANE,// (type: scalar/vector/matrix): type (read this variable's value at the first lane)

    // indirect
    INDIRECT_SET_DISPATCH_KERNEL,// (Buffer, uint offset, uint3 block_size, uint3 dispatch_size, uint kernel_id)
    INDIRECT_SET_DISPATCH_COUNT, // (Buffer, uint count)

    // texture direct sample

    TEXTURE2D_SAMPLE,           // (tex, uv: float2, filter: uint, address: uint): float4
    TEXTURE2D_SAMPLE_LEVEL,     // (tex, uv: float2, level: float, filter: uint, address: uint): float4
    TEXTURE2D_SAMPLE_GRAD,      // (tex, uv: float2, ddx: float2, ddy: float2, filter: uint, address: uint): float4
    TEXTURE2D_SAMPLE_GRAD_LEVEL,// (tex, uv: float2, ddx: float2, ddy: float2,  mip_clamp: float, filter: uint, address: uint): float4
    TEXTURE3D_SAMPLE,           // (tex, uv: float3, filter: uint, address: uint): float4
    TEXTURE3D_SAMPLE_LEVEL,     // (tex, uv: float3, level: float, filter: uint, address: uint): float4
    TEXTURE3D_SAMPLE_GRAD,      // (tex, uv: float3, ddx: float3, ddy: float3, filter: uint, address: uint): float4
    TEXTURE3D_SAMPLE_GRAD_LEVEL,// (tex, uv: float3, ddx: float3, ddy: float3,  mip_clamp: float, filter: uint, address: uint): float4

    // SER
    SHADER_EXECUTION_REORDER,// (uint hint, uint hint_bits): void

    // cooperative
    COOPERATIVE_MUL_ADD,                 // (coop_vec<OutType, M> (matrix_buffer: byte_buffer, matrix_offset: coop_mat_ref<N, M, CoopRefType>, bias_buffer: byte_buffer, bias_offset: coop_vec_ref<M, CoopRefType>, input_vector: coop_vec<N>)
    BINDLESS_COOPERATIVE_MUL_ADD,        // (coop_vec<OutType, M> (bindless_array, matrix_buffer: uint, matrix_offset: coop_mat_ref<N, M, CoopRefType>, bias_buffer: uint, bias_offset: coop_vec_ref<M, CoopRefType>, input_vector: coop_vec<N>)
    TYPED_BINDLESS_COOPERATIVE_MUL_ADD,  // (coop_vec<OutType, M> (bindless_array, matrix_buffer: uint, matrix_offset: coop_mat_ref<N, M, CoopRefType>, bias_buffer: uint, bias_offset: coop_vec_ref<M, CoopRefType>, input_vector: coop_vec<N>)
    COOPERATIVE_MUL,                     // (coop_vec<OutType, M> (matrix_buffer: byte_buffer, matrix_offset: coop_mat_ref<N, M, CoopRefType>input_vector: coop_vec<N>)
    BINDLESS_COOPERATIVE_MUL,            // (coop_vec<OutType, M> (bindless_array, matrix_buffer: uint, matrix_offset: coop_mat_ref<N, M, CoopRefType>input_vector: coop_vec<N>)
    TYPED_BINDLESS_COOPERATIVE_MUL,      // (coop_vec<OutType, M> (bindless_array, matrix_buffer: uint, matrix_offset: coop_mat_ref<N, M, CoopRefType>input_vector: coop_vec<N>)
    COOPERATIVE_OUTER_PRODUCT_ACCUMULATE,// ResultMatrix += InputVector1 * Transpose(InputVector2);
    // void(matrix_buffer: byte_buffer, matrix_offset: coop_mat_ref, input_vec1 : coop_vector, input_vec2 : coop_vector, )
    COOPERATIVE_VECTOR_ACCUMULATE,// void(vector_buffer: byte_buffer, vector_offset: coop_vec_ref, input_vec: coop_vector)
    COOPERATIVE_VECTOR_LOAD,         // coop_vec<T,N> (byte_buffer, coop_vec_ref<N, CoopRefType>)
    COOPERATIVE_VECTOR_STORE,        // void (byte_buffer, coop_vec_ref<N, CoopRefType>, coop_vec<T,N>)
    COOPERATIVE_VECTOR_SPLAT,        // coop_vec<T,N> (T scalar)
    COOPERATIVE_VECTOR_CAST,         // coop_vec<ToT,N> (coop_vec<FromT,N>)
    BINDLESS_COOPERATIVE_VECTOR_LOAD,        // coop_vec<T,N> (bindless_array, buffer_handle: uint, offset: coop_vec_ref)
    TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD,  // typed variant
    BINDLESS_COOPERATIVE_VECTOR_STORE,       // void (bindless_array, buffer_handle: uint, offset: coop_vec_ref, coop_vec<T,N>)
    TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE, // typed variant
    COOPERATIVE_VECTOR_WORKGROUP_LOAD,  // coop_vec<T,N> (shared_buf: array<T>, index: uint)
    COOPERATIVE_VECTOR_WORKGROUP_STORE, // void (shared_buf: array<T>, index: uint, coop_vec<T,N>)

    // Future cooperative-vector element-wise operations. These are native IR
    // operators reserved for backend implementations; the DSL frontend must NOT
    // decompose them into per-element scalar math (see plan.md §cooperative-vector
    // operators). All backends currently reject them with placeholder assertions.
    COOPERATIVE_VECTOR_DOT,             // scalar (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ABS,             // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_SIGN,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_FLOOR,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_CEIL,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_FRACT,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_TRUNC,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ROUND,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_RINT,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_SQRT,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_RSQRT,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_EXP2,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_EXP10,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_LOG2,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_LOG10,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_SATURATE,        // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ISINF,           // coop_vec<bool,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ISNAN,           // coop_vec<bool,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_SIN,             // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_COS,             // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_TAN,             // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ASIN,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ACOS,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_SINH,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_COSH,            // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ASINH,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ACOSH,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_ATANH,           // coop_vec<T,N> (coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_MIX,             // coop_vec<T,N> (coop_vec<T,N>, coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_LERP,            // coop_vec<T,N> (coop_vec<T,N>, coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_POW,             // coop_vec<T,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_STEP,            // coop_vec<T,N> (coop_vec<T,N> edge, coop_vec<T,N> x) — future
    COOPERATIVE_VECTOR_SMOOTHSTEP,      // coop_vec<T,N> (coop_vec<T,N> e0, coop_vec<T,N> e1, coop_vec<T,N> x) — future
    COOPERATIVE_VECTOR_ADD,             // coop_vec<T,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_SUB,             // coop_vec<T,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_MUL,             // coop_vec<T,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_DIV,             // coop_vec<T,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_LESS,            // coop_vec<bool,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_LESS_EQUAL,      // coop_vec<bool,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_GREATER,         // coop_vec<bool,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_GREATER_EQUAL,   // coop_vec<bool,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_EQUAL,           // coop_vec<bool,N> (coop_vec<T,N>, coop_vec<T,N>) — future
    COOPERATIVE_VECTOR_NOT_EQUAL,       // coop_vec<bool,N> (coop_vec<T,N>, coop_vec<T,N>) — future

    // Async group copy
    ASYNC_COPY,/// [(uint scope, ref dst, ref src, uint elem_bytes, uint num, uint stride, uint event) -> uint]: async group copy

    // Async copy pipeline control (CUDA LDGSTS, CC 8.0+)
    PIPELINE_COMMIT,     // (): void — commit pending async copies
    PIPELINE_WAIT_PRIOR,  // (prior_stages: uint): void — wait for pipeline stages

    // Cluster Launch Control (CUDA Blackwell, SM 10.0+)
    CLUSTER_LAUNCH_CONTROL_TRY_CANCEL,      // (result: ref<uint4>, bar: ref<uint64>): void — single-block try_cancel
    CLUSTER_LAUNCH_CONTROL_TRY_CANCEL_MULTICAST, // (result: ref<uint4>, bar: ref<uint64>): void — cluster-wide multicast
    CLUSTER_LAUNCH_CONTROL_QUERY_IS_CANCELED,    // (result: uint4): bool
    CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_X,     // (result: uint4): int
    CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Y,     // (result: uint4): int
    CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Z,     // (result: uint4): int
    MBARRIER_INIT,                                // (bar: ref<uint64>, count: uint): void
    MBARRIER_ARRIVE_EXPECT_TX,                    // (bar: ref<uint64>, tx_bytes: uint): void
    MBARRIER_TRY_WAIT_PARITY,                     // (bar: ref<uint64>, phase: int): bool
    FENCE_PROXY_ASYNC_ACQUIRE,                    // (): void — fence.proxy.async with acquire
    FENCE_PROXY_ASYNC_RELEASE,                    // (): void — fence.proxy.async with release

    // Clock
    CLOCK,// (): uint64

    // Appended to preserve the numeric values of all existing public ops.
    // Unlike ROUND (half away from zero), RINT follows the target's
    // round-to-integral mode (round-to-nearest-even on supported GPU targets).
    RINT,// (floatN)

    // Candidate instance-space ray. This operation is only valid inside a
    // ray-query candidate handler. Its direction is not normalized, so the
    // ray parameter and [t_min, t_max] remain invariant under instancing.
    RAY_QUERY_OBJECT_SPACE_RAY,// (RayQuery): Ray

    // An arbitrary value of the result type. This is a value-level lifetime
    // seed, not a zero initializer: observing it before a dominating
    // definition has unspecified results. Appended to preserve every existing
    // public CallOp value.
    UNDEFINED,// (): T

    // Appended to preserve every existing public CallOp value.
    // [(accel) -> uint32 instance_count]. Enables device-side instance-index
    // bounds guards (see FunctionDebugger) and the Accel::size() DSL query.
    ACCEL_SIZE,// (accel): uint

    // Appended to preserve the numeric values of all existing public ops.
    // Extended mbarrier / proxy-fence / cluster-barrier support for the CUTLASS
    // Blackwell Cluster Launch Control programming model (PTX ISA 8.6, SM 10.0+).
    MBARRIER_ARRIVE, // (bar: ref<uint64>, count: uint): void — mbarrier.arrive.release.cluster.shared::cta
    MBARRIER_ARRIVE_NO_COMPLETE, // (bar: ref<uint64>, count: uint): void — mbarrier.arrive.noComplete (arrive-drop)
    MBARRIER_EXPECT_TX, // (bar: ref<uint64>, tx_bytes: uint): void — mbarrier.expect_tx.relaxed.cta
    MBARRIER_TEST_WAIT_PARITY, // (bar: ref<uint64>, phase: int): bool — non-blocking mbarrier.test_wait.parity
    FENCE_MBARRIER_INIT, // (): void — fence.mbarrier_init.release.cluster
    FENCE_PROXY_ASYNC, // (): void — plain fence.proxy.async
    FENCE_PROXY_ASYNC_GENERIC_ACQUIRE, // (): void — fence.proxy.async::generic.acquire.sync_restrict
    FENCE_PROXY_ASYNC_GENERIC_RELEASE, // (): void — fence.proxy.async::generic.release.sync_restrict
    BARRIER_CLUSTER_ARRIVE, // (): void — barrier.cluster.arrive
    BARRIER_CLUSTER_ARRIVE_RELAXED, // (): void — barrier.cluster.arrive.relaxed
    BARRIER_CLUSTER_WAIT, // (): void — barrier.cluster.wait
    BARRIER_CLUSTER_WAIT_ACQUIRE, // (): void — barrier.cluster.wait.acquire

    // Appended to preserve the numeric values of all existing public ops.
    // Device-side CUDA graph control (CUDA device runtime; see
    // cuda_device_graph.h for the device ABI and the version gates). These are
    // CUDA-only ops: the AST carries them through to the CUDA AST backend, and
    // every other backend/host path rejects them exactly like it rejects the
    // other CUDA-only ops (CLUSTER_LAUNCH_CONTROL_*, MBARRIER_*, ...).
    // Naming rule: an operation that only the CUDA backend can lower must be
    // named `CUDA_<NAME>`, so that its availability is visible at the call
    // site and in a backend rejection. The entries below (and the earlier
    // MBARRIER_*/BARRIER_CLUSTER_*/CLUSTER_LAUNCH_CONTROL_* blocks) predate the
    // rule and keep their historical names.
    GRAPH_SET_CONDITIONAL,   // (uint64 handle, uint value) -> void ; CUDA >= 12.3
    GRAPH_LAUNCH,            // (uint64 exec, uint mode) -> void ; CUDA >= 12.0, mode 0/1/2
    GET_CURRENT_GRAPH_EXEC,  // () -> uint64 ; inline PTX
    GRAPH_NODE_SET_PARAM,    // (uint64 node, uint64 offset, uint64 src_device_addr, uint64 size) -> void ; CUDA >= 12.4
    GRAPH_NODE_SET_GRID_DIM, // (uint64 node, uint x, uint y, uint z) -> void ; CUDA >= 12.4
    GRAPH_NODE_SET_ENABLED,  // (uint64 node, bool enabled) -> void ; CUDA >= 12.4
    GRID_DEPENDENCY_SYNCHRONIZE, // () -> void ; inline PTX, CUDA >= 12.0
    TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION, // () -> void ; inline PTX, CUDA >= 12.0

    // Appended to preserve every existing public CallOp value.
    // Elementary special functions: ERF/ERFC/EXPM1 are unary float ops,
    // LDEXP is the mixed-type (floatN, intN) member of the POW_INT family.
    ERF,   // (floatN)
    ERFC,  // (floatN)
    EXPM1, // (floatN)
    LDEXP, // (floatN, intN)

    // Appended to preserve every existing public CallOp value.
    // Cluster acceleration structures (VK_NV_cluster_acceleration_structure /
    // SPV_NV_cluster_acceleration_structure): reads the cluster ID of one
    // intersection of a ray query, i.e. SPIR-V
    // OpRayQueryGetIntersectionClusterIdNV.  A cluster acceleration structure
    // groups the triangles of a mesh into clusters and gives each cluster an
    // identity, which is what a renderer uses to pick the material, the level of
    // detail or a shading bin of the triangle that was hit instead of deriving
    // that decision from the primitive index.
    // [(RayQuery, uint selector) -> uint], where `selector` must be a *constant*
    // 0 (candidate intersection, i.e. the one the ray-query candidate handlers
    // see) or 1 (committed intersection).  SPIR-V requires the operand to be a
    // constant 32-bit integer, so a computed selector is rejected by the HLSL
    // codegen rather than silently producing an invalid module.
    // The value is only defined for geometry built from a cluster acceleration
    // structure; for ordinary triangle geometry the result is undefined (the
    // compiler cannot know how the acceleration structure was built).
    RAY_QUERY_CLUSTER_ID,// (RayQuery, uint selector): uint

    // Appended to preserve every existing public CallOp value.
    // Mixed-precision two-element dot product with accumulation:
    // a.x * b.x + a.y * b.y + acc, on FP16 inputs with an FP32 accumulator.
    // HLSL lowers it to the `dot2add` intrinsic (DXIL, and SPIR-V through dxc:
    // OpFDot2MixAcc32VALVE with SPV_VALVE_mixed_float_dot_product when the
    // device negotiated it, otherwise dxc's unfused half-product/FP32-add
    // sequence). The exact signature is the only supported shape.
    DOT2ADD,// (half2 a, half2 b, float acc): float

    // Split workgroup barrier (SPV_EXT_split_barrier /
    // VK_EXT_shader_split_barrier), Vulkan compute only.  The arrive is a
    // Release on Workgroup execution / Workgroup memory; the wait is the
    // matching Acquire.  Between them an invocation may run work that does
    // not depend on the rest of the group.  Both take no arguments and
    // return void; pairing and uniform control flow are the caller's
    // responsibility (see split_barrier_arrive/split_barrier_wait in the DSL).
    SPLIT_BARRIER_ARRIVE,// (): void
    SPLIT_BARRIER_WAIT,  // (): void
    // Appended to preserve every existing public CallOp value.
    // Integer dot product of four 8-bit values packed into one 32-bit word
    // with a 32-bit accumulator: acc + sum_i a[i] * b[i], wrapped in 32 bits.
    // This is the DP4A family (VK_KHR_shader_integer_dot_product
    // OpSDot/OpUDot/OpSUDot with PackedVectorFormat4x8Bit, HLSL
    // dot4add_i8packed/dot4add_u8packed, CUDA __dp4a):
    //   DOT4X8    : 4 x int8  in a, 4 x int8  in b, int32  acc -> int32
    //   DOT4X8_U  : 4 x uint8 in a, 4 x uint8 in b, uint32 acc -> uint32
    //   DOT4X8_SU : 4 x int8  in a, 4 x uint8 in b, int32  acc -> int32
    // Every shape is exact: int8 lanes are sign-extended exactly, each
    // product fits in int32 on its own, and the only possible overflow is the
    // final 32-bit wraparound of the accumulator, which every backend (and
    // the portable bitfield fallback) reproduces bit-exactly.
    DOT4X8,   // (uint a, uint b, int acc): int
    DOT4X8_U, // (uint a, uint b, uint acc): uint
    DOT4X8_SU,// (uint a, uint b, int acc): int
    // Appended to preserve the numeric values of all existing public ops.
    // Cyclic trig: sine/cosine of an angle expressed in *turns* (cycles of
    // 2*pi), i.e. sin(2*pi*x) and cos(2*pi*x). These are portable operations
    // with a portable lowering: a backend evaluates sin/cos(2*pi*x) in the
    // element type, and a target with a native 2pi form (CUDA 13.5+
    // __sin2pif/__cos2pif/__sincos2pif, PTX sin.approx.2pi.f32) may use that
    // form instead. Both are approximations with target-dependent numerics.
    //
    // SINCOS_2PI returns both values from one trigonometric call, which is why
    // its result is a float2 {sin, cos} instead of a single value.
    SIN_2PI, // (floatN x) -> floatN ; sin(2*pi*x)
    COS_2PI, // (floatN x) -> floatN ; cos(2*pi*x)
    SINCOS_2PI, // (float x) -> float2 ; {sin(2*pi*x), cos(2*pi*x)}
    // CUDA-only device operations (CUDA 13.5+ device intrinsics / PTX).
    // The CUDA AST backend lowers them to the device library (or inline PTX);
    // the CUDA XIR-to-LLVM path rejects them explicitly, and every other
    // backend/dialect rejects them as CUDA-only (fail closed, never degrade).
    // Naming rule (see the CUDA-only block above): an operation that only the
    // CUDA backend can lower must be named `CUDA_<NAME>`.
    CUDA_PREFETCH_L2,  // (uint64 device_addr) -> void ; inline PTX prefetch.global.L2
    CUDA_SET_MAX_NREG, // (uint count_imm, bool increase_imm) -> void ; sm_90+ setmaxnreg.inc/dec, count multiple of 8 in [24, 256]

    // Appended subgroup / warp operations (Tier 1 / Tier 2). The tuple order
    // matches ThreadGroupOp so AST/XIR/wire tables stay in sync.
    WARP_BROADCAST, // (T value, uint lane): T
    WARP_SHUFFLE_XOR, // (T value, uint lane_mask): T
    WARP_SHUFFLE_UP, // (T value, uint delta): T
    WARP_SHUFFLE_DOWN, // (T value, uint delta): T
    WARP_PREFIX_COUNT_BITS_INCLUSIVE, // (bool pred): uint
    WARP_PREFIX_SUM_INCLUSIVE, // (T value): T
    WARP_PREFIX_PRODUCT_INCLUSIVE, // (T value): T
    WARP_LAST_ACTIVE_LANE, // (): uint
    WARP_BALLOT_FIND_MSB, // (uint4 mask): uint
    WARP_BALLOT_BIT_EXTRACT, // (uint4 mask, uint lane): bool
    WARP_INVERSE_BALLOT, // (uint4 mask): bool
    SYNCHRONIZE_SUBGROUP, // (): void
    WARP_MATCH_ANY, // (T value): uint4
    WARP_MULTI_PREFIX_SUM, // (T value, uint4 mask): T
    WARP_MULTI_PREFIX_PRODUCT, // (T value, uint4 mask): T
    WARP_MULTI_PREFIX_BIT_AND, // (T value, uint4 mask): T
    WARP_MULTI_PREFIX_BIT_OR, // (T value, uint4 mask): T
    WARP_MULTI_PREFIX_BIT_XOR, // (T value, uint4 mask): T
    WARP_MULTI_PREFIX_COUNT_BITS, // (bool pred, uint4 mask): uint
    WARP_CLUSTERED_SUM, // (T value, literal uint cluster_size): T
    WARP_CLUSTERED_PRODUCT, // (T value, literal uint cluster_size): T
    WARP_CLUSTERED_MIN, // (T value, literal uint cluster_size): T
    WARP_CLUSTERED_MAX, // (T value, literal uint cluster_size): T
    WARP_CLUSTERED_BIT_AND, // (T value, literal uint cluster_size): T
    WARP_CLUSTERED_BIT_OR, // (T value, literal uint cluster_size): T
    WARP_CLUSTERED_BIT_XOR, // (T value, literal uint cluster_size): T
    QUAD_READ_LANE_AT, // (T value, uint lane_in_quad): T
    QUAD_SWAP_X, // (T value): T
    QUAD_SWAP_Y, // (T value): T
    QUAD_SWAP_DIAGONAL, // (T value): T
    QUAD_ALL, // (bool pred): bool
    QUAD_ANY, // (bool pred): bool
      WARP_ROTATE, // (T value, uint delta[, literal uint cluster_size]): T
      // Probability hint: (T value, T expected) -> T, scalar/vector bool or
      // integer only. Never substitutes expected for value. Appended to preserve
      // every existing public CallOp value.
      EXPECT,
  };

  static constexpr size_t call_op_count =
      to_underlying(CallOp::EXPECT) + 1u;

[[nodiscard]] constexpr auto is_builtin_operation(CallOp op) noexcept {
    return op != CallOp::CUSTOM && op != CallOp::EXTERNAL;
}

[[nodiscard]] constexpr auto is_atomic_operation(CallOp op) noexcept {
    auto op_value = luisa::to_underlying(op);
    return op_value >= luisa::to_underlying(CallOp::ATOMIC_EXCHANGE) && op_value <= luisa::to_underlying(CallOp::ATOMIC_FETCH_MAX);
}

[[nodiscard]] constexpr auto is_autodiff_operation(CallOp op) noexcept {
    auto op_value = luisa::to_underlying(op);
    return op_value >= luisa::to_underlying(CallOp::REQUIRES_GRADIENT) && op_value <= luisa::to_underlying(CallOp::DETACH);
}

[[nodiscard]] constexpr auto is_vector_maker(CallOp op) noexcept {
    auto op_value = luisa::to_underlying(op);
    return op_value >= luisa::to_underlying(CallOp::MAKE_BOOL2) && op_value <= luisa::to_underlying(CallOp::MAKE_FLOAT4);
}

[[nodiscard]] constexpr auto is_matrix_maker(CallOp op) noexcept {
    return op == CallOp::MAKE_FLOAT2X2 ||
           op == CallOp::MAKE_FLOAT3X3 ||
           op == CallOp::MAKE_FLOAT4X4;
}

/// Returns whether the operation uses the descriptor layout of a typed
/// bindless resource array. The typed-uniform and typed-nonuniform resource
/// operations deliberately form one contiguous block in CallOp.
[[nodiscard]] constexpr auto is_typed_bindless_resource_call(CallOp op) noexcept {
    auto value = luisa::to_underlying(op);
    return value >= luisa::to_underlying(
                        CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE) &&
           value <= luisa::to_underlying(
                        CallOp::TYPED_BINDLESS_BUFFER_ADDRESS);
}

/// Returns whether the operation carries the caller's block-uniform bindless
/// index promise. Native compiler dialects must preserve this promise rather
/// than rediscovering (or silently discarding) it.
[[nodiscard]] constexpr auto is_uniform_bindless_resource_call(CallOp op) noexcept {
    auto value = luisa::to_underlying(op);
    return (value >= luisa::to_underlying(
                         CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE) &&
            value <= luisa::to_underlying(
                         CallOp::UNIFORM_BINDLESS_BUFFER_ADDRESS)) ||
           (value >= luisa::to_underlying(
                         CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE) &&
            value <= luisa::to_underlying(
                         CallOp::TYPED_UNIFORM_BINDLESS_BUFFER_ADDRESS));
}

/// Returns the ordinary (mixed-layout, potentially divergent) bindless
/// opcode corresponding to any of the four typed/uniform variants. The four
/// CallOp blocks are deliberately kept isomorphic; these assertions make a
/// future enum edit fail at compile time instead of silently changing the
/// lowering.
[[nodiscard]] constexpr auto canonical_bindless_resource_call(CallOp op) noexcept {
    constexpr auto base_begin = luisa::to_underlying(
        CallOp::BINDLESS_TEXTURE2D_SAMPLE);
    constexpr auto base_end = luisa::to_underlying(
        CallOp::BINDLESS_BUFFER_ADDRESS);
    constexpr auto uniform_begin = luisa::to_underlying(
        CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE);
    constexpr auto uniform_end = luisa::to_underlying(
        CallOp::UNIFORM_BINDLESS_BUFFER_ADDRESS);
    constexpr auto typed_uniform_begin = luisa::to_underlying(
        CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE);
    constexpr auto typed_uniform_end = luisa::to_underlying(
        CallOp::TYPED_UNIFORM_BINDLESS_BUFFER_ADDRESS);
    constexpr auto typed_begin = luisa::to_underlying(
        CallOp::TYPED_BINDLESS_TEXTURE2D_SAMPLE);
    constexpr auto typed_end = luisa::to_underlying(
        CallOp::TYPED_BINDLESS_BUFFER_ADDRESS);
    static_assert(base_end - base_begin == uniform_end - uniform_begin);
    static_assert(base_end - base_begin ==
                  typed_uniform_end - typed_uniform_begin);
    static_assert(base_end - base_begin == typed_end - typed_begin);

    auto value = luisa::to_underlying(op);
    if (value >= uniform_begin && value <= uniform_end) {
        return static_cast<CallOp>(base_begin + value - uniform_begin);
    }
    if (value >= typed_uniform_begin && value <= typed_uniform_end) {
        return static_cast<CallOp>(
            base_begin + value - typed_uniform_begin);
    }
    if (value >= typed_begin && value <= typed_end) {
        return static_cast<CallOp>(base_begin + value - typed_begin);
    }
    return op;
}

/// Applies typed/uniform bindless semantics to a canonical bindless opcode.
/// Non-bindless operations are returned unchanged; XIR verification rejects
/// non-default bindless attributes on the resulting non-bindless instruction.
[[nodiscard]] constexpr auto specialize_bindless_resource_call(
    CallOp op, bool typed, bool uniform) noexcept {
    constexpr auto base_begin = luisa::to_underlying(
        CallOp::BINDLESS_TEXTURE2D_SAMPLE);
    constexpr auto base_end = luisa::to_underlying(
        CallOp::BINDLESS_BUFFER_ADDRESS);
    auto value = luisa::to_underlying(op);
    if (value < base_begin || value > base_end) { return op; }
    auto offset = value - base_begin;
    auto begin = typed ?
                     (uniform ?
                          luisa::to_underlying(
                              CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE) :
                          luisa::to_underlying(
                              CallOp::TYPED_BINDLESS_TEXTURE2D_SAMPLE)) :
                     (uniform ?
                          luisa::to_underlying(
                              CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE) :
                          base_begin);
    return static_cast<CallOp>(begin + offset);
}

/// Returns whether the operation is a cluster launch control or mbarrier operation.
[[nodiscard]] constexpr auto uses_cluster_launch_control(CallOp op) noexcept {
    auto v = to_underlying(op);
    constexpr auto clc_begin = to_underlying(CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL);
    constexpr auto clc_end = to_underlying(CallOp::FENCE_PROXY_ASYNC_RELEASE);
    constexpr auto mbarrier_begin = to_underlying(CallOp::MBARRIER_ARRIVE);
    constexpr auto mbarrier_end = to_underlying(CallOp::BARRIER_CLUSTER_WAIT_ACQUIRE);
    static_assert(mbarrier_end == mbarrier_begin + 11u,
                  "The appended mbarrier/cluster-barrier CallOp block must be contiguous.");
    return (v >= clc_begin && v <= clc_end) ||
           (v >= mbarrier_begin && v <= mbarrier_end);
}

class Expression;
LUISA_AST_API void check_builtin_call_valid(CallOp op, const Type *return_type, luisa::span<const Expression *const> args) noexcept;

/**
 * @brief Set of call operations.
 * 
 */
class CallableLibrary;

class LUISA_AST_API CallOpSet {

    friend class CallableLibrary;

public:
    using Bitset = std::bitset<call_op_count>;

    /// CallOpSet::Iterator
    class LUISA_AST_API Iterator {

    private:
        const CallOpSet &_set;
        uint _index{0u};

    private:
        friend class CallOpSet;
        Iterator(const CallOpSet &set) noexcept;

    public:
        [[nodiscard]] CallOp operator*() const noexcept;
        Iterator &operator++() noexcept;
        Iterator operator++(int) noexcept;
        [[nodiscard]] bool operator==(luisa::default_sentinel_t) const noexcept;
    };

private:
    Bitset _bits;

public:
    CallOpSet() noexcept : _bits{0} {}
    ~CallOpSet() noexcept = default;
    /// Mark given CallOp
    void mark(CallOp op) noexcept { _bits.set(to_underlying(op)); }
    /// Test given CallOp
    [[nodiscard]] auto test(CallOp op) const noexcept { return _bits.test(to_underlying(op)); }
    void propagate(CallOpSet other) noexcept { _bits |= other._bits; }
    [[nodiscard]] auto begin() const noexcept { return Iterator{*this}; }
    [[nodiscard]] auto end() const noexcept { return luisa::default_sentinel; }
    [[nodiscard]] auto uses_raytracing() const noexcept {
        return test(CallOp::RAY_TRACING_TRACE_CLOSEST) ||
               test(CallOp::RAY_TRACING_TRACE_ANY) ||
               test(CallOp::RAY_TRACING_QUERY_ALL) ||
               test(CallOp::RAY_TRACING_QUERY_ANY) ||
               test(CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR);
    }
    [[nodiscard]] auto uses_ray_query() const noexcept {
        return test(CallOp::RAY_TRACING_QUERY_ALL) ||
               test(CallOp::RAY_TRACING_QUERY_ANY) ||
               test(CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR);
    }
    [[nodiscard]] auto uses_raytracing_motion_blur() const noexcept {
        return test(CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR);
    }
    [[nodiscard]] auto uses_ray_query_motion_blur() const noexcept {
        return test(CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR) ||
               test(CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR);
    }
    [[nodiscard]] auto uses_atomic() const noexcept {
        return test(CallOp::ATOMIC_FETCH_ADD) ||
               test(CallOp::ATOMIC_FETCH_SUB) ||
               test(CallOp::ATOMIC_FETCH_MIN) ||
               test(CallOp::ATOMIC_FETCH_AND) ||
               test(CallOp::ATOMIC_FETCH_OR) ||
               test(CallOp::ATOMIC_FETCH_XOR) ||
               test(CallOp::ATOMIC_FETCH_MAX) ||
               test(CallOp::ATOMIC_EXCHANGE) ||
               test(CallOp::ATOMIC_COMPARE_EXCHANGE);
    }
    [[nodiscard]] auto uses_autodiff() const noexcept {
        return test(CallOp::REQUIRES_GRADIENT) ||
               test(CallOp::GRADIENT) ||
               test(CallOp::GRADIENT_MARKER) ||
               test(CallOp::ACCUMULATE_GRADIENT) ||
               test(CallOp::BACKWARD) ||
               test(CallOp::DETACH);
    }
    [[nodiscard]] auto uses_typed_bindless_resources() const noexcept {
        for (auto op : *this) {
            if (is_typed_bindless_resource_call(op)) { return true; }
        }
        return false;
    }
    [[nodiscard]] auto uses_uniform_bindless_resources() const noexcept {
        for (auto op : *this) {
            if (is_uniform_bindless_resource_call(op)) { return true; }
        }
        return false;
    }
    [[nodiscard]] auto uses_cooperative() const noexcept {
        return test(CallOp::COOPERATIVE_MUL_ADD) ||
               test(CallOp::BINDLESS_COOPERATIVE_MUL_ADD) ||
               test(CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD) ||
               test(CallOp::COOPERATIVE_MUL) ||
               test(CallOp::BINDLESS_COOPERATIVE_MUL) ||
               test(CallOp::TYPED_BINDLESS_COOPERATIVE_MUL) ||
               test(CallOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE) ||
               test(CallOp::COOPERATIVE_VECTOR_ACCUMULATE) ||
               test(CallOp::COOPERATIVE_VECTOR_LOAD) ||
               test(CallOp::COOPERATIVE_VECTOR_STORE) ||
               test(CallOp::COOPERATIVE_VECTOR_SPLAT) ||
               test(CallOp::COOPERATIVE_VECTOR_CAST) ||
               test(CallOp::BINDLESS_COOPERATIVE_VECTOR_LOAD) ||
               test(CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD) ||
               test(CallOp::BINDLESS_COOPERATIVE_VECTOR_STORE) ||
               test(CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE) ||
               test(CallOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD) ||
               test(CallOp::COOPERATIVE_VECTOR_WORKGROUP_STORE) ||
               test(CallOp::COOPERATIVE_VECTOR_DOT) ||
               test(CallOp::COOPERATIVE_VECTOR_ABS) ||
               test(CallOp::COOPERATIVE_VECTOR_SIGN) ||
               test(CallOp::COOPERATIVE_VECTOR_FLOOR) ||
               test(CallOp::COOPERATIVE_VECTOR_CEIL) ||
               test(CallOp::COOPERATIVE_VECTOR_FRACT) ||
               test(CallOp::COOPERATIVE_VECTOR_TRUNC) ||
               test(CallOp::COOPERATIVE_VECTOR_ROUND) ||
               test(CallOp::COOPERATIVE_VECTOR_RINT) ||
               test(CallOp::COOPERATIVE_VECTOR_SQRT) ||
               test(CallOp::COOPERATIVE_VECTOR_RSQRT) ||
               test(CallOp::COOPERATIVE_VECTOR_EXP2) ||
               test(CallOp::COOPERATIVE_VECTOR_EXP10) ||
               test(CallOp::COOPERATIVE_VECTOR_LOG2) ||
               test(CallOp::COOPERATIVE_VECTOR_LOG10) ||
               test(CallOp::COOPERATIVE_VECTOR_SATURATE) ||
               test(CallOp::COOPERATIVE_VECTOR_ISINF) ||
               test(CallOp::COOPERATIVE_VECTOR_ISNAN) ||
               test(CallOp::COOPERATIVE_VECTOR_SIN) ||
               test(CallOp::COOPERATIVE_VECTOR_COS) ||
               test(CallOp::COOPERATIVE_VECTOR_TAN) ||
               test(CallOp::COOPERATIVE_VECTOR_ASIN) ||
               test(CallOp::COOPERATIVE_VECTOR_ACOS) ||
               test(CallOp::COOPERATIVE_VECTOR_SINH) ||
               test(CallOp::COOPERATIVE_VECTOR_COSH) ||
               test(CallOp::COOPERATIVE_VECTOR_ASINH) ||
               test(CallOp::COOPERATIVE_VECTOR_ACOSH) ||
               test(CallOp::COOPERATIVE_VECTOR_ATANH) ||
               test(CallOp::COOPERATIVE_VECTOR_MIX) ||
               test(CallOp::COOPERATIVE_VECTOR_LERP) ||
               test(CallOp::COOPERATIVE_VECTOR_POW) ||
               test(CallOp::COOPERATIVE_VECTOR_STEP) ||
               test(CallOp::COOPERATIVE_VECTOR_SMOOTHSTEP) ||
               test(CallOp::COOPERATIVE_VECTOR_ADD) ||
               test(CallOp::COOPERATIVE_VECTOR_SUB) ||
               test(CallOp::COOPERATIVE_VECTOR_MUL) ||
               test(CallOp::COOPERATIVE_VECTOR_DIV) ||
               test(CallOp::COOPERATIVE_VECTOR_LESS) ||
               test(CallOp::COOPERATIVE_VECTOR_LESS_EQUAL) ||
               test(CallOp::COOPERATIVE_VECTOR_GREATER) ||
               test(CallOp::COOPERATIVE_VECTOR_GREATER_EQUAL) ||
               test(CallOp::COOPERATIVE_VECTOR_EQUAL) ||
               test(CallOp::COOPERATIVE_VECTOR_NOT_EQUAL);
    }
    [[nodiscard]] auto uses_cluster_launch_control() const noexcept {
        return test(CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL) ||
               test(CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL_MULTICAST) ||
               test(CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_IS_CANCELED) ||
               test(CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_X) ||
               test(CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Y) ||
               test(CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Z) ||
               test(CallOp::MBARRIER_INIT) ||
               test(CallOp::MBARRIER_ARRIVE_EXPECT_TX) ||
               test(CallOp::MBARRIER_TRY_WAIT_PARITY) ||
               test(CallOp::FENCE_PROXY_ASYNC_ACQUIRE) ||
               test(CallOp::FENCE_PROXY_ASYNC_RELEASE) ||
               test(CallOp::MBARRIER_ARRIVE) ||
               test(CallOp::MBARRIER_ARRIVE_NO_COMPLETE) ||
               test(CallOp::MBARRIER_EXPECT_TX) ||
               test(CallOp::MBARRIER_TEST_WAIT_PARITY) ||
               test(CallOp::FENCE_MBARRIER_INIT) ||
               test(CallOp::FENCE_PROXY_ASYNC) ||
               test(CallOp::FENCE_PROXY_ASYNC_GENERIC_ACQUIRE) ||
               test(CallOp::FENCE_PROXY_ASYNC_GENERIC_RELEASE) ||
               test(CallOp::BARRIER_CLUSTER_ARRIVE) ||
               test(CallOp::BARRIER_CLUSTER_ARRIVE_RELAXED) ||
               test(CallOp::BARRIER_CLUSTER_WAIT) ||
               test(CallOp::BARRIER_CLUSTER_WAIT_ACQUIRE);
    }
};

  };// namespace luisa::compute

      LUISA_MAGIC_ENUM_RANGE(luisa::compute::CallOp, CUSTOM, EXPECT)

#endif// LUISA_AST_OP_H
