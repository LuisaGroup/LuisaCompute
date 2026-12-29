#pragma once

#include <cstdint>

#include <dxil_builder/dxil_builder.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

#include "target.h"// `DxilTargetFeatureMask`

// Luisa type -> DXIL type/layout plan for the native XIR -> DXIL compiler (M2b).
//
// The compiler distinguishes three views of one Luisa type:
//
//  * the *register* (SSA) type: what a value looks like while it lives in a
//    register. `bool` is `i1`, `boolN` is `<N x i1>`, matrices are an array of
//    column vectors and structures/arrays are LLVM aggregates of their logical
//    members;
//  * the *physical* layout: the exact byte image of the type as the host and the
//    buffer ABI define it (`Type::size()`/`Type::alignment()` recursion, so a
//    `vec3` is four lanes wide and a `bool` is exactly one byte);
//  * the *memory* layout used by function-local and thread-group memory: the same
//    recursion but with `bool` occupying a 4-byte `i32` slot, so no 8-bit memory
//    operation is ever emitted (plans 03 §4.1/§4.2, 06 §2).
//
// `DxilLayoutKind` selects the layout; `DxilTypePlan` caches the register and
// memory types per interned `Type *` identity within one compile.
namespace lc::dxil {

enum class DxilLayoutKind : uint8_t {
    // Exact host/resource ABI image: `bool` is one byte, `vec3` is padded to four
    // lanes, matrices are columns of padded vectors, arrays pack at element size.
    Physical,
    // Function-local / thread-group image: identical except that `bool` and
    // `boolN` lanes occupy 4-byte `i32` slots.
    Memory,
};

// A checked size/alignment pair (always a power-of-two alignment).
struct DxilTypeLayout {
    uint32_t size{0u};
    uint32_t alignment{0u};
};

// ---------------------------------------------------------------------------
// Supported type set
// ---------------------------------------------------------------------------

// A scalar the native DXIL target represents natively: `bool`, `int8`, `uint8`,
// `int16`, `uint16`, `float16`, `bfloat16`, `int32`, `uint32`, `float32`, `int64`,
// `uint64`, `float64`. The fp8 and fp4 scalars stay explicitly rejected (quantized
// storage), so a kernel using them fails with an actionable diagnostic instead of a
// silent emulation.
//
// M4d-2: DXIL has no `bfloat16_t` type, so `bfloat16` is a *software* payload: its
// register/memory image is the plain `i16` (the same image `uint16` uses) and every
// arithmetic/math operation widens to `f32`, computes there and narrows back with
// exact round-to-nearest-even and quiet-NaN preservation (`emit_bf16_to_f32` /
// `emit_f32_to_bf16` in emit.cpp). Note that `Type::is_float()` is *true* for
// `bfloat16` even though its register type is an integer, so use
// `dxil_has_float_register` wherever the DXIL *register* type matters.
//
// M4d-1: an 8-bit integer has two register modes. With `emulate_8bit` every
// `int8_t`/`uint8_t` value is an `i32` that is *canonical* - sign-extended from bit
// 7 for `int8_t`, zero-extended for `uint8_t` - so no `i8` instruction is ever
// emitted; without it (SM 6.9+) the value is a native `i8` and the module records
// `DxilTargetFeatureMask::Native8Bit`.
[[nodiscard]] bool is_dxil_scalar_type(const luisa::compute::Type *type) noexcept;
// A supported scalar, a 2/3/4-lane vector, a 2x2/3x3/4x4 matrix, a positive-length
// array or a structure of supported members (all checked recursively).
[[nodiscard]] bool is_dxil_value_type(const luisa::compute::Type *type) noexcept;
// Empty when `type` is a supported value type, otherwise the milestone/limit that
// rejects it. Used verbatim by the dialect diagnostics.
[[nodiscard]] luisa::string_view dxil_type_rejection_reason(const luisa::compute::Type *type) noexcept;

// M3c: the `IndirectDispatchBuffer` handle. It is the one opaque custom type the
// native DXIL profile binds as a writable descriptor (`RWStructuredBuffer<uint>`
// at the next `u` register, stride 4): DirectX executes GPU-authored indirect
// dispatch records directly through `ExecuteIndirect`, so no DX internal builtin
// is involved. The type is `Type::custom("LC_IndirectDispatchBuffer")`, which the
// AST declares as a `Variable::Tag::BUFFER` and XIR as a `REFERENCE` argument.
[[nodiscard]] bool is_indirect_dispatch_buffer_type(const luisa::compute::Type *type) noexcept;

// Bit width of the register representation of a supported scalar (1 for `bool`).
[[nodiscard]] uint32_t dxil_scalar_bit_width(const luisa::compute::Type *type) noexcept;
// Lane count of a supported type (1 for a scalar; the column count for a matrix,
// the element count for an array and the member count for a structure).
[[nodiscard]] uint32_t dxil_lane_count(const luisa::compute::Type *type) noexcept;
// Scalar element of a supported value type (the type itself for a scalar, the
// member/element scalar for aggregates).
[[nodiscard]] const luisa::compute::Type *dxil_scalar_element(const luisa::compute::Type *type) noexcept;
// True when a `bool` appears anywhere inside `type` (the fast path that skips the
// register/memory conversion of a type with no boolean leaf).
[[nodiscard]] bool dxil_contains_bool(const luisa::compute::Type *type) noexcept;
// True when an 8-bit integer appears anywhere inside `type` (the fast path that
// skips the 8-bit normalization of a type with no byte-sized integer leaf).
[[nodiscard]] bool dxil_contains_byte_scalar(const luisa::compute::Type *type) noexcept;
// True for `int8_t`/`uint8_t` (scalar, vector lane, matrix element or aggregate
// leaf), i.e. for every type whose register form is the 8-bit contract.
[[nodiscard]] bool dxil_is_8bit_integer(const luisa::compute::Type *type) noexcept;

// M4d-2: true for the `bfloat16` scalar itself (never for a vector: use
// `dxil_has_bfloat16_element` for the scalar-or-vector-or-aggregate question).
[[nodiscard]] bool dxil_is_bfloat16(const luisa::compute::Type *type) noexcept;
// True when `type` is `bfloat16` or contains a `bfloat16` leaf anywhere
// (vector, matrix, array, cooperative vector or structure, recursively).
[[nodiscard]] bool dxil_has_bfloat16_element(const luisa::compute::Type *type) noexcept;
// True when `type` is an 8-bit float (`float8_e4m3`/`float8_e5m2`) or contains
// one anywhere in its aggregate/vector/matrix elements, recursively.
[[nodiscard]] bool dxil_contains_float8_scalar(const luisa::compute::Type *type) noexcept;
// True when the *register* type of `type` is a DXIL floating type (`half`, `float`,
// `double`, scalar or `<N x ...>`). `bfloat16` is deliberately excluded: its SSA
// type is `i16` (scalar) or `<N x i16>`, so a `BitCast` is only needed for
// `float16`/`float32`/`float64`, never for the software BF16 payload.
[[nodiscard]] bool dxil_has_float_register(const luisa::compute::Type *type) noexcept;

// A legal `switch`/`indexed_branch` selector: an 8/16/32/64-bit integer scalar.
// This is deliberately *not* part of the value contract - a 64-bit selector may
// be an exact constant even though the arithmetic on it is M2-wide - so the wider
// selector type never leaks into a general value rule.
[[nodiscard]] bool is_dxil_switch_selector_type(const luisa::compute::Type *type) noexcept;
// 8, 16, 32 or 64; zero for a type that is not a legal selector. A selector
// narrower than 32 bits is widened to a word-wide discriminator by the emitter.
[[nodiscard]] uint32_t dxil_switch_selector_bit_width(const luisa::compute::Type *type) noexcept;
[[nodiscard]] bool is_dxil_switch_selector_signed(const luisa::compute::Type *type) noexcept;

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

// Checked layout of `type` under `kind`. Fails (with a diagnostic) for an
// unsupported type, a zero-length array, an overflowing size, or - for the
// physical kind - a computed size/alignment that disagrees with the interned
// Luisa type.
[[nodiscard]] bool dxil_type_layout(const luisa::compute::Type *type,
                                    DxilLayoutKind kind,
                                    DxilTypeLayout &layout,
                                    luisa::string &diagnostic) noexcept;

// Byte offset and type of element `index` of one aggregate level (structure
// member, array element, matrix column or vector lane). `type` must be an
// aggregate whose layout is defined for `kind`.
[[nodiscard]] bool dxil_aggregate_member(const luisa::compute::Type *type,
                                         uint32_t index,
                                         DxilLayoutKind kind,
                                         uint32_t &byte_offset,
                                         const luisa::compute::Type *&member) noexcept;

// Stride between successive elements of one aggregate level.
[[nodiscard]] uint32_t dxil_aggregate_stride(const luisa::compute::Type *type,
                                             DxilLayoutKind kind) noexcept;

// ---------------------------------------------------------------------------
// Type plan
// ---------------------------------------------------------------------------

class DxilTypePlan {

private:
    luisa::dxil::Builder &_builder;
    // M4d-1: 8-bit register mode. `true` keeps every `int8_t`/`uint8_t` value in a
    // canonical 32-bit register (SM 6.5/6.6/6.9), `false` uses the native SM 6.9
    // `i8` (and records `Native8Bit` in `_required_features`).
    bool _emulate_8bit{true};
    // Accumulator of the device capabilities the emitted module really depends on
    // (`DxilCodegenContext::required_target_features`). Owning it here records a bit
    // exactly when a type is materialized into the module.
    DxilTargetFeatureMask *_required_features{nullptr};
    luisa::unordered_map<const luisa::compute::Type *, luisa::dxil::TypeId> _register_types;
    luisa::unordered_map<const luisa::compute::Type *, luisa::dxil::TypeId> _memory_types;
    luisa::unordered_map<const luisa::compute::Type *, bool> _contains_bool;
    luisa::unordered_map<uint32_t, luisa::dxil::TypeId> _image_types;

public:
    explicit DxilTypePlan(luisa::dxil::Builder &builder,
                          bool emulate_8bit = true,
                          DxilTargetFeatureMask *required_features = nullptr) noexcept
        : _builder{builder},
          _emulate_8bit{emulate_8bit},
          _required_features{required_features} {}

    [[nodiscard]] bool emulate_8bit() const noexcept { return _emulate_8bit; }

    // SSA type of a supported value type (`bool` -> i1, `boolN` -> `<N x i1>`,
    // matrices -> `[N x <N x float>]`, structures/arrays -> LLVM aggregates).
    [[nodiscard]] luisa::dxil::TypeId register_type(const luisa::compute::Type *type) noexcept;
    // Addressable memory type of a supported value type (`bool` -> i32,
    // `boolN` -> `<N x i32>`; every other type keeps its register form).
    [[nodiscard]] luisa::dxil::TypeId memory_type(const luisa::compute::Type *type) noexcept;
    // Column type of a matrix (a vector of the matrix element type).
    [[nodiscard]] luisa::dxil::TypeId matrix_column_type(const luisa::compute::Type *type) noexcept;
    // `[words x i32]`: the word-granular image type of a local/thread-group object
    // (cached per word count).
    [[nodiscard]] luisa::dxil::TypeId image_type(uint32_t words) noexcept;
    // Bit width of the *register* form of the scalar element of `type`: 32 for an
    // emulated 8-bit integer, otherwise the declared width (1 for `bool`). Callers
    // use it to pick the exact `trunc`/`zext`/`sext` a conversion needs.
    [[nodiscard]] uint32_t register_bit_width(const luisa::compute::Type *type) noexcept;

    [[nodiscard]] bool contains_bool(const luisa::compute::Type *type) noexcept;

    // Bit-exact constant emission from raw Luisa storage bytes, at the physical
    // layout of `type`. Scalars are emitted through width-matched integer/bit
    // constructors, so -0.0, infinities and NaN payloads survive verbatim;
    // aggregates are assembled from their leaf constants at their exact byte
    // offsets. Returns an empty handle when the type is not representable.
    [[nodiscard]] luisa::dxil::ValueId emit_constant(const luisa::compute::Type *type,
                                                     const void *data) noexcept;
    // Zero of a supported value type.
    [[nodiscard]] luisa::dxil::ValueId zero(const luisa::compute::Type *type) noexcept;

private:
    // Recursive constant assembly from a physical byte image.
    [[nodiscard]] luisa::dxil::ValueId _emit_constant_at(const luisa::compute::Type *type,
                                                        const std::byte *base) noexcept;
};

}// namespace lc::dxil