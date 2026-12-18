#include "raster.h"
#include "emit.h"

#include <algorithm>
#include <array>

#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/passes/integer_alignment.h>

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

// ---------------------------------------------------------------------------
// Alignment proofs
// ---------------------------------------------------------------------------

// Lowest set bit of a non-zero value, and `limit` for zero.
[[nodiscard]] uint32_t lowest_set_bit_or(uint32_t value, uint32_t limit) noexcept {
    if (value == 0u) { return limit; }
    return value & (~value + 1u);
}

// The exact alignment an access at `byte_offset` can prove. Never rounded up: the
// value is the greatest power of two that divides every term of the address.
[[nodiscard]] uint32_t proven_alignment(uint32_t base_alignment, uint32_t byte_offset,
                                        uint32_t declared_alignment) noexcept {
    auto alignment = std::min({base_alignment, declared_alignment, 16u});
    alignment = std::min(alignment, lowest_set_bit_or(byte_offset, 1u << 30u));
    return alignment == 0u ? 1u : alignment;
}

// Proven alignment of a buffer access's byte base. For a byte-addressed buffer
// the index operand *is* the byte offset, so the XIR alignment proof (exact
// modulo the index bit width) directly bounds the address alignment. A typed
// buffer with a multi-byte element indexes elements instead of bytes, so its
// declared element alignment remains the proof.
[[nodiscard]] uint32_t proven_buffer_base_alignment(
    const DxilBufferResource &resource, const xir::Value *index_operand) noexcept {
    if (resource.byte_addressed || resource.stride <= 1u) {
        auto index_alignment = xir::integer_value_guaranteed_alignment(
            index_operand, 16u);
        return static_cast<uint32_t>(
            std::clamp<size_t>(index_alignment, 1u, 16u));
    }
    return std::max(resource.element_alignment, 1u);
}

// Maximum number of lanes one raw buffer operation can move for a scalar width.
[[nodiscard]] uint32_t max_chunk_lanes(const Type *scalar) noexcept {
    if (scalar->is_bool()) { return 1u; }
    switch (dxil_scalar_bit_width(scalar)) {
        case 16u: return 4u;
        case 32u: return 4u;
        case 64u: return 2u;
        default: return 1u;
    }
}

// Number of `rawBufferLoad`/`rawBufferStore` components for `remaining` lanes.
[[nodiscard]] uint32_t chunk_lanes(const Type *scalar, uint32_t remaining) noexcept {
    return std::min(remaining, max_chunk_lanes(scalar));
}

[[nodiscard]] uint8_t lane_mask(uint32_t lanes) noexcept {
    return static_cast<uint8_t>((1u << lanes) - 1u);
}

// rawBufferLoad/store coordinate pair for one access at `byte_offset` relative to
// the address base.
struct BufferCoords {
    luisa::dxil::ValueId index{};
    luisa::dxil::ValueId element_offset{};
};

[[nodiscard]] BufferCoords buffer_coords(luisa::dxil::Builder &builder,
                                         const DxilAddress &address,
                                         uint32_t byte_offset) noexcept {
    BufferCoords coords;
    if (address.stride == 0u) {
        // Byte-addressed resource: the index *is* the byte address and the
        // element offset has to stay inside the one-byte element, i.e. it is zero.
        coords.index = byte_offset == 0u ?
                           address.base :
                           builder.create_bin_op(luisa::dxil::BinaryOp::Add, address.base,
                                                 builder.make_int_constant(32u, byte_offset));
        coords.element_offset = {};
        return coords;
    }
    // Structured resource: the index is the element index and the second coordinate
    // is the byte offset inside the element. A stride-1 view (the SM 6.9 one-byte
    // structured form) still needs that constant coordinate, because the validator
    // rejects an undefined element offset on a structured resource.
    coords.index = address.base;
    coords.element_offset = builder.make_int_constant(32u, byte_offset);
    return coords;
}

// A one-byte cell inside a buffer, addressed as one byte of the
// containing aligned 32-bit word: `word >> shift & 0xff`. Both `bool` and the
// 8-bit integers use it, so a byte-sized element never issues a sub-word memory
// operation and never touches a neighbouring byte.
struct ByteCell {
    luisa::dxil::ValueId index{};
    luisa::dxil::ValueId element_offset{};
    luisa::dxil::ValueId shift{};
    luisa::dxil::ValueId byte_mask{};
    luisa::dxil::ValueId inverse_byte_mask{};
};

[[nodiscard]] ByteCell byte_cell(luisa::dxil::Builder &builder, const DxilAddress &address,
                                 uint32_t byte_offset) noexcept {
    ByteCell cell;
    if (address.stride > 1u) {
        // Structured element whose start is dword-aligned (the plan rejects a
        // sub-word leaf inside an element whose stride is not a multiple of four), so
        // the containing word is a constant offset inside the element.
        auto word_offset = byte_offset & ~3u;
        auto shift = (byte_offset & 3u) * 8u;
        cell.index = address.base;
        cell.element_offset = builder.make_int_constant(32u, word_offset);
        cell.shift = builder.make_int_constant(32u, shift);
        cell.byte_mask = builder.make_int_constant(32u, 0xffu << shift);
        cell.inverse_byte_mask = builder.make_int_constant(32u, ~(0xffu << shift));
        return cell;
    }
    // Byte-addressed resource: the byte address is dynamic, so the containing
    // word address and the byte shift are computed at runtime. Both the atomic
    // coordinate and the raw load/store address a raw view by byte offset, so the
    // same word address is used for the compare-exchange and for the read.
    auto byte_address = byte_offset == 0u ?
                            address.base :
                            builder.create_bin_op(luisa::dxil::BinaryOp::Add, address.base,
                                                  builder.make_int_constant(32u, byte_offset));
    cell.index = builder.create_bin_op(luisa::dxil::BinaryOp::And, byte_address,
                                       builder.make_int_constant(32u, 0xfffffffcu));
    // A stride-1 structured view (SM 6.9 one-byte resources) is still a structured
    // resource, whose element offset is a required (constant) coordinate; only a true
    // byte-address view leaves it undefined.
    cell.element_offset = address.stride == 1u ? builder.make_int_constant(32u, 0u) :
                                                  luisa::dxil::ValueId{};
    cell.shift = builder.create_bin_op(
        luisa::dxil::BinaryOp::Shl,
        builder.create_bin_op(luisa::dxil::BinaryOp::And, byte_address,
                              builder.make_int_constant(32u, 3u)),
        builder.make_int_constant(32u, 3u));
    cell.byte_mask = builder.create_bin_op(luisa::dxil::BinaryOp::Shl,
                                           builder.make_int_constant(32u, 0xffu),
                                           cell.shift);
    cell.inverse_byte_mask = builder.create_bin_op(luisa::dxil::BinaryOp::Xor, cell.byte_mask,
                                                  builder.make_int_constant(32u, 0xffffffffu));
    return cell;
}

}// namespace

// ---------------------------------------------------------------------------
// Address helpers
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_word_pointer(const DxilAddress &address,
                                                           uint32_t byte_offset) noexcept {
    if (!address.is_memory() || !address.base) {
        add_error("codegen", "a private address is required for a word pointer");
        return {};
    }
    if ((byte_offset & 3u) != 0u) {
        add_error("codegen", luisa::format(
                                 "the local memory offset {} is not word aligned", byte_offset));
        return {};
    }
    auto array = _types.image_type(address.object_words);
    if (!array) {
        add_error("codegen", luisa::format(
                                 "the private image of {} word(s) is not available",
                                 address.object_words));
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    luisa::dxil::ValueId word{};
    auto constant_words = byte_offset / 4u;
    if (static_cast<bool>(address.dynamic_words)) {
        word = constant_words == 0u ?
                   address.dynamic_words :
                   _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                          address.dynamic_words,
                                          _builder.make_int_constant(32u, constant_words));
    } else {
        word = _builder.make_int_constant(32u, constant_words);
    }
    if (!word) { return {}; }
    // The index is applied to the *image array* (`{0, word}`), never to a scalar
    // pointer: DXIL rejects a GEP whose provable object is a single element.
    auto indices = std::array<luisa::dxil::ValueId, 2u>{
        _builder.make_int_constant(32u, 0u), word};
    return _builder.create_gep(array, address.base,
                               luisa::span<const luisa::dxil::ValueId>{indices.data(),
                                                                       indices.size()},
                               false);
}

luisa::dxil::ValueId DxilCodegenContext::emit_load_word(const DxilAddress &address,
                                                        uint32_t byte_offset) noexcept {
    auto i32 = _builder.make_int_type(32u);
    if (address.is_buffer()) {
        auto coords = buffer_coords(_builder, address, byte_offset);
        if (!coords.index) { return {}; }
        auto alignment = address.stride <= 1u ?
                             4u :
                             proven_alignment(address.alignment, byte_offset, 4u);
        auto loaded = _builder.create_raw_buffer_load(address.handle, coords.index,
                                                      coords.element_offset, 0x1u,
                                                      alignment, i32);
        if (!loaded) { return {}; }
        return _builder.create_extract_value(
            loaded, luisa::span<const uint32_t>{std::array<uint32_t, 1u>{0u}.data(), 1u});
    }
    auto pointer = emit_word_pointer(address, byte_offset);
    if (!pointer) { return {}; }
    return _builder.create_load(pointer, 4u);
}

void DxilCodegenContext::emit_store_word(const DxilAddress &address, uint32_t byte_offset,
                                         luisa::dxil::ValueId word) noexcept {
    if (!word) { return; }
    if (address.is_buffer()) {
        auto coords = buffer_coords(_builder, address, byte_offset);
        if (!coords.index) { return; }
        auto i32 = _builder.make_int_type(32u);
        auto alignment = address.stride <= 1u ?
                             4u :
                             proven_alignment(address.alignment, byte_offset, 4u);
        std::array<luisa::dxil::ValueId, 4u> values{word, {}, {}, {}};
        _builder.create_raw_buffer_store(address.handle, coords.index, coords.element_offset,
                                         values, 0x1u, alignment, i32);
        return;
    }
    auto pointer = emit_word_pointer(address, byte_offset);
    if (!pointer) { return; }
    _builder.create_store(word, pointer, 4u);
}

// ---------------------------------------------------------------------------
// M4d-1: the 8-bit integer register contract
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::normalize_emulated_i8(
    luisa::dxil::ValueId value, const Type *type) noexcept {
    if (!value || type == nullptr) { return value; }
    auto *element = dxil_scalar_element(type);
    if (!dxil_is_8bit_integer(element)) { return value; }
    // A native `i8` already holds exactly its low eight bits, so it is canonical.
    if (native_8bit()) { return value; }
    auto lanes = dxil_lane_count(type);
    if (lanes <= 1u) {
        if (element->is_int()) {
            auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, value,
                                                  _builder.make_int_constant(32u, 24u));
            if (!shifted) { return {}; }
            return _builder.create_bin_op(luisa::dxil::BinaryOp::AShr, shifted,
                                          _builder.make_int_constant(32u, 24u));
        }
        return _builder.create_bin_op(luisa::dxil::BinaryOp::And, value,
                                      _builder.make_int_constant(32u, 0xffu));
    }
    // Vector: normalize one lane at a time. The builder never splats a scalar
    // constant into a vector shift, so the lane loop is the exact form.
    auto vector_type = _types.register_type(type);
    if (!vector_type) { return {}; }
    auto lane_count = dxil_lane_count(type);
    luisa::vector<luisa::dxil::ValueId> normalized_lanes;
    normalized_lanes.reserve(lane_count);
    for (auto i = 0u; i < lane_count; ++i) {
        auto lane = _builder.create_extract_element(
            value, _builder.make_int_constant(32u, i));
        if (!lane) { return {}; }
        auto normalized = normalize_emulated_i8(lane, element);
        if (!normalized) { return {}; }
        normalized_lanes.emplace_back(normalized);
    }
    return assemble_lanes(vector_type,
                          luisa::span<const luisa::dxil::ValueId>{
                              normalized_lanes.data(), normalized_lanes.size()});
}

luisa::dxil::ValueId DxilCodegenContext::narrow_working_to_register(
    luisa::dxil::ValueId value, const Type *type) noexcept {
    if (!value || type == nullptr) { return value; }
    auto *element = dxil_scalar_element(type);
    if (!dxil_is_8bit_integer(element)) { return value; }
    if (!native_8bit()) { return normalize_emulated_i8(value, type); }
    auto lanes = dxil_lane_count(type);
    auto i8 = _builder.make_int_type(8u);
    if (lanes <= 1u) {
        return _builder.create_cast(luisa::dxil::CastOp::Trunc, value, i8);
    }
    auto i8_vector = _builder.make_vector_type(i8, lanes);
    return _builder.create_cast(luisa::dxil::CastOp::Trunc, value, i8_vector);
}

luisa::dxil::ValueId DxilCodegenContext::widen_8bit_to_word(
    luisa::dxil::ValueId value, const Type *type) noexcept {
    if (!value || type == nullptr) { return value; }
    auto *element = dxil_scalar_element(type);
    if (!dxil_is_8bit_integer(element)) { return value; }
    auto lanes = dxil_lane_count(type);
    auto i32 = _builder.make_int_type(32u);
    auto i32_type = lanes <= 1u ? i32 : _builder.make_vector_type(i32, lanes);
    auto op = element->is_int() ? luisa::dxil::CastOp::SExt : luisa::dxil::CastOp::ZExt;
    return _builder.create_cast(op, value, i32_type);
}

// ---------------------------------------------------------------------------
// One byte of a buffer word, written through a masked compare-exchange loop
// ---------------------------------------------------------------------------
void DxilCodegenContext::emit_buffer_byte_store(const DxilAddress &address,
                                                uint32_t byte_offset,
                                                luisa::dxil::ValueId byte_value) noexcept {
    if (!byte_value || !address.is_buffer()) {
        add_error("codegen", "a one-byte buffer store needs a buffer address and a value");
        return;
    }
    auto i32 = _builder.make_int_type(32u);
    auto cell = byte_cell(_builder, address, byte_offset);
    auto masked = _builder.create_bin_op(luisa::dxil::BinaryOp::And, byte_value,
                                          _builder.make_int_constant(32u, 0xffu));
    auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, masked, cell.shift);
    if (!shifted) {
        add_error("codegen", "failed to place the stored byte");
        return;
    }
    std::array<luisa::dxil::ValueId, 3u> coord{
        cell.index, cell.element_offset, luisa::dxil::ValueId{}};
    auto function = _current_scope == nullptr ?
                        luisa::dxil::FunctionId{} :
                        _current_scope->function_id;
    if (!function) {
        add_error("codegen", "the one-byte store has no enclosing DXIL function");
        return;
    }
    auto zero = _builder.make_int_constant(32u, 0u);
    auto merge = _builder.make_block(function, "byte_store_merge");
    if (!merge || !zero) { add_error("codegen", "invalid byte store continuation"); return; }
    if (_shader_model.kind == luisa::dxil::ShaderKind::Pixel && !(_raster && _raster->info.discard)) {
        auto active = _builder.make_block(function, "byte_store_active");
        auto helper = emit_is_pixel_helper_lane();
        if (!active || !helper) { add_error("codegen", "failed to guard byte store"); return; }
        _builder.create_cond_branch(helper, merge, active);
        _builder.set_build_point(active);
    }
    // A compare-exchange against zero reports the current word.
    auto peek = _builder.create_atomic_compare_exchange(address.handle, coord, zero, zero);
    if (!peek) {
        add_error("codegen", "failed to read the one-byte word");
        return;
    }
    auto condition_block = _builder.build_point();
    auto header = _builder.make_block(function, "byte_store_header");
    auto body = _builder.make_block(function, "byte_store_body");
    if (!header || !body || !condition_block) {
        add_error("codegen", "failed to create the one-byte store loop blocks");
        return;
    }
    _builder.create_branch(header);
    _builder.set_build_point(header);
    auto phi = _builder.create_phi(i32, 2u, "byte_word");
    auto current_byte = _builder.create_bin_op(luisa::dxil::BinaryOp::And, phi,
                                               cell.byte_mask);
    auto matches = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, current_byte, shifted);
    _builder.create_cond_branch(matches, merge, body);
    _builder.set_build_point(body);
    auto cleared = _builder.create_bin_op(luisa::dxil::BinaryOp::And, phi,
                                          cell.inverse_byte_mask);
    auto merged = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, cleared, shifted);
    auto previous = _builder.create_atomic_compare_exchange(address.handle, coord, phi, merged);
    if (!previous) {
        add_error("codegen", "failed to update the one-byte word");
        _builder.create_branch(merge);
    } else {
        _builder.create_branch(header);
    }
    _builder.add_phi_incoming(phi, peek, condition_block);
    if (previous) { _builder.add_phi_incoming(phi, previous, body); }
    _builder.set_build_point(merge);
    // The store split the block, so a PHI incoming edge of the current XIR block must
    // name the loop's merge block, not its entry block (M4a).
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, merge);
    }
}

// ---------------------------------------------------------------------------
// Scalar access
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_load_scalar(const DxilAddress &address,
                                                          const Type *scalar,
                                                          uint32_t byte_offset) noexcept {
    if (scalar == nullptr || !is_dxil_scalar_type(scalar)) {
        add_error("codegen", luisa::format(
                                 "cannot load scalar '{}' from memory",
                                 scalar == nullptr ? "<null>" : scalar->description()));
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    if (scalar->is_bool()) {
        if (address.is_buffer()) {
            auto cell = byte_cell(_builder, address, byte_offset);
            auto loaded = _builder.create_raw_buffer_load(address.handle, cell.index,
                                                          cell.element_offset, 0x1u, 4u, i32);
            if (!loaded) {
                add_error("codegen", "failed to load the bool word");
                return {};
            }
            auto word = _builder.create_extract_value(
                loaded, luisa::span<const uint32_t>{std::array<uint32_t, 1u>{0u}.data(), 1u});
            auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, word, cell.shift);
            auto masked = _builder.create_bin_op(luisa::dxil::BinaryOp::And, shifted,
                                                 _builder.make_int_constant(32u, 0xffu));
            return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, masked,
                                       _builder.make_int_constant(32u, 0u));
        }
        // Local/thread-group memory keeps a bool in a 4-byte slot.
        auto word = emit_load_word(address, byte_offset);
        if (!word) { return {}; }
        return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, word,
                                   _builder.make_int_constant(32u, 0u));
    }
    auto ssa = _types.register_type(scalar);
    if (!ssa) {
        add_error("codegen", luisa::format("scalar '{}' has no DXIL register type",
                                          scalar->description()));
        return {};
    }
    auto size = dxil_scalar_bit_width(scalar) / 8u;
    if (size == 1u) {
        // M4d-1: one byte of an aligned 32-bit word, exactly like a `bool`. The word
        // read never issues a sub-word memory operation, and the extracted byte is
        // re-normalized to the canonical 8-bit register form (sign extension for
        // `int8_t`, zero extension for `uint8_t`).
        auto i32 = _builder.make_int_type(32u);
        if (address.is_buffer()) {
                        // Both register modes read the byte out of its aligned 32-bit word. The `i8`
            // component form of `dx.op.rawBufferLoad` exists only from DXIL 1.9 on (and the
            // bundled pipeline cannot emit `i8` values at all), while the masked word is
            // accepted on every shader model *and* on a stride-1 structured view, so one
            // form serves both register modes.
            auto cell = byte_cell(_builder, address, byte_offset);
            auto loaded = _builder.create_raw_buffer_load(address.handle, cell.index,
                                                          cell.element_offset, 0x1u, 4u, i32);
            if (!loaded) {
                add_error("codegen", "failed to load a one-byte word");
                return {};
            }
            auto word = _builder.create_extract_value(
                loaded, luisa::span<const uint32_t>{std::array<uint32_t, 1u>{0u}.data(), 1u});
            auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, word, cell.shift);
            auto masked = _builder.create_bin_op(luisa::dxil::BinaryOp::And, shifted,
                                                 _builder.make_int_constant(32u, 0xffu));
            return narrow_working_to_register(masked, scalar);
        }
        // Local/thread-group memory keeps a one-byte leaf in a 4-byte word slot.
        auto word = emit_load_word(address, byte_offset);
        if (!word) { return {}; }
        auto masked = _builder.create_bin_op(luisa::dxil::BinaryOp::And, word,
                                             _builder.make_int_constant(32u, 0xffu));
        return narrow_working_to_register(masked, scalar);
    }
    if (address.is_buffer()) {
        auto coords = buffer_coords(_builder, address, byte_offset);
        if (!coords.index) { return {}; }
          auto alignment = proven_alignment(address.alignment, byte_offset, size);
          auto loaded = _builder.create_raw_buffer_load(address.handle, coords.index,
                                                        coords.element_offset, 0x1u,
                                                        alignment, ssa);
        if (!loaded) {
            add_error("codegen", luisa::format(
                                     "failed to load a {}-bit value from a buffer",
                                     dxil_scalar_bit_width(scalar)));
            return {};
        }
        return _builder.create_extract_value(
            loaded, luisa::span<const uint32_t>{std::array<uint32_t, 1u>{0u}.data(), 1u});
    }
    // Local/thread-group memory is a word-granular image, so a 16/32-bit leaf is
    // one word load and a 64-bit leaf is two of them; no sub-word or vector-typed
    // memory access is ever emitted.
    if (size == 2u) {
        auto word = emit_load_word(address, byte_offset);
        if (!word) { return {}; }
        auto i16 = _builder.make_int_type(16u);
        auto bits = _builder.create_cast(luisa::dxil::CastOp::Trunc, word, i16);
        if (!bits) { return {}; }
        // Only a scalar whose *register* type is a DXIL float needs the bitcast: a
        // `bfloat16` payload already *is* an `i16` (M4d-2).
        return dxil_has_float_register(scalar) ?
                   _builder.create_cast(luisa::dxil::CastOp::BitCast, bits, ssa) :
                   bits;
    }
    if (size == 4u) {
        auto word = emit_load_word(address, byte_offset);
        if (!word) { return {}; }
        return dxil_has_float_register(scalar) ?
                   _builder.create_cast(luisa::dxil::CastOp::BitCast, word, ssa) :
                   word;
    }
    if (size == 8u) {
        auto low = emit_load_word(address, byte_offset);
        auto high = emit_load_word(address, byte_offset + 4u);
        if (!low || !high) { return {}; }
        auto i64 = _builder.make_int_type(64u);
        auto low64 = _builder.create_cast(luisa::dxil::CastOp::ZExt, low, i64);
        auto high64 = _builder.create_cast(luisa::dxil::CastOp::ZExt, high, i64);
        auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, high64,
                                              _builder.make_int_constant(64u, 32u));
        auto word = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, low64, shifted);
        if (!word) { return {}; }
        return dxil_has_float_register(scalar) ?
                   _builder.create_cast(luisa::dxil::CastOp::BitCast, word, ssa) :
                   word;
    }
    add_error("codegen",
              luisa::format("the {}-bit scalar '{}' has no word-granular local memory "
                            "representation",
                            dxil_scalar_bit_width(scalar), scalar->description()));
    return {};
}

void DxilCodegenContext::emit_store_scalar(const DxilAddress &address, const Type *scalar,
                                           luisa::dxil::ValueId value,
                                           uint32_t byte_offset) noexcept {
    if (scalar == nullptr || !is_dxil_scalar_type(scalar) || !value) {
        add_error("codegen", luisa::format(
                                 "cannot store scalar '{}' to memory",
                                 scalar == nullptr ? "<null>" : scalar->description()));
        return;
    }
    auto i32 = _builder.make_int_type(32u);
    if (scalar->is_bool()) {
        if (address.is_buffer()) {
            // A one-byte store must never touch the neighbouring bytes: update
            // exactly one byte of the containing 32-bit word with an atomic
            // compare-exchange loop (plans 03 §5.2, 04 §5.1).
            auto byte = _builder.create_cast(luisa::dxil::CastOp::ZExt, value, i32);
            if (!byte) {
                add_error("codegen", "failed to widen the stored boolean byte");
                return;
            }
            emit_buffer_byte_store(address, byte_offset, byte);
            return;
        }
        auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, value, i32);
        emit_store_word(address, byte_offset, widened);
        return;
    }
    auto ssa = _types.register_type(scalar);
    if (!ssa) { return; }
    auto size = dxil_scalar_bit_width(scalar) / 8u;
    if (size == 1u) {
        // M4d-1: one byte of an aligned 32-bit word, exactly like a `bool`. In
        // emulated mode the masked compare-exchange loop keeps neighbouring bytes
        // intact; SM 6.9 native mode stores the byte directly, because a native `i8`
        // access is already byte granular.
        if (address.is_buffer()) {
            // A one-byte store never touches a neighbouring byte: the masked
            // compare-exchange lane update is the same in both register modes (a native
            // `i8` value is zero-extended into the word first).
            auto byte = native_8bit() ?
                            _builder.create_cast(luisa::dxil::CastOp::ZExt, value, i32) :
                            _builder.create_bin_op(luisa::dxil::BinaryOp::And, value,
                                                   _builder.make_int_constant(32u, 0xffu));
            if (!byte) { return; }
            emit_buffer_byte_store(address, byte_offset, byte);
            return;
        }
        // Word-granular local/thread-group slot: only the low byte is meaningful.
        auto word = native_8bit() ?
                        _builder.create_cast(luisa::dxil::CastOp::ZExt, value, i32) :
                        _builder.create_bin_op(luisa::dxil::BinaryOp::And, value,
                                               _builder.make_int_constant(32u, 0xffu));
        if (!word) { return; }
        emit_store_word(address, byte_offset, word);
        return;
    }
    if (address.is_buffer()) {
        auto coords = buffer_coords(_builder, address, byte_offset);
        if (!coords.index) { return; }
          auto alignment = proven_alignment(address.alignment, byte_offset, size);
          std::array<luisa::dxil::ValueId, 4u> values{value, {}, {}, {}};
          _builder.create_raw_buffer_store(address.handle, coords.index, coords.element_offset,
                                           values, 0x1u, alignment, ssa);
        return;
    }
    if (size == 2u) {
        auto i16 = _builder.make_int_type(16u);
        auto bits = dxil_has_float_register(scalar) ?
                        _builder.create_cast(luisa::dxil::CastOp::BitCast, value, i16) :
                        value;
        if (!bits) { return; }
        auto word = _builder.create_cast(luisa::dxil::CastOp::ZExt, bits, i32);
        if (!word) { return; }
        emit_store_word(address, byte_offset, word);
        return;
    }
    if (size == 4u) {
        auto word = dxil_has_float_register(scalar) ?
                        _builder.create_cast(luisa::dxil::CastOp::BitCast, value, i32) :
                        value;
        emit_store_word(address, byte_offset, word);
        return;
    }
    if (size == 8u) {
        auto i64 = _builder.make_int_type(64u);
        auto bits = dxil_has_float_register(scalar) ?
                        _builder.create_cast(luisa::dxil::CastOp::BitCast, value, i64) :
                        value;
        if (!bits) { return; }
        auto low = _builder.create_cast(luisa::dxil::CastOp::Trunc, bits, i32);
        auto high = _builder.create_cast(
            luisa::dxil::CastOp::Trunc,
            _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, bits,
                                   _builder.make_int_constant(64u, 32u)),
            i32);
        if (!low || !high) { return; }
        emit_store_word(address, byte_offset, low);
        emit_store_word(address, byte_offset + 4u, high);
        return;
    }
    add_error("codegen",
              luisa::format("the {}-bit scalar '{}' has no word-granular local memory "
                            "representation",
                            dxil_scalar_bit_width(scalar), scalar->description()));
}

// ---------------------------------------------------------------------------
// Recursive value access
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_load_value(const DxilAddress &address,
                                                         const Type *type,
                                                         uint32_t byte_offset) noexcept {
    if (type == nullptr) {
        add_error("codegen", "cannot load a value without a type");
        return {};
    }
    if (type->is_scalar()) { return emit_load_scalar(address, type, byte_offset); }
    if (type->is_vector()) {
        auto *element = type->element();
        auto lanes = type->dimension();
        // Per-lane byte stride of the layout the address uses: one byte for a
        // `bool` in the physical resource image, four bytes in the word-granular
        // local/thread-group image.
        auto element_size = dxil_aggregate_stride(type, address.layout);
        if (address.is_buffer()) {
            // Chunked raw buffer load: up to 4 lanes of 16/32-bit data and up to 2
            // lanes of 64-bit data per operation.
            luisa::vector<luisa::dxil::ValueId> values;
            values.reserve(lanes);
            for (auto start = 0u; start < lanes;) {
                auto count = chunk_lanes(element, lanes - start);
                auto offset = byte_offset + start * element_size;
                if (element->is_bool() || dxil_is_8bit_integer(element)) {
                    for (auto i = 0u; i < count; ++i) {
                        auto value = emit_load_scalar(address, element,
                                                      offset + i * element_size);
                        if (!value) { return {}; }
                        values.emplace_back(value);
                    }
                } else {
                    auto ssa = _types.register_type(element);
                    auto coords = buffer_coords(_builder, address, offset);
                    if (!coords.index) { return {}; }
                    auto alignment = proven_alignment(
                        address.alignment, offset, type->alignment());
                    // `rawBufferLoad` is overloaded on the *scalar* type; the
                    // component count comes from the write mask.
                    auto loaded = _builder.create_raw_buffer_load(
                        address.handle, coords.index, coords.element_offset,
                        lane_mask(count), alignment, ssa);
                    if (!loaded) {
                        add_error("codegen", luisa::format(
                                                 "failed to load {} lane(s) of a "
                                                 "vector from a buffer",
                                                 count));
                        return {};
                    }
                    for (auto i = 0u; i < count; ++i) {
                        auto index = std::array<uint32_t, 1u>{i};
                        auto lane = _builder.create_extract_value(
                            loaded, luisa::span<const uint32_t>{index.data(), index.size()});
                        if (!lane) { return {}; }
                        values.emplace_back(lane);
                    }
                }
                start += count;
            }
            if (values.size() == 1u) { return values.front(); }
            auto vector_type = _types.register_type(type);
            return assemble_lanes(vector_type,
                                  luisa::span<const luisa::dxil::ValueId>{values.data(), values.size()});
        }
        // Private/thread-group memory is word granular and DXIL forbids a
        // vector-typed memory operation, so every lane is loaded on its own.
        luisa::vector<luisa::dxil::ValueId> lanes_values;
        lanes_values.reserve(lanes);
        for (auto i = 0u; i < lanes; ++i) {
            auto lane = emit_load_scalar(address, element, byte_offset + i * element_size);
            if (!lane) { return {}; }
            lanes_values.emplace_back(lane);
        }
        if (lanes_values.size() == 1u) { return lanes_values.front(); }
        return assemble_lanes(_types.register_type(type),
                              luisa::span<const luisa::dxil::ValueId>{lanes_values.data(),
                                                                      lanes_values.size()});
    }
    if (type->is_matrix()) {
        auto dimension = type->dimension();
        auto array_type = _types.register_type(type);
        if (!array_type) { return {}; }
        auto result = _builder.make_undef(array_type);
        for (auto i = 0u; i < dimension; ++i) {
            auto offset = uint32_t{0u};
            auto *column = static_cast<const Type *>(nullptr);
            if (!dxil_aggregate_member(type, i, address.layout, offset, column)) {
                add_error("codegen", luisa::format("cannot lay out column {} of '{}'",
                                                   i, type->description()));
                return {};
            }
            auto value = emit_load_value(address, column, byte_offset + offset);
            if (!value) { return {}; }
            result = insert_value_at(result, value, i);
            if (!result) { return {}; }
        }
        return result;
    }
    if (type->is_array() || type->is_cooperative_vector()) {
        auto dimension = type->dimension();
        auto *element = type->element();
        auto array_type = _types.register_type(type);
        if (!array_type) { return {}; }
        auto stride = dxil_aggregate_stride(type, address.layout);
        auto result = _builder.make_undef(array_type);
        for (auto i = 0u; i < dimension; ++i) {
            auto value = emit_load_value(address, element, byte_offset + i * stride);
            if (!value) { return {}; }
            result = insert_value_at(result, value, i);
            if (!result) { return {}; }
        }
        return result;
    }
    auto members = type->members();
    auto struct_type = _types.register_type(type);
    if (!struct_type) { return {}; }
    auto result = _builder.make_undef(struct_type);
    for (auto i = 0u; i < members.size(); ++i) {
        auto offset = uint32_t{0u};
        auto *member = static_cast<const Type *>(nullptr);
        if (!dxil_aggregate_member(type, i, address.layout, offset, member)) {
            add_error("codegen", luisa::format("cannot lay out member {} of '{}'",
                                               i, type->description()));
            return {};
        }
        auto value = emit_load_value(address, member, byte_offset + offset);
        if (!value) { return {}; }
        result = insert_value_at(result, value, i);
        if (!result) { return {}; }
    }
    return result;
}

void DxilCodegenContext::emit_store_value(const DxilAddress &address, const Type *type,
                                          luisa::dxil::ValueId value,
                                          uint32_t byte_offset) noexcept {
    if (type == nullptr || !value) {
        add_error("codegen", "cannot store a value without a type");
        return;
    }
    if (type->is_scalar()) {
        emit_store_scalar(address, type, value, byte_offset);
        return;
    }
    if (type->is_vector()) {
        auto *element = type->element();
        auto lanes = type->dimension();
        // Per-lane byte stride of the layout the address uses: one byte for a
        // `bool` in the physical resource image, four bytes in the word-granular
        // local/thread-group image.
        auto element_size = dxil_aggregate_stride(type, address.layout);
        if (address.is_buffer()) {
            for (auto start = 0u; start < lanes;) {
                auto count = chunk_lanes(element, lanes - start);
                auto offset = byte_offset + start * element_size;
                if (element->is_bool() || dxil_is_8bit_integer(element)) {
                    for (auto i = 0u; i < count; ++i) {
                        auto lane = _builder.create_extract_element(
                            value, _builder.make_int_constant(32u, start + i));
                        if (!lane) {
                            add_error("codegen", "failed to extract a bool lane");
                            return;
                        }
                        emit_store_scalar(address, element, lane, offset + i * element_size);
                    }
                } else {
                    auto ssa = _types.register_type(element);
                    auto coords = buffer_coords(_builder, address, offset);
                    if (!coords.index) { return; }
                      auto alignment = proven_alignment(
                          address.alignment, offset, type->alignment());
                      std::array<luisa::dxil::ValueId, 4u> values{};
                    for (auto i = 0u; i < count; ++i) {
                        values[i] = count == 1u && start == 0u ?
                                        value :
                                        _builder.create_extract_element(
                                            value, _builder.make_int_constant(32u, start + i));
                        if (!values[i]) {
                            add_error("codegen", "failed to extract a vector lane");
                            return;
                        }
                    }
                    _builder.create_raw_buffer_store(address.handle, coords.index,
                                                     coords.element_offset, values,
                                                     lane_mask(count), alignment, ssa);
                }
                start += count;
            }
            return;
        }
        // Word-granular memory: store each lane separately (DXIL forbids a
        // vector-typed memory operation).
        for (auto i = 0u; i < lanes; ++i) {
            auto lane = _builder.create_extract_element(
                value, _builder.make_int_constant(32u, i));
            if (!lane) {
                add_error("codegen", "failed to extract a stored vector lane");
                return;
            }
            emit_store_scalar(address, element, lane, byte_offset + i * element_size);
        }
        return;
    }
    if (type->is_matrix()) {
        auto dimension = type->dimension();
        for (auto i = 0u; i < dimension; ++i) {
            auto offset = uint32_t{0u};
            auto *column = static_cast<const Type *>(nullptr);
            if (!dxil_aggregate_member(type, i, address.layout, offset, column)) {
                add_error("codegen", luisa::format("cannot lay out column {} of '{}'",
                                                   i, type->description()));
                return;
            }
            auto column_value = extract_value_at(value, i);
            if (!column_value) {
                add_error("codegen", "failed to extract a matrix column");
                return;
            }
            emit_store_value(address, column, column_value, byte_offset + offset);
        }
        return;
    }
    if (type->is_array() || type->is_cooperative_vector()) {
        auto dimension = type->dimension();
        auto *element = type->element();
        auto stride = dxil_aggregate_stride(type, address.layout);
        for (auto i = 0u; i < dimension; ++i) {
            auto element_value = extract_value_at(value, i);
            if (!element_value) {
                add_error("codegen", "failed to extract an array element");
                return;
            }
            emit_store_value(address, element, element_value, byte_offset + i * stride);
        }
        return;
    }
    auto members = type->members();
    for (auto i = 0u; i < members.size(); ++i) {
        auto offset = uint32_t{0u};
        auto *member = static_cast<const Type *>(nullptr);
        if (!dxil_aggregate_member(type, i, address.layout, offset, member)) {
            add_error("codegen", luisa::format("cannot lay out member {} of '{}'",
                                               i, type->description()));
            return;
        }
        auto member_value = extract_value_at(value, i);
        if (!member_value) {
            add_error("codegen", luisa::format("failed to extract member {} of '{}'",
                                               i, type->description()));
            return;
        }
        emit_store_value(address, member, member_value, byte_offset + offset);
    }
}

luisa::dxil::ValueId DxilCodegenContext::normalize_buffer_index(
    luisa::dxil::ValueId index, const Type *index_type) noexcept {
    if (!index || index_type == nullptr || !index_type->is_scalar()) { return index; }
    // The *register* width of the index, so an emulated 8-bit index (already a
    // canonical 32-bit value) needs no conversion at all.
    auto bits = _types.register_bit_width(index_type);
    if (bits == 32u) { return index; }
    auto i32 = _builder.make_int_type(32u);
    if (bits > 32u) {
        return _builder.create_cast(luisa::dxil::CastOp::Trunc, index, i32);
    }
    if (bits == 0u) { return index; }
    auto op = index_type->is_int() ?
                  luisa::dxil::CastOp::SExt :
                  luisa::dxil::CastOp::ZExt;
    return _builder.create_cast(op, index, i32);
}

// ---------------------------------------------------------------------------
// Buffer read/write instructions
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_buffer_read(
    const xir::Instruction *instruction) noexcept {
    auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
    auto op = read->op();
    if (read->operand_count() < 2u) {
        add_error_at(instruction, "a buffer read needs a resource and an index");
        return {};
    }
    auto *resource_value = read->operand(0u);
    auto *buffer_type = resource_value == nullptr ? nullptr : resource_value->type();
    auto *element = buffer_type != nullptr && buffer_type->is_buffer() ?
                        buffer_type->element() :
                        nullptr;
    auto *result_type = read->type();
    auto *load_type = element != nullptr ? element : result_type;
    if (!is_dxil_value_type(load_type)) {
        add_error_at(instruction,
                     luisa::format("buffer read of '{}' is not representable: {}",
                                   load_type == nullptr ? "<null>" : load_type->description(),
                                   dxil_type_rejection_reason(load_type)));
        return {};
    }
    auto it = _buffer_resources.find(resource_value);
    if (it == _buffer_resources.end()) {
        add_error_at(instruction, "the buffer read operand is not a bound buffer argument");
        return {};
    }
    auto *index_operand = read->operand(1u);
    auto index = normalize_buffer_index(
        emit_value(index_operand),
        index_operand == nullptr ? nullptr : index_operand->type());
    if (!index) {
        add_error_at(instruction, "the buffer read index is not available");
        return {};
    }
      auto &resource = it->second;
      auto base_alignment =
          proven_buffer_base_alignment(resource, index_operand);
      // M4a: a debug out-of-range read is reported and the invocation aborts *before*
    // the invalid address is formed. The bound is the element count for a structured
    // (or one-byte typed) buffer and the byte size for a `void`/byte-address buffer,
    // exactly what `LCCmdBuffer` pushes into the `_Global` trailer word.
    if (is_debug_oob_check_enabled(_option)) {
        auto bound = emit_resource_oob_bound(resource_value);
        if (bound) {
            if (element != nullptr) {
                emit_oob_guard(index, bound, kDxOobKindBuffer);
            } else {
                emit_oob_guard_range(index,
                                     static_cast<uint32_t>(load_type->size()),
                                     bound, kDxOobKindBuffer);
            }
        }
    }
    // A byte-addressed resource (`void`/one-byte element) is indexed by byte
    // address, so a logical element index is scaled by the element size.
    auto base = index;
    if (resource.byte_addressed && element != nullptr && element->size() > 1u) {
        base = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, index,
                                      _builder.make_int_constant(
                                          32u, static_cast<uint64_t>(element->size())));
    }
    // The descriptor *kind* comes from the bound view, not from the addressing form: a
    // one-byte element is byte-addressed but is still a stride-1 `StructuredBuffer` on
    // an SM 6.9+ target, whose access needs the defined element-offset coordinate.
      DxilAddress address{
          .kind = resource.stride == 0u ? DxilAddress::Kind::RawBuffer :
                                          DxilAddress::Kind::StructuredBuffer,
          .handle = resource.handle,
          .base = base,
          .stride = resource.stride,
          .alignment = base_alignment,
          .layout = DxilLayoutKind::Physical};
      auto value = emit_load_value(address, load_type, 0u);
    if (!value) {
        add_error_at(instruction,
                     luisa::format("failed to read '{}' from a buffer ({})",
                                   load_type->description(), xir::to_string(op)));
        return {};
    }
    return value;
}

void DxilCodegenContext::emit_buffer_write(const xir::Instruction *instruction) noexcept {
    auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
    auto op = write->op();
    if (write->operand_count() < 3u) {
        add_error_at(instruction, "a buffer write needs a resource, an index and a value");
        return;
    }
    auto *resource_value = write->operand(0u);
    auto *buffer_type = resource_value == nullptr ? nullptr : resource_value->type();
    auto *element = buffer_type != nullptr && buffer_type->is_buffer() ?
                        buffer_type->element() :
                        nullptr;
    auto *value_type = write->operand(2u) == nullptr ? nullptr : write->operand(2u)->type();
    if (!is_dxil_value_type(value_type)) {
        add_error_at(instruction,
                     luisa::format("buffer write of '{}' is not representable: {}",
                                   value_type == nullptr ? "<null>" : value_type->description(),
                                   dxil_type_rejection_reason(value_type)));
        return;
    }
    auto it = _buffer_resources.find(resource_value);
    if (it == _buffer_resources.end()) {
        add_error_at(instruction, "the buffer write operand is not a bound buffer argument");
        return;
    }
    auto *index_operand = write->operand(1u);
    auto index = normalize_buffer_index(
        emit_value(index_operand),
        index_operand == nullptr ? nullptr : index_operand->type());
    auto value = emit_value(write->operand(2u));
    if (!index || !value) {
        add_error_at(instruction, "the buffer write operand is not available");
        return;
    }
      auto &resource = it->second;
      auto base_alignment =
          proven_buffer_base_alignment(resource, index_operand);
      // M4a: a debug out-of-range write is reported and the invocation aborts *before*
    // the invalid address is formed, so no neighbouring element can be corrupted.
    if (is_debug_oob_check_enabled(_option)) {
        auto bound = emit_resource_oob_bound(resource_value);
        if (bound) {
            if (element != nullptr) {
                emit_oob_guard(index, bound, kDxOobKindBuffer);
            } else {
                emit_oob_guard_range(index,
                                     static_cast<uint32_t>(value_type->size()),
                                     bound, kDxOobKindBuffer);
            }
        }
    }
    auto base = index;
    if (resource.byte_addressed && element != nullptr && element->size() > 1u) {
        base = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, index,
                                      _builder.make_int_constant(
                                          32u, static_cast<uint64_t>(element->size())));
    }
      DxilAddress address{
          .kind = resource.stride == 0u ? DxilAddress::Kind::RawBuffer :
                                          DxilAddress::Kind::StructuredBuffer,
          .handle = resource.handle,
          .base = base,
          .stride = resource.stride,
          .alignment = base_alignment,
          .layout = DxilLayoutKind::Physical};
      emit_store_value(address, value_type, value, 0u);
    (void)op;
}

// ---------------------------------------------------------------------------
// Cooperative vector operations (SM 6.6+ wave-reduced native DXIL lowering)
// ---------------------------------------------------------------------------
namespace {

[[nodiscard]] const Type *coop_ref_element_type(const xir::Value *interp_val) noexcept {
    uint32_t raw = static_cast<uint32_t>(CoopRefVecType::FLOAT16);
    if (interp_val != nullptr &&
        interp_val->derived_value_tag() == xir::DerivedValueTag::CONSTANT) {
        auto *c = static_cast<const xir::Constant *>(interp_val);
        if (c->type() != nullptr && c->type()->is_uint32()) {
            raw = c->as<uint32_t>();
        } else if (c->type() != nullptr && c->type()->is_int32()) {
            raw = static_cast<uint32_t>(c->as<int32_t>());
        }
    }
    switch (static_cast<CoopRefVecType>(raw)) {
        case CoopRefVecType::FLOAT32: return Type::of<float>();
        case CoopRefVecType::FLOAT16: return Type::of<half>();
        case CoopRefVecType::INT32: return Type::of<int>();
        case CoopRefVecType::UINT32: return Type::of<uint>();
        case CoopRefVecType::INT8: return Type::of<int8_t>();
        case CoopRefVecType::UINT8: return Type::of<uint8_t>();
        default: return Type::of<half>();
    }
}

}// namespace

luisa::dxil::ValueId DxilCodegenContext::emit_cooperative_read(
    const xir::Instruction *instruction) noexcept {
    auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
    auto op = read->op();
    auto *result_type = read->type();
    if (result_type == nullptr || !result_type->is_cooperative_vector()) {
        add_error_at(instruction, "cooperative read must produce a cooperative vector");
        return {};
    }
    auto *dst_elem = result_type->element();
    auto dst_dim = static_cast<uint32_t>(result_type->dimension());
    auto i32 = _builder.make_int_type(32u);
    auto f32 = _builder.make_float_type(32u);

    auto cast_scalar_to = [&](luisa::dxil::ValueId val, const Type *src_t, const Type *dst_t) noexcept -> luisa::dxil::ValueId {
        if (src_t == dst_t) { return val; }
        auto dst_dxil = _types.register_type(dst_t);
        if (!dst_dxil) { return {}; }
        auto src_fp = src_t->is_float16() || src_t->is_float32() || src_t->is_float64();
        auto dst_fp = dst_t->is_float16() || dst_t->is_float32() || dst_t->is_float64();
        if (src_fp && dst_fp) {
            auto cast_op = src_t->size() < dst_t->size() ? luisa::dxil::CastOp::FPExt : luisa::dxil::CastOp::FPTrunc;
            return _builder.create_cast(cast_op, val, dst_dxil);
        }
        if (src_fp && !dst_fp) {
            return _builder.create_cast(dst_t->is_int() ? luisa::dxil::CastOp::FPToSI : luisa::dxil::CastOp::FPToUI, val, dst_dxil);
        }
        if (!src_fp && dst_fp) {
            return _builder.create_cast(src_t->is_int() ? luisa::dxil::CastOp::SIToFP : luisa::dxil::CastOp::UIToFP, val, dst_dxil);
        }
        auto src_bits = _types.register_bit_width(src_t);
        auto dst_bits = _types.register_bit_width(dst_t);
        if (src_bits == dst_bits) { return val; }
        if (src_bits < dst_bits) {
            return _builder.create_cast(src_t->is_int() ? luisa::dxil::CastOp::SExt : luisa::dxil::CastOp::ZExt, val, dst_dxil);
        }
        return _builder.create_cast(luisa::dxil::CastOp::Trunc, val, dst_dxil);
    };

    switch (op) {
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SPLAT: {
            auto scalar = emit_value(read->operand(0u));
            auto arr_ty = _types.register_type(result_type);
            if (!scalar || !arr_ty) { return {}; }
            auto res = _builder.make_undef(arr_ty);
            for (auto i = 0u; i < dst_dim; ++i) {
                res = insert_value_at(res, scalar, i);
            }
            return res;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_CAST: {
            auto *src_op = read->operand(0u);
            auto src_val = emit_value(src_op);
            auto *src_elem = src_op->type()->element();
            auto arr_ty = _types.register_type(result_type);
            if (!src_val || !arr_ty) { return {}; }
            auto res = _builder.make_undef(arr_ty);
            for (auto i = 0u; i < dst_dim; ++i) {
                auto elem = extract_value_at(src_val, i);
                auto casted = cast_scalar_to(elem, src_elem, dst_elem);
                res = insert_value_at(res, casted, i);
            }
            return res;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOAD: {
            auto it = _buffer_resources.find(read->operand(0u));
            if (it == _buffer_resources.end()) {
                add_error_at(instruction, "cooperative vector load operand is not a bound buffer");
                return {};
            }
            auto byte_off = normalize_buffer_index(emit_value(read->operand(1u)), read->operand(1u)->type());
            auto &resource = it->second;
            DxilAddress address{
                .kind = resource.stride == 0u ? DxilAddress::Kind::RawBuffer : DxilAddress::Kind::StructuredBuffer,
                .handle = resource.handle,
                .base = byte_off,
                .stride = resource.stride,
                .alignment = resource.element_alignment,
                .layout = DxilLayoutKind::Physical};
            return emit_load_value(address, result_type, 0u);
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD: {
            auto addr_it = _addresses.find(read->operand(0u));
            if (addr_it == _addresses.end()) {
                add_error_at(instruction, "cooperative workgroup load operand has no TGSM address");
                return {};
            }
            auto idx = normalize_buffer_index(emit_value(read->operand(1u)), read->operand(1u)->type());
            auto base_addr = addr_it->second;
            auto arr_ty = _types.register_type(result_type);
            auto res = _builder.make_undef(arr_ty);
            auto elem_stride = dxil_aggregate_stride(result_type, DxilLayoutKind::Memory);
            for (auto i = 0u; i < dst_dim; ++i) {
                auto elem_idx = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, idx, _builder.make_int_constant(32u, i));
                auto word_idx = elem_stride == 4u ? elem_idx :
                                                    _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, elem_idx,
                                                                           _builder.make_int_constant(32u, elem_stride / 4u));
                auto elem_addr = base_addr;
                elem_addr.dynamic_words = word_idx;
                auto val = emit_load_scalar(elem_addr, dst_elem, 0u);
                res = insert_value_at(res, val, i);
            }
            return res;
        }
        case xir::ResourceReadOp::COOPERATIVE_MUL:
        case xir::ResourceReadOp::COOPERATIVE_MUL_ADD: {
            auto mul_add = op == xir::ResourceReadOp::COOPERATIVE_MUL_ADD;
            auto mat_it = _buffer_resources.find(read->operand(0u));
            if (mat_it == _buffer_resources.end()) {
                add_error_at(instruction, "cooperative mul matrix operand is not a bound buffer");
                return {};
            }
            auto mat_off = normalize_buffer_index(emit_value(read->operand(1u)), read->operand(1u)->type());
            auto &mat_res = mat_it->second;
            luisa::dxil::ValueId bias_off{};
            const DxilBufferResource *bias_res = nullptr;
            if (mul_add) {
                auto bias_it = _buffer_resources.find(read->operand(2u));
                if (bias_it == _buffer_resources.end()) {
                    add_error_at(instruction, "cooperative mul_add bias operand is not a bound buffer");
                    return {};
                }
                bias_res = &bias_it->second;
                bias_off = normalize_buffer_index(emit_value(read->operand(3u)), read->operand(3u)->type());
            }
            auto input_idx = mul_add ? 4u : 2u;
            auto interp_idx = input_idx + 1u;
            auto *in_op = read->operand(input_idx);
            auto in_val = emit_value(in_op);
            auto *in_elem = in_op->type()->element();
            auto k_dim = static_cast<uint32_t>(in_op->type()->dimension());
            auto m_dim = dst_dim;
            auto *mat_elem_type = coop_ref_element_type(read->operand(interp_idx));
            auto mat_elem_bytes = static_cast<uint32_t>(mat_elem_type->size());
            const Type *bias_elem_type = mul_add ? coop_ref_element_type(read->operand(interp_idx + 1u)) : Type::of<float>();
            auto bias_elem_bytes = static_cast<uint32_t>(bias_elem_type->size());
            auto function = _current_scope == nullptr ? luisa::dxil::FunctionId{} : _current_scope->function_id;
            if (!function || !_coop_scratch_a || !_coop_scratch_b || _coop_scratch_dim < std::max(m_dim, k_dim)) {
                add_error_at(instruction, "cooperative mul scratch allocation missing");
                return {};
            }
            auto scratch_ty = _builder.make_array_type(i32, _coop_scratch_dim);
            auto zero32 = _builder.make_int_constant(32u, 0u);
            auto one32 = _builder.make_int_constant(32u, 1u);
            // Store input vector into _coop_scratch_a as f32 bits
            for (auto k = 0u; k < k_dim; ++k) {
                auto xk = cast_scalar_to(extract_value_at(in_val, k), in_elem, Type::of<float>());
                auto xk_bits = _builder.create_cast(luisa::dxil::CastOp::BitCast, xk, i32);
                std::array<luisa::dxil::ValueId, 2u> idxs{zero32, _builder.make_int_constant(32u, k)};
                auto ptr = _builder.create_gep(scratch_ty, _coop_scratch_a, idxs, false);
                _builder.create_store(xk_bits, ptr, 4u);
            }
            auto load_buf_as_f32 = [&](const DxilBufferResource &res, luisa::dxil::ValueId byte_addr, const Type *elem_t) noexcept {
                DxilAddress addr{
                    .kind = res.stride == 0u ? DxilAddress::Kind::RawBuffer : DxilAddress::Kind::StructuredBuffer,
                    .handle = res.handle,
                    .base = byte_addr,
                    .stride = res.stride,
                    .alignment = res.element_alignment,
                    .layout = DxilLayoutKind::Physical};
                auto raw = emit_load_scalar(addr, elem_t, 0u);
                return cast_scalar_to(raw, elem_t, Type::of<float>());
            };
            // 2-level DXIL loop: for m = 0..M-1: acc = bias[m]; for k = 0..K-1: acc += W[m,k]*x[k]; scratch_b[m] = acc
            auto pre_m = _builder.build_point();
            auto m_hdr = _builder.make_block(function, "coop_mul_m_hdr");
            auto k_hdr = _builder.make_block(function, "coop_mul_k_hdr");
            auto m_latch = _builder.make_block(function, "coop_mul_m_latch");
            auto done = _builder.make_block(function, "coop_mul_done");
            _builder.create_branch(m_hdr);

            _builder.set_build_point(m_hdr);
            auto m_phi = _builder.create_phi(i32, 2u, "coop_m");
            luisa::dxil::ValueId acc_init = _types.zero(Type::of<float>());
            if (mul_add) {
                auto b_delta = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, m_phi,
                                                      _builder.make_int_constant(32u, bias_elem_bytes));
                auto b_addr = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, bias_off, b_delta);
                acc_init = load_buf_as_f32(*bias_res, b_addr, bias_elem_type);
            }
            auto row_base_elems = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, m_phi,
                                                         _builder.make_int_constant(32u, k_dim));
            auto row_base_bytes = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, row_base_elems,
                                                         _builder.make_int_constant(32u, mat_elem_bytes));
            auto row_addr = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, mat_off, row_base_bytes);
            auto k_pre = _builder.build_point();
            _builder.create_branch(k_hdr);

            _builder.set_build_point(k_hdr);
            auto k_phi = _builder.create_phi(i32, 2u, "coop_k");
            auto acc_phi = _builder.create_phi(f32, 2u, "coop_acc");
            std::array<luisa::dxil::ValueId, 2u> x_idxs{zero32, k_phi};
            auto x_ptr = _builder.create_gep(scratch_ty, _coop_scratch_a, x_idxs, false);
            auto x_val = _builder.create_cast(luisa::dxil::CastOp::BitCast, _builder.create_load(x_ptr, 4u), f32);
            auto w_delta = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, k_phi,
                                                  _builder.make_int_constant(32u, mat_elem_bytes));
            auto w_addr = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, row_addr, w_delta);
            auto w_val = load_buf_as_f32(mat_res, w_addr, mat_elem_type);
            auto prod = _builder.create_bin_op(luisa::dxil::BinaryOp::FMul, w_val, x_val);
            auto acc_next = _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd, acc_phi, prod);
            auto k_next = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, k_phi, one32);
            auto k_cond = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, k_next,
                                              _builder.make_int_constant(32u, k_dim));
            auto k_back = _builder.build_point();
            _builder.create_cond_branch(k_cond, k_hdr, m_latch);
            _builder.add_phi_incoming(k_phi, zero32, k_pre);
            _builder.add_phi_incoming(k_phi, k_next, k_back);
            _builder.add_phi_incoming(acc_phi, acc_init, k_pre);
            _builder.add_phi_incoming(acc_phi, acc_next, k_back);

            _builder.set_build_point(m_latch);
            auto acc_bits = _builder.create_cast(luisa::dxil::CastOp::BitCast, acc_next, i32);
            std::array<luisa::dxil::ValueId, 2u> out_idxs{zero32, m_phi};
            auto out_ptr = _builder.create_gep(scratch_ty, _coop_scratch_b, out_idxs, false);
            _builder.create_store(acc_bits, out_ptr, 4u);
            auto m_next = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, m_phi, one32);
            auto m_cond = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, m_next,
                                              _builder.make_int_constant(32u, m_dim));
            auto m_back = _builder.build_point();
            _builder.create_cond_branch(m_cond, m_hdr, done);
            _builder.add_phi_incoming(m_phi, zero32, pre_m);
            _builder.add_phi_incoming(m_phi, m_next, m_back);

            _builder.set_build_point(done);
            if (_current_xir_block != nullptr) {
                _block_exits.insert_or_assign(_current_xir_block, done);
            }
            auto arr_ty = _types.register_type(result_type);
            auto res = _builder.make_undef(arr_ty);
            for (auto m = 0u; m < m_dim; ++m) {
                std::array<luisa::dxil::ValueId, 2u> r_idxs{zero32, _builder.make_int_constant(32u, m)};
                auto r_ptr = _builder.create_gep(scratch_ty, _coop_scratch_b, r_idxs, false);
                auto rf = _builder.create_cast(luisa::dxil::CastOp::BitCast, _builder.create_load(r_ptr, 4u), f32);
                auto elem = cast_scalar_to(rf, Type::of<float>(), dst_elem);
                res = insert_value_at(res, elem, m);
            }
            return res;
        }
        default:
            add_error_at(instruction, "unsupported cooperative read op");
            return {};
    }
}

void DxilCodegenContext::emit_cooperative_write(
    const xir::Instruction *instruction) noexcept {
    auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
    auto op = write->op();
    auto i32 = _builder.make_int_type(32u);
    auto f32 = _builder.make_float_type(32u);
    auto void_type = _builder.make_void_type();

    auto to_f32 = [&](luisa::dxil::ValueId val, const Type *src_t) noexcept -> luisa::dxil::ValueId {
        if (src_t->is_float32()) { return val; }
        if (src_t->is_float16()) { return _builder.create_cast(luisa::dxil::CastOp::FPExt, val, f32); }
        if (src_t->is_float64()) { return _builder.create_cast(luisa::dxil::CastOp::FPTrunc, val, f32); }
        return _builder.create_cast(src_t->is_int() ? luisa::dxil::CastOp::SIToFP : luisa::dxil::CastOp::UIToFP, val, f32);
    };

    auto emit_raw_atomic_fadd = [&](luisa::dxil::FunctionId function,
                                    const DxilBufferResource &res,
                                    luisa::dxil::ValueId byte_addr,
                                    luisa::dxil::ValueId delta_f32,
                                    bool is_f16) noexcept {
        auto zero32 = _builder.make_int_constant(32u, 0u);
        if (!is_f16) {
            auto loaded = _builder.create_raw_buffer_load(res.handle, byte_addr, {}, 0x1u, 4u, i32);
            auto seed = extract_value_at(loaded, 0u);
            auto pre = _builder.build_point();
            auto hdr = _builder.make_block(function, "coop_cas_hdr");
            auto retry = _builder.make_block(function, "coop_cas_retry");
            auto done = _builder.make_block(function, "coop_cas_done");
            _builder.create_branch(hdr);
            _builder.set_build_point(hdr);
            auto old_w = _builder.create_phi(i32, 2u, "coop_cas_old");
            auto old_f = _builder.create_cast(luisa::dxil::CastOp::BitCast, old_w, f32);
            auto sum_f = _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd, old_f, delta_f32);
            auto new_w = _builder.create_cast(luisa::dxil::CastOp::BitCast, sum_f, i32);
            std::array<luisa::dxil::ValueId, 3u> coord{byte_addr, {}, {}};
            auto obs = _builder.create_atomic_compare_exchange(res.handle, coord, old_w, new_w);
            auto ok = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, obs, old_w);
            _builder.create_cond_branch(ok, done, retry);
            _builder.set_build_point(retry);
            _builder.create_branch(hdr);
            _builder.add_phi_incoming(old_w, seed, pre);
            _builder.add_phi_incoming(old_w, obs, retry);
            _builder.set_build_point(done);
            if (_current_xir_block != nullptr) {
                _block_exits.insert_or_assign(_current_xir_block, done);
            }
        } else {
            auto i16 = _builder.make_int_type(16u);
            auto f16 = _types.register_type(Type::of<half>());
            auto word_addr = _builder.create_bin_op(luisa::dxil::BinaryOp::And, byte_addr,
                                                    _builder.make_int_constant(32u, ~3u));
            auto shift = _builder.create_bin_op(
                luisa::dxil::BinaryOp::Shl,
                _builder.create_bin_op(luisa::dxil::BinaryOp::And, byte_addr, _builder.make_int_constant(32u, 2u)),
                _builder.make_int_constant(32u, 3u));
            auto mask16 = _builder.make_int_constant(32u, 0xffffu);
            auto shifted_mask = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, mask16, shift);
            auto inv_mask = _builder.create_bin_op(luisa::dxil::BinaryOp::Xor, shifted_mask,
                                                   _builder.make_int_constant(32u, 0xffffffffu));
            auto loaded = _builder.create_raw_buffer_load(res.handle, word_addr, {}, 0x1u, 4u, i32);
            auto seed = extract_value_at(loaded, 0u);
            auto pre = _builder.build_point();
            auto hdr = _builder.make_block(function, "coop_cas16_hdr");
            auto retry = _builder.make_block(function, "coop_cas16_retry");
            auto done = _builder.make_block(function, "coop_cas16_done");
            _builder.create_branch(hdr);
            _builder.set_build_point(hdr);
            auto old_w = _builder.create_phi(i32, 2u, "coop_cas16_old");
            auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, old_w, shift);
            auto old_h16 = _builder.create_cast(luisa::dxil::CastOp::Trunc, shifted, i16);
            auto old_hf = _builder.create_cast(luisa::dxil::CastOp::BitCast, old_h16, f16);
            auto old_f32 = _builder.create_cast(luisa::dxil::CastOp::FPExt, old_hf, f32);
            auto sum_f32 = _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd, old_f32, delta_f32);
            auto sum_hf = _builder.create_cast(luisa::dxil::CastOp::FPTrunc, sum_f32, f16);
            auto sum_h16 = _builder.create_cast(luisa::dxil::CastOp::BitCast, sum_hf, i16);
            auto sum_u32 = _builder.create_cast(luisa::dxil::CastOp::ZExt, sum_h16, i32);
            auto placed = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, sum_u32, shift);
            auto cleared = _builder.create_bin_op(luisa::dxil::BinaryOp::And, old_w, inv_mask);
            auto new_w = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, cleared, placed);
            std::array<luisa::dxil::ValueId, 3u> coord{word_addr, {}, {}};
            auto obs = _builder.create_atomic_compare_exchange(res.handle, coord, old_w, new_w);
            auto ok = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, obs, old_w);
            _builder.create_cond_branch(ok, done, retry);
            _builder.set_build_point(retry);
            _builder.create_branch(hdr);
            _builder.add_phi_incoming(old_w, seed, pre);
            _builder.add_phi_incoming(old_w, obs, retry);
            _builder.set_build_point(done);
            if (_current_xir_block != nullptr) {
                _block_exits.insert_or_assign(_current_xir_block, done);
            }
        }
        (void)zero32;
    };

    switch (op) {
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_STORE: {
            auto it = _buffer_resources.find(write->operand(0u));
            if (it == _buffer_resources.end()) {
                add_error_at(instruction, "cooperative vector store operand is not a bound buffer");
                return;
            }
            auto byte_off = normalize_buffer_index(emit_value(write->operand(1u)), write->operand(1u)->type());
            auto val = emit_value(write->operand(2u));
            auto &resource = it->second;
            DxilAddress address{
                .kind = resource.stride == 0u ? DxilAddress::Kind::RawBuffer : DxilAddress::Kind::StructuredBuffer,
                .handle = resource.handle,
                .base = byte_off,
                .stride = resource.stride,
                .alignment = resource.element_alignment,
                .layout = DxilLayoutKind::Physical};
            emit_store_value(address, write->operand(2u)->type(), val, 0u);
            return;
        }
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE: {
            auto addr_it = _addresses.find(write->operand(0u));
            if (addr_it == _addresses.end()) {
                add_error_at(instruction, "cooperative workgroup store operand has no TGSM address");
                return;
            }
            auto idx = normalize_buffer_index(emit_value(write->operand(1u)), write->operand(1u)->type());
            auto val = emit_value(write->operand(2u));
            auto *vec_type = write->operand(2u)->type();
            auto dim = static_cast<uint32_t>(vec_type->dimension());
            auto *elem_t = vec_type->element();
            auto elem_stride = dxil_aggregate_stride(vec_type, DxilLayoutKind::Memory);
            for (auto i = 0u; i < dim; ++i) {
                auto elem_idx = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, idx, _builder.make_int_constant(32u, i));
                auto word_idx = elem_stride == 4u ? elem_idx :
                                                    _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, elem_idx,
                                                                           _builder.make_int_constant(32u, elem_stride / 4u));
                auto elem_addr = addr_it->second;
                elem_addr.dynamic_words = word_idx;
                emit_store_scalar(elem_addr, elem_t, extract_value_at(val, i), 0u);
            }
            return;
        }
        case xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE: {
            auto it = _buffer_resources.find(write->operand(0u));
            if (it == _buffer_resources.end()) {
                add_error_at(instruction, "cooperative outer product buffer is not a bound buffer");
                return;
            }
            auto &mat_res = it->second;
            auto mat_off = normalize_buffer_index(emit_value(write->operand(1u)), write->operand(1u)->type());
            auto *v1_op = write->operand(2u);
            auto *v2_op = write->operand(3u);
            auto v1_val = emit_value(v1_op);
            auto v2_val = emit_value(v2_op);
            auto m_dim = static_cast<uint32_t>(v1_op->type()->dimension());
            auto k_dim = static_cast<uint32_t>(v2_op->type()->dimension());
            auto *mat_elem_t = coop_ref_element_type(write->operand(4u));
            auto is_f16 = mat_elem_t->is_float16();
            auto elem_bytes = is_f16 ? 2u : 4u;
            auto function = _current_scope == nullptr ? luisa::dxil::FunctionId{} : _current_scope->function_id;
            if (!function || !_coop_scratch_a || !_coop_scratch_b || _coop_scratch_dim < std::max(m_dim, k_dim)) {
                add_error_at(instruction, "cooperative outer product scratch allocation missing");
                return;
            }
            auto scratch_ty = _builder.make_array_type(i32, _coop_scratch_dim);
            auto zero32 = _builder.make_int_constant(32u, 0u);
            auto one32 = _builder.make_int_constant(32u, 1u);
            for (auto m = 0u; m < m_dim; ++m) {
                auto f = to_f32(extract_value_at(v1_val, m), v1_op->type()->element());
                std::array<luisa::dxil::ValueId, 2u> idxs{zero32, _builder.make_int_constant(32u, m)};
                _builder.create_store(_builder.create_cast(luisa::dxil::CastOp::BitCast, f, i32),
                                      _builder.create_gep(scratch_ty, _coop_scratch_a, idxs, false), 4u);
            }
            for (auto k = 0u; k < k_dim; ++k) {
                auto f = to_f32(extract_value_at(v2_val, k), v2_op->type()->element());
                std::array<luisa::dxil::ValueId, 2u> idxs{zero32, _builder.make_int_constant(32u, k)};
                _builder.create_store(_builder.create_cast(luisa::dxil::CastOp::BitCast, f, i32),
                                      _builder.create_gep(scratch_ty, _coop_scratch_b, idxs, false), 4u);
            }
            auto pre_m = _builder.build_point();
            auto m_hdr = _builder.make_block(function, "coop_op_m_hdr");
            auto k_hdr = _builder.make_block(function, "coop_op_k_hdr");
            auto atomic_bb = _builder.make_block(function, "coop_op_atomic");
            auto k_latch = _builder.make_block(function, "coop_op_k_latch");
            auto m_latch = _builder.make_block(function, "coop_op_m_latch");
            auto done = _builder.make_block(function, "coop_op_done");
            _builder.create_branch(m_hdr);

            _builder.set_build_point(m_hdr);
            auto m_phi = _builder.create_phi(i32, 2u, "coop_op_m");
            std::array<luisa::dxil::ValueId, 2u> a_idxs{zero32, m_phi};
            auto a_val = _builder.create_cast(luisa::dxil::CastOp::BitCast,
                                              _builder.create_load(_builder.create_gep(scratch_ty, _coop_scratch_a, a_idxs, false), 4u), f32);
            auto row_bytes = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, m_phi,
                                                    _builder.make_int_constant(32u, k_dim * elem_bytes));
            auto row_addr = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, mat_off, row_bytes);
            auto k_pre = _builder.build_point();
            _builder.create_branch(k_hdr);

            _builder.set_build_point(k_hdr);
            auto k_phi = _builder.create_phi(i32, 2u, "coop_op_k");
            std::array<luisa::dxil::ValueId, 2u> b_idxs{zero32, k_phi};
            auto b_val = _builder.create_cast(luisa::dxil::CastOp::BitCast,
                                              _builder.create_load(_builder.create_gep(scratch_ty, _coop_scratch_b, b_idxs, false), 4u), f32);
            auto prod = _builder.create_bin_op(luisa::dxil::BinaryOp::FMul, a_val, b_val);
            std::array<luisa::dxil::ValueId, 3u> wave_args{
                prod, _builder.make_int_constant(8u, 0u), _builder.make_int_constant(8u, 0u)};
            auto wave_sum = emit_wave_scalar_op(luisa::dxil::DxilOpCode::WaveActiveOp, f32, wave_args);
            auto is_first = emit_wave_scalar_op(luisa::dxil::DxilOpCode::WaveIsFirstLane, void_type, {});
            _builder.create_cond_branch(is_first, atomic_bb, k_latch);

            _builder.set_build_point(atomic_bb);
            auto k_bytes = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, k_phi,
                                                  _builder.make_int_constant(32u, elem_bytes));
            auto elem_addr = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, row_addr, k_bytes);
            emit_raw_atomic_fadd(function, mat_res, elem_addr, wave_sum, is_f16);
            _builder.create_branch(k_latch);

            _builder.set_build_point(k_latch);
            auto k_next = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, k_phi, one32);
            auto k_cond = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, k_next,
                                              _builder.make_int_constant(32u, k_dim));
            auto k_back = _builder.build_point();
            _builder.create_cond_branch(k_cond, k_hdr, m_latch);
            _builder.add_phi_incoming(k_phi, zero32, k_pre);
            _builder.add_phi_incoming(k_phi, k_next, k_back);

            _builder.set_build_point(m_latch);
            auto m_next = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, m_phi, one32);
            auto m_cond = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, m_next,
                                              _builder.make_int_constant(32u, m_dim));
            auto m_back = _builder.build_point();
            _builder.create_cond_branch(m_cond, m_hdr, done);
            _builder.add_phi_incoming(m_phi, zero32, pre_m);
            _builder.add_phi_incoming(m_phi, m_next, m_back);

            _builder.set_build_point(done);
            if (_current_xir_block != nullptr) {
                _block_exits.insert_or_assign(_current_xir_block, done);
            }
            return;
        }
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE: {
            auto it = _buffer_resources.find(write->operand(0u));
            if (it == _buffer_resources.end()) {
                add_error_at(instruction, "cooperative vector accumulate buffer is not a bound buffer");
                return;
            }
            auto &vec_res = it->second;
            auto vec_off = normalize_buffer_index(emit_value(write->operand(1u)), write->operand(1u)->type());
            auto *v_op = write->operand(2u);
            auto v_val = emit_value(v_op);
            auto dim = static_cast<uint32_t>(v_op->type()->dimension());
            auto is_f16 = v_op->type()->element()->is_float16();
            auto elem_bytes = is_f16 ? 2u : 4u;
            auto function = _current_scope == nullptr ? luisa::dxil::FunctionId{} : _current_scope->function_id;
            if (!function || !_coop_scratch_a || _coop_scratch_dim < dim) {
                add_error_at(instruction, "cooperative vector accumulate scratch allocation missing");
                return;
            }
            auto scratch_ty = _builder.make_array_type(i32, _coop_scratch_dim);
            auto zero32 = _builder.make_int_constant(32u, 0u);
            auto one32 = _builder.make_int_constant(32u, 1u);
            for (auto m = 0u; m < dim; ++m) {
                auto f = to_f32(extract_value_at(v_val, m), v_op->type()->element());
                std::array<luisa::dxil::ValueId, 2u> idxs{zero32, _builder.make_int_constant(32u, m)};
                _builder.create_store(_builder.create_cast(luisa::dxil::CastOp::BitCast, f, i32),
                                      _builder.create_gep(scratch_ty, _coop_scratch_a, idxs, false), 4u);
            }
            auto pre = _builder.build_point();
            auto hdr = _builder.make_block(function, "coop_va_hdr");
            auto atomic_bb = _builder.make_block(function, "coop_va_atomic");
            auto latch = _builder.make_block(function, "coop_va_latch");
            auto done = _builder.make_block(function, "coop_va_done");
            _builder.create_branch(hdr);

            _builder.set_build_point(hdr);
            auto m_phi = _builder.create_phi(i32, 2u, "coop_va_m");
            std::array<luisa::dxil::ValueId, 2u> idxs{zero32, m_phi};
            auto val_f = _builder.create_cast(luisa::dxil::CastOp::BitCast,
                                              _builder.create_load(_builder.create_gep(scratch_ty, _coop_scratch_a, idxs, false), 4u), f32);
            std::array<luisa::dxil::ValueId, 3u> wave_args{
                val_f, _builder.make_int_constant(8u, 0u), _builder.make_int_constant(8u, 0u)};
            auto wave_sum = emit_wave_scalar_op(luisa::dxil::DxilOpCode::WaveActiveOp, f32, wave_args);
            auto is_first = emit_wave_scalar_op(luisa::dxil::DxilOpCode::WaveIsFirstLane, void_type, {});
            _builder.create_cond_branch(is_first, atomic_bb, latch);

            _builder.set_build_point(atomic_bb);
            auto m_bytes = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, m_phi,
                                                  _builder.make_int_constant(32u, elem_bytes));
            auto elem_addr = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, vec_off, m_bytes);
            emit_raw_atomic_fadd(function, vec_res, elem_addr, wave_sum, is_f16);
            _builder.create_branch(latch);

            _builder.set_build_point(latch);
            auto m_next = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, m_phi, one32);
            auto m_cond = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, m_next,
                                              _builder.make_int_constant(32u, dim));
            auto m_back = _builder.build_point();
            _builder.create_cond_branch(m_cond, hdr, done);
            _builder.add_phi_incoming(m_phi, zero32, pre);
            _builder.add_phi_incoming(m_phi, m_next, m_back);

            _builder.set_build_point(done);
            if (_current_xir_block != nullptr) {
                _block_exits.insert_or_assign(_current_xir_block, done);
            }
            return;
        }
        default:
            add_error_at(instruction, "unsupported cooperative write op");
            return;
    }
}

// ---------------------------------------------------------------------------
// Direct resource size queries
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_resource_query(
    const xir::Instruction *instruction) noexcept {
    auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
    auto op = query->op();
    if (op != xir::ResourceQueryOp::BUFFER_SIZE &&
        op != xir::ResourceQueryOp::BYTE_BUFFER_SIZE) {
        add_error_at(instruction,
                     luisa::format("resource query '{}' is not supported by the native "
                                   "DXIL profile",
                                   xir::to_string(op)));
        return {};
    }
    if (query->operand_count() < 1u) {
        add_error_at(instruction, "a resource size query needs a resource operand");
        return {};
    }
    auto *resource_value = query->operand(0u);
    auto it = _resource_argument_indices.find(resource_value);
    if (it == _resource_argument_indices.end()) {
        add_error_at(instruction,
                     "a resource size query must read a kernel buffer argument");
        return {};
    }
    auto *entry = _resources.find(it->second);
    if (entry == nullptr || entry->trailer_byte_offset == ~size_t{0u}) {
        add_error_at(instruction,
                     luisa::format("kernel argument {} has no resource-size word in "
                                   "_Global; the argument block was planned without "
                                   "the trailer",
                                   it->second));
        return {};
    }
    if (!_has_global_resource || !_global_handle) {
        add_error_at(instruction, "the _Global argument buffer is not available");
        return {};
    }
    auto global_address = argument_block_address();
    auto word = emit_load_word(global_address,
                               static_cast<uint32_t>(entry->trailer_byte_offset));
    if (!word) {
        add_error_at(instruction,
                     luisa::format("failed to read the resource-size word of kernel "
                                   "argument {} from _Global",
                                   it->second));
        return {};
    }
    auto *type = query->type();
    if (type != nullptr && dxil_scalar_bit_width(type) == 64u) {
        auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, word,
                                            _types.register_type(type));
        if (!widened) {
            add_error_at(instruction, "failed to widen the resource size to 64 bits");
            return {};
        }
        return widened;
    }
    return word;
}

}// namespace lc::dxil