#include "raster.h"
#include "emit.h"

#include <algorithm>
#include <array>

#include <luisa/core/stl/format.h>
#include <luisa/xir/instructions/atomic.h>

#include "aggregate_index.h"

// M3b: buffer (UAV) and thread-group (TGSM) atomics.
//
// The lowering is written against one abstract *word slot*: a 32-bit or 64-bit
// atomic location that can be loaded and compare-exchanged. A buffer UAV
// addresses it with a `dx.op.atomicCompareExchange` coordinate (the DXIL raw or
// structured coordinate pair), a thread-group global with an `addrspace(3)`
// pointer, so every higher-level rule - the float bit proxy, the compare-exchange
// retry loop and the masked sub-word update - is expressed exactly once.
//
// Notes on the individual forms:
//   * 32-bit integers: the native `dx.op.atomicBinOp` / `dx.op.atomicCompareExchange`
//     forms. `FETCH_SUB` is `Add(0 - value)`, and FETCH_MIN/FETCH_MAX pick the
//     signed (`IMin`/`IMax`) or unsigned (`UMin`/`UMax`) atomic opcode from the XIR
//     element type, exactly like `atomic_codegen_policy.h` does for HLSL.
//   * 64-bit integers: the same forms with an `i64` overload, i.e. Shader Model 6.6
//     (`enable_int64_atomics`); the thread-group variant additionally needs
//     `enable_int64_group_shared_atomics`.
//   * floats: EXCHANGE / COMPARE_EXCHANGE are exact integer operations on the bit
//     proxy (bit-exact for -0.0, NaN payloads and subnormals); FETCH_ADD/SUB/MIN/MAX
//     run a raw-CFG compare-exchange loop that recomputes the operand in the
//     floating domain. The min/max predicate is `old <= value` / `old >= value`, so a
//     NaN operand replaces the stored value - the exact behavior of the legacy DX
//     `Interlocked*` lowering (`codegen_stack_data.cpp`) this mirrors.
//   * 16-bit values and the one-byte physical `bool` of a buffer: one masked
//     compare-exchange of the containing 32-bit word, so the neighbouring
//     sub-words are preserved.
namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

// Width of one atomic slot.
enum class AtomicWidth : uint8_t {
    Word32 = 32u,
    Word64 = 64u,
};

[[nodiscard]] constexpr bool is_word64(AtomicWidth width) noexcept {
    return width == AtomicWidth::Word64;
}

// One addressable atomic location: either a buffer UAV coordinate or a
// thread-group (address space 3) pointer.
struct DxilAtomicSlot {
    bool is_pointer{false};
    // Buffer UAV coordinate: `index` is the element index (structured) or the byte
    // address (byte-addressed), `element_offset` the compile-time byte offset inside
    // a structured element.
    luisa::dxil::ValueId handle{};
    luisa::dxil::ValueId index{};
    luisa::dxil::ValueId element_offset{};
    // Thread-group pointer to the slot itself (`i32*` or `i64*`, address space 3).
    luisa::dxil::ValueId pointer{};
    // Provable alignment of the access, never larger than the access width.
    uint32_t alignment{4u};

    [[nodiscard]] std::array<luisa::dxil::ValueId, 3u> coord() const noexcept {
        return {index, element_offset, luisa::dxil::ValueId{}};
    }
    [[nodiscard]] bool valid() const noexcept {
        return is_pointer ? static_cast<bool>(pointer) : static_cast<bool>(handle && index);
    }
};

// Loads one slot of `width` bits.
[[nodiscard]] luisa::dxil::ValueId load_slot(luisa::dxil::Builder &builder,
                                             const DxilAtomicSlot &slot,
                                             AtomicWidth width) noexcept {
    auto alignment = std::min(slot.alignment, is_word64(width) ? 8u : 4u);
    if (!slot.is_pointer) {
        auto type = builder.make_int_type(is_word64(width) ? 64u : 32u);
        auto loaded = builder.create_raw_buffer_load(slot.handle, slot.index,
                                                     slot.element_offset, 0x1u,
                                                     alignment, type);
        if (!loaded) { return {}; }
        auto indices = std::array<uint32_t, 1u>{0u};
        return builder.create_extract_value(
            loaded, luisa::span<const uint32_t>{indices.data(), indices.size()});
    }
    return builder.create_load(slot.pointer, alignment);
}

// Compare-exchanges one slot. Returns the *observed* value, which equals
// `expected` exactly when the exchange happened.
[[nodiscard]] luisa::dxil::ValueId compare_exchange_slot(
    luisa::dxil::Builder &builder, const DxilAtomicSlot &slot,
    luisa::dxil::ValueId expected, luisa::dxil::ValueId desired) noexcept {
    if (!slot.is_pointer) {
        return builder.create_atomic_compare_exchange(slot.handle, slot.coord(),
                                                      expected, desired);
    }
    // `cmpxchg` yields `{ iN, i1 }`: element 0 is the observed value and element 1
    // the success flag.
    auto pair = builder.create_atomic_cmp_xchg(slot.pointer, expected, desired);
    if (!pair) { return {}; }
    auto indices = std::array<uint32_t, 1u>{0u};
    return builder.create_extract_value(
        pair, luisa::span<const uint32_t>{indices.data(), indices.size()});
}

// Byte width of a scalar leaf in the *layout the address uses*: a `bool` is one
// byte in the physical resource image and a full `i32` slot in thread-group memory.
[[nodiscard]] uint32_t storage_bytes(const Type *leaf, bool memory_target) noexcept {
    if (leaf == nullptr) { return 0u; }
    if (leaf->is_bool()) { return memory_target ? 4u : 1u; }
    return static_cast<uint32_t>(leaf->size());
}

// The XIR atomic value kind of one leaf, i.e. which lowering family applies.
enum class AtomicLeafKind : uint8_t {
    Bool,
    SignedInt,
    UnsignedInt,
    Float,
};

[[nodiscard]] AtomicLeafKind leaf_kind(const Type *leaf) noexcept {
    if (leaf->is_bool()) { return AtomicLeafKind::Bool; }
    // M4d-2: a `bfloat16` payload is an `i16` bit image, not a float register, so it
    // must never be lowered as a half/float atomic (`emit_atomic` rejects it).
    if (leaf->is_float() && !leaf->is_bfloat16()) { return AtomicLeafKind::Float; }
    return leaf->is_int() ? AtomicLeafKind::SignedInt : AtomicLeafKind::UnsignedInt;
}

[[nodiscard]] bool needs_int64_atomic(const Type *leaf) noexcept {
    return leaf->is_int64() || leaf->is_uint64() || leaf->is_float64();
}

}// namespace

luisa::dxil::ValueId DxilCodegenContext::emit_atomic(
    const xir::Instruction *instruction) noexcept {
    auto *atomic = static_cast<const xir::AtomicInst *>(instruction);
    auto op = atomic->op();
    auto *leaf = atomic->type();
    if (leaf == nullptr || !leaf->is_scalar()) {
        add_error_at(instruction,
                     luisa::format("an atomic operation needs one scalar value type, "
                                   "not '{}'",
                                   leaf == nullptr ? "<null>" : leaf->description()));
        return {};
    }
    // M4d-2: there is no BF16 atomic in DXIL (and no widening atomic either), so a
    // `bfloat16` leaf fails closed instead of being silently treated as `uint16`.
    if (dxil_is_bfloat16(leaf)) {
        add_error_at(instruction,
                     "a bfloat16 atomic is not supported by the native XIR-to-DXIL "
                     "target: no DXIL atomic form takes a BF16 payload");
        return {};
    }
    auto *base = atomic->base();
    if (base == nullptr) {
        add_error_at(instruction, "the atomic operation has no base operand");
        return {};
    }
    // Operand layout of `AtomicInst`: (base, indices..., values...). The trailing
    // `atomic_op_value_count` operands belong to the operation itself.
    auto *base_type = base->type();
    auto index_count = atomic->index_count();
    luisa::vector<const xir::Value *> indices;
    indices.reserve(index_count);
    for (auto i = size_t{0u}; i < index_count; ++i) {
        indices.emplace_back(atomic->operand(1u + i));
    }
    auto value_count = xir::atomic_op_value_count(op);
    luisa::vector<luisa::dxil::ValueId> operands;
    operands.reserve(value_count);
    for (auto i = size_t{0u}; i < value_count; ++i) {
        auto emitted = emit_value(atomic->operand(1u + index_count + i));
        if (!emitted) {
            add_error_at(instruction, "the atomic operand value is not available");
            return {};
        }
        operands.emplace_back(emitted);
    }
    auto i32 = _builder.make_int_type(32u);
    auto i64 = _builder.make_int_type(64u);

    // -----------------------------------------------------------------------
    // 1. Resolve the base into leaf geometry
    // -----------------------------------------------------------------------
    // `memory_target` is true for a thread-group object, whose addressing unit is a
    // whole 32-bit word, and false for a buffer UAV, which keeps the exact physical
    // byte image of its element.
    auto memory_target = false;
    // Buffer UAV facts.
    auto buffer_handle = luisa::dxil::ValueId{};
    auto buffer_index = luisa::dxil::ValueId{};
    auto buffer_structured = false;
 auto buffer_needs_element_offset = false;
    auto buffer_constant_bytes = uint32_t{0u};
    // The runtime part of the byte offset inside one structured element (a dynamic
    // sub-element index), or an invalid id when every step is constant.
    auto buffer_dynamic_bytes = luisa::dxil::ValueId{};
    auto buffer_element_size = uint32_t{0u};
    auto buffer_alignment = 4u;
    // Thread-group facts.
    DxilAddress memory_address{};
    if (base_type != nullptr && base_type->is_buffer()) {
        auto it = _buffer_resources.find(base);
        if (it == _buffer_resources.end()) {
            add_error_at(instruction,
                         "the atomic base is not a bound buffer argument; a buffer "
                         "atomic needs a direct buffer argument");
            return {};
        }
        auto &resource = it->second;
        if (indices.empty()) {
            add_error_at(instruction,
                         "an atomic operation on a buffer needs one element index");
            return {};
        }
        auto *element = base_type->element();
        if (element == nullptr) {
            add_error_at(instruction, "the atomic buffer has no element type");
            return {};
        }
        auto *index_type = indices.front() == nullptr ? nullptr : indices.front()->type();
        auto index = emit_value(indices.front());
        if (!index) {
            add_error_at(instruction, "the atomic buffer index is not available");
            return {};
        }
if (index_type != nullptr && index_type->is_scalar()) {
              auto bits = dxil_scalar_bit_width(index_type);
              if (bits < 32u) {
                  index = _builder.create_cast(index_type->is_int() ?
                                                   luisa::dxil::CastOp::SExt :
                                                   luisa::dxil::CastOp::ZExt,
                                               index, i32);
              } else if (bits > 32u) {
                  index = _builder.create_cast(luisa::dxil::CastOp::Trunc, index, i32);
              }
          }
          // M4a: a debug out-of-range atomic index is reported and the invocation
          // aborts before the (read-modify-write) access reaches the GPU. The bound is
          // the element count of a structured buffer and the byte size of a
          // byte-addressed one, exactly like a plain buffer access.
          if (is_debug_oob_check_enabled(_option)) {
              auto bound = emit_resource_oob_bound(base);
              if (bound) {
                  emit_oob_guard(index, bound, kDxOobKindBuffer);
              }
          }
        // The in-element path: constant offsets and, for a byte-addressed resource, a
        // runtime byte delta.
        auto walk = DxilAggregateWalk{};
        auto diagnostic = luisa::string{};
        auto in_element = luisa::span<const xir::Value *const>{indices.data() + 1u,
                                                              indices.size() - 1u};
        if (!plan_aggregate_index(element, in_element, leaf, DxilLayoutKind::Physical,
                                  walk, diagnostic)) {
            add_error_at(instruction,
                         luisa::format("invalid atomic element index: {}", diagnostic));
            return {};
        }
        // A one-byte element is byte-address arithmetic (its element index *is* its
        // byte address), but it is still a *structured* descriptor when the plan bound a
        // stride-1 view (SM 6.9+), which requires a defined element offset.
        auto byte_addressed = resource.byte_addressed || element->size() == 1u;
        auto buffer_requires_element_offset = resource.stride != 0u;
        auto dynamic_bytes = luisa::dxil::ValueId{};
        // The alignment one atomic access needs: a dynamic sub-element index of a
        // structured element becomes a run-time *byte* offset inside the DXIL element
        // coordinate, so its scaled value must stay a multiple of the access
        // alignment. A sub-word leaf (one or two bytes) still requires four bytes, so
        // that the containing-word shift `(offset & 3) * 8` stays a compile-time
        // constant. A byte-addressed resource scales its own byte address, so the
        // element-relative proof is neither possible nor needed there.
        auto const required_stride_align =
            (leaf != nullptr && leaf->size() >= 8u) ? 8u : 4u;
        for (auto &&step : walk.steps) {
            if (!step.dynamic) { continue; }
            if (!byte_addressed &&
                (step.stride == 0u || (step.stride % required_stride_align) != 0u)) {
                add_error_at(instruction,
                             luisa::format("the dynamic sub-element index of the "
                                           "structured buffer element '{}' has a stride "
                                           "of {} byte(s), which is not a multiple of the "
                                           "{}-byte atomic access alignment; use a "
                                           "byte-address buffer or a constant "
                                           "sub-element index",
                                           element->description(), step.stride,
                                           required_stride_align));
                return {};
            }
            auto value = emit_value(step.index_value);
            if (!value) {
                add_error_at(instruction, "the atomic index is not available");
                return {};
            }
            value = _builder.create_cast(
                step.index_value->type() != nullptr && step.index_value->type()->is_int() ?
                    luisa::dxil::CastOp::SExt :
                    luisa::dxil::CastOp::ZExt,
                value, i32);
            if (step.stride != 1u) {
                value = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, value,
                                               _builder.make_int_constant(32u, step.stride));
            }
            if (!value) {
                add_error_at(instruction, "failed to scale the atomic byte offset");
                return {};
            }
            dynamic_bytes = dynamic_bytes ?
                                _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                                       dynamic_bytes, value) :
                                value;
            if (!dynamic_bytes) {
                add_error_at(instruction, "failed to build the atomic byte offset");
                return {};
            }
        }
        buffer_handle = resource.handle;
        buffer_structured = !byte_addressed;
 buffer_needs_element_offset = buffer_requires_element_offset;
        buffer_constant_bytes = walk.constant_byte_offset;
        buffer_dynamic_bytes = dynamic_bytes;
        buffer_element_size = static_cast<uint32_t>(element->size());
        if (byte_addressed) {
            // One byte address: `element_index * element_size + offset + delta`.
            auto address = index;
            auto element_size = static_cast<uint32_t>(element->size());
            if (element_size != 1u) {
                address = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, address,
                                                 _builder.make_int_constant(32u, element_size));
            }
            if (dynamic_bytes) {
                address = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, address,
                                                 dynamic_bytes);
            }
            if (walk.constant_byte_offset != 0u) {
                address = _builder.create_bin_op(
                    luisa::dxil::BinaryOp::Add, address,
                    _builder.make_int_constant(32u, walk.constant_byte_offset));
            }
            if (!address) {
                add_error_at(instruction, "failed to build the atomic byte address");
                return {};
            }
            buffer_index = address;
            // Only a fully static address of a multi-byte element view proves an
            // alignment above one byte; a one-byte view is word-aligned by the
            // sub-word addressing rule (`address & ~3`), exactly like the boolean
            // store CAS loop of the M2b memory path.
            buffer_alignment = 1u;
            if (element_size != 1u && !dynamic_bytes &&
                walk.constant_byte_offset == 0u) {
                buffer_alignment = std::min(
                    std::max(1u, resource.element_alignment == 0u ?
                                     4u :
                                     resource.element_alignment),
                    std::min(element_size,
                             std::max(1u, static_cast<uint32_t>(element->alignment()))));
            }
        } else {
            buffer_index = index;
            auto alignment = std::max(1u, resource.element_alignment == 0u ?
                                              4u :
                                              resource.element_alignment);
            alignment = std::min(
                alignment,
                std::max(1u, static_cast<uint32_t>(element->alignment())));
            // A dynamic sub-element index contributes `index * stride` bytes to the
            // element offset, so the access is only as aligned as the lowest set bit
            // of that stride (the stride is a multiple of the access alignment, checked
            // above, so this never drops below one byte).
            for (auto &&step : walk.steps) {
                if (!step.dynamic) { continue; }
                alignment = std::min(alignment,
                                     static_cast<uint32_t>(step.stride &
                                                           (~step.stride + 1u)));
            }
            if (walk.constant_byte_offset != 0u) {
                alignment = std::min(
                    alignment,
                    walk.constant_byte_offset & (~walk.constant_byte_offset + 1u));
            }
            buffer_alignment = alignment;
        }
    } else {
        auto it = _addresses.find(base);
        if (it == _addresses.end()) {
            add_error_at(instruction,
                         "the atomic base is neither a bound buffer argument nor a "
                         "local/thread-group object");
            return {};
        }
        auto address = it->second;
        if (address.kind != DxilAddress::Kind::GroupShared) {
            add_error_at(instruction,
                         "a private function-local object has no DXIL atomic contract "
                         "(atomics exist only on buffer UAVs and on shared (TGSM) "
                         "memory)");
            return {};
        }
        auto walk = DxilAggregateWalk{};
        auto diagnostic = luisa::string{};
        if (!plan_aggregate_index(base_type,
                                  luisa::span<const xir::Value *const>{indices.data(),
                                                                       indices.size()},
                                  leaf, DxilLayoutKind::Memory, walk, diagnostic)) {
            add_error_at(instruction,
                         luisa::format("invalid atomic shared-memory index: {}",
                                       diagnostic));
            return {};
        }
        address.constant_bytes += walk.constant_byte_offset;
        auto alignment = std::max(1u, address.alignment);
        for (auto &&step : walk.steps) {
            alignment = std::min(alignment, step.element_alignment);
            if (!step.dynamic) { continue; }
            if ((step.stride & 3u) != 0u) {
                add_error_at(instruction,
                             luisa::format("the dynamic stride {} of '{}' is not a whole "
                                           "number of 32-bit words",
                                           step.stride,
                                           step.level == nullptr ?
                                               "<null>" :
                                               step.level->description()));
                return {};
            }
            auto value = emit_value(step.index_value);
            if (!value) {
                add_error_at(instruction, "the dynamic atomic index is not available");
                return {};
            }
value = _builder.create_cast(
                  step.index_value->type() != nullptr && step.index_value->type()->is_int() ?
                      luisa::dxil::CastOp::SExt :
                      luisa::dxil::CastOp::ZExt,
                  value, i32);
              // M4a: a dynamic array index into the thread-group object is
              // range-checked on the *element* index, before it is scaled to whole
              // 32-bit words.
              if (is_debug_oob_check_enabled(_option) &&
                  step.level != nullptr && step.level->is_array()) {
                  emit_oob_guard(value,
                                 _builder.make_int_constant(32u, step.level->dimension()),
                                 kDxOobKindSharedArray);
              }
              auto word_stride = step.stride / 4u;
            if (word_stride != 1u) {
                value = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, value,
                                               _builder.make_int_constant(32u, word_stride));
            }
            if (!value) {
                add_error_at(instruction, "failed to scale the atomic word offset");
                return {};
            }
            address.dynamic_words = static_cast<bool>(address.dynamic_words) ?
                                        _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                                               address.dynamic_words, value) :
                                        value;
        }
        if (address.constant_bytes != 0u) {
            auto constant_alignment = address.constant_bytes &
                                      (~address.constant_bytes + 1u);
            alignment = std::min(alignment, constant_alignment);
        }
        address.alignment = std::max(1u, alignment);
        memory_target = true;
        memory_address = address;
    }
    auto leaf_alignment = memory_target ?
                              std::max(1u, memory_address.alignment) :
                              std::max(1u, buffer_alignment);

    // -----------------------------------------------------------------------
    // 2. Slot builders
    // -----------------------------------------------------------------------
    // `slot_at(byte_offset, width)` addresses `byte_offset` bytes past the leaf.
    // Only the sub-word family ever asks for an offset other than zero (the
    // containing 32-bit word of a 16-bit or one-byte leaf).
    // Thread-group word pointer: the TGSM object is a `[W x i32] addrspace(3)` global,
    // so a 32-bit access is a GEP of its `i32` element. A *64-bit* thread-group atomic
    // would need an `i64 addrspace(3)*`, and neither route to one is legal here:
    //  * a pointer `BitCast` from `i32*` is rejected by the DXIL validator
    //    (`InstrPtrBitCast`: the pointee allocation sizes differ), and
    //  * a GEP whose source element type differs from the pointee is rejected by
    //    LLVM itself (`GetElementPtrInst::Create` asserts on the mismatch).
    // A 64-bit TGSM atomic therefore fails closed with an actionable diagnostic
    // instead of emitting an invalid module (see `emit_atomic`).
    auto memory_pointer = [&](uint32_t bits, uint32_t byte_offset) -> luisa::dxil::ValueId {
        auto address = memory_address;
        auto offset = address.constant_bytes + byte_offset;
        auto element_bytes = bits / 8u;
        if (bits != 32u) {
            add_error_at(instruction,
                         luisa::format("a {}-bit thread-group atomic has no DXIL "
                                       "pointer form: the TGSM image is 32-bit word "
                                       "granular and a pointer reinterpretation to a "
                                       "wider element is rejected by both LLVM and the "
                                       "DXIL validator. Use a Buffer<{}> atomic (a UAV) "
                                       "instead",
                                       bits, bits == 64u ? "int64/uint64/float64" :
                                                          "value"));
            return {};
        }
        if (element_bytes == 0u || (offset % element_bytes) != 0u) {
            add_error_at(instruction,
                         luisa::format("the thread-group atomic offset {} is not aligned "
                                       "for a {}-bit access",
                                       offset, bits));
            return {};
        }
        auto constant_index = offset / element_bytes;
        auto index = luisa::dxil::ValueId{};
        if (address.dynamic_words) {
            index = address.dynamic_words;
            if (constant_index != 0u) {
                index = _builder.create_bin_op(
                    luisa::dxil::BinaryOp::Add, index,
                    _builder.make_int_constant(32u, constant_index));
            }
        } else {
            index = _builder.make_int_constant(32u, constant_index);
        }
        if (!index) { return {}; }
        auto array = _types.image_type(address.object_words);
        if (!array) {
            add_error_at(instruction,
                         luisa::format("the shared-memory image of {} word(s) is not "
                                       "available",
                                       address.object_words));
            return {};
        }
        // The index is applied to the *image array* (`{0, word}`), never to a scalar
        // pointer: the GEP source element type is the image type itself, which is what
        // LLVM requires of a typed-pointer GEP.
        auto indices = std::array<luisa::dxil::ValueId, 2u>{
            _builder.make_int_constant(32u, 0u), index};
        return _builder.create_gep(array, address.base,
                                   luisa::span<const luisa::dxil::ValueId>{
                                       indices.data(), indices.size()},
                                   false);
    };
    auto slot_at = [&](uint32_t byte_offset, AtomicWidth width) -> DxilAtomicSlot {
        DxilAtomicSlot slot;
        slot.is_pointer = memory_target;
        if (!memory_target) {
            slot.handle = buffer_handle;
            if (buffer_structured) {
                auto const_bytes = buffer_constant_bytes + byte_offset;
                slot.index = buffer_index;
                if (buffer_dynamic_bytes) {
                    slot.element_offset = const_bytes == 0u ?
                                              buffer_dynamic_bytes :
                                              _builder.create_bin_op(
                                                  luisa::dxil::BinaryOp::Add,
                                                  buffer_dynamic_bytes,
                                                  _builder.make_int_constant(32u,
                                                                             const_bytes));
                    if (!slot.element_offset) {
                        add_error_at(instruction,
                                     "failed to build the atomic element offset");
                        return DxilAtomicSlot{};
                    }
                } else {
                    slot.element_offset = _builder.make_int_constant(32u, const_bytes);
                }
            } else {
                slot.index = byte_offset == 0u ?
                                 buffer_index :
                                 _builder.create_bin_op(
                                     luisa::dxil::BinaryOp::Add, buffer_index,
                                     _builder.make_int_constant(32u, byte_offset));
                slot.element_offset = {};
            }
            auto alignment = leaf_alignment;
            if (byte_offset != 0u) {
                alignment = std::min(alignment, byte_offset & (~byte_offset + 1u));
            }
            slot.alignment = std::max(1u, alignment);
            return slot;
        }
        auto address = memory_address;
        auto offset = address.constant_bytes + byte_offset;
        slot.alignment = std::max(1u, std::min(leaf_alignment,
                                              offset == 0u ?
                                                  leaf_alignment :
                                                  (offset & (~offset + 1u))));
        slot.pointer = memory_pointer(is_word64(width) ? 64u : 32u, byte_offset);
        return slot;
    };

    // -----------------------------------------------------------------------
    // 3. Compare-exchange retry loop
    // -----------------------------------------------------------------------
    // Emits the canonical raw-CFG loop
    //
    //   pre:    br header
    //   header: old = phi [seed, pre], [observed, retry]
    //           desired = compute(old)
    //           observed = cmpxchg(slot, old, desired)
    //           br observed == old ? done : retry
    //   retry:  br header
    //   done:   (the caller continues here)
    //
    // `compute` returns the desired *word* value, so the loop itself is shared by the
    // float bit-proxy forms and the masked sub-word forms. It leaves the builder in
    // the `done` block and records `done` as the exit of the current XIR block, so a
    // downstream XIR PHI names the real post-loop block.
    auto cas_loop = [&](const DxilAtomicSlot &slot, AtomicWidth width,
                        auto &&compute) -> luisa::dxil::ValueId {
        auto function = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                    _current_scope->function_id;
        if (!function) {
            add_error_at(instruction, "the atomic loop has no enclosing DXIL function");
            return {};
        }
        auto word_type = is_word64(width) ? i64 : i32;
        auto entry = _builder.build_point();
        auto done = _builder.make_block(function, "atomic_done");
        if (!entry || !done) { add_error_at(instruction, "invalid atomic loop entry"); return {}; }
        auto pixel = _shader_model.kind == luisa::dxil::ShaderKind::Pixel && !(_raster && _raster->info.discard);
        if (pixel) {
            auto active = _builder.make_block(function, "atomic_active");
            auto helper = emit_is_pixel_helper_lane();
            if (!active || !helper) { add_error_at(instruction, "failed to guard atomic loop"); return {}; }
            _builder.create_cond_branch(helper, done, active);
            _builder.set_build_point(active);
        }
        auto seed = load_slot(_builder, slot, width);
        if (!seed) {
            add_error_at(instruction, "failed to load the atomic word");
            return {};
        }
        auto pre_block = _builder.build_point();
        auto header = _builder.make_block(function, "atomic_header");
        auto retry = _builder.make_block(function, "atomic_retry");
        if (!header || !retry || !pre_block) {
            add_error_at(instruction, "failed to create the atomic loop blocks");
            return {};
        }
        _builder.create_branch(header);
        _builder.set_build_point(header);
        auto old_word = _builder.create_phi(word_type, 2u, "atomic_old");
        auto desired = compute(old_word);
        if (!desired) {
            add_error_at(instruction, "failed to compute the atomic value");
            return {};
        }
        auto observed = compare_exchange_slot(_builder, slot, old_word, desired);
        if (!observed) {
            add_error_at(instruction, "failed to emit the atomic compare-exchange");
            return {};
        }
        auto matched = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, observed,
                                          old_word);
        if (!matched) {
            add_error_at(instruction, "failed to compare the atomic exchange result");
            return {};
        }
        _builder.create_cond_branch(matched, done, retry);
        _builder.set_build_point(retry);
        _builder.create_branch(header);
        _builder.add_phi_incoming(old_word, seed, pre_block);
        _builder.add_phi_incoming(old_word, observed, retry);
        _builder.set_build_point(done);
        if (_current_xir_block != nullptr) {
            _block_exits.insert_or_assign(_current_xir_block, done);
        }
        if (pixel) {
            auto result = _builder.create_phi(word_type, 2u, "atomic_result");
            _builder.add_phi_incoming(result, _builder.make_int_constant(is_word64(width) ? 64u : 32u, 0u), entry);
            _builder.add_phi_incoming(result, old_word, header);
            return result;
        }
        return old_word;
    };

    // Native integer operation shared by the integer and the float bit-proxy forms.
    auto native_integer_op = [&](const DxilAtomicSlot &slot,
                                 luisa::dxil::AtomicOp native_op,
                                 luisa::dxil::ValueId value) -> luisa::dxil::ValueId {
        auto result = slot.is_pointer ?
                          _builder.create_atomic_rmw(native_op, slot.pointer, value,
                                                     luisa::dxil::AtomicOrdering::Monotonic) :
                          _builder.create_atomic_bin_op(slot.handle, native_op,
                                                        slot.coord(), value);
        if (!result) {
            add_error_at(instruction, "failed to emit the atomic operation");
        }
        return result;
    };

    auto kind = leaf_kind(leaf);
    auto width_bytes = storage_bytes(leaf, memory_target);
    if (width_bytes == 0u || width_bytes > 8u) {
        add_error_at(instruction,
                     luisa::format("a {}-byte atomic has no DXIL storage form",
                                   width_bytes));
        return {};
    }
    // Operand order of a COMPARE_EXCHANGE is (expected, desired), so `value` is the
    // expected value and `second_operand` the replacement for that operation.
    auto value = operands.empty() ? luisa::dxil::ValueId{} : operands.front();
    auto second_operand = operands.size() > 1u ? operands[1] : luisa::dxil::ValueId{};
    if (!value || (op == xir::AtomicOp::COMPARE_EXCHANGE && !second_operand)) {
        add_error_at(instruction, "the atomic operand is missing");
        return {};
    }
    if (needs_int64_atomic(leaf)) {
        // Every 64-bit form is a Shader Model 6.6 64-bit atomic, including the
        // float64 bit proxy the CAS loop below uses.
        _required_features |= DxilTargetFeatureMask::Int64Atomics;
    }

    // -----------------------------------------------------------------------
    // 4a. 32/64-bit integer atomics (native forms)
    // -----------------------------------------------------------------------
    // M4d-1: a one-byte integer leaf is a masked sub-word update (4c) even when it
    // is an 8-bit integer, because `dx.op.atomicBinOp` only declares the i32/i64
    // overloads.
    if ((kind == AtomicLeafKind::SignedInt || kind == AtomicLeafKind::UnsignedInt) &&
        width_bytes >= 4u) {
        auto width = width_bytes == 8u ? AtomicWidth::Word64 : AtomicWidth::Word32;
        auto slot = slot_at(0u, width);
        if (!slot.valid()) {
            add_error_at(instruction, "failed to resolve the atomic word slot");
            return {};
        }
        auto zero = _builder.make_int_constant(is_word64(width) ? 64u : 32u, 0u);
        switch (op) {
            case xir::AtomicOp::EXCHANGE:
                return native_integer_op(slot, luisa::dxil::AtomicOp::Exchange, value);
            case xir::AtomicOp::COMPARE_EXCHANGE:
                // (expected, desired)
                return compare_exchange_slot(_builder, slot, value, second_operand);
            case xir::AtomicOp::FETCH_ADD:
                return native_integer_op(slot, luisa::dxil::AtomicOp::Add, value);
            case xir::AtomicOp::FETCH_SUB: {
                // The DXIL atomic table has no subtraction: `Add(0 - value)`.
                auto negated = _builder.create_bin_op(luisa::dxil::BinaryOp::Sub, zero,
                                                      value);
                if (!negated) {
                    add_error_at(instruction, "failed to negate the atomic operand");
                    return {};
                }
                return native_integer_op(slot, luisa::dxil::AtomicOp::Add, negated);
            }
            case xir::AtomicOp::FETCH_AND:
                return native_integer_op(slot, luisa::dxil::AtomicOp::And, value);
            case xir::AtomicOp::FETCH_OR:
                return native_integer_op(slot, luisa::dxil::AtomicOp::Or, value);
            case xir::AtomicOp::FETCH_XOR:
                return native_integer_op(slot, luisa::dxil::AtomicOp::Xor, value);
            case xir::AtomicOp::FETCH_MIN:
                return native_integer_op(
                    slot,
                    kind == AtomicLeafKind::SignedInt ? luisa::dxil::AtomicOp::IMin :
                                                        luisa::dxil::AtomicOp::UMin,
                    value);
            case xir::AtomicOp::FETCH_MAX:
                return native_integer_op(
                    slot,
                    kind == AtomicLeafKind::SignedInt ? luisa::dxil::AtomicOp::IMax :
                                                        luisa::dxil::AtomicOp::UMax,
                    value);
        }
    }

    // -----------------------------------------------------------------------
    // 4b. 32/64-bit floating-point atomics (bit proxy)
    // -----------------------------------------------------------------------
    if (kind == AtomicLeafKind::Float && (width_bytes == 4u || width_bytes == 8u)) {
        auto bits = width_bytes * 8u;
        auto width = width_bytes == 8u ? AtomicWidth::Word64 : AtomicWidth::Word32;
        auto bit_type = is_word64(width) ? i64 : i32;
        auto float_type = _builder.make_float_type(bits);
        auto slot = slot_at(0u, width);
        if (!slot.valid()) {
            add_error_at(instruction, "failed to resolve the atomic word slot");
            return {};
        }
        auto bitcast = [&](luisa::dxil::ValueId from,
                           luisa::dxil::TypeId to) noexcept {
            return _builder.create_cast(luisa::dxil::CastOp::BitCast, from, to);
        };
        switch (op) {
            case xir::AtomicOp::EXCHANGE: {
                // `InterlockedExchange` on the integer word is bit-exact for -0.0,
                // NaN payloads and subnormals.
                auto bits_value = bitcast(value, bit_type);
                if (!bits_value) {
                    add_error_at(instruction, "failed to bitcast the atomic operand");
                    return {};
                }
                auto old_bits = native_integer_op(slot, luisa::dxil::AtomicOp::Exchange,
                                                  bits_value);
                if (!old_bits) { return {}; }
                return bitcast(old_bits, float_type);
            }
            case xir::AtomicOp::COMPARE_EXCHANGE: {
                // (expected, desired)
                auto expected = bitcast(value, bit_type);
                auto desired = bitcast(second_operand, bit_type);
                if (!expected || !desired) {
                    add_error_at(instruction,
                                 "failed to bitcast the compare-exchange operands");
                    return {};
                }
                auto old_bits = compare_exchange_slot(_builder, slot, expected, desired);
                if (!old_bits) { return {}; }
                return bitcast(old_bits, float_type);
            }
            case xir::AtomicOp::FETCH_ADD:
            case xir::AtomicOp::FETCH_SUB:
            case xir::AtomicOp::FETCH_MIN:
            case xir::AtomicOp::FETCH_MAX: {
                auto is_min = op == xir::AtomicOp::FETCH_MIN;
                auto is_max = op == xir::AtomicOp::FETCH_MAX;
                auto old_bits = cas_loop(
                    slot, width, [&](luisa::dxil::ValueId old_word) noexcept {
                        auto old_float = bitcast(old_word, float_type);
                        if (!old_float) { return luisa::dxil::ValueId{}; }
                        auto result = luisa::dxil::ValueId{};
                        if (is_min || is_max) {
                            // `old <= value` (min) / `old >= value` (max) keeps the
                            // stored value; a NaN on either side makes the comparison
                            // false, which is the documented "a NaN operand replaces
                            // the stored value" behavior of the legacy DX float CAS
                            // loop this mirrors.
                            auto keep = _builder.create_cmp(
                                is_min ? luisa::dxil::CmpPred::FCmpOLE :
                                         luisa::dxil::CmpPred::FCmpOGE,
                                old_float, value);
                            if (!keep) { return luisa::dxil::ValueId{}; }
                            result = _builder.create_select(keep, old_float, value);
                        } else {
                            result = _builder.create_bin_op(
                                op == xir::AtomicOp::FETCH_ADD ?
                                    luisa::dxil::BinaryOp::FAdd :
                                    luisa::dxil::BinaryOp::FSub,
                                old_float, value);
                        }
                        if (!result) { return luisa::dxil::ValueId{}; }
                        return bitcast(result, bit_type);
                    });
                if (!old_bits) { return {}; }
                return bitcast(old_bits, float_type);
            }
            default: break;
        }
        add_error_at(instruction,
                     luisa::format("atomic operation '{}' has no floating-point "
                                   "lowering",
                                   xir::to_string(op)));
        return {};
    }

    // -----------------------------------------------------------------------
    // 4c. Sub-word atomics: 16-bit values, and the one-byte buffer `bool`
    // -----------------------------------------------------------------------
    auto sub_word_bits = width_bytes < 4u ? width_bytes * 8u : 0u;
    if (sub_word_bits != 8u && sub_word_bits != 16u) {
        add_error_at(instruction,
                     luisa::format("a {}-byte atomic has no DXIL sub-word lowering",
                                   width_bytes));
        return {};
    }
    if (kind == AtomicLeafKind::Bool &&
        (op == xir::AtomicOp::FETCH_ADD || op == xir::AtomicOp::FETCH_SUB ||
         op == xir::AtomicOp::FETCH_MIN || op == xir::AtomicOp::FETCH_MAX)) {
        add_error_at(instruction,
                     luisa::format("atomic operation '{}' has no defined value for a "
                                   "boolean; use COMPARE_EXCHANGE",
                                   xir::to_string(op)));
        return {};
    }
    // The containing 32-bit word, plus the shift/mask that isolate the sub-word.
    auto containing_slot = DxilAtomicSlot{};
    auto shift = luisa::dxil::ValueId{};
    auto mask = luisa::dxil::ValueId{};
    auto inverse_mask = luisa::dxil::ValueId{};
    auto mask_bits = sub_word_bits == 16u ? 0xffffu : 0xffu;
    if (memory_target) {
        // Thread-group storage is word granular, so only a 16-bit leaf can be a
        // sub-word here and its byte offset is a compile-time constant.
        auto byte_offset = memory_address.constant_bytes;
        if ((byte_offset % static_cast<uint32_t>(width_bytes)) != 0u) {
            add_error_at(instruction,
                         luisa::format("the thread-group atomic offset {} is not "
                                       "aligned for a {}-byte value",
                                       byte_offset, width_bytes));
            return {};
        }
        auto shift_bits = (byte_offset & 3u) * 8u;
        containing_slot = slot_at(byte_offset & ~3u, AtomicWidth::Word32);
        if (!containing_slot.valid()) {
            add_error_at(instruction, "failed to resolve the atomic word slot");
            return {};
        }
        shift = _builder.make_int_constant(32u, shift_bits);
        mask = _builder.make_int_constant(32u, mask_bits);
        inverse_mask = _builder.make_int_constant(32u, ~(mask_bits << shift_bits));
    } else if (buffer_structured) {
        // The containing word is a compile-time offset inside one structured element.
        // Its base is element-aligned, so the word is 4-byte aligned exactly when the
        // element stride is a multiple of four.
        if ((buffer_element_size % 4u) != 0u) {
            add_error_at(instruction,
                         luisa::format("the buffer element is {} byte(s) wide, so the "
                                       "containing 32-bit word of a sub-word atomic "
                                       "cannot be confined to one aligned element; use a "
                                       "byte-address buffer or a 4-byte-multiple element",
                                       buffer_element_size));
            return {};
        }
        auto shift_bits = (buffer_constant_bytes & 3u) * 8u;
        // The containing word starts at the *absolute* element-relative offset
        // `buffer_constant_bytes & ~3`, so the structured slot is built from that value
        // directly: going through `slot_at` would add `buffer_constant_bytes` a second
        // time. Any dynamic sub-element delta is a whole number of words (the stride
        // check of step 1 guarantees it for a sub-word leaf), so it leaves the shift
        // unchanged and only moves the word.
        auto const_bytes = buffer_constant_bytes & ~3u;
        containing_slot.is_pointer = false;
        containing_slot.handle = buffer_handle;
        containing_slot.index = buffer_index;
        if (buffer_dynamic_bytes) {
            containing_slot.element_offset =
                const_bytes == 0u ?
                    buffer_dynamic_bytes :
                    _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                           buffer_dynamic_bytes,
                                           _builder.make_int_constant(32u, const_bytes));
        } else {
            containing_slot.element_offset = _builder.make_int_constant(32u, const_bytes);
        }
        containing_slot.alignment = 4u;
        if (!containing_slot.valid() || !containing_slot.element_offset) {
            add_error_at(instruction, "failed to resolve the atomic word slot");
            return {};
        }
        shift = _builder.make_int_constant(32u, shift_bits);
        mask = _builder.make_int_constant(32u, mask_bits);
        inverse_mask = _builder.make_int_constant(32u, ~(mask_bits << shift_bits));
        if ((shift_bits & 7u) != 0u) {
            add_error_at(instruction,
                         luisa::format("the atomic sub-word offset {} is not byte "
                                       "aligned",
                                       buffer_constant_bytes));
            return {};
        }
    } else {
        // A byte-addressed view (a `void`/one-byte element): the containing word is
        // `address & ~3` and the shift is `(address & 3) * 8`, both at run time, so
        // the emitted word address is 4-byte aligned by construction.
        auto word_address = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                  buffer_index,
                                                  _builder.make_int_constant(32u,
                                                                             0xfffffffcu));
        auto shift_bits = _builder.create_bin_op(
            luisa::dxil::BinaryOp::Shl,
            _builder.create_bin_op(luisa::dxil::BinaryOp::And, buffer_index,
                                   _builder.make_int_constant(32u, 3u)),
            _builder.make_int_constant(32u, 3u));
        if (!word_address || !shift_bits) {
            add_error_at(instruction, "failed to build the atomic word address");
            return {};
        }
        containing_slot.is_pointer = false;
        containing_slot.handle = buffer_handle;
        containing_slot.index = word_address;
        containing_slot.element_offset = {};
        containing_slot.alignment = 4u;
        shift = shift_bits;
        mask = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl,
                                      _builder.make_int_constant(32u, mask_bits), shift);
        inverse_mask = _builder.create_bin_op(
            luisa::dxil::BinaryOp::Xor, mask,
            _builder.make_int_constant(32u, 0xffffffffu));
    }
    if (!shift || !mask || !inverse_mask) {
        add_error_at(instruction, "failed to build the atomic sub-word mask");
        return {};
    }
    auto sub_word_type = _builder.make_int_type(sub_word_bits);
    auto extract_sub_word = [&](luisa::dxil::ValueId word) noexcept {
        auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, word, shift);
        if (!shifted) { return luisa::dxil::ValueId{}; }
        return _builder.create_cast(luisa::dxil::CastOp::Trunc, shifted, sub_word_type);
    };
    // A boolean leaf is stored as one 0/1 byte, so it takes part in the sub-word
    // arithmetic as its zero-extended integer image.
    auto is_bool_leaf = kind == AtomicLeafKind::Bool;
    auto is_float_leaf = kind == AtomicLeafKind::Float;
    auto is_signed_leaf = kind == AtomicLeafKind::SignedInt;
    // M4d-1: an 8-bit integer leaf works inside the sub-word image (`i8`), so in
    // emulated mode the canonical 32-bit operand is truncated in and the observed
    // byte is re-normalized on the way out. In native mode the operand already is
    // the native `i8`.
    auto is_byte_leaf = dxil_is_8bit_integer(leaf);
    auto emulate_byte_leaf = is_byte_leaf && !native_8bit();
    if (emulate_byte_leaf) {
        value = _builder.create_cast(luisa::dxil::CastOp::Trunc, value, sub_word_type);
        if (second_operand) {
            second_operand = _builder.create_cast(luisa::dxil::CastOp::Trunc,
                                                 second_operand, sub_word_type);
        }
        if (!value || (op == xir::AtomicOp::COMPARE_EXCHANGE && !second_operand)) {
            add_error_at(instruction, "failed to narrow the 8-bit atomic operand");
            return {};
        }
    }
    if (is_bool_leaf) {
        value = _builder.create_cast(luisa::dxil::CastOp::ZExt, value, sub_word_type);
        if (second_operand) {
            second_operand = _builder.create_cast(luisa::dxil::CastOp::ZExt,
                                                  second_operand, sub_word_type);
        }
        if (!value || (op == xir::AtomicOp::COMPARE_EXCHANGE && !second_operand)) {
            add_error_at(instruction, "failed to widen the boolean atomic operand");
            return {};
        }
    }
    auto old_word = cas_loop(
        containing_slot, AtomicWidth::Word32,
        [&](luisa::dxil::ValueId word) noexcept -> luisa::dxil::ValueId {
            auto old_bits = extract_sub_word(word);
            if (!old_bits) { return luisa::dxil::ValueId{}; }
            // A binary16 leaf computes in the floating domain and is stored through
            // its 16-bit bit proxy; every other sub-word leaf is an integer.
            auto half_type = is_float_leaf ? _builder.make_float_type(sub_word_bits) :
                                             luisa::dxil::TypeId{};
            auto old_value = old_bits;
            auto operand = value;
            if (is_float_leaf) {
                old_value = _builder.create_cast(luisa::dxil::CastOp::BitCast, old_bits,
                                                 half_type);
                if (!old_value) { return luisa::dxil::ValueId{}; }
            }
            auto new_sub = luisa::dxil::ValueId{};
            switch (op) {
                case xir::AtomicOp::EXCHANGE:
                    new_sub = is_float_leaf ?
                                  _builder.create_cast(luisa::dxil::CastOp::BitCast,
                                                       operand, sub_word_type) :
                                  operand;
                    break;
                case xir::AtomicOp::COMPARE_EXCHANGE: {
                    // `operand` is the expected value, `replacement` the desired one.
                    auto replacement = second_operand;
                    auto expected = operand;
                    if (is_float_leaf) {
                        auto compared = _builder.create_cast(
                            luisa::dxil::CastOp::BitCast, expected, sub_word_type);
                        auto next = _builder.create_cast(luisa::dxil::CastOp::BitCast,
                                                         replacement, sub_word_type);
                        auto equal = compared && next ?
                                         _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ,
                                                             old_bits, compared) :
                                         luisa::dxil::ValueId{};
                        if (!equal) { return luisa::dxil::ValueId{}; }
                        new_sub = _builder.create_select(equal, next, old_bits);
                        break;
                    }
                    auto equal = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, old_bits,
                                                    expected);
                    if (!equal) { return luisa::dxil::ValueId{}; }
                    new_sub = _builder.create_select(equal, replacement, old_bits);
                    break;
                }
                case xir::AtomicOp::FETCH_ADD:
                case xir::AtomicOp::FETCH_SUB: {
                    auto result = _builder.create_bin_op(
                        op == xir::AtomicOp::FETCH_ADD ?
                            (is_float_leaf ? luisa::dxil::BinaryOp::FAdd :
                                             luisa::dxil::BinaryOp::Add) :
                            (is_float_leaf ? luisa::dxil::BinaryOp::FSub :
                                             luisa::dxil::BinaryOp::Sub),
                        old_value, operand);
                    if (!result) { return luisa::dxil::ValueId{}; }
                    new_sub = is_float_leaf ?
                                  _builder.create_cast(luisa::dxil::CastOp::BitCast,
                                                       result, sub_word_type) :
                                  result;
                    break;
                }
                case xir::AtomicOp::FETCH_AND:
                case xir::AtomicOp::FETCH_OR:
                case xir::AtomicOp::FETCH_XOR: {
                    auto bit_op = op == xir::AtomicOp::FETCH_AND ?
                                      luisa::dxil::BinaryOp::And :
                                  op == xir::AtomicOp::FETCH_OR ?
                                      luisa::dxil::BinaryOp::Or :
                                      luisa::dxil::BinaryOp::Xor;
                    new_sub = _builder.create_bin_op(bit_op, old_bits, operand);
                    break;
                }
                case xir::AtomicOp::FETCH_MIN:
                case xir::AtomicOp::FETCH_MAX: {
                    auto is_min = op == xir::AtomicOp::FETCH_MIN;
                    // A binary16 min/max uses the same `old <= value` / `old >= value`
                    // predicate as the 32/64-bit float forms, so a NaN operand
                    // replaces the stored value on every width.
                    auto predicate = is_float_leaf ?
                                         (is_min ? luisa::dxil::CmpPred::FCmpOLE :
                                                   luisa::dxil::CmpPred::FCmpOGE) :
                                         (is_min ?
                                              (is_signed_leaf ?
                                                   luisa::dxil::CmpPred::ICmpSLT :
                                                   luisa::dxil::CmpPred::ICmpULT) :
                                              (is_signed_leaf ?
                                                   luisa::dxil::CmpPred::ICmpSGT :
                                                   luisa::dxil::CmpPred::ICmpUGT));
                    auto take_old = _builder.create_cmp(predicate, old_value, operand);
                    if (!take_old) { return luisa::dxil::ValueId{}; }
                    auto selected = _builder.create_select(take_old, old_value, operand);
                    if (!selected) { return luisa::dxil::ValueId{}; }
                    new_sub = is_float_leaf ?
                                  _builder.create_cast(luisa::dxil::CastOp::BitCast,
                                                       selected, sub_word_type) :
                                  selected;
                    break;
                }
                default: return luisa::dxil::ValueId{};
            }
            if (!new_sub) { return luisa::dxil::ValueId{}; }
            // Reinsert the new sub-word into the containing word.
            auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, new_sub, i32);
            if (!widened) { return luisa::dxil::ValueId{}; }
            auto placed = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, widened, shift);
            auto cleared = _builder.create_bin_op(luisa::dxil::BinaryOp::And, word,
                                                  inverse_mask);
            if (!placed || !cleared) { return luisa::dxil::ValueId{}; }
            return _builder.create_bin_op(luisa::dxil::BinaryOp::Or, cleared, placed);
        });
    if (!old_word) { return {}; }
    if (is_bool_leaf) {
        auto byte = _builder.create_bin_op(luisa::dxil::BinaryOp::And, old_word, mask);
        auto shifted = byte ? _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, byte,
                                                     shift) :
                              luisa::dxil::ValueId{};
        if (!shifted) { return {}; }
        return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, shifted,
                                   _builder.make_int_constant(32u, 0u));
    }
    if (is_float_leaf) {
        auto old_bits = extract_sub_word(old_word);
        if (!old_bits) { return {}; }
        return _builder.create_cast(luisa::dxil::CastOp::BitCast, old_bits,
                                    _builder.make_float_type(sub_word_bits));
    }
    auto observed = extract_sub_word(old_word);
    if (emulate_byte_leaf) {
        if (!observed) { return {}; }
        auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, observed, i32);
        return normalize_emulated_i8(widened, leaf);
    }
    return observed;
}

}// namespace lc::dxil