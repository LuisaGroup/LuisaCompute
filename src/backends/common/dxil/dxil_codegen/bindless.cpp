// Bindless arrays (M3a): descriptor resolution, reads, size queries and sampling
// (plan 04 §6.3).
//
// A `BindlessArray` argument owns one `StructuredBuffer` property (`t` register,
// `space 0`, `array_size = 1`): the host binds `BindlessArray::BindlessBuffer()`
// there with element stride 4, so the shader sees one `uint` stream. Its layout
// is exactly what `BindlessArray.cpp` writes:
//
//  * `BindlessSlotType::MULTIPLE` - three words per slot
//    `{buffer, packed tex2D, packed tex3D}`, where a packed texture word holds the
//    global-heap descriptor index in its low 28 bits and the slot-authored sampler
//    selector in its high 4 bits (`BindlessStruct::write_samp2d`);
//  * a typed array - a *single* word (word 0) holding the global-heap base index,
//    so `descriptor = base + slot` for buffers and both texture families (the
//    host writes `global_heap->GetSubAllocOffset` there through `copy_buffer`).
//
// The descriptors themselves live in the device's global descriptor heap, which
// the runtime binds once per heap family (`CommandBuffer.cpp` pushes
// `bindless_count()` copies of one `DescriptorHeapView`). Buffers are
// `ByteAddressBuffer`s (`DXGI_FORMAT_R32_TYPELESS` + RAW), the texture heaps are
// `Texture2D<float4>`/`Texture3D<float4>`, so this file addresses a bindless
// buffer by *byte* offset and a bindless texture by 2D/3D coordinates.
//
// `BINDLESS_*_WRITE` stays rejected: the runtime has no UAV-capable slot or
// descriptor ABI, so an SRV descriptor index must never be reinterpreted as a UAV
// handle (plan 04 §6.3).
#include "emit.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <luisa/core/stl/format.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/passes/integer_alignment.h>

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

constexpr auto k_bindless_texture_mask = 0x0fffffffu;

[[nodiscard]] bool is_texture_heap(DxilResourceKind kind) noexcept {
    return kind == DxilResourceKind::BindlessTexture2DHeap ||
           kind == DxilResourceKind::BindlessTexture3DHeap;
}

// Truncate/extend a bindless index to the `i32` a DXIL descriptor index uses,
// preserving the low 32 bits (the same rule as the direct buffer path).
[[nodiscard]] luisa::dxil::ValueId normalize_index_i32(luisa::dxil::Builder &builder,
                                                      luisa::dxil::ValueId index,
                                                      const Type *index_type) noexcept {
    if (!index || index_type == nullptr || !index_type->is_scalar()) { return index; }
    auto bits = dxil_scalar_bit_width(index_type);
    auto i32 = builder.make_int_type(32u);
    if (bits == 32u) { return index; }
    if (bits > 32u) {
        return builder.create_cast(luisa::dxil::CastOp::Trunc, index, i32);
    }
    auto op = index_type->is_int() ? luisa::dxil::CastOp::SExt : luisa::dxil::CastOp::ZExt;
    return builder.create_cast(op, index, i32);
}

// One `i32`/`f32` lane of a *vector* value (`insertelement`-built values are
// taken apart with `extractelement`).
[[nodiscard]] luisa::dxil::ValueId bindless_vector_lane_of(luisa::dxil::Builder &builder,
                                                 luisa::dxil::ValueId value,
                                                 const Type *type, uint32_t lane) noexcept {
    if (!value) { return {}; }
    if (type != nullptr && type->is_scalar()) { return lane == 0u ? value : luisa::dxil::ValueId{}; }
    auto index = builder.make_int_constant(32u, lane);
    return builder.create_extract_element(value, index);
}

// One lane of a DXIL aggregate result (`%dx.types.ResRet.*`,
// `%dx.types.Dimensions`): `extractvalue` by constant index.
[[nodiscard]] luisa::dxil::ValueId bindless_struct_lane_of(luisa::dxil::Builder &builder,
                                                 luisa::dxil::ValueId value,
                                                 uint32_t lane) noexcept {
    if (!value) { return {}; }
    auto index = std::array<uint32_t, 1u>{lane};
    return builder.create_extract_value(
        value, luisa::span<const uint32_t>{index.data(), index.size()});
}

}// namespace

bool DxilCodegenContext::value_is_uniform(const xir::Instruction *instruction,
                                          const xir::Value *value) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<xir::Constant>()) { return true; }
    auto *function = instruction == nullptr ? nullptr : instruction->parent_function();
    if (function == nullptr) { return false; }
    auto it = _uniformity.find(function);
    if (it == _uniformity.end()) {
        xir::UniformityAnalysis analysis;
        analysis.analyze(function);
        it = _uniformity.emplace(function, std::move(analysis)).first;
    }
    return it->second.is_uniform(value);
}

luisa::dxil::ValueId DxilCodegenContext::emit_bindless_table_word(
    const xir::Instruction *instruction,
    luisa::dxil::ValueId table_handle,
    luisa::dxil::ValueId element_index) noexcept {
    if (!table_handle || !element_index) {
        add_error_at(instruction, "the bindless slot table is not available");
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    auto zero = _builder.make_int_constant(32u, 0u);
    // The slot table is a `StructuredBuffer<uint>` (element stride 4), so a word
    // is one element and the in-element byte offset is zero.
    auto loaded = _builder.create_buffer_load(table_handle, element_index, zero, i32);
    if (!loaded) {
        add_error_at(instruction, "failed to read a word of the bindless slot table");
        return {};
    }
    auto index = std::array<uint32_t, 1u>{0u};
    return _builder.create_extract_value(
        loaded, luisa::span<const uint32_t>{index.data(), index.size()});
}

DxilCodegenContext::BindlessDescriptor
DxilCodegenContext::emit_bindless_descriptor(const xir::Instruction *instruction,
                                             const DxilResourceEntry &entry,
                                             DxilResourceKind heap_kind) noexcept {
    BindlessDescriptor result;
    if (instruction->operand_count() < 2u) {
        add_error_at(instruction, "a bindless access needs a bindless array and a slot index");
        return result;
    }
    auto *array_value = instruction->operand(0u);
    auto table_it = _argument_handles.find(entry.ast_arg_index);
    if (table_it == _argument_handles.end()) {
        add_error_at(instruction, "the bindless array argument has no slot-table handle");
        return result;
    }
    auto *slot_operand = instruction->operand(1u);
    if (_current_xir_block != nullptr) {
        for (const auto &cached : _block_bindless_descriptors) {
            if (cached.ast_arg_index == entry.ast_arg_index &&
                cached.heap_kind == heap_kind &&
                cached.slot_operand == slot_operand) {
                return cached.descriptor;
            }
        }
    }
    auto slot = normalize_index_i32(_builder, emit_value(slot_operand),
                                   slot_operand == nullptr ? nullptr : slot_operand->type());
    if (!slot) {
        add_error_at(instruction, "the bindless slot index is not available");
        return result;
    }
    result.non_uniform = !value_is_uniform(instruction, slot_operand);
    // M4a: a debug out-of-range slot is reported and the invocation aborts before the
    // descriptor is resolved. The bound is the *slot count* the runtime pushes into the
    // bindless array's `_Global` trailer word (`BindlessArray::size()`), so only an
    // unbound array can be checked - a captured binding carries no capacity.
    if (is_debug_oob_check_enabled(_option)) {
        auto bound = emit_resource_oob_bound(array_value);
        if (bound) {
            emit_oob_guard(slot, bound, kDxOobKindBindlessSlot);
        }
    }
    if (entry.bindless_typed) {
        // Typed contiguous range: word 0 holds the global-heap base index and the
        // slot is a relative offset (`_TYPED_BUFFER_INDEX`/`_TYPED_TEXTURE_INDEX`
        // for the DX ABI), so no sampler is encoded in the slot.
        luisa::dxil::ValueId base{};
        if (_current_xir_block != nullptr) {
            for (const auto &cached : _block_bindless_typed_bases) {
                if (cached.ast_arg_index == entry.ast_arg_index) {
                    base = cached.base_index;
                    break;
                }
            }
        }
        if (!base) {
            base = emit_bindless_table_word(instruction, table_it->second,
                                            _builder.make_int_constant(32u, 0u));
            if (!base) { return result; }
            if (_current_xir_block != nullptr) {
                _block_bindless_typed_bases.push_back({entry.ast_arg_index, base});
            }
        }
        result.descriptor_index = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, base, slot);
        if (!result.descriptor_index) {
            add_error_at(instruction, "failed to compute the typed bindless descriptor index");
        } else if (_current_xir_block != nullptr) {
            _block_bindless_descriptors.push_back(
                {entry.ast_arg_index, heap_kind, slot_operand, result});
        }
        (void)array_value;
        (void)heap_kind;
        return result;
    }
    // Mixed slot table: `slot * 3 + {0, 1, 2}`. The runtime allocates the three
    // words as one 12-byte `BindlessStruct` per slot.
    auto word = heap_kind == DxilResourceKind::BindlessBufferHeap ?
                    0u :
                    heap_kind == DxilResourceKind::BindlessTexture2DHeap ? 1u : 2u;
    auto element_index = _builder.create_bin_op(
        luisa::dxil::BinaryOp::Add,
        _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, slot,
                               _builder.make_int_constant(32u, 3u)),
        _builder.make_int_constant(32u, word));
    if (!element_index) {
        add_error_at(instruction, "failed to compute the bindless slot-table index");
        return result;
    }
    auto packed = emit_bindless_table_word(instruction, table_it->second, element_index);
    if (!packed) { return result; }
    if (is_texture_heap(heap_kind)) {
        result.descriptor_index = _builder.create_bin_op(
            luisa::dxil::BinaryOp::And, packed,
            _builder.make_int_constant(32u, k_bindless_texture_mask));
        result.sampler_selector = _builder.create_bin_op(
            luisa::dxil::BinaryOp::LShr, packed,
            _builder.make_int_constant(32u, 28u));
    } else {
        result.descriptor_index = packed;
    }
    if (!result.descriptor_index) {
        add_error_at(instruction, "failed to decode the bindless descriptor index");
    } else if (_current_xir_block != nullptr) {
        _block_bindless_descriptors.push_back(
            {entry.ast_arg_index, heap_kind, slot_operand, result});
    }
    return result;
}

luisa::dxil::ValueId DxilCodegenContext::emit_bindless_handle(
    const xir::Instruction *instruction,
    DxilResourceKind heap_kind,
    luisa::dxil::ValueId descriptor_index,
    bool non_uniform) noexcept {
    auto heap_it = _bindless_heap_resources.find(static_cast<uint32_t>(heap_kind));
    if (heap_it == _bindless_heap_resources.end()) {
        add_error_at(instruction, "the required global bindless heap was not declared");
        return {};
    }
    if (!descriptor_index) {
        add_error_at(instruction, "the bindless descriptor index is not available");
        return {};
    }
    if (_current_xir_block != nullptr) {
        for (const auto &cached : _block_bindless_handles) {
            if (cached.heap_kind == heap_kind &&
                cached.descriptor_index == descriptor_index &&
                cached.non_uniform == non_uniform) {
                return cached.handle;
            }
        }
    }
    auto raw = _builder.create_resource_handle(heap_it->second, descriptor_index, non_uniform);
    if (!raw) {
        add_error_at(instruction, "failed to create the bindless descriptor handle");
        return {};
    }
    luisa::dxil::ValueId handle = raw;
    if (shader_model().at_least(6u, 6u)) {
        // SM 6.6+ requires every handle to carry its physical properties.
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::SRV;
        if (heap_kind == DxilResourceKind::BindlessBufferHeap) {
            props.kind = luisa::dxil::ResourceKind::RawBuffer;
        } else {
            props.kind = heap_kind == DxilResourceKind::BindlessTexture3DHeap ?
                             luisa::dxil::ResourceKind::Texture3D :
                             luisa::dxil::ResourceKind::Texture2D;
            props.comp_type = luisa::dxil::CompType::F32;
            props.comp_count = 4u;
        }
        handle = _builder.annotate_handle(raw, props);
        if (!handle) {
            add_error_at(instruction, "failed to annotate the bindless descriptor handle");
            return {};
        }
    }
    if (_current_xir_block != nullptr) {
        _block_bindless_handles.push_back({heap_kind, descriptor_index, non_uniform, handle});
    }
    return handle;
}

luisa::dxil::ValueId DxilCodegenContext::emit_bindless_read(const xir::Instruction *instruction) noexcept {
    auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
    auto op = read->op();
    auto *resource_value = read->operand_count() > 0u ? read->operand(0u) : nullptr;
    auto it = _resource_argument_indices.find(resource_value);
    if (it == _resource_argument_indices.end()) {
        add_error_at(instruction, "the bindless read operand is not a bound bindless-array argument");
        return {};
    }
    auto *entry = _resources.find(it->second);
    if (entry == nullptr) {
        add_error_at(instruction, "the bindless read operand has no resource entry");
        return {};
    }
    switch (op) {
        case xir::ResourceReadOp::BINDLESS_BUFFER_READ: {
            if (read->operand_count() < 3u) {
                add_error_at(instruction, "a bindless buffer read needs array, slot and index");
                return {};
            }
            auto *type = read->type();
            if (type == nullptr || !is_dxil_value_type(type)) {
                add_error_at(instruction, luisa::format(
                                              "a bindless buffer read of '{}' is not representable: {}",
                                              type == nullptr ? "<null>" : type->description(),
                                              dxil_type_rejection_reason(type)));
                return {};
            }
            auto descriptor = emit_bindless_descriptor(instruction, *entry,
                                                       DxilResourceKind::BindlessBufferHeap);
            auto handle = emit_bindless_handle(instruction, DxilResourceKind::BindlessBufferHeap,
                                              descriptor.descriptor_index, descriptor.non_uniform);
            if (!handle) { return {}; }
            auto *index_operand = read->operand(2u);
            auto element_index = normalize_index_i32(
                _builder, emit_value(index_operand),
                index_operand == nullptr ? nullptr : index_operand->type());
            if (!element_index) {
                add_error_at(instruction, "the bindless buffer element index is not available");
                return {};
            }
            // The resolved descriptor is a `ByteAddressBuffer`: the element index
            // is scaled by the exact element size and the access engine works on
            // the raw byte address.
            auto byte_address = element_index;
            if (type->size() != 1u) {
                byte_address = _builder.create_bin_op(
                    luisa::dxil::BinaryOp::Mul, element_index,
                    _builder.make_int_constant(32u, static_cast<uint64_t>(type->size())));
            }
            if (!byte_address) {
                add_error_at(instruction, "failed to compute the bindless buffer byte address");
                return {};
            }
            auto alignment = std::clamp<uint32_t>(
                static_cast<uint32_t>(std::gcd(type->size(), size_t{16u})),
                1u, 16u);
            DxilAddress address{
                .kind = DxilAddress::Kind::RawBuffer,
                .handle = handle,
                .base = byte_address,
                .stride = 0u,
                .constant_bytes = 0u,
                .alignment = alignment,
                .object_words = 0u,
                .layout = DxilLayoutKind::Physical};
            auto value = emit_load_value(address, type, 0u);
            if (!value) {
                add_error_at(instruction, luisa::format(
                                              "failed to read '{}' from a bindless buffer",
                                              type->description()));
            }
            return value;
        }
        case xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ: {
            if (read->operand_count() < 3u) {
                add_error_at(instruction, "a bindless byte-buffer read needs array, slot and offset");
                return {};
            }
            auto *type = read->type();
            if (type == nullptr || !is_dxil_value_type(type)) {
                add_error_at(instruction, luisa::format(
                                              "a bindless byte-buffer read of '{}' is not representable: {}",
                                              type == nullptr ? "<null>" : type->description(),
                                              dxil_type_rejection_reason(type)));
                return {};
            }
            auto descriptor = emit_bindless_descriptor(instruction, *entry,
                                                       DxilResourceKind::BindlessBufferHeap);
            auto handle = emit_bindless_handle(instruction, DxilResourceKind::BindlessBufferHeap,
                                              descriptor.descriptor_index, descriptor.non_uniform);
            if (!handle) { return {}; }
            auto *offset_operand = read->operand(2u);
            auto byte_offset = normalize_index_i32(
                _builder, emit_value(offset_operand),
                offset_operand == nullptr ? nullptr : offset_operand->type());
            if (!byte_offset) {
                add_error_at(instruction, "the bindless byte-buffer offset is not available");
                return {};
            }
            auto alignment = static_cast<uint32_t>(std::clamp<size_t>(
                xir::integer_value_guaranteed_alignment(offset_operand, 16u),
                1u, 16u));
            DxilAddress address{
                .kind = DxilAddress::Kind::RawBuffer,
                .handle = handle,
                .base = byte_offset,
                .stride = 0u,
                .constant_bytes = 0u,
                .alignment = alignment,
                .object_words = 0u,
                .layout = DxilLayoutKind::Physical};
            auto value = emit_load_value(address, type, 0u);
            if (!value) {
                add_error_at(instruction, luisa::format(
                                              "failed to read '{}' from a bindless byte buffer",
                                              type->description()));
            }
            return value;
        }
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ:
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ:
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL: {
            auto is_2d = op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ ||
                         op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL;
            auto has_level = op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL ||
                             op == xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL;
            if (read->operand_count() < (has_level ? 4u : 3u)) {
                add_error_at(instruction, "a bindless texture read is missing an operand");
                return {};
            }
            auto heap_kind = is_2d ? DxilResourceKind::BindlessTexture2DHeap :
                                     DxilResourceKind::BindlessTexture3DHeap;
            auto descriptor = emit_bindless_descriptor(instruction, *entry, heap_kind);
            auto handle = emit_bindless_handle(instruction, heap_kind,
                                              descriptor.descriptor_index, descriptor.non_uniform);
            if (!handle) { return {}; }
            auto *coord_operand = read->operand(2u);
            auto coord = emit_value(coord_operand);
            auto *coord_type = coord_operand == nullptr ? nullptr : coord_operand->type();
            if (!coord) {
                add_error_at(instruction, "the bindless texture coordinate is not available");
                return {};
            }
            auto i32 = _builder.make_int_type(32u);
            std::array<luisa::dxil::ValueId, 3u> coordinates{};
            auto dimensions = is_2d ? 2u : 3u;
            for (auto i = 0u; i < dimensions; ++i) {
                auto lane = bindless_vector_lane_of(_builder, coord, coord_type, i);
                if (!lane) {
                    add_error_at(instruction, "failed to select a coordinate lane");
                    return {};
                }
                coordinates[i] = _builder.create_cast(luisa::dxil::CastOp::Trunc, lane, i32);
            }
            auto mip = _builder.make_int_constant(32u, 0u);
            if (has_level) {
                auto *level_operand = read->operand(3u);
                auto level = normalize_index_i32(
                    _builder, emit_value(level_operand),
                    level_operand == nullptr ? nullptr : level_operand->type());
                if (!level) {
                    add_error_at(instruction, "the bindless texture mip level is not available");
                    return {};
                }
                mip = level;
            }
            std::array<luisa::dxil::ValueId, 3u> offsets{};
            auto loaded = _builder.create_texture_load(
                handle, mip, coordinates, offsets, _builder.make_float_type(32u));
            if (!loaded) {
                add_error_at(instruction, "failed to read the bindless texture");
                return {};
            }
            auto *result_type = read->type();
            if (result_type == nullptr || !result_type->is_vector() ||
                result_type->dimension() != 4u) {
                add_error_at(instruction, "a bindless texture read result must be float4");
                return {};
            }
            luisa::vector<luisa::dxil::ValueId> lanes;
            lanes.reserve(4u);
            for (auto i = 0u; i < 4u; ++i) {
                auto lane = bindless_struct_lane_of(_builder, loaded, i);
                if (!lane) {
                    add_error_at(instruction, "failed to extract a bindless texture lane");
                    return {};
                }
                lanes.emplace_back(lane);
            }
            return assemble_lanes(_types.register_type(result_type),
                                  luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
        }
        default:
            add_error_at(instruction, luisa::format(
                                          "bindless read '{}' is not implemented by the native "
                                          "XIR-to-DXIL profile",
                                          xir::to_string(op)));
            return {};
    }
}

luisa::dxil::ValueId DxilCodegenContext::emit_bindless_query(const xir::Instruction *instruction) noexcept {
    auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
    auto op = query->op();
    if (op >= xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE &&
        op <= xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER) {
        auto shape = texture_sample_shape(op);
        if (!shape.valid) {
            add_error_at(instruction, luisa::format("unknown sampling operation '{}'",
                                                    xir::to_string(op)));
            return {};
        }
        if (query->operand_count() < 3u) {
            add_error_at(instruction, "a bindless sampling operation is missing an operand");
            return {};
        }
        auto *resource_value = query->operand(0u);
        auto it = _resource_argument_indices.find(resource_value);
        if (it == _resource_argument_indices.end()) {
            add_error_at(instruction, "the sampling operand is not a bound bindless-array argument");
            return {};
        }
        auto *entry = _resources.find(it->second);
        if (entry == nullptr) {
            add_error_at(instruction, "the sampling operand has no resource entry");
            return {};
        }
        auto heap_kind = shape.is_2d ? DxilResourceKind::BindlessTexture2DHeap :
                                       DxilResourceKind::BindlessTexture3DHeap;
        auto descriptor = emit_bindless_descriptor(instruction, *entry, heap_kind);
        auto texture = emit_bindless_handle(instruction, heap_kind,
                                           descriptor.descriptor_index, descriptor.non_uniform);
        if (!texture) { return {}; }
        luisa::dxil::ValueId sampler;
        if (shape.explicit_sampler) {
            // The two trailing operands are the configured `(filter, address)`
            // selectors; they override the slot-authored selector exactly as in
            // HLSL.
            auto count = query->operand_count();
            sampler = emit_configured_sampler_handle(
                instruction, query->operand(count - 2u), query->operand(count - 1u));
        } else {
            if (!descriptor.sampler_selector) {
                add_error_at(instruction,
                             "the bindless slot does not encode a sampler selector");
                return {};
            }
            sampler = emit_packed_sampler_handle(instruction, query->operand(1u),
                                                 descriptor.sampler_selector);
        }
        if (!sampler) { return {}; }
        return emit_texture_sample(instruction, shape, texture, sampler, 2u);
    }

    auto *resource_value = query->operand_count() > 0u ? query->operand(0u) : nullptr;
    auto it = _resource_argument_indices.find(resource_value);
    if (it == _resource_argument_indices.end()) {
        add_error_at(instruction, "the bindless query operand is not a bound bindless-array argument");
        return {};
    }
    auto *entry = _resources.find(it->second);
    if (entry == nullptr) {
        add_error_at(instruction, "the bindless query operand has no resource entry");
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    switch (op) {
        case xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE:
        case xir::ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE: {
            if (op == xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE &&
                query->operand_count() < 3u) {
                add_error_at(instruction, "a bindless buffer size query needs the element stride");
                return {};
            }
            auto descriptor = emit_bindless_descriptor(instruction, *entry,
                                                       DxilResourceKind::BindlessBufferHeap);
            auto handle = emit_bindless_handle(instruction, DxilResourceKind::BindlessBufferHeap,
                                              descriptor.descriptor_index, descriptor.non_uniform);
            if (!handle) { return {}; }
            // A raw buffer is byte-addressed in DXIL (the resource element stride is
            // one byte), so the first dimension is the binding's byte size.
            luisa::dxil::ValueId args[] = {handle, _builder.make_undef(i32)};
            auto dimensions = _builder.create_dxil_op(
                luisa::dxil::DxilOpCode::GetDimensions, luisa::dxil::TypeId{},
                luisa::span<const luisa::dxil::ValueId>{args, 2u}, "dx.op.getDimensions");
            if (!dimensions) {
                add_error_at(instruction, "failed to query the bindless buffer dimensions");
                return {};
            }
            auto byte_size = bindless_struct_lane_of(_builder, dimensions, 0u);
            if (!byte_size) {
                add_error_at(instruction, "failed to extract the bindless buffer size");
                return {};
            }
            auto size = byte_size;
            if (op == xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE) {
                auto *stride_operand = query->operand(2u);
                auto stride = normalize_index_i32(
                    _builder, emit_value(stride_operand),
                    stride_operand == nullptr ? nullptr : stride_operand->type());
                if (!stride) {
                    add_error_at(instruction, "the bindless buffer element stride is not available");
                    return {};
                }
                size = _builder.create_bin_op(luisa::dxil::BinaryOp::UDiv, byte_size, stride);
                if (!size) {
                    add_error_at(instruction, "failed to convert the bindless buffer size");
                    return {};
                }
            }
            auto *result_type = query->type();
            if (result_type != nullptr && dxil_scalar_bit_width(result_type) == 64u) {
                auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, size,
                                                    _types.register_type(result_type));
                if (!widened) {
                    add_error_at(instruction, "failed to widen the bindless buffer size to 64 bits");
                    return {};
                }
                return widened;
            }
            return size;
        }
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL: {
            auto is_2d = op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL;
            auto has_level = op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL ||
                             op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL;
            if (has_level && query->operand_count() < 3u) {
                add_error_at(instruction, "a bindless texture size query needs a mip level");
                return {};
            }
            auto heap_kind = is_2d ? DxilResourceKind::BindlessTexture2DHeap :
                                     DxilResourceKind::BindlessTexture3DHeap;
            auto descriptor = emit_bindless_descriptor(instruction, *entry, heap_kind);
            auto handle = emit_bindless_handle(instruction, heap_kind,
                                              descriptor.descriptor_index, descriptor.non_uniform);
            if (!handle) { return {}; }
            auto level = _builder.make_int_constant(32u, 0u);
            if (has_level) {
                auto *level_operand = query->operand(2u);
                auto value = normalize_index_i32(
                    _builder, emit_value(level_operand),
                    level_operand == nullptr ? nullptr : level_operand->type());
                if (!value) {
                    add_error_at(instruction, "the bindless texture mip level is not available");
                    return {};
                }
                level = value;
            }
            luisa::dxil::ValueId args[] = {handle, level};
            auto dimensions = _builder.create_dxil_op(
                luisa::dxil::DxilOpCode::GetDimensions, luisa::dxil::TypeId{},
                luisa::span<const luisa::dxil::ValueId>{args, 2u}, "dx.op.getDimensions");
            if (!dimensions) {
                add_error_at(instruction, "failed to query the bindless texture dimensions");
                return {};
            }
            auto *result_type = query->type();
            if (result_type == nullptr || !result_type->is_vector() ||
                result_type->element() == nullptr || !result_type->element()->is_uint32()) {
                add_error_at(instruction, "a bindless texture size result must be a uint vector");
                return {};
            }
            luisa::vector<luisa::dxil::ValueId> lanes;
            lanes.reserve(result_type->dimension());
            for (auto i = 0u; i < result_type->dimension(); ++i) {
                auto lane = bindless_struct_lane_of(_builder, dimensions, i);
                if (!lane) {
                    add_error_at(instruction, "failed to extract a bindless dimension lane");
                    return {};
                }
                lanes.emplace_back(lane);
            }
            return assemble_lanes(_types.register_type(result_type),
                                  luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
        }
        default:
            add_error_at(instruction, luisa::format(
                                          "bindless query '{}' is not implemented by the native "
                                          "XIR-to-DXIL profile",
                                          xir::to_string(op)));
            return {};
    }
}

}// namespace lc::dxil