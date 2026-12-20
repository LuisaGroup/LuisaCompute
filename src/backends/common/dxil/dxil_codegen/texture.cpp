// Direct texture arguments (M3a): `Texture2D<T>`/`Texture3D<T>` reads, writes,
// size queries and sampling (plans 03 §2 and 04 §6.1/§6.2).
//
// A direct texture argument owns exactly one DX property: an `SRVTextureHeap`
// entry at the next `t` register when the kernel only reads/samples it, or a
// `UAVTextureHeap` entry at the next `u register` when it writes it (`t`/`u`,
// `space 0`, `array_size = 1`, exactly what `RootSigLayout` expects for a
// `Type::Tag::TEXTURE` argument). Sampling needs an SRV, so a texture that is
// both sampled and written is rejected by `resource_plan.cpp` before emission.
//
// Sampling uses the immutable 16-entry sampler heap, address-major and
// filter-minor: `index = address * 4 + filter` (`GlobalSamplers.cpp`). Compute
// shaders cannot use implicit derivatives, so `TEXTURE*_SAMPLE` maps to
// `SampleLevel` with `lod = 0`, which is the explicit-level policy of the
// existing backend.
#include "emit.h"

#include <array>
#include <cmath>
#include <luisa/core/stl/format.h>
#include <luisa/xir/instructions/resource.h>

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

// The `i32` lane of an integer/floating vector component, preserving its exact
// bit pattern (texture coordinates are unsigned in XIR and `i32` in DXIL).
[[nodiscard]] luisa::dxil::ValueId as_i32(luisa::dxil::Builder &builder,
                                          luisa::dxil::ValueId value,
                                          const Type *type) noexcept {
    if (!value || type == nullptr) { return value; }
    auto i32 = builder.make_int_type(32u);
    if (dxil_scalar_bit_width(type) != 32u) {
        return builder.create_cast(luisa::dxil::CastOp::Trunc, value, i32);
    }
    return value;
}

// One `i32`/`f32` lane of a *vector* value (`insertelement`-built values are
// taken apart with `extractelement`).
[[nodiscard]] luisa::dxil::ValueId texture_vector_lane_of(luisa::dxil::Builder &builder,
                                                 luisa::dxil::ValueId value,
                                                 const Type *type, uint32_t lane) noexcept {
    if (!value) { return {}; }
    if (type != nullptr && type->is_scalar()) { return lane == 0u ? value : luisa::dxil::ValueId{}; }
    auto index = builder.make_int_constant(32u, lane);
    return builder.create_extract_element(value, index);
}

// One lane of a DXIL aggregate result (`%dx.types.ResRet.*`,
// `%dx.types.Dimensions`): `extractvalue` by constant index.
[[nodiscard]] luisa::dxil::ValueId texture_struct_lane_of(luisa::dxil::Builder &builder,
                                                 luisa::dxil::ValueId value,
                                                 uint32_t lane) noexcept {
    if (!value) { return {}; }
    auto index = std::array<uint32_t, 1u>{lane};
    return builder.create_extract_value(
        value, luisa::span<const uint32_t>{index.data(), index.size()});
}

}// namespace

DxilCodegenContext::TextureSampleShape
DxilCodegenContext::texture_sample_shape(xir::ResourceQueryOp op) noexcept {
    switch (op) {
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE:
            return {.valid = true, .bindless = false, .is_2d = true,
                    .explicit_lod = false, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL:
            return {.valid = true, .bindless = false, .is_2d = true,
                    .explicit_lod = true, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD:
            return {.valid = true, .bindless = false, .is_2d = true,
                    .explicit_lod = false, .gradients = true, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
            return {.valid = true, .bindless = false, .is_2d = true,
                    .explicit_lod = false, .gradients = true, .lod_clamp = true,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE:
            return {.valid = true, .bindless = false, .is_2d = false,
                    .explicit_lod = false, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL:
            return {.valid = true, .bindless = false, .is_2d = false,
                    .explicit_lod = true, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD:
            return {.valid = true, .bindless = false, .is_2d = false,
                    .explicit_lod = false, .gradients = true, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
            return {.valid = true, .bindless = false, .is_2d = false,
                    .explicit_lod = false, .gradients = true, .lod_clamp = true,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = false, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = true, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = false, .gradients = true, .lod_clamp = false,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = false, .gradients = true, .lod_clamp = true,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = false, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = true, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = false, .gradients = true, .lod_clamp = false,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = false, .gradients = true, .lod_clamp = true,
                    .explicit_sampler = false};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = false, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = true, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = false, .gradients = true, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = true,
                    .explicit_lod = false, .gradients = true, .lod_clamp = true,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = false, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = true, .gradients = false, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = false, .gradients = true, .lod_clamp = false,
                    .explicit_sampler = true};
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            return {.valid = true, .bindless = true, .is_2d = false,
                    .explicit_lod = false, .gradients = true, .lod_clamp = true,
                    .explicit_sampler = true};
        default: break;
    }
    return {};
}

luisa::dxil::ValueId DxilCodegenContext::emit_configured_sampler_handle(
    const xir::Instruction *instruction,
    const xir::Value *filter,
    const xir::Value *address) noexcept {
    if (!_has_sampler_heap || !_sampler_heap_resource) {
        add_error_at(instruction, "the sampler heap was not declared for this shader");
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    auto clamp_selector = [this, i32](luisa::dxil::ValueId value) noexcept {
        // Saturated to [0, 3] so an invalid runtime enum value cannot index
        // outside the fixed 4x4 table while every valid value is unchanged.
        auto three = _builder.make_int_constant(32u, 3u);
        auto high = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGT, value, three);
        auto clamped = _builder.create_select(high, three, value);
        return clamped;
    };
    auto filter_value = as_i32(_builder, emit_value(filter),
                              filter == nullptr ? nullptr : filter->type());
    auto address_value = as_i32(_builder, emit_value(address),
                               address == nullptr ? nullptr : address->type());
    if (!filter_value || !address_value) {
        add_error_at(instruction, "the sampling selectors are not available");
        return {};
    }
    filter_value = clamp_selector(filter_value);
    address_value = clamp_selector(address_value);
    auto index = _builder.create_bin_op(
        luisa::dxil::BinaryOp::Add,
        _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, address_value,
                               _builder.make_int_constant(32u, 4u)),
        filter_value);
    if (!index) {
        add_error_at(instruction, "failed to compute the sampler index");
        return {};
    }
    auto non_uniform = !value_is_uniform(instruction, filter) ||
                       !value_is_uniform(instruction, address);
    auto raw = _builder.create_resource_handle(_sampler_heap_resource, index, non_uniform);
    if (!raw) {
        add_error_at(instruction, "failed to create the sampler handle");
        return {};
    }
    if (shader_model().at_least(6u, 6u)) {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::Sampler;
        props.kind = luisa::dxil::ResourceKind::Sampler;
        props.sampler_kind = luisa::dxil::SamplerKind::Default;
        auto annotated = _builder.annotate_handle(raw, props);
        if (!annotated) {
            add_error_at(instruction, "failed to annotate the sampler handle");
            return {};
        }
        return annotated;
    }
    return raw;
}

luisa::dxil::ValueId DxilCodegenContext::emit_packed_sampler_handle(
    const xir::Instruction *instruction,
    const xir::Value *slot,
    luisa::dxil::ValueId selector) noexcept {
    if (!_has_sampler_heap || !_sampler_heap_resource) {
        add_error_at(instruction, "the sampler heap was not declared for this shader");
        return {};
    }
    // The high four bits of the packed bindless texture word hold the
    // slot-authored sampler selector (`BindlessStruct::write_samp2d`); the packed
    // word is already masked by `0x0fffffff`, so the shift is exact.
    if (!selector) {
        add_error_at(instruction, "the bindless sampler selector is not available");
        return {};
    }
    auto non_uniform = !value_is_uniform(instruction, slot);
    auto raw = _builder.create_resource_handle(_sampler_heap_resource, selector, non_uniform);
    if (!raw) {
        add_error_at(instruction, "failed to create the slot-authored sampler handle");
        return {};
    }
    if (shader_model().at_least(6u, 6u)) {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::Sampler;
        props.kind = luisa::dxil::ResourceKind::Sampler;
        props.sampler_kind = luisa::dxil::SamplerKind::Default;
        auto annotated = _builder.annotate_handle(raw, props);
        if (!annotated) {
            add_error_at(instruction, "failed to annotate the slot-authored sampler handle");
            return {};
        }
        return annotated;
    }
    return raw;
}

luisa::dxil::ValueId DxilCodegenContext::emit_texture_sample(
    const xir::Instruction *instruction,
    const TextureSampleShape &shape,
    luisa::dxil::ValueId texture_handle,
 luisa::dxil::ValueId sampler_handle,
 uint32_t base,
 const DxilResourceEntry *resource) noexcept {

    if (!texture_handle || !sampler_handle) {
        add_error_at(instruction, "the texture or sampler handle is not available");
        return {};
    }
    auto f32 = _builder.make_float_type(32u);
    auto i32 = _builder.make_int_type(32u);
    auto undef_f32 = _builder.make_undef(f32);
    auto undef_i32 = _builder.make_undef(i32);
    // Coordinates: the XIR float2/float3 lanes, padded with `undef` to the four
    // coordinate slots `dx.op.sample*` always carries.
    std::array<luisa::dxil::ValueId, 4u> coord{undef_f32, undef_f32, undef_f32, undef_f32};
    auto *uv = instruction->operand(base);
    auto uv_value = emit_value(uv);
    auto *uv_type = uv == nullptr ? nullptr : uv->type();
    if (!uv_value) {
        add_error_at(instruction, "the sampling coordinate is not available");
        return {};
    }
    auto dimensions = shape.is_2d ? 2u : 3u;
    for (auto i = 0u; i < dimensions; ++i) {
        coord[i] = texture_vector_lane_of(_builder, uv_value, uv_type, i);
        if (!coord[i]) {
            add_error_at(instruction, "failed to select a sampling coordinate lane");
            return {};
        }
    }
    // Gradients.
    std::array<luisa::dxil::ValueId, 3u> ddx{undef_f32, undef_f32, undef_f32};
    std::array<luisa::dxil::ValueId, 3u> ddy{undef_f32, undef_f32, undef_f32};
    auto lod = _builder.make_float_constant(0.0f);
    auto clamp = undef_f32;
    auto cursor = base + 1u;
    if (shape.gradients) {
        luisa::dxil::ValueId gradient_scale;
        if (resource != nullptr) {
            luisa::dxil::ValueId base_float;
            if (resource->texture_fixed_base_level.has_value()) {
                gradient_scale = _builder.make_float_constant(
                    std::exp2(static_cast<float>(
                        resource->texture_fixed_base_level.value())));
            } else {
                if (!_has_global_resource || !_global_handle ||
                    resource->trailer_byte_offset == ~size_t{0u}) {
                    add_error_at(
                        instruction,
                        "direct gradient sampling needs the texture base-mip word in _Global");
                    return {};
                }
                auto base_word = emit_load_word(
                    argument_block_address(),
                    static_cast<uint32_t>(resource->trailer_byte_offset));
                base_float = _builder.create_cast(
                    luisa::dxil::CastOp::UIToFP, base_word, f32);
                std::array<luisa::dxil::ValueId, 1u> exp_operands{base_float};
                gradient_scale = _builder.create_dxil_op(
                    luisa::dxil::DxilOpCode::Exp, f32,
                    luisa::span<const luisa::dxil::ValueId>{
                        exp_operands.data(), exp_operands.size()},
                    "dx.op.exp");
            }
            if (!gradient_scale) {
                add_error_at(instruction,
                             "failed to compute 2^base for texture gradients");
                return {};
            }
        }
        for (auto i = 0u; i < 2u; ++i) {
            auto *operand = instruction->operand(cursor + i);
            auto value = emit_value(operand);
            auto *type = operand == nullptr ? nullptr : operand->type();
            if (!value) {
                add_error_at(instruction, "the sampling gradient is not available");
                return {};
            }
            for (auto lane = 0u; lane < dimensions; ++lane) {
                auto component = texture_vector_lane_of(_builder, value, type, lane);
                if (!component) {
                    add_error_at(instruction, "failed to select a gradient lane");
                    return {};
                }
                if (gradient_scale) {
                    component = _builder.create_bin_op(
                        luisa::dxil::BinaryOp::FMul,
                        component, gradient_scale);
                }
                (i == 0u ? ddx : ddy)[lane] = component;
            }
        }
        cursor += 2u;
        if (shape.lod_clamp) {
            auto *operand = instruction->operand(cursor);
            auto value = emit_value(operand);
            if (!value) {
                add_error_at(instruction, "the sampling LOD clamp is not available");
                return {};
            }
            clamp = value;
            cursor += 1u;
        }
    } else if (shape.explicit_lod) {
        auto *operand = instruction->operand(cursor);
        auto value = emit_value(operand);
        if (!value) {
            add_error_at(instruction, "the sampling LOD is not available");
            return {};
        }
        lod = value;
    }
    // `dx.op.sampleLevel` and `dx.op.sampleGrad` operand order (DXC
    // DxilInstructions.h): handle, sampler, coord0..3, offset0..2, then the
    // LOD (sampleLevel) or ddx0..2, ddy0..2, clamp (sampleGrad).
    luisa::vector<luisa::dxil::ValueId> operands;
    operands.reserve(17u);
    operands.emplace_back(texture_handle);
    operands.emplace_back(sampler_handle);
    for (auto &&value : coord) { operands.emplace_back(value); }
    for (auto i = 0u; i < 3u; ++i) { operands.emplace_back(undef_i32); }
    // Only pixel stages have implicit screen-space gradients. Keep the
    // existing explicit level-zero contract in other stages.
    auto implicit_lod = !shape.gradients && !shape.explicit_lod && _shader_model.kind == luisa::dxil::ShaderKind::Pixel;
    auto op = shape.gradients ? luisa::dxil::DxilOpCode::SampleGrad :
              implicit_lod    ? luisa::dxil::DxilOpCode::Sample :
                                luisa::dxil::DxilOpCode::SampleLevel;
    if (shape.gradients) {
        for (auto &&value : ddx) { operands.emplace_back(value); }
        for (auto &&value : ddy) { operands.emplace_back(value); }
        operands.emplace_back(clamp);
    } else {
        operands.emplace_back(implicit_lod ? clamp : lod);
    }
    auto sampled = _builder.create_dxil_op(
        op, f32, luisa::span<const luisa::dxil::ValueId>{operands.data(), operands.size()},
        shape.gradients ? "dx.op.sampleGrad" : implicit_lod ? "dx.op.sample" : "dx.op.sampleLevel");
    if (!sampled) {
        add_error_at(instruction, "failed to sample the texture");
        return {};
    }
    // The result is `%dx.types.ResRet.f32`; a sampling instruction always yields a
    // four-lane float vector.
    auto *result_type = instruction->type();
    if (result_type == nullptr || !result_type->is_vector() ||
        result_type->dimension() != 4u || !result_type->element()->is_float32()) {
        add_error_at(instruction, luisa::format(
                                      "a texture sampling result must be float4, not '{}'",
                                      result_type == nullptr ? "<null>" :
                                                               result_type->description()));
        return {};
    }
    luisa::vector<luisa::dxil::ValueId> lanes;
    lanes.reserve(4u);
    for (auto i = 0u; i < 4u; ++i) {
        auto lane = texture_struct_lane_of(_builder, sampled, i);
        if (!lane) {
            add_error_at(instruction, "failed to extract a sampled lane");
            return {};
        }
        lanes.emplace_back(lane);
    }
    return assemble_lanes(_types.register_type(result_type),
                          luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
}

luisa::dxil::ValueId DxilCodegenContext::emit_texture_read(const xir::Instruction *instruction) noexcept {
    auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
    auto op = read->op();
    auto is_2d = op == xir::ResourceReadOp::TEXTURE2D_READ;
    if (read->operand_count() < 2u) {
        add_error_at(instruction, "a texture read needs a texture and a coordinate");
        return {};
    }
    auto *resource_value = read->operand(0u);
    auto it = _resource_argument_indices.find(resource_value);
    if (it == _resource_argument_indices.end()) {
        add_error_at(instruction, "the texture read operand is not a bound kernel argument");
        return {};
    }
    auto uav = _raster ? _resources.find(it->second, DxilResourceKind::TextureUAV) : nullptr;
    auto &handles = uav ? _texture_uav_handles : _texture_handles;
    auto handle_it = handles.find(it->second);
    if (handle_it == handles.end()) {
        add_error_at(instruction, "the texture read operand has no DXIL handle");
        return {};
    }
    auto *entry = uav ? uav : _resources.find(it->second);
    if (entry == nullptr) {
        add_error_at(instruction, "the texture read operand has no resource entry");
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    // Coordinates are unsigned in XIR and signed i32 lanes in DXIL; the bit
    // pattern is preserved exactly.
    auto *coord_operand = read->operand(1u);
    auto coord = emit_value(coord_operand);
    auto *coord_type = coord_operand == nullptr ? nullptr : coord_operand->type();
    if (!coord) {
        add_error_at(instruction, "the texture coordinate is not available");
        return {};
    }
    std::array<luisa::dxil::ValueId, 3u> coordinates{};
    auto dimensions = is_2d ? 2u : 3u;
    for (auto i = 0u; i < dimensions; ++i) {
        auto lane = texture_vector_lane_of(_builder, coord, coord_type, i);
        if (!lane) {
            add_error_at(instruction, "failed to select a texture coordinate lane");
            return {};
        }
        coordinates[i] = as_i32(_builder, lane,
                                coord_type == nullptr || coord_type->is_scalar() ?
                                    coord_type :
                                    coord_type->element());
    }
    // A UAV texture has no mip chain: the mip level operand must be `undef`
    // (DXIL validator rule InstrMipOnUAVLoad). An SRV texture load always names a
    // level, and mip 0 is the exact image the DSL addresses.
    auto mip = entry->kind == DxilResourceKind::TextureUAV ?
                   _builder.make_undef(i32) :
                   _builder.make_int_constant(32u, 0u);
    std::array<luisa::dxil::ValueId, 3u> offsets{};
    auto channel = entry->channel == DxilChannelType::Int32 ?
                       _builder.make_int_type(32u) :
                   entry->channel == DxilChannelType::Uint32 ?
                       _builder.make_int_type(32u) :
                       _builder.make_float_type(32u);
    auto loaded = _builder.create_texture_load(handle_it->second, mip, coordinates, offsets, channel);
    if (!loaded) {
        add_error_at(instruction, "failed to read the texture");
        return {};
    }
    auto *result_type = read->type();
    if (result_type == nullptr || !result_type->is_vector() || result_type->dimension() != 4u) {
        add_error_at(instruction, luisa::format(
                                      "a texture read result must be a four-lane vector, "
                                      "not '{}'",
                                      result_type == nullptr ? "<null>" :
                                                               result_type->description()));
        return {};
    }
    luisa::vector<luisa::dxil::ValueId> lanes;
    lanes.reserve(4u);
    for (auto i = 0u; i < 4u; ++i) {
        auto lane = texture_struct_lane_of(_builder, loaded, i);
        if (!lane) {
            add_error_at(instruction, "failed to extract a texture read lane");
            return {};
        }
        lanes.emplace_back(lane);
    }
    return assemble_lanes(_types.register_type(result_type),
                          luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
}

void DxilCodegenContext::emit_texture_write(const xir::Instruction *instruction) noexcept {
    auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
    auto op = write->op();
    auto is_2d = op == xir::ResourceWriteOp::TEXTURE2D_WRITE;
    if (write->operand_count() < 3u) {
        add_error_at(instruction, "a texture write needs a texture, a coordinate and a value");
        return;
    }
    auto *resource_value = write->operand(0u);
    auto it = _resource_argument_indices.find(resource_value);
    if (it == _resource_argument_indices.end()) {
        add_error_at(instruction, "the texture write operand is not a bound kernel argument");
        return;
    }
    auto handle_it = _texture_uav_handles.find(it->second);
    if (handle_it == _texture_uav_handles.end()) {
        add_error_at(instruction, "the texture write operand has no DXIL handle");
        return;
    }
    auto *entry = _resources.find(it->second, DxilResourceKind::TextureUAV);
    if (entry == nullptr || entry->kind != DxilResourceKind::TextureUAV) {
        add_error_at(instruction, "the texture write operand is not bound as a UAV");
        return;
    }
    auto *coord_operand = write->operand(1u);
    auto coord = emit_value(coord_operand);
    auto *coord_type = coord_operand == nullptr ? nullptr : coord_operand->type();
    if (!coord) {
        add_error_at(instruction, "the texture write coordinate is not available");
        return;
    }
    std::array<luisa::dxil::ValueId, 3u> coordinates{};
    auto dimensions = is_2d ? 2u : 3u;
    for (auto i = 0u; i < dimensions; ++i) {
        auto lane = texture_vector_lane_of(_builder, coord, coord_type, i);
        if (!lane) {
            add_error_at(instruction, "failed to select a texture write coordinate lane");
            return;
        }
        coordinates[i] = as_i32(_builder, lane,
                                coord_type == nullptr || coord_type->is_scalar() ?
                                    coord_type :
                                    coord_type->element());
    }
    auto *value_operand = write->operand(2u);
    auto value = emit_value(value_operand);
    auto *value_type = value_operand == nullptr ? nullptr : value_operand->type();
    if (!value || value_type == nullptr || !value_type->is_vector() ||
        value_type->dimension() != 4u) {
        add_error_at(instruction, "a texture write value must be a four-lane vector");
        return;
    }
    std::array<luisa::dxil::ValueId, 4u> values{};
    for (auto i = 0u; i < 4u; ++i) {
        values[i] = texture_vector_lane_of(_builder, value, value_type, i);
        if (!values[i]) {
            add_error_at(instruction, "failed to select a texture write value lane");
            return;
        }
    }
    auto channel = entry->channel == DxilChannelType::Float32 ?
                       _builder.make_float_type(32u) :
                       _builder.make_int_type(32u);
    // `dx.op.textureStore` writes exactly the four verifier-required values with
    // an explicit write mask; a short payload is a dialect error, never padded.
    _builder.create_texture_store(handle_it->second, coordinates, values, 0x0fu, channel);
}

luisa::dxil::ValueId DxilCodegenContext::emit_texture_query(const xir::Instruction *instruction) noexcept {
    auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
    auto op = query->op();
    auto is_2d = op == xir::ResourceQueryOp::TEXTURE2D_SIZE;
    auto shape = texture_sample_shape(op);
    if (shape.valid) {
        // Sampling: the texture handle is the argument, the sampler comes from the
        // two trailing `(filter, address)` selectors.
        if (query->operand_count() < 2u) {
            add_error_at(instruction, "a texture sampling operation needs a texture");
            return {};
        }
        auto *resource_value = query->operand(0u);
        auto it = _resource_argument_indices.find(resource_value);
        if (it == _resource_argument_indices.end()) {
            add_error_at(instruction, "the sampling operand is not a bound texture argument");
            return {};
        }
        auto handle_it = _texture_handles.find(it->second);
        if (handle_it == _texture_handles.end()) {
            add_error_at(instruction, _texture_uav_handles.contains(it->second) ?
                                          "a texture cannot be both sampled and written through a UAV" :
                                          "the sampling operand has no DXIL handle");
            return {};
        }
        auto *entry = _resources.find(it->second);
        if (entry == nullptr || entry->kind != DxilResourceKind::TextureSRV) {
            add_error_at(instruction,
                         "a sampled texture operand is not bound as an SRV");
            return {};
        }
        auto count = query->operand_count();
        auto sampler = emit_configured_sampler_handle(
            instruction, query->operand(count - 2u), query->operand(count - 1u));
        if (!sampler) { return {}; }
        return emit_texture_sample(instruction, shape, handle_it->second,
                                   sampler, 1u, entry);
    }
    if (query->operand_count() < 1u) {
        add_error_at(instruction, "a texture size query needs a texture operand");
        return {};
    }
    auto *resource_value = query->operand(0u);
    auto it = _resource_argument_indices.find(resource_value);
    if (it == _resource_argument_indices.end()) {
        add_error_at(instruction, "the texture size query operand is not a bound kernel argument");
        return {};
    }
    auto uav = _raster ? _resources.find(it->second, DxilResourceKind::TextureUAV) : nullptr;
    auto &handles = uav ? _texture_uav_handles : _texture_handles;
    auto handle_it = handles.find(it->second);
    if (handle_it == handles.end()) {
        add_error_at(instruction, "the texture size query operand has no DXIL handle");
        return {};
    }
    auto *entry = uav ? uav : _resources.find(it->second);
    if (entry == nullptr) {
        add_error_at(instruction, "the texture size query operand has no resource entry");
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    auto mip = entry->kind == DxilResourceKind::TextureUAV ?
                   _builder.make_undef(i32) :
                   _builder.make_int_constant(32u, 0u);
    luisa::dxil::ValueId args[] = {handle_it->second, mip};
    auto dimensions = _builder.create_dxil_op(
        luisa::dxil::DxilOpCode::GetDimensions, luisa::dxil::TypeId{},
        luisa::span<const luisa::dxil::ValueId>{args, 2u}, "dx.op.getDimensions");
    if (!dimensions) {
        add_error_at(instruction, "failed to query the texture dimensions");
        return {};
    }
    // `%dx.types.Dimensions` holds `(width, height, depth)`. Only those lanes are
    // extracted: the DXIL validator rejects an undefined result component, and a
    // 2D texture has no depth lane at all.
    auto *result_type = query->type();
    if (result_type == nullptr || !result_type->is_vector() ||
        result_type->element() == nullptr || !result_type->element()->is_uint32()) {
        add_error_at(instruction, luisa::format(
                                      "a texture size result must be a uint vector, not '{}'",
                                      result_type == nullptr ? "<null>" :
                                                               result_type->description()));
        return {};
    }
    auto lanes_count = result_type->dimension();
    luisa::vector<luisa::dxil::ValueId> lanes;
    lanes.reserve(lanes_count);
    for (auto i = 0u; i < lanes_count; ++i) {
        auto lane = texture_struct_lane_of(_builder, dimensions, i);
        if (!lane) {
            add_error_at(instruction, "failed to extract a texture dimension lane");
            return {};
        }
        lanes.emplace_back(lane);
    }
    (void)is_2d;
    return assemble_lanes(_types.register_type(result_type),
                          luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
}

}// namespace lc::dxil