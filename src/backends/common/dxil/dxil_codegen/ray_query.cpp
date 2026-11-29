#include "emit.h"

#include <luisa/ast/type_registry.h>
#include "layout.h"

#include <algorithm>
#include <array>

#include <luisa/core/stl/format.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>

#include "ray_query_lifetime.h"

// M4c: hardware DXR 1.1 inline ray query.
//
// DXIL has no memory form for a ray query: `dx.op.allocateRayQuery` yields an
// `i32` handle and the whole traversal state machine (`rayQuery_TraceRayInline`,
// `rayQuery_Proceed`, `rayQuery_Commit*`, `rayQuery_*Status`, the intersection
// getters) operates on that handle. This translation unit lowers
//
//  * the two *direct* forms (`Accel::intersect` / `Accel::intersect_any`), which
//    create a private query, run the proceed loop to completion and read the
//    committed intersection,
//  * the *stateful* form (`Accel::traverse` / `RayQuery` / `InlineRayQuery`),
//    whose mutable `is_terminated` flag lives in one `i32` entry-block slot per
//    query while the handle and the original `TMin` stay SSA values, and
//  * the `_MeshInst` instance-buffer surface (`ACCEL_SIZE`,
//    `instance_transform`, `instance_user_id`, `instance_visibility_mask` and the
//    four `set_instance_*` mutations), which addresses exactly the 64-byte record
//    layout of the legacy HLSL path (`accel_header.bytes`, `struct _MeshInst`).
//
// Every `_MeshInst` word is moved through the raw-buffer engine of `buffer.cpp`,
// so the record is bit-identical to the one the DX runtime writes and reads.
namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

// `D3D12_RAY_FLAG_*` bits the native profile uses.
constexpr uint32_t k_ray_flag_force_opaque = 1u;
constexpr uint32_t k_ray_flag_accept_first_hit_and_end_search = 4u;
constexpr uint32_t k_ray_flag_skip_closest_hit_shader = 8u;
constexpr uint32_t k_ray_flag_skip_procedural_primitives = 512u;
// `_LC_RayQueryAll`: `RAY_FLAG_NONE`.
constexpr uint32_t k_ray_query_all_flags = 0u;
// `_LC_RayQueryAny`: `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`.
constexpr uint32_t k_ray_query_any_flags = k_ray_flag_accept_first_hit_and_end_search;

// `Accel::intersect(ray, options)`: `_CLOSEST_HIT_RAY_FLAG`
// (`RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`, i.e. 513), so
// only an opaque triangle/curve intersection can ever be committed.
constexpr uint32_t k_closest_trace_flags =
    k_ray_flag_force_opaque | k_ray_flag_skip_procedural_primitives;
// `Accel::intersect_any(ray, options)`: `_ANY_HIT_RAY_FLAG`
// (`RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER |
// RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`, i.e. 525).
constexpr uint32_t k_any_trace_flags = k_ray_flag_accept_first_hit_and_end_search |
                                       k_ray_flag_skip_closest_hit_shader |
                                       k_ray_flag_force_opaque |
                                       k_ray_flag_skip_procedural_primitives;

// `D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE` (0x4) /
// `D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE` (0x8): the two values
// `_SetAccelOpaque` writes into the `Flags:8` byte of the second packed
// `_MeshInst` word.
constexpr uint32_t k_instance_flag_force_opaque = 4u;
constexpr uint32_t k_instance_flag_force_non_opaque = 8u;

// `Ray` register layout: `{float3 compressed_origin, float compressed_t_min,
// float3 compressed_direction, float compressed_t_max}`.
constexpr uint32_t k_ray_origin_index = 0u;
constexpr uint32_t k_ray_t_min_index = 1u;
constexpr uint32_t k_ray_direction_index = 2u;
constexpr uint32_t k_ray_t_max_index = 3u;

// `_MeshInst` byte offsets (`struct _MeshInst` in `hlsl_header.bytes`):
//   float4 p0;  float4 p1;  float4 p2;                        -> bytes 0/16/32
//   uint InstanceID:24; uint InstanceMask:8;                  -> byte 48
//   uint InstanceContributionToHitGroupIndex:24; uint Flags:8; -> byte 52
//   uint2 accelStructPtr;                                     -> bytes 56..63
constexpr uint32_t k_mesh_instance_row0_offset = 0u;
constexpr uint32_t k_mesh_instance_row1_offset = 16u;
constexpr uint32_t k_mesh_instance_row2_offset = 32u;
constexpr uint32_t k_mesh_instance_id_word_offset = 48u;
constexpr uint32_t k_mesh_instance_flags_word_offset = 52u;
constexpr uint32_t k_mesh_instance_id_mask = 0x00ffffffu;
constexpr uint32_t k_mesh_instance_high_byte_mask = 0xff000000u;
constexpr uint32_t k_mesh_instance_mask_shift = 24u;

// `RayQuery_CommittedStatus` results.
constexpr uint32_t k_ray_status_none = 0u;
constexpr uint32_t k_ray_status_triangle = 1u;
constexpr uint32_t k_ray_status_procedural = 2u;
// `RayQuery_CandidateType` results.
constexpr uint32_t k_candidate_triangle = 0u;
constexpr uint32_t k_candidate_procedural = 1u;
// `HitType` of `CommittedHit::hit_type`.
constexpr uint32_t k_hit_type_miss = 0u;
constexpr uint32_t k_hit_type_surface = 1u;
constexpr uint32_t k_hit_type_procedural = 2u;
// `inst` of a miss, matching the HLSL and SPIR-V miss records.
constexpr uint32_t k_miss_instance_index = 0xffffffffu;

[[nodiscard]] const Type *float2_vector_type() noexcept {
    return Type::vector(Type::of<float>(), 2u);
}

[[nodiscard]] const Type *float3_vector_type() noexcept {
    return Type::vector(Type::of<float>(), 3u);
}

[[nodiscard]] const Type *float4_vector_type() noexcept {
    return Type::vector(Type::of<float>(), 4u);
}

// One index operand as the exact `i32` a DXIL intrinsic takes. The dialect
// validator already rejected a non-32-bit operand, so this is a widening of the
// narrow integer forms only.
[[nodiscard]] luisa::dxil::ValueId xir_scalar_to_i32(luisa::dxil::Builder &builder,
                                                    const xir::Value *xir_value,
                                                    luisa::dxil::ValueId value) noexcept {
    if (!value) { return {}; }
    auto *type = xir_value == nullptr ? nullptr : xir_value->type();
    if (type == nullptr || !type->is_scalar() ||
        !(type->is_int() || type->is_uint())) {
        return value;
    }
    auto i32 = builder.make_int_type(32u);
    switch (dxil_scalar_bit_width(type)) {
        case 32u: return value;
        case 1u:
        case 8u:
        case 16u: return builder.create_cast(luisa::dxil::CastOp::ZExt, value, i32);
        default: return builder.create_cast(luisa::dxil::CastOp::Trunc, value, i32);
    }
}

// One lane of a DXIL *vector*. `extractvalue` is only legal on an aggregate, and
// an LLVM vector is not one, so a vector lane always goes through
// `extractelement`.
[[nodiscard]] luisa::dxil::ValueId vector_lane(luisa::dxil::Builder &builder,
                                              luisa::dxil::ValueId vector,
                                              uint32_t index) noexcept {
    return builder.create_extract_element(vector,
                                          builder.make_int_constant(32u, index));
}

// One lane of a three-lane `Ray` field: a `float3` member is a DXIL vector
// (`extractelement`) while a `std::array<float, 3>` member is a DXIL array
// (`extractvalue`), and the DSL reflects both spellings.
[[nodiscard]] luisa::dxil::ValueId ray_field_lane(DxilCodegenContext &context,
                                                 luisa::dxil::ValueId field,
                                                 const luisa::compute::Type *field_type,
                                                 uint32_t index) noexcept {
    if (field_type != nullptr && field_type->is_vector()) {
        return vector_lane(context.builder(), field, index);
    }
    return context.extract_value_at(field, index);
}

// The declared origin/direction member type of a `Ray` structure, or null when the
// value is not a `Ray`.
[[nodiscard]] const luisa::compute::Type *
ray_field_type(const xir::Value *ray_value, uint32_t member) noexcept {
    auto *type = ray_value == nullptr ? nullptr : ray_value->type();
    if (type == nullptr || !type->is_structure() || type->members().size() != 4u) {
        return nullptr;
    }
    return type->members()[member];
}

// The 64-byte instance record of one accel argument, as a structured address.
[[nodiscard]] DxilAddress instance_address(luisa::dxil::ValueId handle,
                                          luisa::dxil::ValueId index) noexcept {
    return DxilAddress{
        .kind = DxilAddress::Kind::StructuredBuffer,
        .handle = handle,
        .base = index,
        .stride = kDxAccelInstanceStride,
        .constant_bytes = 0u,
        .alignment = 16u,
        .layout = DxilLayoutKind::Physical};
}

// ---------------------------------------------------------------------------
// Aggregate spill helpers
// ---------------------------------------------------------------------------
// DXIL restricts the aggregate instruction forms (`extractvalue`/`insertvalue`)
// to the `dx.types.*` structs, and a vector type must have two or four lanes, so
// a `Ray` value - whose origin/direction members may be a `float3` *vector* or a
// `std::array<float, 3>` - is never taken apart in registers. It is spilled into
// one private object with a single aggregate store and every field is read back
// with an ordinary GEP + load, which is exactly the shape DXC emits for an HLSL
// struct copy. Building a `Ray`/matrix result works the other way round: the
// scalar leaves are stored into a private object and the object is loaded once.

// Aggregate spills
//
// DXIL refuses an aggregate memory object that contains a *vector* type: the
// alloca `[4 x <4 x float>]` a `float4x4` registers as is rejected by the
// validator ("Vector type '<4 x float>' is not allowed"). Every aggregate is
// therefore spilled into the word-granular private image this backend already
// uses for a LOCAL alloca (`[W x i32]`, one word per 32-bit leaf), and every
// leaf is read and written through the ordinary recursive value access engine.
// The register value of a whole object is rebuilt leaf by leaf, so no aggregate
// instruction ever names a memory object.
struct AggregateSpill {
 const luisa::compute::Type *type{nullptr};
 DxilAddress address{};
 [[nodiscard]] bool valid() const noexcept {
  return type != nullptr && address.valid();
 }
};

// One word-granular private image for `type`, backed by the entry-block
// ray-query scratch alloca so non-entry blocks (and O0 loops) never emit an
// alloca.
[[nodiscard]] AggregateSpill make_spill(DxilCodegenContext &context,
                                        const luisa::compute::Type *type,
                                        luisa::string_view /*name*/) noexcept {
 AggregateSpill spill;
 if (type == nullptr) { return spill; }
 auto layout = DxilTypeLayout{};
 auto diagnostic = luisa::string{};
 if (!dxil_type_layout(type, DxilLayoutKind::Memory, layout, diagnostic)) {
  return spill;
 }
 auto words = static_cast<uint32_t>(
  DxilCodegenContext::builder_byte_array_size(layout.size) / 4ull);
 if (words == 0u || words > DxilCodegenContext::kRayQueryScratchWords) {
  return spill;
 }
 auto pointer = context.ray_query_scratch_alloca();
 if (!pointer) { return spill; }
 auto alignment = std::max(layout.alignment, 4u);
 spill.type = type;
 spill.address = DxilAddress{.kind = DxilAddress::Kind::Private,
                             .base = pointer,
                             .stride = 0u,
                             .constant_bytes = 0u,
                             .alignment = alignment,
                             .object_words = DxilCodegenContext::kRayQueryScratchWords,
                             .layout = DxilLayoutKind::Memory};
 return spill;
}

// One private object of `type`, holding `value`.
[[nodiscard]] AggregateSpill spill_aggregate(DxilCodegenContext &context,
                                             const luisa::compute::Type *type,
                                             luisa::dxil::ValueId value,
                                             luisa::string_view name) noexcept {
 auto spill = make_spill(context, type, name);
 if (!spill.valid() || !value) { return AggregateSpill{}; }
 context.emit_store_value(spill.address, type, value, 0u);
 return spill;
}

// One private object of `type`, left uninitialized (every leaf is stored by the
// caller before the object is loaded).
[[nodiscard]] AggregateSpill create_aggregate_object(
    DxilCodegenContext &context, const luisa::compute::Type *type,
    luisa::string_view name) noexcept {
 return make_spill(context, type, name);
}

// Byte offset and type of one leaf of a spilled aggregate (`path` is the
// member/lane/column index path of the object).
[[nodiscard]] bool spill_leaf_type(const AggregateSpill &spill,
                                   std::initializer_list<uint32_t> path,
                                   uint32_t &byte_offset,
                                   const luisa::compute::Type *&leaf) noexcept {
 if (!spill.valid()) { return false; }
 auto *type = spill.type;
 auto offset = uint32_t{0u};
 for (auto index : path) {
  auto delta = uint32_t{0u};
  auto *member = static_cast<const luisa::compute::Type *>(nullptr);
  if (!dxil_aggregate_member(type, index, DxilLayoutKind::Memory, delta, member)) {
   return false;
  }
  offset += delta;
  type = member;
 }
 byte_offset = offset;
 leaf = type;
 return true;
}

[[nodiscard]] luisa::dxil::ValueId load_spill_leaf(
    DxilCodegenContext &context, const AggregateSpill &spill,
    std::initializer_list<uint32_t> path) noexcept {
 auto offset = uint32_t{0u};
 auto *leaf = static_cast<const luisa::compute::Type *>(nullptr);
 if (!spill_leaf_type(spill, path, offset, leaf)) { return {}; }
 return context.emit_load_value(spill.address, leaf, offset);
}

void store_spill_leaf(DxilCodegenContext &context, const AggregateSpill &spill,
                      std::initializer_list<uint32_t> path,
                      luisa::dxil::ValueId value) noexcept {
 if (!value) { return; }
 auto offset = uint32_t{0u};
 auto *leaf = static_cast<const luisa::compute::Type *>(nullptr);
 if (!spill_leaf_type(spill, path, offset, leaf)) { return; }
 context.emit_store_value(spill.address, leaf, value, offset);
}

// The register value of the whole spilled object.
[[nodiscard]] luisa::dxil::ValueId load_spill_object(
    DxilCodegenContext &context, const AggregateSpill &spill) noexcept {
 if (!spill.valid()) { return {}; }
 return context.emit_load_value(spill.address, spill.type, 0u);
}

// The eight scalar fields of one `Ray` value, read out of a private spill.
struct RayFields {
 std::array<luisa::dxil::ValueId, 3u> origin{};
 luisa::dxil::ValueId t_min{};
 std::array<luisa::dxil::ValueId, 3u> direction{};
 luisa::dxil::ValueId t_max{};
 [[nodiscard]] bool valid() const noexcept {
  return static_cast<bool>(t_min) && static_cast<bool>(t_max) &&
         static_cast<bool>(origin[0]) && static_cast<bool>(origin[1]) &&
         static_cast<bool>(origin[2]) && static_cast<bool>(direction[0]) &&
         static_cast<bool>(direction[1]) && static_cast<bool>(direction[2]);
 }
};

[[nodiscard]] RayFields read_ray_fields(DxilCodegenContext &context,
                                        const luisa::compute::Type *ray_type,
                                        luisa::dxil::ValueId ray) noexcept {
 RayFields fields;
 auto spill = spill_aggregate(context, ray_type, ray, "rq_ray");
 if (!spill.valid()) { return fields; }
 for (auto i = 0u; i < 3u; ++i) {
  fields.origin[i] = load_spill_leaf(context, spill, {k_ray_origin_index, i});
  fields.direction[i] = load_spill_leaf(context, spill,
                                        {k_ray_direction_index, i});
 }
 fields.t_min = load_spill_leaf(context, spill, {k_ray_t_min_index});
 fields.t_max = load_spill_leaf(context, spill, {k_ray_t_max_index});
 return fields;
}

}// namespace

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_inline_ray_query_op(
    luisa::dxil::DxilOpCode op, luisa::dxil::TypeId overload_type,
    luisa::span<const luisa::dxil::ValueId> args) noexcept {
    // The emitted module depends on the DXR 1.1 inline-ray-query capability, so the
    // requirement is recorded even when the call itself fails: a rejected compile
    // still reports the feature it would have needed.
    _required_features |= DxilTargetFeatureMask::InlineRayQuery;
    auto value = _builder.create_dxil_op(op, overload_type, args);
    if (!value) {
        add_error("codegen",
                  luisa::format("failed to emit the inline ray-query intrinsic with "
                                "DXIL opcode {}",
                                static_cast<uint32_t>(op)));
    }
    return value;
}

const DxilRayQueryState *
DxilCodegenContext::find_ray_query_state(const xir::Value *owner) noexcept {
    if (owner == nullptr) { return nullptr; }
    auto it = _ray_queries.find(owner);
    return it == _ray_queries.end() ? nullptr : &it->second;
}

luisa::dxil::ValueId
DxilCodegenContext::accel_tlas_handle(const xir::Value *accel) noexcept {
    if (accel == nullptr) { return {}; }
    auto index_it = _resource_argument_indices.find(accel);
    if (index_it == _resource_argument_indices.end()) { return {}; }
    auto handle_it = _accel_tlas_handles.find(index_it->second);
    return handle_it == _accel_tlas_handles.end() ? luisa::dxil::ValueId{} :
                                                    handle_it->second;
}

luisa::dxil::ValueId
DxilCodegenContext::accel_instance_handle(const xir::Value *accel) noexcept {
    if (accel == nullptr) { return {}; }
    auto index_it = _resource_argument_indices.find(accel);
    if (index_it == _resource_argument_indices.end()) { return {}; }
    auto handle_it = _accel_inst_handles.find(index_it->second);
    return handle_it == _accel_inst_handles.end() ? luisa::dxil::ValueId{} :
                                                    handle_it->second;
}

luisa::dxil::ValueId DxilCodegenContext::assemble_query_result(
    const xir::Instruction *instruction,
    luisa::span<const luisa::dxil::ValueId> members) noexcept {
    auto *type = instruction == nullptr ? nullptr : instruction->type();
    auto llvm_type = _types.register_type(type);
    if (!llvm_type) {
        add_error_at(instruction,
                     luisa::format("the ray-query result type '{}' is not "
                                   "representable: {}",
                                   type == nullptr ? "<null>" : type->description(),
                                   dxil_type_rejection_reason(type)));
        return {};
    }
    auto member_count = static_cast<size_t>(dxil_lane_count(type));
    auto result = _builder.make_undef(llvm_type);
    for (auto i = size_t{0u}; i < members.size() && i < member_count; ++i) {
        if (!members[i]) { continue; }
        result = insert_value_at(result, members[i], static_cast<uint32_t>(i));
        if (!result) {
            add_error_at(instruction, "failed to assemble a ray-query result member");
            return {};
        }
    }
    return result;
}

luisa::dxil::ValueId DxilCodegenContext::assemble_query_ray(
    const xir::Instruction *instruction,
    luisa::span<const luisa::dxil::ValueId> origin_lanes,
    luisa::span<const luisa::dxil::ValueId> direction_lanes,
    luisa::dxil::ValueId committed_t, luisa::dxil::ValueId tmin) noexcept {
    // The traced ray lives in the shifted representation, so the reported origin
    // moves back by `direction * t_min` and the reported TMax adds `t_min` to the
    // current committed distance (`_RayQueryGetWorldRayT` /
    // `_RayQueryGetObjectRayT`).
    if (origin_lanes.size() != 3u || direction_lanes.size() != 3u ||
        !committed_t || !tmin) {
        return {};
    }
    auto *type = instruction == nullptr ? nullptr : instruction->type();
    auto spill = create_aggregate_object(*this, type, "rq_ray_out");
    if (!spill.valid()) {
        add_error_at(instruction,
                     luisa::format("the 'Ray' type is not representable: {}",
                                   type == nullptr ? "<null>" : type->description()));
        return {};
    }
    // The spill was created from an `undef` image: fill it in place instead.
    for (auto i = 0u; i < 3u; ++i) {
        if (!origin_lanes[i] || !direction_lanes[i]) {
            add_error_at(instruction, "the ray-query ray has no lane");
            return {};
        }
        auto offset = _builder.create_bin_op(luisa::dxil::BinaryOp::FMul,
                                             direction_lanes[i], tmin);
        auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::FSub,
                                              origin_lanes[i], offset);
        if (!shifted) {
            add_error_at(instruction, "failed to rebuild the ray-query origin");
            return {};
        }
        store_spill_leaf(*this, spill, {k_ray_origin_index, i}, shifted);
        store_spill_leaf(*this, spill, {k_ray_direction_index, i},
                         direction_lanes[i]);
    }
    auto reported_t_max = _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd,
                                                 committed_t, tmin);
    if (!reported_t_max) {
        add_error_at(instruction, "failed to rebuild the ray-query ray");
        return {};
    }
    store_spill_leaf(*this, spill, {k_ray_t_min_index}, tmin);
    store_spill_leaf(*this, spill, {k_ray_t_max_index}, reported_t_max);
    auto result = load_spill_object(*this, spill);
    if (!result) {
        add_error_at(instruction, "failed to assemble the ray-query ray");
    }
    return result;
}

// ---------------------------------------------------------------------------
// Stateful query construction
// ---------------------------------------------------------------------------
luisa::dxil::ValueId
DxilCodegenContext::emit_ray_query_init(const xir::Instruction *instruction) noexcept {
    auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
    auto is_query_all = query->op() == xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL;
    // The output slot was created by `declare_allocas()`, because LLVM requires
    // every alloca in the function entry block and that block is already
    // terminated here.
auto slot_it = _ray_query_proceed_slots.find(instruction);
    if (slot_it == _ray_query_proceed_slots.end()) {
        add_error_at(instruction,
                     "the inline ray query has no proceed slot; the alloca prologue "
                     "did not see this initializer");
        return {};
    }
    // Operands: (accel, ray, mask).
    if (query->operand_count() < 3u) {
        add_error_at(instruction,
                     "an inline ray query needs (accel, ray, mask) operands");
        return {};
    }
auto *accel_value = query->operand(0u);
    auto tlas = accel_tlas_handle(accel_value);
    if (!tlas) {
        add_error_at(instruction,
                     luisa::format(
                         "the inline ray query traces acceleration argument '{}', but no "
                         "TLAS descriptor was declared for it; a writable acceleration "
                         "argument owns only the instance-buffer UAV and can never be "
                         "traced in the same dispatch",
                         accel_value == nullptr || accel_value->type() == nullptr ?
                             "<null>" :
                             accel_value->type()->description()));
        return {};
    }
auto ray = emit_value(query->operand(1u));
    if (!ray) {
        add_error_at(instruction, "the ray of an inline ray query is not available");
        return {};
    }
    auto mask = xir_scalar_to_i32(_builder, query->operand(2u),
                                  emit_value(query->operand(2u)));
    if (!mask) {
        add_error_at(instruction,
                     "the visibility mask of an inline ray query is not available");
        return {};
    }
    // The ray fields.
    // The ray fields, read out of a private spill: DXIL restricts the aggregate
    // instruction forms, so a `Ray` value is never taken apart in registers.
auto fields = read_ray_fields(*this, query->operand(1u)->type(), ray);
    if (!fields.valid()) {
        add_error_at(instruction,
                     "the ray argument is not a 'Ray' structure");
        return {};
    }
 auto t_min = fields.t_min;
    auto t_max = fields.t_max;
    auto &origin_lanes = fields.origin;
    auto &direction_lanes = fields.direction;
    // Shift the ray into the DXR representation of the AST contract
    // (`_toRayShifted`): origin' = origin + direction * t_min, TMin' = 0 and
    // TMax' = t_max - t_min. Every reconstruction adds the remembered t_min back,
    // so a runtime whose TMin is non-zero keeps exact distances.
 std::array<luisa::dxil::ValueId, 3u> shifted_origin{};
    for (auto i = 0u; i < 3u; ++i) {
        auto offset = _builder.create_bin_op(luisa::dxil::BinaryOp::FMul,
                                             direction_lanes[i], t_min);
shifted_origin[i] = _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd,
                                                    origin_lanes[i], offset);
        if (!shifted_origin[i]) {
            add_error_at(instruction, "failed to shift the inline ray-query origin");
            return {};
        }
    }
 auto shifted_t_max = _builder.create_bin_op(luisa::dxil::BinaryOp::FSub,
                                                t_max, t_min);
    if (!shifted_t_max) {
        add_error_at(instruction, "failed to shift the inline ray-query TMax");
        return {};
    }
    auto flags = _builder.make_int_constant(
        32u, is_query_all ? k_ray_query_all_flags : k_ray_query_any_flags);
    std::array<luisa::dxil::ValueId, 1u> allocate_args{flags};
auto handle = emit_inline_ray_query_op(
        luisa::dxil::DxilOpCode::AllocateRayQuery, luisa::dxil::TypeId{},
        luisa::span<const luisa::dxil::ValueId>{allocate_args.data(),
                                                allocate_args.size()});
    if (!handle) {
        add_error_at(instruction, "failed to allocate the inline ray-query handle");
        return {};
    }
    auto zero = _builder.make_float_constant(0.0f);
    std::array<luisa::dxil::ValueId, 12u> trace_args{
        handle, tlas, flags, mask,
        shifted_origin[0], shifted_origin[1], shifted_origin[2], zero,
        direction_lanes[0], direction_lanes[1], direction_lanes[2], shifted_t_max};
auto traced = emit_inline_ray_query_op(
        luisa::dxil::DxilOpCode::RayQuery_TraceRayInline, luisa::dxil::TypeId{},
        luisa::span<const luisa::dxil::ValueId>{trace_args.data(), trace_args.size()});
    if (!traced) {
        add_error_at(instruction, "failed to trace the inline ray query");
        return {};
    }
    // The object is live from here on: `is_terminated()` must read false until the
    // traversal finishes (`proceed()` returned false) or the AST aborts it.
_builder.create_store(_builder.make_int_constant(32u, 1u), slot_it->second, 4u);
    _ray_queries.insert_or_assign(
        instruction,
        DxilRayQueryState{.handle = handle,
                          .tmin = t_min,
                          .proceed_slot = slot_it->second});
    return handle;
}

// ---------------------------------------------------------------------------
// Direct traces
// ---------------------------------------------------------------------------
void DxilCodegenContext::emit_ray_query_proceed_loop(luisa::dxil::ValueId query) noexcept {
    if (!query) { return; }
    auto function_id = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                   _current_scope->function_id;
    auto header = _builder.make_block(function_id, "rq_proceed");
    auto candidate = _builder.make_block(function_id, "rq_candidate");
    auto exit = _builder.make_block(function_id, "rq_traversal_done");
    if (!header || !candidate || !exit) {
        add_error("codegen", "failed to create the ray-query proceed-loop blocks");
        return;
    }
    _builder.create_branch(header);
    _builder.set_build_point(header);
    std::array<luisa::dxil::ValueId, 1u> args{query};
    auto proceed = emit_inline_ray_query_op(
        luisa::dxil::DxilOpCode::RayQuery_Proceed,
        _builder.make_bool_type(),
        luisa::span<const luisa::dxil::ValueId>{args.data(), args.size()});
    if (proceed) {
        _builder.create_cond_branch(proceed, candidate, exit);
        _builder.set_build_point(candidate);
        _builder.create_branch(header);
    } else {
        // A failed intrinsic would leave the header unterminated; branch straight
        // out so even the discarded module never holds a malformed block.
        _builder.create_branch(exit);
    }
    _builder.set_build_point(exit);
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, exit);
    }
}

luisa::dxil::ValueId DxilCodegenContext::emit_ray_tracing_trace(
    const xir::Instruction *instruction) noexcept {
    auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
    auto is_closest = query->op() == xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST;
    if (query->operand_count() < 3u) {
        add_error_at(instruction,
                     "a direct ray-tracing call needs (accel, ray, mask) operands");
        return {};
    }
    auto *accel_value = query->operand(0u);
    auto tlas = accel_tlas_handle(accel_value);
    if (!tlas) {
        add_error_at(instruction,
                     luisa::format(
                         "the ray-tracing call traces acceleration argument '{}', but no "
                         "TLAS descriptor was declared for it; a writable acceleration "
                         "argument owns only the instance-buffer UAV and can never be "
                         "traced in the same dispatch",
                         accel_value == nullptr || accel_value->type() == nullptr ?
                             "<null>" :
                             accel_value->type()->description()));
        return {};
    }
    auto ray = emit_value(query->operand(1u));
    if (!ray) {
        add_error_at(instruction, "the ray of a ray-tracing call is not available");
        return {};
    }
    auto mask = xir_scalar_to_i32(_builder, query->operand(2u),
                                  emit_value(query->operand(2u)));
    if (!mask) {
        add_error_at(instruction,
                     "the visibility mask of a ray-tracing call is not available");
        return {};
    }
    // The ray fields, read out of a private spill: DXIL restricts the aggregate
    // instruction forms, so a `Ray` value is never taken apart in registers.
    auto fields = read_ray_fields(*this, query->operand(1u)->type(), ray);
    if (!fields.valid()) {
        add_error_at(instruction,
                     "the ray argument is not a 'Ray' structure");
        return {};
    }
    auto t_min = fields.t_min;
    auto t_max = fields.t_max;
    auto &origin_lanes = fields.origin;
    auto &direction_lanes = fields.direction;
    auto flags = _builder.make_int_constant(
        32u, is_closest ? k_closest_trace_flags : k_any_trace_flags);
    std::array<luisa::dxil::ValueId, 1u> allocate_args{flags};
    auto handle = emit_inline_ray_query_op(
        luisa::dxil::DxilOpCode::AllocateRayQuery, luisa::dxil::TypeId{},
        luisa::span<const luisa::dxil::ValueId>{allocate_args.data(),
                                                allocate_args.size()});
    if (!handle) {
        add_error_at(instruction, "failed to allocate the ray-tracing query handle");
        return {};
    }
    std::array<luisa::dxil::ValueId, 12u> trace_args{
        handle, tlas, flags, mask,
        origin_lanes[0], origin_lanes[1], origin_lanes[2], t_min,
        direction_lanes[0], direction_lanes[1], direction_lanes[2], t_max};
    auto traced = emit_inline_ray_query_op(
        luisa::dxil::DxilOpCode::RayQuery_TraceRayInline, luisa::dxil::TypeId{},
        luisa::span<const luisa::dxil::ValueId>{trace_args.data(), trace_args.size()});
    if (!traced) {
        add_error_at(instruction, "failed to trace the ray-tracing query");
        return {};
    }
    // The traversal is driven to completion before the committed intersection is
    // read, so the result never depends on how many candidates a driver chooses to
    // publish per `Proceed()`.
    emit_ray_query_proceed_loop(handle);
    if (has_errors()) { return {}; }
    auto i32 = _builder.make_int_type(32u);
    std::array<luisa::dxil::ValueId, 1u> handle_args{handle};
    auto handle_span = luisa::span<const luisa::dxil::ValueId>{handle_args.data(),
                                                               handle_args.size()};
    auto status = emit_inline_ray_query_op(
        luisa::dxil::DxilOpCode::RayQuery_CommittedStatus, i32, handle_span);
    if (!status) {
        add_error_at(instruction, "failed to read the committed ray-query status");
        return {};
    }
    if (!is_closest) {
        // `Accel::intersect_any`: any committed intersection means "hit".
        return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, status,
                                   _builder.make_int_constant(32u, k_ray_status_none));
    }
    auto *result_type = query->type();
    auto result_llvm_type = _types.register_type(result_type);
    if (!result_llvm_type) {
        add_error_at(instruction,
                     luisa::format("the result type '{}' of a ray-tracing call is not "
                                   "representable: {}",
                                   result_type == nullptr ? "<null>" :
                                                            result_type->description(),
                                   dxil_type_rejection_reason(result_type)));
        return {};
    }
    auto function_id = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                   _current_scope->function_id;
    auto hit_block = _builder.make_block(function_id, "rt_hit");
    auto miss_block = _builder.make_block(function_id, "rt_miss");
    auto merge_block = _builder.make_block(function_id, "rt_merge");
    auto is_triangle = _builder.create_cmp(
        luisa::dxil::CmpPred::ICmpEQ, status,
        _builder.make_int_constant(32u, k_ray_status_triangle));
    if (!hit_block || !miss_block || !merge_block || !is_triangle) {
        add_error_at(instruction, "failed to create the ray-tracing result blocks");
        return {};
    }
    auto barycentrics = [&](luisa::dxil::ValueId component) noexcept {
        std::array<luisa::dxil::ValueId, 2u> args{handle, component};
        return emit_inline_ray_query_op(
            luisa::dxil::DxilOpCode::RayQuery_CommittedTriangleBarycentrics,
            _builder.make_float_type(32u),
            luisa::span<const luisa::dxil::ValueId>{args.data(), args.size()});
    };
    // Hit block: the committed triangle intersection.
    _builder.create_cond_branch(is_triangle, hit_block, miss_block);
    _builder.set_build_point(hit_block);
    std::array<luisa::dxil::ValueId, 5u> hit_fields{
        emit_inline_ray_query_op(
            luisa::dxil::DxilOpCode::RayQuery_CommittedInstanceIndex, i32, handle_span),
        emit_inline_ray_query_op(
            luisa::dxil::DxilOpCode::RayQuery_CommittedPrimitiveIndex, i32, handle_span),
        barycentrics(_builder.make_int_constant(8u, 0u)),
        barycentrics(_builder.make_int_constant(8u, 1u)),
        emit_inline_ray_query_op(
            luisa::dxil::DxilOpCode::RayQuery_CommittedRayT,
            _builder.make_float_type(32u), handle_span)};
    for (auto &&field : hit_fields) {
        if (!field) {
            add_error_at(instruction, "failed to read the committed triangle hit");
            return {};
        }
    }
    _builder.create_branch(merge_block);
    // Miss block: `{0xffffffff, 0, {0, 0}, 0}`, exactly like `_TraceClosest`.
    _builder.set_build_point(miss_block);
    auto zero = _builder.make_float_constant(0.0f);
    std::array<luisa::dxil::ValueId, 5u> miss_fields{
        _builder.make_int_constant(32u, k_miss_instance_index),
        _builder.make_int_constant(32u, 0u), zero, zero, zero};
    _builder.create_branch(merge_block);
    // Merge block: one *scalar* PHI per field. DXIL forbids an aggregate PHI, and a
    // struct PHI would also stop `extractvalue` on the record from folding away, so
    // the record itself is assembled here instead of being branched.
    _builder.set_build_point(merge_block);
    std::array<luisa::dxil::ValueId, 5u> merged{};
    auto field_types = std::array<luisa::dxil::TypeId, 5u>{
        i32, i32, _builder.make_float_type(32u), _builder.make_float_type(32u),
        _builder.make_float_type(32u)};
    for (auto i = 0u; i < 5u; ++i) {
        auto phi = _builder.create_phi(field_types[i], 2u);
        if (!phi) {
            add_error_at(instruction, "failed to merge the ray-tracing result");
            return {};
        }
        _builder.add_phi_incoming(phi, hit_fields[i], hit_block);
        _builder.add_phi_incoming(phi, miss_fields[i], miss_block);
        merged[i] = phi;
    }
    // `SurfaceHit {uint inst; uint prim; float2 bary; float committed_ray_t}`, in the
    // exact order `LCCmdBuffer`/`HitType` consume it.
    auto bary = assemble_lanes(
        float2_vector_type(),
        luisa::span<const luisa::dxil::ValueId>{std::array<luisa::dxil::ValueId, 2u>{
                                                    merged[2], merged[3]}
                                                    .data(),
                                                2u});
    auto result = _builder.make_undef(result_llvm_type);
    result = insert_value_at(result, merged[0], 0u);
    result = insert_value_at(result, merged[1], 1u);
    result = insert_value_at(result, bary, 2u);
    result = insert_value_at(result, merged[4], 3u);
    if (!result) {
        add_error_at(instruction, "failed to assemble the surface-hit record");
        return {};
    }
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, merge_block);
    }
    return result;
}

// ---------------------------------------------------------------------------
// `_MeshInst` instance-buffer access
// ---------------------------------------------------------------------------
luisa::dxil::ValueId
DxilCodegenContext::emit_accel_query(const xir::Instruction *instruction) noexcept {
    auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
    auto op = query->op();
    auto *accel_value = query->operand_count() > 0u ? query->operand(0u) : nullptr;
    if (accel_value == nullptr) {
        add_error_at(instruction, "an acceleration-structure query has no accel operand");
        return {};
    }
    if (op == xir::ResourceQueryOp::ACCEL_SIZE) {
        // A hardware TLAS cannot report its instance count from device code, so the
        // host injects it through the very same `_Global` validation word a buffer
        // size uses (`LCCmdBuffer`'s `pending_validations`).
        auto word = emit_resource_oob_bound(accel_value);
        if (!word) {
            add_error_at(instruction,
                         luisa::format(
                             "the instance count of acceleration argument '{}' is "
                             "host-injected through the _Global validation trailer word, "
                             "and this argument has none; dispatch the acceleration "
                             "structure as a command argument instead of capturing it",
                             accel_value->type() == nullptr ?
                                 "<null>" :
                                 accel_value->type()->description()));
            return {};
        }
        auto *type = query->type();
        if (type != nullptr && dxil_scalar_bit_width(type) == 64u) {
            auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, word,
                                                _types.register_type(type));
            if (!widened) {
                add_error_at(instruction, "failed to widen the accel instance count");
                return {};
            }
            return widened;
        }
        return word;
    }
    auto handle = accel_instance_handle(accel_value);
    if (!handle) {
        add_error_at(instruction,
                     luisa::format(
                         "acceleration argument '{}' has no instance-buffer descriptor; "
                         "the resource plan did not declare one",
                         accel_value->type() == nullptr ?
                             "<null>" :
                             accel_value->type()->description()));
        return {};
    }
    if (query->operand_count() < 2u) {
        add_error_at(instruction, "an instance-buffer accessor needs an instance index");
        return {};
    }
    auto index = xir_scalar_to_i32(_builder, query->operand(1u),
                                   emit_value(query->operand(1u)));
    if (!index) {
        add_error_at(instruction, "the instance index is not available");
        return {};
    }
    if (auto bound = emit_resource_oob_bound(accel_value)) {
        // A debug build aborts the invocation instead of reading a neighbouring
        // allocation (`test_out_of_range`'s accel case relies on this).
        emit_oob_guard(index, bound, kDxOobKindAccel);
    }
    auto address = instance_address(handle, index);
    switch (op) {
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM: {
            // `_InstMatrix`: three rows of the 3x4 affine transform, transposed into
            // four column vectors. The matrix is assembled in a private object and
            // loaded once, because DXIL restricts the aggregate instruction forms.
            auto p0 = emit_load_value(address, float4_vector_type(),
                                      k_mesh_instance_row0_offset);
            auto p1 = emit_load_value(address, float4_vector_type(),
                                      k_mesh_instance_row1_offset);
            auto p2 = emit_load_value(address, float4_vector_type(),
                                      k_mesh_instance_row2_offset);
            if (!p0 || !p1 || !p2) {
                add_error_at(instruction, "failed to read the instance transform rows");
                return {};
            }
            std::array<luisa::dxil::ValueId, 3u> rows{p0, p1, p2};
            auto spill = create_aggregate_object(*this, query->type(), "inst_matrix");
            if (!spill.valid()) {
                add_error_at(instruction,
                             luisa::format("the instance-transform type '{}' is not "
                                           "representable: {}",
                                           query->type() == nullptr ?
                                               "<null>" :
                                               query->type()->description(),
                                           dxil_type_rejection_reason(query->type())));
                return {};
            }
            auto zero_f = _builder.make_float_constant(0.0f);
            auto one_f = _builder.make_float_constant(1.0f);
            for (auto column = 0u; column < 4u; ++column) {
                for (auto row = 0u; row < 3u; ++row) {
                    auto lane = vector_lane(_builder, rows[row], column);
                    if (!lane) {
                        add_error_at(instruction,
                                     "failed to read an instance-transform lane");
                        return {};
                    }
                    store_spill_leaf(*this, spill, {column, row}, lane);
                }
                store_spill_leaf(*this, spill, {column, 3u},
                                 column == 3u ? one_f : zero_f);
            }
            return load_spill_object(*this, spill);
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID: {
            auto word = emit_load_word(address, k_mesh_instance_id_word_offset);
            if (!word) {
                add_error_at(instruction, "failed to read the packed instance word");
                return {};
            }
            return _builder.create_bin_op(
                luisa::dxil::BinaryOp::And, word,
                _builder.make_int_constant(32u, k_mesh_instance_id_mask));
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK: {
            auto word = emit_load_word(address, k_mesh_instance_id_word_offset);
            if (!word) {
                add_error_at(instruction, "failed to read the packed instance word");
                return {};
            }
            return _builder.create_bin_op(
                luisa::dxil::BinaryOp::LShr, word,
                _builder.make_int_constant(32u, k_mesh_instance_mask_shift));
        }
        default: break;
    }
    add_error_at(instruction,
                 luisa::format("acceleration-structure query '{}' is not supported by "
                               "the native DXIL profile",
                               xir::to_string(op)));
    return {};
}

void DxilCodegenContext::emit_accel_write(const xir::Instruction *instruction) noexcept {
    auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
    auto op = write->op();
    auto *accel_value = write->operand_count() > 0u ? write->operand(0u) : nullptr;
    if (accel_value == nullptr) {
        add_error_at(instruction,
                     "an instance-buffer write has no acceleration-structure operand");
        return;
    }
    auto handle = accel_instance_handle(accel_value);
    if (!handle) {
        add_error_at(instruction,
                     luisa::format(
                         "acceleration argument '{}' has no writable instance-buffer "
                         "descriptor; the resource plan did not declare one",
                         accel_value->type() == nullptr ?
                             "<null>" :
                             accel_value->type()->description()));
        return;
    }
    if (write->operand_count() < 2u) {
        add_error_at(instruction, "an instance-buffer write needs an instance index");
        return;
    }
    auto index = xir_scalar_to_i32(_builder, write->operand(1u),
                                  emit_value(write->operand(1u)));
    if (!index) {
        add_error_at(instruction, "the instance index is not available");
        return;
    }
    if (auto bound = emit_resource_oob_bound(accel_value)) {
        emit_oob_guard(index, bound, kDxOobKindAccel);
    }
    auto address = instance_address(handle, index);
    switch (op) {
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM: {
            if (write->operand_count() < 3u) {
                add_error_at(instruction,
                             "set_instance_transform needs a matrix operand");
                return;
            }
            auto matrix = emit_value(write->operand(2u));
            if (!matrix) {
                add_error_at(instruction,
                             "the instance-transform matrix is not available");
                return;
            }
            // The matrix value is read out of a private spill: DXIL restricts the
            // aggregate instruction forms, so it is never taken apart in registers.
            auto spill = spill_aggregate(*this, write->operand(2u)->type(), matrix,
                                         "inst_matrix_in");
            if (!spill.valid()) {
                add_error_at(instruction,
                             "the instance-transform matrix is not representable");
                return;
            }
            auto build_row = [&](uint32_t lane) noexcept -> luisa::dxil::ValueId {
                std::array<luisa::dxil::ValueId, 4u> values{};
                for (auto column = 0u; column < 4u; ++column) {
                    values[column] = load_spill_leaf(*this, spill, {column, lane});
                    if (!values[column]) { return {}; }
                }
                return assemble_lanes(
                    float4_vector_type(),
                    luisa::span<const luisa::dxil::ValueId>{values.data(),
                                                            values.size()});
            };
            auto p0 = build_row(0u);
            auto p1 = build_row(1u);
            auto p2 = build_row(2u);
            if (!p0 || !p1 || !p2) {
                add_error_at(instruction,
                             "failed to transpose the instance transform");
                return;
            }
            // The packed id/flags/pointer words (bytes 48..63) keep the values the
            // runtime wrote: a transform write never touches them.
            emit_store_value(address, float4_vector_type(), p0,
                             k_mesh_instance_row0_offset);
            emit_store_value(address, float4_vector_type(), p1,
                             k_mesh_instance_row1_offset);
            emit_store_value(address, float4_vector_type(), p2,
                             k_mesh_instance_row2_offset);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK: {
            if (write->operand_count() < 3u) {
                add_error_at(instruction,
                             "set_instance_visibility needs a mask operand");
                return;
            }
            auto mask = xir_scalar_to_i32(_builder, write->operand(2u),
                                         emit_value(write->operand(2u)));
            auto word = emit_load_word(address, k_mesh_instance_id_word_offset);
            if (!mask || !word) {
                add_error_at(instruction,
                             "failed to read-modify-write the instance mask");
                return;
            }
            auto high = _builder.create_bin_op(
                luisa::dxil::BinaryOp::Shl,
                _builder.create_bin_op(luisa::dxil::BinaryOp::And, mask,
                                       _builder.make_int_constant(32u, 0xffu)),
                _builder.make_int_constant(32u, k_mesh_instance_mask_shift));
            auto packed = _builder.create_bin_op(
                luisa::dxil::BinaryOp::Or,
                _builder.create_bin_op(luisa::dxil::BinaryOp::And, word,
                                       _builder.make_int_constant(
                                           32u, k_mesh_instance_id_mask)),
                high);
            emit_store_word(address, k_mesh_instance_id_word_offset, packed);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID: {
            if (write->operand_count() < 3u) {
                add_error_at(instruction,
                             "set_instance_user_id needs an id operand");
                return;
            }
            auto id = xir_scalar_to_i32(_builder, write->operand(2u),
                                       emit_value(write->operand(2u)));
            auto word = emit_load_word(address, k_mesh_instance_id_word_offset);
            if (!id || !word) {
                add_error_at(instruction,
                             "failed to read-modify-write the instance id");
                return;
            }
            auto packed = _builder.create_bin_op(
                luisa::dxil::BinaryOp::Or,
                _builder.create_bin_op(luisa::dxil::BinaryOp::And, word,
                                       _builder.make_int_constant(
                                           32u, k_mesh_instance_high_byte_mask)),
                _builder.create_bin_op(luisa::dxil::BinaryOp::And, id,
                                       _builder.make_int_constant(
                                           32u, k_mesh_instance_id_mask)));
            emit_store_word(address, k_mesh_instance_id_word_offset, packed);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY: {
            if (write->operand_count() < 3u) {
                add_error_at(instruction, "set_instance_opaque needs a flag operand");
                return;
            }
            auto opaque = emit_value(write->operand(2u));
            auto word = emit_load_word(address, k_mesh_instance_flags_word_offset);
            if (!opaque || !word) {
                add_error_at(instruction,
                             "failed to read-modify-write the instance flags");
                return;
            }
            // `_SetAccelOpaque`: `Flags = select(opaque, 4, 8)` in the high byte.
            auto flag = _builder.create_select(
                opaque,
                _builder.make_int_constant(32u,
                                           k_instance_flag_force_opaque << 24u),
                _builder.make_int_constant(32u,
                                           k_instance_flag_force_non_opaque << 24u));
            auto packed = _builder.create_bin_op(
                luisa::dxil::BinaryOp::Or,
                _builder.create_bin_op(luisa::dxil::BinaryOp::And, word,
                                       _builder.make_int_constant(
                                           32u, k_mesh_instance_id_mask)),
                flag);
            emit_store_word(address, k_mesh_instance_flags_word_offset, packed);
            return;
        }
        default: break;
    }
    add_error_at(instruction,
                 luisa::format("acceleration-structure write '{}' is not supported by "
                               "the native DXIL profile",
                               xir::to_string(op)));
}

// ---------------------------------------------------------------------------
// Query object state machine
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_ray_query_object_read(
    const xir::Instruction *instruction) noexcept {
    auto *read = static_cast<const xir::RayQueryObjectReadInst *>(instruction);
    auto op = read->op();
    auto *owner = read->operand_count() > 0u ? read->operand(0u) : nullptr;
    auto *state = find_ray_query_state(owner);
    if (state == nullptr) {
        add_error_at(instruction,
                     "a ray-query object read has no live query state; the object was "
                     "not initialized before the read");
        return {};
    }
    auto handle = state->handle;
    auto tmin = state->tmin;
    std::array<luisa::dxil::ValueId, 1u> handle_args{handle};
    auto handle_span = luisa::span<const luisa::dxil::ValueId>{handle_args.data(),
                                                               handle_args.size()};
    auto i32 = _builder.make_int_type(32u);
    auto f32 = _builder.make_float_type(32u);
    // One `f32` component of a vector-valued getter (the component is an `i8`).
    auto component = [&](luisa::dxil::DxilOpCode dxil_op,
                         uint32_t lane) noexcept -> luisa::dxil::ValueId {
        std::array<luisa::dxil::ValueId, 2u> args{
            handle, _builder.make_int_constant(8u, lane)};
        return emit_inline_ray_query_op(
            dxil_op, f32,
            luisa::span<const luisa::dxil::ValueId>{args.data(), args.size()});
    };
    auto build_vector = [&](luisa::dxil::DxilOpCode dxil_op, uint32_t lanes) noexcept {
        std::array<luisa::dxil::ValueId, 3u> values{};
        for (auto i = 0u; i < lanes; ++i) {
            values[i] = component(dxil_op, i);
            if (!values[i]) { return luisa::dxil::ValueId{}; }
        }
        auto *type = lanes == 2u ? float2_vector_type() : float3_vector_type();
        return assemble_lanes(type,
                              luisa::span<const luisa::dxil::ValueId>{values.data(),
                                                                      lanes});
    };
    switch (op) {
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY: {
            auto is_world =
                op == xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY;
            std::array<luisa::dxil::ValueId, 3u> origin{};
            std::array<luisa::dxil::ValueId, 3u> direction{};
            for (auto i = 0u; i < 3u; ++i) {
                origin[i] = component(
                    is_world ? luisa::dxil::DxilOpCode::RayQuery_WorldRayOrigin :
                               luisa::dxil::DxilOpCode::RayQuery_CandidateObjectRayOrigin,
                    i);
                direction[i] = component(
                    is_world ? luisa::dxil::DxilOpCode::RayQuery_WorldRayDirection :
                               luisa::dxil::DxilOpCode::RayQuery_CandidateObjectRayDirection,
                    i);
            }
            auto t = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_CommittedRayT, f32, handle_span);
            if (!origin[0] || !origin[1] || !origin[2] || !direction[0] ||
                !direction[1] || !direction[2] || !t) {
                add_error_at(instruction, "failed to read the ray-query ray");
                return {};
            }
            return assemble_query_ray(
                instruction,
                luisa::span<const luisa::dxil::ValueId>{origin.data(), origin.size()},
                luisa::span<const luisa::dxil::ValueId>{direction.data(),
                                                        direction.size()},
                t, tmin);
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT: {
            auto bary = build_vector(
                luisa::dxil::DxilOpCode::RayQuery_CandidateTriangleBarycentrics, 2u);
            auto t = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_CandidateTriangleRayT, f32,
                handle_span);
            if (!bary || !t) {
                add_error_at(instruction, "failed to read the triangle candidate");
                return {};
            }
            auto reported_t = _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd,
                                                     t, tmin);
            std::array<luisa::dxil::ValueId, 4u> members{
                emit_inline_ray_query_op(
                    luisa::dxil::DxilOpCode::RayQuery_CandidateInstanceIndex, i32,
                    handle_span),
                emit_inline_ray_query_op(
                    luisa::dxil::DxilOpCode::RayQuery_CandidatePrimitiveIndex, i32,
                    handle_span),
                bary, reported_t};
            auto result = assemble_query_result(
                instruction,
                luisa::span<const luisa::dxil::ValueId>{members.data(),
                                                        members.size()});
            if (!result) {
                add_error_at(instruction, "failed to assemble the triangle candidate");
            }
            return result;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT: {
            std::array<luisa::dxil::ValueId, 2u> members{
                emit_inline_ray_query_op(
                    luisa::dxil::DxilOpCode::RayQuery_CandidateInstanceIndex, i32,
                    handle_span),
                emit_inline_ray_query_op(
                    luisa::dxil::DxilOpCode::RayQuery_CandidatePrimitiveIndex, i32,
                    handle_span)};
            auto result = assemble_query_result(
                instruction,
                luisa::span<const luisa::dxil::ValueId>{members.data(),
                                                        members.size()});
            if (!result) {
                add_error_at(instruction,
                             "failed to assemble the procedural candidate");
            }
            return result;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT: {
            auto status = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_CommittedStatus, i32, handle_span);
            if (!status) {
                add_error_at(instruction, "failed to read the committed status");
                return {};
            }
            auto function_id = _current_scope == nullptr ?
                                   luisa::dxil::FunctionId{} :
                                   _current_scope->function_id;
            auto triangle_block = _builder.make_block(function_id, "rq_committed_tri");
            auto check_block = _builder.make_block(function_id, "rq_committed_check");
            auto procedural_block = _builder.make_block(function_id,
                                                        "rq_committed_proc");
            auto miss_block = _builder.make_block(function_id, "rq_committed_none");
            auto merge_block = _builder.make_block(function_id, "rq_committed_merge");
            auto is_triangle = _builder.create_cmp(
                luisa::dxil::CmpPred::ICmpEQ, status,
                _builder.make_int_constant(32u, k_ray_status_triangle));
            if (!triangle_block || !check_block || !procedural_block ||
                !miss_block || !merge_block || !is_triangle) {
                add_error_at(instruction,
                             "failed to create the committed-hit blocks");
                return {};
            }
auto zero_f = _builder.make_float_constant(0.0f);
            std::array<luisa::dxil::ValueId, 2u> zero_bary_lanes{zero_f, zero_f};
            auto zero_bary = assemble_lanes(
                float2_vector_type(),
                luisa::span<const luisa::dxil::ValueId>{zero_bary_lanes.data(),
                                                        zero_bary_lanes.size()});
            _builder.create_cond_branch(is_triangle, triangle_block, check_block);
            _builder.set_build_point(check_block);
            auto is_procedural = _builder.create_cmp(
                luisa::dxil::CmpPred::ICmpEQ, status,
                _builder.make_int_constant(32u, k_ray_status_procedural));
            if (!is_procedural) {
                add_error_at(instruction, "failed to compare the committed status");
                return {};
            }
            _builder.create_cond_branch(is_procedural, procedural_block, miss_block);
            auto committed_t = [&]() noexcept {
                return emit_inline_ray_query_op(
                    luisa::dxil::DxilOpCode::RayQuery_CommittedRayT, f32, handle_span);
            };
            auto committed_instance = [&]() noexcept {
                return emit_inline_ray_query_op(
                    luisa::dxil::DxilOpCode::RayQuery_CommittedInstanceIndex, i32,
                    handle_span);
            };
            auto committed_primitive = [&]() noexcept {
                return emit_inline_ray_query_op(
                    luisa::dxil::DxilOpCode::RayQuery_CommittedPrimitiveIndex, i32,
                    handle_span);
            };
                        // Triangle: barycentrics plus the committed distance (`_GetCommitedHitT`).
            _builder.set_build_point(triangle_block);
            auto triangle_bary = build_vector(
                luisa::dxil::DxilOpCode::RayQuery_CommittedTriangleBarycentrics, 2u);
            auto triangle_t = committed_t();
            std::array<luisa::dxil::ValueId, 5u> triangle_fields{
                committed_instance(), committed_primitive(), triangle_bary,
                _builder.make_int_constant(32u, k_hit_type_surface),
                triangle_t ? _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd,
                                                    triangle_t, tmin) :
                             luisa::dxil::ValueId{}};
            for (auto &&field : triangle_fields) {
                if (!field) {
                    add_error_at(instruction,
                                 "failed to build the committed triangle hit");
                    return {};
                }
            }
            _builder.create_branch(merge_block);
            // Procedural: no barycentrics and the same committed distance.
            _builder.set_build_point(procedural_block);
            auto procedural_t = committed_t();
            std::array<luisa::dxil::ValueId, 5u> procedural_fields{
                committed_instance(), committed_primitive(), zero_bary,
                _builder.make_int_constant(32u, k_hit_type_procedural),
                procedural_t ? _builder.create_bin_op(luisa::dxil::BinaryOp::FAdd,
                                                      procedural_t, tmin) :
                               luisa::dxil::ValueId{}};
            for (auto &&field : procedural_fields) {
                if (!field) {
                    add_error_at(instruction,
                                 "failed to build the committed procedural hit");
                    return {};
                }
            }
            _builder.create_branch(merge_block);
            // Miss: `{0xffffffff, 0, {0, 0}, 0, 0}`.
            _builder.set_build_point(miss_block);
            std::array<luisa::dxil::ValueId, 5u> miss_fields{
                _builder.make_int_constant(32u, k_miss_instance_index),
                _builder.make_int_constant(32u, 0u), zero_bary,
                _builder.make_int_constant(32u, k_hit_type_miss), zero_f};
            for (auto &&field : miss_fields) {
                if (!field) {
                    add_error_at(instruction,
                                 "failed to build the committed miss record");
                    return {};
                }
            }
            _builder.create_branch(merge_block);
            // Merge: one *scalar* PHI per field, because DXIL forbids an aggregate PHI
            // (and an aggregate PHI would also stop a later `extractvalue` on the
            // record from folding away).
            _builder.set_build_point(merge_block);
            std::array<luisa::dxil::TypeId, 5u> field_types{
                i32, i32, _types.register_type(float2_vector_type()), i32,
                _builder.make_float_type(32u)};
            std::array<luisa::dxil::ValueId, 5u> merged{};
            for (auto i = 0u; i < 5u; ++i) {
                auto phi = _builder.create_phi(field_types[i], 3u);
                if (!phi) {
                    add_error_at(instruction, "failed to merge the committed hit");
                    return {};
                }
                _builder.add_phi_incoming(phi, triangle_fields[i], triangle_block);
                _builder.add_phi_incoming(phi, procedural_fields[i], procedural_block);
                _builder.add_phi_incoming(phi, miss_fields[i], miss_block);
                merged[i] = phi;
            }
            auto record = assemble_query_result(
                instruction,
                luisa::span<const luisa::dxil::ValueId>{merged.data(), merged.size()});
            if (!record) {
                add_error_at(instruction, "failed to assemble the committed hit");
                return {};
            }
            if (_current_xir_block != nullptr) {
                _block_exits.insert_or_assign(_current_xir_block, merge_block);
            }
            return record;
        }
        
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE: {
            auto candidate_type = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_CandidateType, i32, handle_span);
            if (!candidate_type) {
                add_error_at(instruction, "failed to read the candidate type");
                return {};
            }
            auto expected =
                op == xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE ?
                    k_candidate_triangle :
                    k_candidate_procedural;
            return _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, candidate_type,
                                       _builder.make_int_constant(32u, expected));
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED: {
            // Reading the flag never advances traversal: it is the raw result of the
            // last `Proceed()` (1 while the query may still publish candidates).
            auto current = _builder.create_load(state->proceed_slot, 4u);
            if (!current) {
                add_error_at(instruction,
                             "failed to read the ray-query proceed state");
                return {};
            }
            return _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, current,
                                       _builder.make_int_constant(32u, 0u));
        }
    }
    add_error_at(instruction,
                 luisa::format("ray-query object read '{}' is not supported by the "
                               "native DXIL profile",
                               xir::to_string(op)));
    return {};
}

void DxilCodegenContext::emit_ray_query_object_write(
    const xir::Instruction *instruction) noexcept {
    auto *write = static_cast<const xir::RayQueryObjectWriteInst *>(instruction);
    auto op = write->op();
    auto *owner = write->operand_count() > 0u ? write->operand(0u) : nullptr;
    auto *state = find_ray_query_state(owner);
    if (state == nullptr) {
        add_error_at(instruction,
                     "a ray-query object write has no live query state; the object was "
                     "not initialized before the write");
        return;
    }
    auto handle = state->handle;
    std::array<luisa::dxil::ValueId, 1u> handle_args{handle};
    auto handle_span = luisa::span<const luisa::dxil::ValueId>{handle_args.data(),
                                                               handle_args.size()};
    switch (op) {
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED: {
            auto proceed = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_Proceed,
                _builder.make_bool_type(), handle_span);
            if (!proceed) {
                add_error_at(instruction, "failed to advance the ray query");
                return;
            }
            // The flag is the *raw* proceed result; `is_terminated()` reads it back
            // as `!proceed()`.
            auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, proceed,
                                                _builder.make_int_type(32u));
            _builder.create_store(widened, state->proceed_slot, 4u);
            return;
        }
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_TRIANGLE: {
            auto committed = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_CommitNonOpaqueTriangleHit,
                luisa::dxil::TypeId{}, handle_span);
            if (!committed) {
                add_error_at(instruction, "failed to commit the triangle hit");
            }
            return;
        }
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL: {
            if (write->operand_count() < 2u) {
                add_error_at(instruction,
                             "commit_procedural needs a distance operand");
                return;
            }
            auto distance = emit_value(write->operand(1u));
            if (!distance) {
                add_error_at(instruction,
                             "the procedural hit distance is not available");
                return;
            }
            // `_CommitProceduralT`: `local_t = dist - t_min`, and the hit is only
            // committed when `local_t >= 0 && local_t < CommittedRayT()` (ordered
            // comparisons, so NaN is rejected). DXIL has no rejecting form of
            // `CommitProceduralPrimitiveHit`, so the range test is a branch.
            auto f32 = _builder.make_float_type(32u);
            auto local_t = _builder.create_bin_op(luisa::dxil::BinaryOp::FSub,
                                                  distance, state->tmin);
            auto committed_t = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_CommittedRayT, f32, handle_span);
            if (!local_t || !committed_t) {
                add_error_at(instruction,
                             "failed to compute the procedural hit range");
                return;
            }
            auto nonnegative = _builder.create_cmp(luisa::dxil::CmpPred::FCmpOGE,
                                                  local_t,
                                                  _builder.make_float_constant(0.0f));
            auto below_committed = _builder.create_cmp(luisa::dxil::CmpPred::FCmpOLT,
                                                       local_t, committed_t);
            auto in_range = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                  nonnegative, below_committed);
            if (!in_range) {
                add_error_at(instruction,
                             "failed to combine the procedural hit range");
                return;
            }
            auto function_id = _current_scope == nullptr ?
                                   luisa::dxil::FunctionId{} :
                                   _current_scope->function_id;
            auto commit_block = _builder.make_block(function_id,
                                                   "rq_commit_procedural");
            auto merge_block = _builder.make_block(function_id, "rq_commit_merge");
            if (!commit_block || !merge_block) {
                add_error_at(instruction, "failed to create the commit blocks");
                return;
            }
            _builder.create_cond_branch(in_range, commit_block, merge_block);
            _builder.set_build_point(commit_block);
            std::array<luisa::dxil::ValueId, 2u> commit_args{handle, local_t};
            auto committed = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_CommitProceduralPrimitiveHit,
                luisa::dxil::TypeId{},
                luisa::span<const luisa::dxil::ValueId>{commit_args.data(),
                                                        commit_args.size()});
            if (!committed) {
                add_error_at(instruction, "failed to commit the procedural hit");
                return;
            }
            _builder.create_branch(merge_block);
            _builder.set_build_point(merge_block);
            if (_current_xir_block != nullptr) {
                _block_exits.insert_or_assign(_current_xir_block, merge_block);
            }
            return;
        }
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_TERMINATE: {
            auto aborted = emit_inline_ray_query_op(
                luisa::dxil::DxilOpCode::RayQuery_Abort, luisa::dxil::TypeId{},
                handle_span);
            if (!aborted) {
                add_error_at(instruction, "failed to abort the ray query");
                return;
            }
            _builder.create_store(_builder.make_int_constant(32u, 0u),
                                  state->proceed_slot, 4u);
            return;
        }
    }
    add_error_at(instruction,
                 luisa::format("ray-query object write '{}' is not supported by the "
                               "native DXIL profile",
                               xir::to_string(op)));
}

}// namespace lc::dxil