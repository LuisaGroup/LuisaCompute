#include "raster.h"
#include "emit.h"
#include "../../xir/read_only_projection.h"

#include <array>
#include <algorithm>

#include <luisa/core/stl/format.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/unreachable.h>

#include "aggregate_index.h"
#include "ray_query_lifetime.h"

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

enum class ScalarKind : uint8_t {
    Bool,
    SignedInt,
    UnsignedInt,
    Float,
    // M4d-2: the software BF16 payload. `Type::is_float()` is true for it, but its
    // DXIL register type is an integer (`i16`), so it must never reach a path that
    // assumes an `f16`/`f32`/`f64` overload.
    BFloat16,
};

[[nodiscard]] ScalarKind scalar_kind(const Type *element) noexcept {
    switch (element->tag()) {
        case Type::Tag::BOOL: return ScalarKind::Bool;
        case Type::Tag::INT8:
        case Type::Tag::INT16:
        case Type::Tag::INT32:
        case Type::Tag::INT64: return ScalarKind::SignedInt;
        case Type::Tag::UINT8:
        case Type::Tag::UINT16:
        case Type::Tag::UINT32:
        case Type::Tag::UINT64: return ScalarKind::UnsignedInt;
        case Type::Tag::BFLOAT16: return ScalarKind::BFloat16;
        case Type::Tag::FLOAT16:
        case Type::Tag::FLOAT32:
        case Type::Tag::FLOAT64: return ScalarKind::Float;
        default: return ScalarKind::Float;
    }
}

// Index operand of a dynamic aggregate step, widened/truncated to the i32 GEP
// index width while preserving its non-negative value.
[[nodiscard]] luisa::dxil::ValueId to_gep_index(luisa::dxil::Builder &builder,
                                                luisa::dxil::ValueId value,
                                                const Type *type,
                                                uint32_t register_bits) noexcept {
    if (!value) { return {}; }
    auto i32 = builder.make_int_type(32u);
    if (register_bits == 32u) { return value; }
    if (register_bits == 0u) {
        // Unknown width: fall back to the declared byte width.
        register_bits = type == nullptr ? 0u : static_cast<uint32_t>(type->size()) * 8u;
        if (register_bits == 32u) { return value; }
    }
    if (register_bits < 32u) {
        auto op = type != nullptr && type->is_int() ? luisa::dxil::CastOp::SExt :
                                                      luisa::dxil::CastOp::ZExt;
        return builder.create_cast(op, value, i32);
    }
    if (register_bits > 32u) { return builder.create_cast(luisa::dxil::CastOp::Trunc, value, i32); }
    return {};
}

[[nodiscard]] bool decode_uint32_constant_bits(const xir::Value *value, uint32_t &bits) noexcept {
    if (value == nullptr || !value->isa<xir::Constant>()) { return false; }
    auto *constant = static_cast<const xir::Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    auto *element = type->is_vector() ? type->element() : type;
    if (!element->is_int32() && !element->is_uint32()) { return false; }
    auto *data = static_cast<const uint32_t *>(constant->data());
    auto first = data[0u];
    if (type->is_vector()) {
        for (auto i = 1u; i < type->dimension(); ++i) {
            if (data[i] != first) { return false; }
        }
    }
    bits = first;
    return true;
}

[[nodiscard]] bool uint32_scalar_upper_bound(const xir::Value *value, uint32_t &bound) noexcept {
    if (value == nullptr) { return false; }
    auto bits = uint32_t{0u};
    if (decode_uint32_constant_bits(value, bits)) {
        bound = bits;
        return true;
    }
    if (!value->isa<xir::ArithmeticInst>()) { return false; }
    auto *arith = static_cast<const xir::ArithmeticInst *>(value);
    if (arith->operand_count() != 2u || arith->type() == nullptr ||
        !arith->type()->is_uint32()) {
        return false;
    }
    auto lhs = uint32_t{0u};
    auto rhs = uint32_t{0u};
    switch (arith->op()) {
        case xir::ArithmeticOp::BINARY_BIT_AND:
            if (decode_uint32_constant_bits(arith->operand(1u), lhs)) {
                bound = lhs;
                return true;
            }
            if (decode_uint32_constant_bits(arith->operand(0u), lhs)) {
                bound = lhs;
                return true;
            }
            return false;
        case xir::ArithmeticOp::BINARY_MUL: {
            if (!uint32_scalar_upper_bound(arith->operand(0u), lhs) ||
                !uint32_scalar_upper_bound(arith->operand(1u), rhs)) {
                return false;
            }
            auto product = static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs);
            if (product > 0xffffffffull) { return false; }
            bound = static_cast<uint32_t>(product);
            return true;
        }
        case xir::ArithmeticOp::BINARY_ADD: {
            if (!uint32_scalar_upper_bound(arith->operand(0u), lhs) ||
                !uint32_scalar_upper_bound(arith->operand(1u), rhs)) {
                return false;
            }
            auto sum = static_cast<uint64_t>(lhs) + static_cast<uint64_t>(rhs);
            if (sum > 0xffffffffull) { return false; }
            bound = static_cast<uint32_t>(sum);
            return true;
        }
        case xir::ArithmeticOp::BINARY_SHIFT_LEFT: {
            if (!uint32_scalar_upper_bound(arith->operand(0u), lhs) ||
                !decode_uint32_constant_bits(arith->operand(1u), rhs) ||
                rhs >= 32u) {
                return false;
            }
            auto shifted = static_cast<uint64_t>(lhs) << rhs;
            if (shifted > 0xffffffffull) { return false; }
            bound = static_cast<uint32_t>(shifted);
            return true;
        }
        default: return false;
    }
}

struct DxilBitfieldExtractPlan {
    enum class Kind : uint8_t { SignedShift, UnsignedMask } kind{};
    const xir::Value *base{nullptr};
    const xir::Value *offset{nullptr};
    uint32_t count{0u};
    const xir::Instruction *producer{nullptr};
    [[nodiscard]] explicit operator bool() const noexcept {
        return base != nullptr;
    }
};

[[nodiscard]] DxilBitfieldExtractPlan plan_dxil_signed_shift_extract(
    const xir::ArithmeticInst *inst) noexcept {
    if (inst == nullptr ||
        inst->op() != xir::ArithmeticOp::BINARY_SHIFT_RIGHT ||
        inst->operand_count() != 2u || inst->type() == nullptr ||
        inst->type()->is_matrix() || inst->type()->is_array() ||
        inst->type()->is_structure()) {
        return {};
    }
    auto *element = inst->type()->is_vector() ? inst->type()->element() : inst->type();
    if (element == nullptr || element->tag() != Type::Tag::INT32) { return {}; }
    if (inst->operand(0u) == nullptr || inst->operand(0u)->type() != inst->type()) {
        return {};
    }
    auto amount = uint32_t{0u};
    if (!decode_uint32_constant_bits(inst->operand(1u), amount) ||
        amount == 0u || amount >= 32u) {
        return {};
    }
    auto *lhs = inst->operand(0u);
    if (!lhs->isa<xir::ArithmeticInst>()) { return {}; }
    auto *shift_left = static_cast<const xir::ArithmeticInst *>(lhs);
    if (shift_left->op() != xir::ArithmeticOp::BINARY_SHIFT_LEFT ||
        shift_left->operand_count() != 2u ||
        shift_left->type() != inst->type() ||
        shift_left->operand(0u) == nullptr ||
        shift_left->operand(0u)->type() != inst->type()) {
        return {};
    }
    auto lhs_amount = uint32_t{0u};
    if (!decode_uint32_constant_bits(shift_left->operand(1u), lhs_amount) ||
        lhs_amount != amount) {
        return {};
    }
    return {.kind = DxilBitfieldExtractPlan::Kind::SignedShift,
            .base = shift_left->operand(0u),
            .offset = nullptr,
            .count = 32u - amount,
            .producer = shift_left};
}

[[nodiscard]] DxilBitfieldExtractPlan plan_dxil_unsigned_shift_mask_extract(
    const xir::ArithmeticInst *inst) noexcept {
    if (inst == nullptr ||
        inst->op() != xir::ArithmeticOp::BINARY_BIT_AND ||
        inst->operand_count() != 2u || inst->type() == nullptr ||
        !inst->type()->is_uint32()) {
        return {};
    }
    auto mask = uint32_t{0u};
    const xir::Value *shifted = nullptr;
    auto mask_seen = false;
    for (auto i = 0u; i < 2u; ++i) {
        auto bits = uint32_t{0u};
        auto *candidate = inst->operand(i);
        if (decode_uint32_constant_bits(candidate, bits)) {
            if (mask_seen || bits == 0u || (bits & (bits + 1u)) != 0u) {
                return {};
            }
            mask_seen = true;
            mask = bits;
        } else {
            if (shifted != nullptr) { return {}; }
            shifted = candidate;
        }
    }
    if (!mask_seen || shifted == nullptr || shifted->isa<xir::Constant>() ||
        !shifted->isa<xir::ArithmeticInst>() ||
        shifted->type() != inst->type()) {
        return {};
    }
    auto *shift = static_cast<const xir::ArithmeticInst *>(shifted);
    if (shift->op() != xir::ArithmeticOp::BINARY_SHIFT_RIGHT ||
        shift->operand_count() != 2u || shift->type() != inst->type() ||
        shift->operand(0u) == nullptr ||
        shift->operand(0u)->type() != inst->type() ||
        shift->operand(1u) == nullptr ||
        shift->operand(1u)->type() != inst->type()) {
        return {};
    }
    auto count = 0u;
    for (auto m = mask; (m & 1u) != 0u; m >>= 1u) { ++count; }
    if (count == 0u || count >= 32u) { return {}; }
    auto offset_bound = uint32_t{0u};
    if (!uint32_scalar_upper_bound(shift->operand(1u), offset_bound) ||
        static_cast<uint64_t>(offset_bound) + count > 32u) {
        return {};
    }
    return {.kind = DxilBitfieldExtractPlan::Kind::UnsignedMask,
            .base = shift->operand(0u),
            .offset = shift->operand(1u),
            .count = count,
            .producer = shift};
}

[[nodiscard]] const xir::Instruction *single_instruction_user(
    const xir::Instruction *inst) noexcept {
    const xir::Instruction *user = nullptr;
    for (auto *use : inst->use_list()) {
        auto *candidate = use->user();
        if (candidate == nullptr || !candidate->isa<xir::Instruction>()) {
            return nullptr;
        }
        auto *candidate_inst = static_cast<const xir::Instruction *>(candidate);
        if (user != nullptr) { return nullptr; }
        user = candidate_inst;
    }
    return user;
}

[[nodiscard]] bool is_dxil_folded_bitfield_producer(
    const xir::ArithmeticInst *inst) noexcept {
    if (inst == nullptr) { return false; }
    auto *user = single_instruction_user(inst);
    if (user == nullptr || !user->isa<xir::ArithmeticInst>()) { return false; }
    auto *consumer = static_cast<const xir::ArithmeticInst *>(user);
    if (inst->op() == xir::ArithmeticOp::BINARY_SHIFT_LEFT) {
        auto plan = plan_dxil_signed_shift_extract(consumer);
        return plan && plan.producer == inst;
    }
    if (inst->op() == xir::ArithmeticOp::BINARY_SHIFT_RIGHT) {
        auto plan = plan_dxil_unsigned_shift_mask_extract(consumer);
        return plan && plan.producer == inst;
    }
    return false;
}

}// namespace

luisa::dxil::ValueId DxilCodegenContext::emit_instruction(const xir::Instruction *instruction) noexcept {
    using Tag = xir::DerivedInstructionTag;
    if (!instruction || !_current_scope || !_builder.build_point() || _builder.is_current_block_terminated()) {
        add_error("codegen", "invalid instruction or terminated insertion block");
        return {};
    }
    auto tag = instruction->derived_instruction_tag();
    if (_shader_model.kind != luisa::dxil::ShaderKind::Pixel || (tag != Tag::RESOURCE_WRITE && tag != Tag::ATOMIC)) {
        return emit_instruction_body(instruction);
    }
    // Guard the entire cooperative expansion once, including every f16/f32 CAS loop.
    auto guard = _raster && _raster->info.discard;
    if (tag == Tag::RESOURCE_WRITE) {
        auto op = static_cast<const xir::ResourceWriteInst *>(instruction)->op();
        guard |= op == xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE ||
                 op == xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE;
    }
    if (!guard) { return emit_instruction_body(instruction); }
    auto function = _current_scope->function_id;
    auto before = _builder.build_point();
    auto helper = emit_is_pixel_helper_lane();
    if (!function || !helper) { add_error_at(instruction, "failed to check pixel helper lane"); return {}; }
    auto active = _builder.make_block(function, "uav_active");
    auto done = _builder.make_block(function, "uav_done");
    if (!active || !done) { add_error_at(instruction, "failed to create pixel write blocks"); return {}; }
    _builder.create_cond_branch(helper, done, active);
    _builder.set_build_point(active);
    auto result = emit_instruction_body(instruction);
    auto tail = _builder.build_point();
    if (has_errors()) { return {}; }
    if (!tail || _builder.is_current_block_terminated()) {
        add_error_at(instruction, "invalid pixel write continuation");
        return {};
    }
    _builder.create_branch(done);
    _builder.set_build_point(done);
    if (_current_xir_block) { _block_exits.insert_or_assign(_current_xir_block, done); }
    if (!result) { return {}; }
    auto type = instruction->type();
    if (!type) { add_error_at(instruction, "pixel write result has no type"); return {}; }
    auto phi = _builder.create_phi(_types.register_type(type), 2u, "active_result");
    auto zero = _types.zero(type);
    if (!phi || !zero) { add_error_at(instruction, "invalid pixel write result"); return {}; }
    _builder.add_phi_incoming(phi, zero, before);
    _builder.add_phi_incoming(phi, result, tail);
    return phi;
}

luisa::dxil::ValueId DxilCodegenContext::emit_instruction_body(
    const xir::Instruction *instruction) noexcept {
    switch (instruction->derived_instruction_tag()) {
        case xir::DerivedInstructionTag::ALLOCA: {
            // Every alloca is predeclared in the function prologue, so reaching
            // this case means the value map was not populated.
            // M4c: a LOCAL alloca of an opaque ray-query object has no DXIL memory
            // form; the object is the query state registered by its initializer (and
            // by the store that binds it), so the alloca itself emits nothing.
            auto *alloca_type = static_cast<const xir::AllocaInst *>(instruction)->type();
            if (is_dxil_ray_query_type(alloca_type)) { return {}; }
            if (auto it = _values.find(instruction); it != _values.end()) {
                return it->second;
            }
            add_error_at(instruction,
                         "the alloca was not declared in the function prologue");
            return {};
        }
        case xir::DerivedInstructionTag::LOAD: {
            auto *load = static_cast<const xir::LoadInst *>(instruction);
            auto it = _addresses.find(load->variable());
            if (it == _addresses.end()) {
                add_error_at(instruction,
                             "the load pointer is not rooted in a declared local or "
                             "thread-group object");
                return {};
            }
            auto &address = it->second;
            auto value = emit_load_value(address, load->type(), address.constant_bytes);
            if (!value) {
                add_error_at(instruction,
                             luisa::format("failed to load '{}' from memory",
                                           load->type() == nullptr ? "<null>" :
                                                                     load->type()->description()));
            }
            return value;
        }
case xir::DerivedInstructionTag::STORE: {
              auto *store = static_cast<const xir::StoreInst *>(instruction);
              // M4c: a store of an opaque ray-query object into its LOCAL alloca is
              // the *binding* step of the object, not a memory write: DXIL has no
              // ray-query memory form, so the store only makes the query state of the
              // initializer reachable through the object value. The ray-query lifetime
              // validator proved the value is exactly one query initializer.
              auto *stored_type = store->value() == nullptr ?
                                      nullptr :
                                      store->value()->type();
              if (is_dxil_ray_query_type(stored_type)) {
                  auto state_it = _ray_queries.find(store->value());
                  if (state_it == _ray_queries.end()) {
                      add_error_at(instruction,
                                   "a ray-query object is bound before its initializer "
                                   "was emitted");
                      return {};
                  }
                  auto state = state_it->second;
                  _ray_queries.insert_or_assign(store->variable(), state);
                  return {};
              }
              auto it = _addresses.find(store->variable());
            if (it == _addresses.end()) {
                add_error_at(instruction,
                             "the store pointer is not rooted in a declared local or "
                             "thread-group object");
                return {};
            }
            auto center = _values.find(store->value());
            if (center == _values.end()) {
                add_error_at(instruction, "the stored value is not available");
                return {};
            }
            auto &address = it->second;
            if (store->value()->derived_value_tag() ==
                    xir::DerivedValueTag::UNDEFINED &&
                address.kind == DxilAddress::Kind::Private) {
                // `Local<T>` declarations emit `store(alloca, Undefined)` as an
                // XIR lifetime marker (not a zero fill); skipping it avoids
                // emitting O(words) bulk zero-stores at every declaration site.
                return {};
            }
            emit_store_value(address, store->value()->type(), center->second,
                             address.constant_bytes);
            return {};
        }
        case xir::DerivedInstructionTag::GEP: {
            auto *gep = static_cast<const xir::GEPInst *>(instruction);
            auto *base_value = gep->base();
            auto base_it = _addresses.find(base_value);
            if (base_it == _addresses.end()) {
                add_error_at(instruction,
                             "the GEP base is not rooted in a declared local or "
                             "thread-group object");
                return {};
            }
            luisa::vector<const xir::Value *> indices;
            indices.reserve(gep->index_count());
            for (auto i = size_t{0u}; i < gep->index_count(); ++i) {
                indices.emplace_back(gep->index(i));
            }
            auto *base_type = base_value->type();
            auto walk = DxilAggregateWalk{};
            auto diagnostic = luisa::string{};
            auto &base_address = base_it->second;
            if (!plan_aggregate_index(base_type,
                                      luisa::span<const xir::Value *const>{indices.data(),
                                                                           indices.size()},
                                      gep->type(), base_address.layout, walk, diagnostic)) {
                add_error_at(instruction, luisa::format("invalid aggregate index: {}",
                                                        diagnostic));
                return {};
            }
            DxilAddress address = base_address;
            address.constant_bytes += walk.constant_byte_offset;
            auto alignment = base_address.alignment;
            for (auto &&step : walk.steps) {
                alignment = std::min(alignment, step.element_alignment);
                if (!step.dynamic) { continue; }
                if (address.is_buffer()) {
                    add_error_at(instruction,
                                 "a buffer address cannot be walked with a GEP; use a "
                                 "BUFFER_READ/BUFFER_WRITE");
                    return {};
                }
                if ((step.stride & 3u) != 0u) {
                    add_error_at(instruction,
                                 luisa::format("the dynamic stride {} of '{}' is not a "
                                               "whole number of 32-bit words",
                                               step.stride,
                                               step.level == nullptr ?
                                                   "<null>" :
                                                   step.level->description()));
                    return {};
                }
                auto index_value = emit_value(step.index_value);
                if (!index_value) {
                    add_error_at(instruction, "the dynamic GEP index is not available");
                    return {};
                }
index_value = to_gep_index(_builder, index_value, step.index_value->type(),
                                   _types.register_bit_width(step.index_value->type()));
                    if (!index_value) {
                        add_error_at(instruction, "the dynamic GEP index has no integer type");
                        return {};
                    }
                    // M4a: a dynamic array index can walk out of a local or
                    // thread-group object, and on DX such an access silently removes
                    // the whole device. The check runs on the *element* index, before
                    // it is scaled to whole 32-bit words.
                    if (is_debug_oob_check_enabled(_option) &&
                        step.level != nullptr && (step.level->is_array() || step.level->is_cooperative_vector())) {
                        emit_oob_guard(
                            index_value,
                            _builder.make_int_constant(32u, step.level->dimension()),
                            address.kind == DxilAddress::Kind::GroupShared ?
                                kDxOobKindSharedArray :
                                kDxOobKindPrivateArray);
                    }
                    auto word_stride = step.stride / 4u;
                if (word_stride != 1u) {
                    index_value = _builder.create_bin_op(
                        luisa::dxil::BinaryOp::Mul, index_value,
                        _builder.make_int_constant(32u, word_stride));
                }
                address.dynamic_words = static_cast<bool>(address.dynamic_words) ?
                                            _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                                                   address.dynamic_words,
                                                                   index_value) :
                                            index_value;
            }
            // Fold the constant part of the alignment proof.
            if (address.constant_bytes != 0u) {
                auto constant_alignment = address.constant_bytes & (~address.constant_bytes + 1u);
                alignment = std::min(alignment, constant_alignment);
            }
            address.alignment = alignment == 0u ? 1u : alignment;
            _addresses.emplace(instruction, address);
            // A GEP is an lvalue; the value handle only exists so a branch/PHI
            // referencing the pointer fails closed instead of silently aliasing.
            return address.base;
        }
        case xir::DerivedInstructionTag::ARITHMETIC: return emit_arithmetic(instruction);
        case xir::DerivedInstructionTag::CAST: return emit_cast(instruction);
        case xir::DerivedInstructionTag::RESOURCE_READ: {
            // Texture, bindless and buffer accesses share one instruction tag; the
            // operation decides which translation unit owns the emission.
            auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
            switch (read->op()) {
                case xir::ResourceReadOp::TEXTURE2D_READ:
                case xir::ResourceReadOp::TEXTURE3D_READ: return emit_texture_read(instruction);
                case xir::ResourceReadOp::BINDLESS_BUFFER_READ:
                case xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
                case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ:
                case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ:
                case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
                case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL:
                    return emit_bindless_read(instruction);
                case xir::ResourceReadOp::COOPERATIVE_MUL_ADD:
                case xir::ResourceReadOp::COOPERATIVE_MUL:
                case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOAD:
                case xir::ResourceReadOp::COOPERATIVE_VECTOR_SPLAT:
                case xir::ResourceReadOp::COOPERATIVE_VECTOR_CAST:
                case xir::ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD:
                    return emit_cooperative_read(instruction);
                default: return emit_buffer_read(instruction);
            }
        }
        case xir::DerivedInstructionTag::RESOURCE_WRITE: {
            auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
            switch (write->op()) {
                case xir::ResourceWriteOp::TEXTURE2D_WRITE:
                case xir::ResourceWriteOp::TEXTURE3D_WRITE:
                    emit_texture_write(instruction);
                    return {};
case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT:
          case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL:
              // M3c: the GPU-authored dispatch count/record write
              // (`indirect.cpp`).
              emit_indirect_dispatch_write(instruction);
              return {};
          // M4c: `_MeshInst` instance-record mutations (`ray_query.cpp`).
          case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
          case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
          case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
          case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID:
              emit_accel_write(instruction);
              return {};
          case xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE:
          case xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE:
          case xir::ResourceWriteOp::COOPERATIVE_VECTOR_STORE:
          case xir::ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE:
              emit_cooperative_write(instruction);
              return {};
          default:
              emit_buffer_write(instruction);
              return {};
            }
        }
        case xir::DerivedInstructionTag::RESOURCE_QUERY: {
            auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
            switch (query->op()) {
                case xir::ResourceQueryOp::TEXTURE2D_SIZE:
                case xir::ResourceQueryOp::TEXTURE3D_SIZE:
                case xir::ResourceQueryOp::TEXTURE2D_SAMPLE:
                case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL:
                case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD:
                case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
                case xir::ResourceQueryOp::TEXTURE3D_SAMPLE:
                case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL:
                case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD:
                case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
                    return emit_texture_query(instruction);
                case xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE:
                case xir::ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
              return emit_bindless_query(instruction);
          // M4c: hardware acceleration-structure queries.
          case xir::ResourceQueryOp::ACCEL_SIZE:
          case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM:
          case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
          case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK:
              return emit_accel_query(instruction);
          case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
          case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY:
              return emit_ray_tracing_trace(instruction);
          case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
          case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY:
              return emit_ray_query_init(instruction);
          default: return emit_resource_query(instruction);
            }
        }
        case xir::DerivedInstructionTag::BRANCH: {
            auto *branch = static_cast<const xir::BranchInst *>(instruction);
            auto target = block_id(branch->target_block());
            if (!target) {
                add_error_at(instruction, "the branch target is not reachable");
                return {};
            }
            _builder.create_branch(target);
            return {};
        }
        case xir::DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *branch = static_cast<const xir::ConditionalBranchInst *>(instruction);
            auto condition = emit_value(branch->condition());
            auto true_block = block_id(branch->true_block());
            auto false_block = block_id(branch->false_block());
            if (!condition || !true_block || !false_block) {
                add_error_at(instruction,
                             "the conditional branch operand or target is not available");
                return {};
            }
            if (branch->true_block() == branch->false_block()) {
                _builder.create_branch(true_block);
                return {};
            }
            _builder.create_cond_branch(condition, true_block, false_block);
            return {};
        }
        case xir::DerivedInstructionTag::RASTER_DISCARD:
            emit_raster_discard();
            return {};
        case xir::DerivedInstructionTag::RETURN:
            emit_return(instruction);
            return {};
        case xir::DerivedInstructionTag::UNREACHABLE:
            emit_unreachable(instruction);
            return {};
        case xir::DerivedInstructionTag::INDEXED_BRANCH:
            return emit_indexed_branch(instruction);
        case xir::DerivedInstructionTag::CALL:
            return emit_call(instruction);
        case xir::DerivedInstructionTag::PHI: {
            if (auto it = _values.find(instruction); it != _values.end()) {
                return it->second;
            }
            add_error_at(instruction, "the PHI node was not pre-created");
            return {};
        }
        case xir::DerivedInstructionTag::ASSUME: {
            // Optimization-only hint: ignoring it preserves every defined result.
            return {};
        }
        case xir::DerivedInstructionTag::ATOMIC:
            return emit_atomic(instruction);
        case xir::DerivedInstructionTag::THREAD_GROUP:
            return _raster ? emit_raster_op(instruction) : emit_thread_group_op(instruction);
        case xir::DerivedInstructionTag::CLOCK:
            return emit_clock(instruction);
case xir::DerivedInstructionTag::ASSERT: {
            // M4a: a debug assertion prints and aborts the invocation; without
            // `enable_debug_info` it is the documented release no-op.
            return emit_assert(instruction);
        }
case xir::DerivedInstructionTag::PRINT: {
              // M4a: one record per print site in the printer payload.
              return emit_print(instruction);
          }
          // M4c: the stateful inline-ray-query state machine (`ray_query.cpp`).
          case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
              return emit_ray_query_object_read(instruction);
          case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
              emit_ray_query_object_write(instruction);
              return {};
        default: break;
    }
    auto tag = instruction->derived_instruction_tag();
    auto info = classify_instruction_tag(tag);
    add_error_at(instruction, info.known() ?
                                  luisa::format("'{}' is not supported by the native "
                                                "DXIL profile: {}",
                                                xir::to_string(tag), info.reason) :
                                  luisa::format("unknown instruction tag {}",
                                                static_cast<uint32_t>(tag)));
    return {};
}

luisa::dxil::ValueId DxilCodegenContext::emit_arithmetic(
    const xir::Instruction *instruction) noexcept {
      auto *arith = static_cast<const xir::ArithmeticInst *>(
          instruction);
      auto op = arith->op();
      if (op == xir::ArithmeticOp::EXPECT) {
          // EXPECT returns operand(0) verbatim; expected is a hint only.
          auto value = emit_value(arith->operand(0u));
          if (!value) {
              add_error_at(instruction, "the EXPECT value operand is not available");
          }
          return value;
      }
    if ((op == xir::ArithmeticOp::BINARY_SHIFT_LEFT ||
         op == xir::ArithmeticOp::BINARY_SHIFT_RIGHT) &&
        is_dxil_folded_bitfield_producer(arith)) {
        return {};
    }
    switch (op) {
        case xir::ArithmeticOp::AGGREGATE:
        case xir::ArithmeticOp::SHUFFLE:
        case xir::ArithmeticOp::EXTRACT:
        case xir::ArithmeticOp::INSERT: return emit_aggregate_op(instruction);
        default: break;
    }
    // The M2c extension tables own the whole math/matrix surface; they run before
    // the scalar-representability check because a matrix result is intentionally
    // outside it.
    if (is_matrix_arithmetic_op(op)) { return emit_matrix_arithmetic(instruction); }
    // A matrix `select` stays outside the scalar-representability gate below: the
    // matrix is an SSA aggregate and is selected column by column.
    if (op == xir::ArithmeticOp::SELECT &&
        arith->type() != nullptr && arith->type()->is_matrix()) {
        return emit_matrix_select(instruction);
    }
    if (op == xir::ArithmeticOp::SELECT && arith->type() != nullptr &&
        (arith->type()->is_structure() || arith->type()->is_array())) {
        auto when_false = emit_value(arith->operand(0u));
        auto when_true = emit_value(arith->operand(1u));
        auto condition = emit_value(arith->operand(2u));
        if (when_false && when_true && condition) {
            // The low-level pipeline projects aggregate selects and phis to
            // the requested scalar components before DXIL validation.
            return _builder.create_select(condition, when_true, when_false);
        }
        add_error_at(instruction, "the aggregate select operand is not available");
        return {};
    }
    if (is_math_arithmetic_op(op)) { return emit_math_arithmetic(instruction); }
    auto *type = arith->type();
    auto *element = dxil_scalar_element(type);
    if (element == nullptr || !is_dxil_value_type(type) || type->is_matrix() ||
        type->is_array() || type->is_cooperative_vector() || type->is_structure()) {
        add_error_at(instruction,
                     luisa::format("arithmetic result type '{}' is not representable: {}",
                                   type == nullptr ? "<null>" : type->description(),
                                   dxil_type_rejection_reason(type)));
        return {};
    }
    auto kind = scalar_kind(element);
    auto is_float = kind == ScalarKind::Float;
    auto is_signed = kind == ScalarKind::SignedInt;
    auto lane_count = dxil_lane_count(type);
    auto op_is_max = op == xir::ArithmeticOp::MAX;
    // M4d-1: an 8-bit result must stay in the canonical register form of the mode.
    // In the emulated (`i32`) mode every arithmetic result is re-normalized; a native
    // `i8` operation wraps at eight bits by construction, so the helper is the
    // identity there.
    auto is_byte = dxil_is_8bit_integer(element);
    auto normalize = [&](luisa::dxil::ValueId value) noexcept {
        return is_byte ? normalize_emulated_i8(value, type) : value;
    };

    auto operand = [&](size_t index) noexcept {
        return index < arith->operand_count() ? emit_value(arith->operand(index)) :
                                                luisa::dxil::ValueId{};
    };
    // The zero operand belongs to a *scalar* lane operation (`create_cmp` rejects a
    // vector constant against one extracted lane), so it is the element constant, not
    // the vector constant of the declared result type.
    auto zero = [&]() noexcept { return _types.zero(element); };
    auto binary = [&](luisa::dxil::BinaryOp float_op,
                      luisa::dxil::BinaryOp signed_op,
                      luisa::dxil::BinaryOp unsigned_op) noexcept {
        auto lhs = operand(0u);
        auto rhs = operand(1u);
        if (!lhs || !rhs) {
            add_error_at(instruction, "the arithmetic operand is not available");
            return luisa::dxil::ValueId{};
        }
        auto selected = is_float ? float_op : (is_signed ? signed_op : unsigned_op);
        return _builder.create_bin_op(selected, lhs, rhs);
    };
    // Scalar DXIL type of the declared element, i.e. the overload every `dx.op.*`
    // intrinsic below needs (they never take vector operands).
    auto scalar_dxil_type = _types.register_type(element);
    // Applies `scalar_op` to every lane of `value` and reassembles the result, so
    // the intrinsic helpers stay valid for one- to four-lane vectors.
    auto lane_map = [&](auto &&scalar_op, luisa::dxil::ValueId value) -> luisa::dxil::ValueId {
        if (!value) { return {}; }
        if (lane_count <= 1u) { return scalar_op(value); }
        luisa::vector<luisa::dxil::ValueId> lanes;
        lanes.reserve(lane_count);
        for (auto i = 0u; i < lane_count; ++i) {
            auto lane = _builder.create_extract_element(
                value, _builder.make_int_constant(32u, i));
            if (!lane) {
                add_error_at(instruction, "failed to extract an arithmetic lane");
                return {};
            }
            lanes.emplace_back(scalar_op(lane));
        }
        return assemble_lanes(type, luisa::span<const luisa::dxil::ValueId>{
                                         lanes.data(), lanes.size()});
    };
    auto compare = [&](luisa::dxil::CmpPred float_pred,
                       luisa::dxil::CmpPred signed_pred,
                       luisa::dxil::CmpPred unsigned_pred) noexcept {
        if (arith->operand_count() < 2u) {
            add_error_at(instruction, "the comparison needs two operands");
            return luisa::dxil::ValueId{};
        }
        auto *operand_type = arith->operand(0u) == nullptr ?
                                 nullptr :
                                 arith->operand(0u)->type();
        auto *operand_element = dxil_scalar_element(operand_type);
        if (operand_element == nullptr) {
            add_error_at(instruction, "the comparison operand has no scalar element");
            return luisa::dxil::ValueId{};
        }
        auto lhs = operand(0u);
        auto rhs = operand(1u);
        if (!lhs || !rhs) {
            add_error_at(instruction, "the comparison operand is not available");
            return luisa::dxil::ValueId{};
        }
        auto operand_kind = scalar_kind(operand_element);
        // M4d-2: a `bfloat16` comparison is an ordered binary32 comparison of the
        // widened operands (the payload has no `i16` compare contract).
        if (operand_kind == ScalarKind::BFloat16) {
            auto wide_lhs = emit_bf16_to_f32(lhs, operand_type);
            auto wide_rhs = emit_bf16_to_f32(rhs, operand_type);
            if (!wide_lhs || !wide_rhs) {
                add_error_at(instruction, "failed to widen a bfloat16 comparison operand");
                return luisa::dxil::ValueId{};
            }
            return _builder.create_cmp(float_pred, wide_lhs, wide_rhs);
        }
        auto predicate = operand_kind == ScalarKind::Float ?
                             float_pred :
                             (operand_kind == ScalarKind::SignedInt ? signed_pred :
                                                                      unsigned_pred);
        return _builder.create_cmp(predicate, lhs, rhs);
    };

    // -----------------------------------------------------------------------
    // M4d-2: the software BF16 payload (`bfloat16`, `bfloat162/3/4`)
    // -----------------------------------------------------------------------
    // DXIL has no `bfloat16_t`, so an arithmetic result of that type widens both
    // operands to binary32, computes there and narrows back through
    // `emit_f32_to_bf16` (exact RNE, quiet NaN). The sign-only operations stay in
    // the 16-bit payload so they are bit-exact (`-0.0`, NaN payloads).
    if (kind == ScalarKind::BFloat16) {
        auto bf16_lane = [&](luisa::dxil::ValueId lane,
                             luisa::dxil::BinaryOp lane_op,
                             uint16_t mask) noexcept -> luisa::dxil::ValueId {
            return _builder.create_bin_op(lane_op, lane,
                                          _builder.make_int_constant(16u, mask, true));
        };
        if (op == xir::ArithmeticOp::UNARY_MINUS) {
            auto value = operand(0u);
            if (!value) {
                add_error_at(instruction, "the negation operand is not available");
                return {};
            }
            return lane_map([&](luisa::dxil::ValueId lane) noexcept {
                return bf16_lane(lane, luisa::dxil::BinaryOp::Xor, 0x8000u);
            }, value);
        }
        if (op == xir::ArithmeticOp::ABS) {
            auto value = operand(0u);
            if (!value) {
                add_error_at(instruction, "the abs operand is not available");
                return {};
            }
            return lane_map([&](luisa::dxil::ValueId lane) noexcept {
                return bf16_lane(lane, luisa::dxil::BinaryOp::And, 0x7fffu);
            }, value);
        }
        auto widen_binary = [&](luisa::dxil::BinaryOp wide_op) noexcept {
            auto lhs = operand(0u);
            auto rhs = operand(1u);
            if (!lhs || !rhs) {
                add_error_at(instruction, "the arithmetic operand is not available");
                return luisa::dxil::ValueId{};
            }
            auto wide_lhs = emit_bf16_to_f32(lhs, type);
            auto wide_rhs = emit_bf16_to_f32(rhs, type);
            if (!wide_lhs || !wide_rhs) {
                add_error_at(instruction, "failed to widen a bfloat16 operand");
                return luisa::dxil::ValueId{};
            }
            auto wide = _builder.create_bin_op(wide_op, wide_lhs, wide_rhs);
            if (!wide) { return luisa::dxil::ValueId{}; }
            return emit_f32_to_bf16(wide, type);
        };
        switch (op) {
            case xir::ArithmeticOp::BINARY_ADD:
                return widen_binary(luisa::dxil::BinaryOp::FAdd);
            case xir::ArithmeticOp::BINARY_SUB:
                return widen_binary(luisa::dxil::BinaryOp::FSub);
            case xir::ArithmeticOp::BINARY_MUL:
                return widen_binary(luisa::dxil::BinaryOp::FMul);
            case xir::ArithmeticOp::BINARY_DIV:
                return widen_binary(luisa::dxil::BinaryOp::FDiv);
            // The exact C `fmod` of the widened operands (`emit_float_remainder`
            // widens and narrows a BF16 result itself).
            case xir::ArithmeticOp::BINARY_MOD: return emit_float_remainder(instruction);
            case xir::ArithmeticOp::MIN:
            case xir::ArithmeticOp::MAX: {
                auto lhs = operand(0u);
                auto rhs = operand(1u);
                if (!lhs || !rhs) {
                    add_error_at(instruction, "the min/max operand is not available");
                    return {};
                }
                auto wide_lhs = emit_bf16_to_f32(lhs, type);
                auto wide_rhs = emit_bf16_to_f32(rhs, type);
                if (!wide_lhs || !wide_rhs) {
                    add_error_at(instruction, "failed to widen a bfloat16 min/max operand");
                    return {};
                }
                // `dx.op.fmin`/`fmax` are the C `fmin`/`fmax` contract (a lone NaN
                // yields the numeric operand), exactly like the f16/f32 path.
                auto wide_op = op == xir::ArithmeticOp::MAX ?
                                   luisa::dxil::DxilOpCode::FMax :
                                   luisa::dxil::DxilOpCode::FMin;
                auto f32 = _builder.make_float_type(32u);
                auto min_max_lane = [&](luisa::dxil::ValueId a,
                                        luisa::dxil::ValueId b) noexcept -> luisa::dxil::ValueId {
                    std::array<luisa::dxil::ValueId, 2u> args{a, b};
                    return _builder.create_dxil_op(
                        wide_op, f32, luisa::span<const luisa::dxil::ValueId>{args.data(), args.size()});
                };
                luisa::dxil::ValueId wide;
                if (lane_count <= 1u) {
                    wide = min_max_lane(wide_lhs, wide_rhs);
                } else {
                    luisa::vector<luisa::dxil::ValueId> lanes;
                    lanes.reserve(lane_count);
                    for (auto i = 0u; i < lane_count; ++i) {
                        auto index = _builder.make_int_constant(32u, i);
                        auto a = _builder.create_extract_element(wide_lhs, index);
                        auto b = _builder.create_extract_element(wide_rhs, index);
                        if (!a || !b) {
                            add_error_at(instruction, "failed to extract a bfloat16 min/max lane");
                            return {};
                        }
                        auto lane = min_max_lane(a, b);
                        if (!lane) { return {}; }
                        lanes.emplace_back(lane);
                    }
                    wide = assemble_lanes(_builder.make_vector_type(f32, lane_count),
                                          luisa::span<const luisa::dxil::ValueId>{lanes.data(),
                                                                                  lanes.size()});
                }
                if (!wide) {
                    add_error_at(instruction, "failed to emit a bfloat16 min/max");
                    return {};
                }
                return emit_f32_to_bf16(wide, type);
            }
            default: break;
        }
    }


    switch (op) {
        case xir::ArithmeticOp::UNARY_MINUS: {
            auto value = operand(0u);
            if (!value) {
                add_error_at(instruction, "the negation operand is not available");
                return {};
            }
            if (kind == ScalarKind::Bool) {
                add_error_at(instruction, "a boolean value cannot be negated");
                return {};
            }
            return normalize(_builder.create_unary_op(
                is_float ? luisa::dxil::UnaryOp::FNeg : luisa::dxil::UnaryOp::Neg,
                value));
        }
        case xir::ArithmeticOp::UNARY_BIT_NOT: {
            auto value = operand(0u);
            if (!value) {
                add_error_at(instruction, "the bitwise-not operand is not available");
                return {};
            }
            return normalize(_builder.create_unary_op(luisa::dxil::UnaryOp::Not, value));
        }
        case xir::ArithmeticOp::BINARY_ADD:
            return normalize(binary(luisa::dxil::BinaryOp::FAdd, luisa::dxil::BinaryOp::Add,
                                    luisa::dxil::BinaryOp::Add));
        case xir::ArithmeticOp::BINARY_SUB:
            return normalize(binary(luisa::dxil::BinaryOp::FSub, luisa::dxil::BinaryOp::Sub,
                                    luisa::dxil::BinaryOp::Sub));
        case xir::ArithmeticOp::BINARY_MUL:
            return normalize(binary(luisa::dxil::BinaryOp::FMul, luisa::dxil::BinaryOp::Mul,
                                    luisa::dxil::BinaryOp::Mul));
        case xir::ArithmeticOp::BINARY_DIV:
            if (is_float && element->is_float16()) {
                // Binary16 division widens to binary32: native `fdiv half` lowers to
                // `fmul(a, rcp(b))` on D3D12 drivers, which overflows `rcp(b)` to
                // `+inf` for every subnormal binary16 divisor (`<= 2^-16`). All
                // binary16 subnormals are ordinary normal binary32 values, so
                // `fpext -> fdiv f32 -> fptrunc` is exact across the whole range.
                auto lhs = operand(0u);
                auto rhs = operand(1u);
                if (!lhs || !rhs) {
                    add_error_at(instruction, "the arithmetic operand is not available");
                    return {};
                }
                auto f32_scalar = _builder.make_float_type(32u);
                auto wide_type = lane_count > 1u ?
                                     _builder.make_vector_type(f32_scalar, lane_count) :
                                     f32_scalar;
                auto wide_lhs = _builder.create_cast(luisa::dxil::CastOp::FPExt, lhs, wide_type);
                auto wide_rhs = _builder.create_cast(luisa::dxil::CastOp::FPExt, rhs, wide_type);
                auto quotient = _builder.create_bin_op(luisa::dxil::BinaryOp::FDiv,
                                                       wide_lhs, wide_rhs);
                return _builder.create_cast(luisa::dxil::CastOp::FPTrunc, quotient,
                                            _types.register_type(type));
            }
            return normalize(binary(luisa::dxil::BinaryOp::FDiv, luisa::dxil::BinaryOp::SDiv,
                                    luisa::dxil::BinaryOp::UDiv));
        case xir::ArithmeticOp::BINARY_MOD:
            // The floating-point remainder is always the exact C `fmod`, never
            // `FRem` and never a reciprocal-multiply range reduction, in strict and
            // fast math mode alike (plan 04 §3.2 and §4).
            if (is_float) { return emit_float_remainder(instruction); }
            return normalize(binary(luisa::dxil::BinaryOp::SRem,
                                    luisa::dxil::BinaryOp::SRem,
                                    luisa::dxil::BinaryOp::URem));
        case xir::ArithmeticOp::BINARY_BIT_AND:
            if (auto bitfield = plan_dxil_unsigned_shift_mask_extract(arith)) {
                auto base = emit_value(bitfield.base);
                auto offset = emit_value(bitfield.offset);
                if (!base || !offset) {
                    add_error_at(instruction,
                                 "the bitfield extract operand is not available");
                    return {};
                }
                auto width = _builder.make_int_constant(32u, bitfield.count);
                std::array<luisa::dxil::ValueId, 3u> args{width, offset, base};
                return _builder.create_dxil_op(
                    luisa::dxil::DxilOpCode::Ubfe, scalar_dxil_type,
                    luisa::span<const luisa::dxil::ValueId>{args.data(), args.size()});
            }
            return binary(luisa::dxil::BinaryOp::And, luisa::dxil::BinaryOp::And,
                          luisa::dxil::BinaryOp::And);
        case xir::ArithmeticOp::BINARY_BIT_OR:
            return binary(luisa::dxil::BinaryOp::Or, luisa::dxil::BinaryOp::Or,
                          luisa::dxil::BinaryOp::Or);
        case xir::ArithmeticOp::BINARY_BIT_XOR:
            return binary(luisa::dxil::BinaryOp::Xor, luisa::dxil::BinaryOp::Xor,
                          luisa::dxil::BinaryOp::Xor);
        case xir::ArithmeticOp::BINARY_SHIFT_LEFT:
            // `x << s` on an 8-bit value: the low eight bits of the 32-bit shift are
            // exactly the 8-bit result, and the normalization discards the rest.
            return normalize(binary(luisa::dxil::BinaryOp::Shl, luisa::dxil::BinaryOp::Shl,
                                    luisa::dxil::BinaryOp::Shl));
        case xir::ArithmeticOp::BINARY_SHIFT_RIGHT:
            if (auto bitfield = plan_dxil_signed_shift_extract(arith)) {
                auto base = emit_value(bitfield.base);
                if (!base) {
                    add_error_at(instruction,
                                 "the bitfield extract operand is not available");
                    return {};
                }
                auto width = _builder.make_int_constant(32u, bitfield.count);
                auto offset = _builder.make_int_constant(32u, 0u);
                auto extract_lane = [&](luisa::dxil::ValueId lane) noexcept -> luisa::dxil::ValueId {
                    std::array<luisa::dxil::ValueId, 3u> args{width, offset, lane};
                    return _builder.create_dxil_op(
                        luisa::dxil::DxilOpCode::Ibfe, scalar_dxil_type,
                        luisa::span<const luisa::dxil::ValueId>{args.data(), args.size()});
                };
                return lane_map(extract_lane, base);
            }
            // A sign-extended `int8_t` keeps its sign bits under `ashr`, and a
            // zero-extended `uint8_t` keeps its zeros under `lshr`, so both stay
            // canonical; the normalize is still applied for symmetry and to make a
            // future change of the representation fail loudly.
            return normalize(binary(luisa::dxil::BinaryOp::AShr, luisa::dxil::BinaryOp::AShr,
                                    luisa::dxil::BinaryOp::LShr));
        case xir::ArithmeticOp::BINARY_LESS:
            return compare(luisa::dxil::CmpPred::FCmpOLT,
                           luisa::dxil::CmpPred::ICmpSLT,
                           luisa::dxil::CmpPred::ICmpULT);
        case xir::ArithmeticOp::BINARY_GREATER:
            return compare(luisa::dxil::CmpPred::FCmpOGT,
                           luisa::dxil::CmpPred::ICmpSGT,
                           luisa::dxil::CmpPred::ICmpUGT);
        case xir::ArithmeticOp::BINARY_LESS_EQUAL:
            return compare(luisa::dxil::CmpPred::FCmpOLE,
                           luisa::dxil::CmpPred::ICmpSLE,
                           luisa::dxil::CmpPred::ICmpULE);
        case xir::ArithmeticOp::BINARY_GREATER_EQUAL:
            return compare(luisa::dxil::CmpPred::FCmpOGE,
                           luisa::dxil::CmpPred::ICmpSGE,
                           luisa::dxil::CmpPred::ICmpUGE);
        case xir::ArithmeticOp::BINARY_EQUAL:
            return compare(luisa::dxil::CmpPred::FCmpOEQ,
                           luisa::dxil::CmpPred::ICmpEQ,
                           luisa::dxil::CmpPred::ICmpEQ);
        case xir::ArithmeticOp::BINARY_NOT_EQUAL:
            // `a != b` is true when either operand is NaN, i.e. unordered-not-equal.
            return compare(luisa::dxil::CmpPred::FCmpUNE,
                           luisa::dxil::CmpPred::ICmpNE,
                           luisa::dxil::CmpPred::ICmpNE);
        case xir::ArithmeticOp::SELECT: {
            // XIR SELECT operands are (false_value, true_value, condition).
            auto false_value = operand(0u);
            auto true_value = operand(1u);
            auto condition = operand(2u);
            if (!false_value || !true_value || !condition) {
                add_error_at(instruction, "the SELECT operand is not available");
                return {};
            }
            auto *condition_type = arith->operand_count() < 3u ||
                                           arith->operand(2u) == nullptr ?
                                       nullptr :
                                       arith->operand(2u)->type();
            if (dxil_lane_count(condition_type) <= 1u || lane_count <= 1u) {
                return _builder.create_select(condition, true_value, false_value);
            }
            luisa::vector<luisa::dxil::ValueId> lanes;
            lanes.reserve(lane_count);
            for (auto i = 0u; i < lane_count; ++i) {
                auto index = _builder.make_int_constant(32u, i);
                auto lane_condition = _builder.create_extract_element(condition, index);
                auto lane_true = _builder.create_extract_element(true_value, index);
                auto lane_false = _builder.create_extract_element(false_value, index);
                if (!lane_condition || !lane_true || !lane_false) {
                    add_error_at(instruction, "failed to extract a SELECT lane");
                    return {};
                }
                auto selected = _builder.create_select(lane_condition, lane_true,
                                                       lane_false);
                if (!selected) {
                    add_error_at(instruction, "failed to emit a SELECT lane");
                    return {};
                }
                lanes.emplace_back(selected);
            }
            return assemble_lanes(type, luisa::span<const luisa::dxil::ValueId>{
                                             lanes.data(), lanes.size()});
        }
        case xir::ArithmeticOp::ABS: {
            auto value = operand(0u);
            if (!value) {
                add_error_at(instruction, "the abs operand is not available");
                return {};
            }
            if (kind == ScalarKind::UnsignedInt) { return value; }
            if (kind == ScalarKind::Bool) {
                add_error_at(instruction, "a boolean value has no absolute value");
                return {};
            }
            if (is_float) {
                // `dx.op.unary(FAbs)` is the sign-bit clear, i.e. exactly C
                // `fabs`/`std::abs`, and holds the half/float/double overload.
                return lane_map([&](luisa::dxil::ValueId lane) noexcept {
                    return _builder.create_dxil_op(
                        luisa::dxil::DxilOpCode::FAbs, scalar_dxil_type,
                        luisa::span<const luisa::dxil::ValueId>{&lane, 1u});
                }, value);
            }
            return normalize(lane_map([&](luisa::dxil::ValueId lane) noexcept {
                auto negative = _builder.create_unary_op(luisa::dxil::UnaryOp::Neg, lane);
                auto is_negative = _builder.create_cmp(luisa::dxil::CmpPred::ICmpSLT,
                                                       lane, zero());
                return _builder.create_select(is_negative, negative, lane);
            }, value));
        }
        case xir::ArithmeticOp::MIN:
        case xir::ArithmeticOp::MAX: {
            auto lhs = operand(0u);
            auto rhs = operand(1u);
            if (!lhs || !rhs) {
                add_error_at(instruction, "the min/max operand is not available");
                return {};
            }
            if (is_byte) {
                // `dx.op.{i,u}{min,max}` has no `i8` overload (the core opcode table
                // only declares the i16/i32/i64 forms). Canonical operands make an
                // integer compare/select exact, and it needs no `dx.op` call at all.
                auto predicate = is_signed ?
                                     (op_is_max ? luisa::dxil::CmpPred::ICmpSGT :
                                                  luisa::dxil::CmpPred::ICmpSLT) :
                                     (op_is_max ? luisa::dxil::CmpPred::ICmpUGT :
                                                  luisa::dxil::CmpPred::ICmpULT);
                auto select_lane = [&](luisa::dxil::ValueId a,
                                       luisa::dxil::ValueId b) noexcept {
                    auto take_a = _builder.create_cmp(predicate, a, b);
                    if (!take_a) { return luisa::dxil::ValueId{}; }
                    return _builder.create_select(take_a, a, b);
                };
                if (lane_count <= 1u) { return select_lane(lhs, rhs); }
                luisa::vector<luisa::dxil::ValueId> lanes;
                lanes.reserve(lane_count);
                for (auto i = 0u; i < lane_count; ++i) {
                    auto index = _builder.make_int_constant(32u, i);
                    auto lane = select_lane(_builder.create_extract_element(lhs, index),
                                            _builder.create_extract_element(rhs, index));
                    if (!lane) { return {}; }
                    lanes.emplace_back(lane);
                }
                return assemble_lanes(type, luisa::span<const luisa::dxil::ValueId>{
                                                 lanes.data(), lanes.size()});
            }
            // The floating contract is C `fmin`/`fmax` (LLVM `minnum`/`maxnum`: a
            // lone NaN yields the numeric operand), which is exactly what
            // `dx.op.fmin`/`fmax` implement; the M1 compare/select form returned the
            // NaN for `min(3, NaN)`.
            auto op = is_float ? (op_is_max ? luisa::dxil::DxilOpCode::FMax :
                                                    luisa::dxil::DxilOpCode::FMin) :
                        is_signed ? (op_is_max ? luisa::dxil::DxilOpCode::IMax :
                                                       luisa::dxil::DxilOpCode::IMin) :
                                    (op_is_max ? luisa::dxil::DxilOpCode::UMax :
                                                       luisa::dxil::DxilOpCode::UMin);
            std::array<luisa::dxil::ValueId, 2u> args{lhs, rhs};
            if (lane_count <= 1u) {
                return _builder.create_dxil_op(
                    op, scalar_dxil_type,
                    luisa::span<const luisa::dxil::ValueId>{args.data(), args.size()});
            }
            luisa::vector<luisa::dxil::ValueId> lanes;
            lanes.reserve(lane_count);
            for (auto i = 0u; i < lane_count; ++i) {
                auto index = _builder.make_int_constant(32u, i);
                std::array<luisa::dxil::ValueId, 2u> lane_args{
                    _builder.create_extract_element(lhs, index),
                    _builder.create_extract_element(rhs, index)};
                if (!lane_args[0] || !lane_args[1]) {
                    add_error_at(instruction, "failed to extract a min/max lane");
                    return {};
                }
                lanes.emplace_back(_builder.create_dxil_op(
                    op, scalar_dxil_type,
                    luisa::span<const luisa::dxil::ValueId>{lane_args.data(),
                                                            lane_args.size()}));
            }
            return assemble_lanes(type, luisa::span<const luisa::dxil::ValueId>{
                                             lanes.data(), lanes.size()});
        }
        default: break;
    }
    auto info = classify_arithmetic_op(op);
    add_error_at(instruction, info.known() ?
                                  luisa::format("arithmetic op '{}' is not supported by "
                                                "the native DXIL profile: {}",
                                                xir::to_string(op), info.reason) :
                                  luisa::format("unknown arithmetic op {}",
                                                static_cast<uint32_t>(op)));
    return {};
}

// ---------------------------------------------------------------------------
// Aggregates: AGGREGATE / EXTRACT / INSERT / SHUFFLE
// ---------------------------------------------------------------------------
namespace {

// Constant lane indices of a SHUFFLE / EXTRACT / INSERT path.
[[nodiscard]] bool constant_chain(luisa::span<const xir::Value *const> values,
                                  luisa::vector<uint32_t> &indices) noexcept {
    indices.clear();
    for (auto *value : values) {
        auto index = uint32_t{0u};
        if (!dxil_constant_index(value, index)) { return false; }
        indices.emplace_back(index);
    }
    return true;
}

}// namespace

// Keep extraction-only arguments in the immutable byte-addressed
// root. Loading an entire array here would expand thousands of unused loads
// and force a private per-invocation copy for a dynamic subscript.
bool DxilCodegenContext::defer_argument_projection(const xir::Value *value, DxilAddress address) noexcept {
    if (!xir_codegen::extraction_only(value)) { return false; }
    _addresses.emplace(value, address);
    return true;
}

luisa::dxil::ValueId DxilCodegenContext::emit_aggregate_op(
    const xir::Instruction *instruction) noexcept {
    auto *arith = static_cast<const xir::ArithmeticInst *>(instruction);
    auto op = arith->op();
    auto *type = arith->type();
    auto operand = [&](size_t index) noexcept {
        return index < arith->operand_count() ? emit_value(arith->operand(index)) :
                                                luisa::dxil::ValueId{};
    };
    if (op == xir::ArithmeticOp::AGGREGATE) {
        if (type == nullptr) {
            add_error_at(instruction, "the aggregate has no result type");
            return {};
        }
        if (type->is_vector()) {
            auto lanes = type->dimension();
            if (arith->operand_count() != lanes) {
                add_error_at(instruction,
                             luisa::format("AGGREGATE of '{}' needs {} operands but the "
                                           "instruction has {}",
                                           type->description(), lanes,
                                           arith->operand_count()));
                return {};
            }
            luisa::vector<luisa::dxil::ValueId> values;
            values.reserve(lanes);
            for (auto i = 0u; i < lanes; ++i) {
                auto value = operand(i);
                if (!value) {
                    add_error_at(instruction, "an aggregate lane is not available");
                    return {};
                }
                values.emplace_back(value);
            }
            auto vector_type = _types.register_type(type);
            return assemble_lanes(vector_type, luisa::span<const luisa::dxil::ValueId>{
                                                   values.data(), values.size()});
        }
        // Matrix / array / structure: ordered insertion into an undef aggregate.
        auto count = type->is_matrix() || type->is_array() || type->is_cooperative_vector() ?
                         type->dimension() :
                         static_cast<uint32_t>(type->members().size());
        if (arith->operand_count() != count) {
            add_error_at(instruction,
                         luisa::format("AGGREGATE of '{}' needs {} operands but the "
                                       "instruction has {}",
                                       type->description(), count,
                                       arith->operand_count()));
            return {};
        }
        auto aggregate_type = _types.register_type(type);
        if (!aggregate_type) {
            add_error_at(instruction,
                         luisa::format("the aggregate type '{}' has no DXIL "
                                       "representation",
                                       type->description()));
            return {};
        }
        auto result = _builder.make_undef(aggregate_type);
        for (auto i = 0u; i < count; ++i) {
            auto value = operand(i);
            if (!value) {
                add_error_at(instruction, "an aggregate member is not available");
                return {};
            }
            result = insert_value_at(result, value, i);
            if (!result) {
                add_error_at(instruction, "failed to build an aggregate member");
                return {};
            }
        }
        return result;
    }
    if (op == xir::ArithmeticOp::SHUFFLE) {
        if (arith->operand_count() < 2u) {
            add_error_at(instruction, "SHUFFLE needs a base and at least one index");
            return {};
        }
        auto base = operand(0u);
        if (!base) {
            add_error_at(instruction, "the shuffle base is not available");
            return {};
        }
        luisa::vector<const xir::Value *> index_values;
        index_values.reserve(arith->operand_count() - 1u);
        for (auto i = 1u; i < arith->operand_count(); ++i) {
            index_values.emplace_back(arith->operand(i));
        }
        luisa::vector<uint32_t> indices;
        if (!constant_chain(luisa::span<const xir::Value *const>{index_values.data(),
                                                                 index_values.size()},
                            indices)) {
            add_error_at(instruction,
                         "SHUFFLE indices must be constant integers");
            return {};
        }
        luisa::vector<luisa::dxil::ValueId> lanes;
        lanes.reserve(indices.size());
        for (auto index : indices) {
            auto lane = _builder.create_extract_element(
                base, _builder.make_int_constant(32u, index));
            if (!lane) {
                add_error_at(instruction, "failed to extract a shuffle lane");
                return {};
            }
            lanes.emplace_back(lane);
        }
        if (lanes.size() == 1u) { return lanes.front(); }
        auto vector_type = _types.register_type(type);
        return assemble_lanes(vector_type, luisa::span<const luisa::dxil::ValueId>{
                                               lanes.data(), lanes.size()});
    }
    if (op == xir::ArithmeticOp::EXTRACT) {
        if (arith->operand_count() < 2u) {
            add_error_at(instruction, "EXTRACT needs a base and one index");
            return {};
        }
        if (_uniforms.raw_alignment) {
            auto it = _addresses.find(arith->operand(0u));
            if (it != _addresses.end() && it->second.kind == DxilAddress::Kind::ArgumentBlock) {
                auto address = it->second;
                luisa::fixed_vector<const xir::Value *, 4u> indices;
                for (auto i = 1u; i < arith->operand_count(); ++i) { indices.emplace_back(arith->operand(i)); }
                DxilAggregateWalk walk;
                luisa::string diagnostic;
                if (!plan_aggregate_index(arith->operand(0u)->type(), indices, type, address.layout, walk, diagnostic)) {
                    add_error_at(instruction, diagnostic);
                    return {};
                }
                address.constant_bytes += walk.constant_byte_offset;
                for (auto &&step : walk.steps) {
                    if (!step.dynamic) { continue; }
                    // Constant offsets are folded at the load. A variable
                    // index only preserves the factors shared by its stride.
                    address.alignment = std::min(address.alignment, step.stride & (0u - step.stride));
                    if (!step.index_value || !step.index_value->type()) {
                        add_error_at(instruction, "missing dynamic projection index");
                        return {};
                    }
                    auto t = step.index_value->type();
                    auto index = to_gep_index(_builder, emit_value(step.index_value), t, _types.register_bit_width(t));
                    if (!index) { add_error_at(instruction, "invalid dynamic projection index"); return {}; }
                    if (is_debug_oob_check_enabled(_option) && step.level &&
                        (step.level->is_array() || step.level->is_cooperative_vector())) {
                        emit_oob_guard(index, _builder.make_int_constant(32u, step.level->dimension()), kDxOobKindPrivateArray);
                    }
                    auto offset = _builder.create_bin_op(luisa::dxil::BinaryOp::Mul, index,
                                                         _builder.make_int_constant(32u, step.stride));
                    address.base = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, address.base, offset);
                }
                if (defer_argument_projection(instruction, address)) { return {}; }
                return emit_load_value(address, type, address.constant_bytes);
            }
        }
        auto base = operand(0u);
        if (!base) {
            add_error_at(instruction, "the extract base is not available");
            return {};
        }
        auto *base_type = arith->operand(0u)->type();
        luisa::vector<const xir::Value *> index_values;
        index_values.reserve(arith->operand_count() - 1u);
        auto dynamic = false;
        for (auto i = 1u; i < arith->operand_count(); ++i) {
            index_values.emplace_back(arith->operand(i));
            auto index = uint32_t{0u};
            if (!dxil_constant_index(arith->operand(i), index)) { dynamic = true; }
        }
        if (!dynamic) {
            // Constant path: a single extractvalue through the whole index chain.
            luisa::vector<uint32_t> indices;
            if (!constant_chain(luisa::span<const xir::Value *const>{index_values.data(),
                                                                     index_values.size()},
                                indices)) {
                add_error_at(instruction, "the extract index chain is not constant");
                return {};
            }
            auto current_type = base_type;
            auto current = base;
            for (auto index : indices) {
                if (current_type == nullptr) {
                    add_error_at(instruction, "the extract base has no type");
                    return {};
                }
                if (current_type->is_vector()) {
                    current = _builder.create_extract_element(
                        current, _builder.make_int_constant(32u, index));
                    current_type = current_type->element();
                } else {
                    auto array_type = std::array<uint32_t, 1u>{index};
                    current = _builder.create_extract_value(
                        current, luisa::span<const uint32_t>{array_type.data(),
                                                             array_type.size()});
                    auto *element = static_cast<const Type *>(nullptr);
                    auto byte_offset = uint32_t{0u};
                    if (!dxil_aggregate_member(current_type, index,
                                               DxilLayoutKind::Physical, byte_offset,
                                               element)) {
                        add_error_at(instruction, "invalid constant extract path");
                        return {};
                    }
                    current_type = element;
                }
                if (!current) {
                    add_error_at(instruction, "failed to extract an aggregate member");
                    return {};
                }
            }
            return current;
        }
        // Dynamic path: walk the constant prefix, then use one legal dynamic
        // element operation and continue with the remaining constant steps.
        auto walk = DxilAggregateWalk{};
        auto diagnostic = luisa::string{};
        if (!plan_aggregate_index(base_type,
                                  luisa::span<const xir::Value *const>{index_values.data(),
                                                                       index_values.size()},
                                  type, DxilLayoutKind::Physical, walk, diagnostic)) {
            add_error_at(instruction, luisa::format("invalid extract path: {}", diagnostic));
            return {};
        }
        auto dynamic_step = size_t{0u};
        for (auto i = size_t{0u}; i < walk.steps.size(); ++i) {
            if (walk.steps[i].dynamic) {
                dynamic_step = i;
                break;
            }
        }
        auto current = base;
        auto *current_type = base_type;
        luisa::vector<uint32_t> prefix;
        for (auto i = size_t{0u}; i < dynamic_step; ++i) {
            prefix.emplace_back(walk.steps[i].index);
        }
        if (!prefix.empty()) {
            auto indices = std::array<uint32_t, 1u>{0u};
            auto result = current;
            for (auto index : prefix) {
                if (current_type == nullptr) { break; }
                if (current_type->is_vector()) {
                    result = _builder.create_extract_element(
                        result, _builder.make_int_constant(32u, index));
                    current_type = current_type->element();
                } else {
                    indices[0] = index;
                    result = _builder.create_extract_value(
                        result, luisa::span<const uint32_t>{indices.data(), indices.size()});
                    auto byte_offset = uint32_t{0u};
                    auto *element = static_cast<const Type *>(nullptr);
                    if (!dxil_aggregate_member(current_type, index,
                                               DxilLayoutKind::Physical, byte_offset,
                                               element)) {
                        add_error_at(instruction, "invalid extract prefix");
                        return {};
                    }
                    current_type = element;
                }
                if (!result) {
                    add_error_at(instruction, "failed to extract an aggregate prefix");
                    return {};
                }
            }
            current = result;
        }
        auto &step = walk.steps[dynamic_step];
        auto index_value = emit_value(step.index_value);
        if (!index_value) {
            add_error_at(instruction, "the dynamic extract index is not available");
            return {};
        }
index_value = to_gep_index(_builder, index_value, step.index_value->type(),
                                           _types.register_bit_width(step.index_value->type()));
          if (!index_value) {
              add_error_at(instruction, "the dynamic extract index has no integer type");
              return {};
          }
          // M4a: a dynamic array index selects an element that may not exist. On DX an
          // out-of-range aggregate access silently removes the device, so the index is
          // checked before it is used (the vector-lane case is a register selection and
          // needs no guard).
          if (is_debug_oob_check_enabled(_option) &&
              step.level != nullptr && (step.level->is_array() || step.level->is_cooperative_vector())) {
              emit_oob_guard(index_value,
                             _builder.make_int_constant(32u, step.level->dimension()),
                             kDxOobKindPrivateArray);
          }
          if (step.kind == DxilAggregateStepKind::VectorLane) {
            // DXIL forbids surviving vector instructions, and LLVM's Scalarizer /
            // DxilEliminateVector cannot scalarize a dynamic `extractelement` index.
            // Lower dynamic vector lane extraction to a bounded constant-index
            // extractelement + select chain (2..4 lanes) that scalarizes cleanly.
            auto count = step.level->dimension();
            auto result = luisa::dxil::ValueId{};
            for (auto i = 0u; i < count; ++i) {
                auto candidate = _builder.create_extract_element(
                    current, _builder.make_int_constant(32u, i));
                if (!candidate) {
                    add_error_at(instruction, "failed to extract a vector lane");
                    return {};
                }
                if (!result) {
                    result = candidate;
                    continue;
                }
                auto matches = _builder.create_cmp(
                    luisa::dxil::CmpPred::ICmpEQ, index_value,
                    _builder.make_int_constant(32u, i));
                result = _builder.create_select(matches, candidate, result);
                if (!result) {
                    add_error_at(instruction, "failed to select a vector lane");
                    return {};
                }
            }
            current = result;
            current_type = step.element;
        } else {
            // Array or matrix column: a bounded select chain over small SSA
            // aggregates, or a function-entry word-granular scratch alloca for
            // larger arrays (> 64 elements).
            auto count = step.level->dimension();
            if (count > 64u) {
                auto scratch_it = _extract_scratch_allocas.find(instruction);
                if (scratch_it == _extract_scratch_allocas.end()) {
                    add_error_at(instruction,
                                 luisa::format("a dynamic index into a {}-element '{}' has "
                                               "no predeclared scratch alloca",
                                               count, step.level->description()));
                    return {};
                }
                auto scratch = scratch_it->second;
                emit_store_value(scratch, step.level, current, 0u);
                if (has_errors()) { return {}; }
                auto element_stride = dxil_aggregate_stride(step.level, DxilLayoutKind::Memory);
                auto element_words = element_stride / 4u;
                auto dyn_words = element_words <= 1u ?
                                     index_value :
                                     _builder.create_bin_op(
                                         luisa::dxil::BinaryOp::Mul, index_value,
                                         _builder.make_int_constant(32u, element_words));
                scratch.dynamic_words = dyn_words;
                current = emit_load_value(scratch, step.element, 0u);
                if (!current) {
                    add_error_at(instruction, "failed to load a dynamically indexed aggregate element");
                    return {};
                }
                current_type = step.element;
            } else {
                auto indices = std::array<uint32_t, 1u>{0u};
                auto result = luisa::dxil::ValueId{};
                for (auto i = 0u; i < count; ++i) {
                    indices[0] = i;
                    auto candidate = _builder.create_extract_value(
                        current, luisa::span<const uint32_t>{indices.data(), indices.size()});
                    if (!candidate) {
                        add_error_at(instruction, "failed to extract an aggregate element");
                        return {};
                    }
                    if (!result) {
                        result = candidate;
                        continue;
                    }
                    auto matches = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, index_value,
                                                       _builder.make_int_constant(32u, i));
                    result = _builder.create_select(matches, candidate, result);
                    if (!result) {
                        add_error_at(instruction, "failed to select an aggregate element");
                        return {};
                    }
                }
                current = result;
                current_type = step.element;
            }
        }
        // Remaining constant steps after the dynamic one.
        for (auto i = dynamic_step + 1u; i < walk.steps.size(); ++i) {
            auto index = walk.steps[i].index;
            auto array_type = std::array<uint32_t, 1u>{index};
            if (current_type != nullptr && current_type->is_vector()) {
                current = _builder.create_extract_element(
                    current, _builder.make_int_constant(32u, index));
            } else {
                current = _builder.create_extract_value(
                    current, luisa::span<const uint32_t>{array_type.data(),
                                                         array_type.size()});
            }
            if (!current) {
                add_error_at(instruction, "failed to extract a trailing member");
                return {};
            }
            auto byte_offset = uint32_t{0u};
            auto *element = static_cast<const Type *>(nullptr);
            if (current_type == nullptr ||
                !dxil_aggregate_member(current_type, index, DxilLayoutKind::Physical,
                                       byte_offset, element)) {
                add_error_at(instruction, "invalid trailing extract step");
                return {};
            }
            current_type = element;
        }
        return current;
    }
    // INSERT
    if (arith->operand_count() < 3u) {
        add_error_at(instruction, "INSERT needs an aggregate, a value and one index");
        return {};
    }
    auto base = operand(0u);
    auto inserted = operand(1u);
    if (!base || !inserted) {
        add_error_at(instruction, "the insert operand is not available");
        return {};
    }
    auto *base_type = arith->operand(0u)->type();
    luisa::vector<const xir::Value *> index_values;
    index_values.reserve(arith->operand_count() - 2u);
    auto dynamic = false;
    for (auto i = 2u; i < arith->operand_count(); ++i) {
        index_values.emplace_back(arith->operand(i));
        auto index = uint32_t{0u};
        if (!dxil_constant_index(arith->operand(i), index)) { dynamic = true; }
    }
    if (!dynamic) {
        std::array<uint32_t, 1u> indices{0u};
        auto result = base;
        for (auto *index_value : index_values) {
            auto index = uint32_t{0u};
            if (!dxil_constant_index(index_value, index)) {
                add_error_at(instruction, "the insert index chain is not constant");
                return {};
            }
            indices[0] = index;
            result = _builder.create_insert_value(
                result, inserted, luisa::span<const uint32_t>{indices.data(), indices.size()});
            if (!result) {
                add_error_at(instruction, "failed to insert an aggregate member");
                return {};
            }
        }
        return result;
    }
add_error_at(instruction,
                   luisa::format("a dynamic index into the SSA aggregate '{}' cannot be "
                                 "inserted without an addressable temporary; store the "
                                 "aggregate into local memory and index it there",
                                 base_type == nullptr ? "<null>" : base_type->description()));
      // M4a deliberately needs no out-of-range guard here: this path is fail-closed, so
      // a dynamic `INSERT` index never reaches the device. The corresponding guard for
      // dynamic aggregate reads lives in `EXTRACT` above.
      return {};
}

// ---------------------------------------------------------------------------
// Casts
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_cast(
    const xir::Instruction *instruction) noexcept {
    auto *cast = static_cast<const xir::CastInst *>(instruction);
    auto *source_type = cast->value() == nullptr ? nullptr : cast->value()->type();
    auto *target_type = cast->type();
    auto source = emit_value(cast->value());
    if (!source || source_type == nullptr || target_type == nullptr) {
        add_error_at(instruction, "the cast operand is not available");
        return {};
    }
    if (!is_dxil_value_type(source_type) || !is_dxil_value_type(target_type)) {
        add_error_at(instruction,
                     luisa::format("the cast '{}' -> '{}' is not representable: {}",
                                   source_type->description(), target_type->description(),
                                   dxil_type_rejection_reason(
                                       is_dxil_value_type(source_type) ? target_type :
                                                                         source_type)));
        return {};
    }
    auto target = _types.register_type(target_type);
    if (!target) {
        add_error_at(instruction,
                     luisa::format("the cast result type '{}' has no DXIL representation",
                                   target_type->description()));
        return {};
    }
    if (cast->op() == xir::CastOp::BITWISE_CAST) {
        // Reinterpretation is only defined between layouts with the same total
        // bit width; a boolean has no bit image and stays rejected.
        if (dxil_contains_bool(source_type) || dxil_contains_bool(target_type)) {
            add_error_at(instruction,
                         "BITWISE_CAST cannot reinterpret a boolean value; use "
                         "STATIC_CAST");
            return {};
        }
        auto source_layout = DxilTypeLayout{};
        auto target_layout = DxilTypeLayout{};
        auto diagnostic = luisa::string{};
        if (!dxil_type_layout(source_type, DxilLayoutKind::Physical, source_layout, diagnostic) ||
            !dxil_type_layout(target_type, DxilLayoutKind::Physical, target_layout, diagnostic)) {
            add_error_at(instruction, luisa::format("BITWISE_CAST layout failed: {}",
                                                    diagnostic));
            return {};
        }
        if (source_layout.size != target_layout.size) {
            add_error_at(instruction,
                         luisa::format("BITWISE_CAST from '{}' ({} bytes) to '{}' ({} "
                                       "bytes) changes the size",
                                       source_type->description(), source_layout.size,
                                       target_type->description(), target_layout.size));
            return {};
        }
        // M4d-1: a byte-sized leaf cannot be reinterpreted by a plain `bitcast`. An
        // emulated 8-bit value is a *canonical* 32-bit register, so the bit image has
        // to be repacked byte by byte (dropping the sign/zero extension bits); a
        // native `i8` lane is already the byte itself.
        auto byte_shaped = [](const Type *type) noexcept {
            return type != nullptr && (type->is_scalar() || type->is_vector()) &&
                   dxil_is_8bit_integer(type->is_scalar() ? type : type->element());
        };
        auto pack_byte_image = [&](luisa::dxil::ValueId value,
                                   const Type *type) noexcept -> luisa::dxil::ValueId {
            auto lanes = dxil_lane_count(type);
            auto bits = static_cast<uint32_t>(lanes) * 8u;
            auto image_bits = bits <= 8u ? 8u : bits <= 16u ? 16u : bits <= 32u ? 32u : 64u;
            auto image_type = _builder.make_int_type(image_bits);
            auto lane_of = [&](uint32_t index) noexcept {
                if (type->is_scalar()) { return value; }
                return _builder.create_extract_element(
                    value, _builder.make_int_constant(32u, index));
            };
            auto accumulator = luisa::dxil::ValueId{};
            for (auto i = 0u; i < lanes; ++i) {
                auto lane = lane_of(i);
                if (!lane) { return luisa::dxil::ValueId{}; }
                // The image is assembled in 32-bit words: a native `i8` lane is widened
                // first, while an emulated lane already *is* the canonical 32-bit value.
                if (native_8bit()) {
                    lane = _builder.create_cast(luisa::dxil::CastOp::ZExt, lane,
                                                _builder.make_int_type(32u));
                    if (!lane) { return luisa::dxil::ValueId{}; }
                }
                // The byte image of one lane is its low eight bits, whatever the
                // canonical extension put above them.
                auto byte = _builder.create_bin_op(luisa::dxil::BinaryOp::And, lane,
                                                   _builder.make_int_constant(32u, 0xffu));
                if (!byte) { return luisa::dxil::ValueId{}; }
                // The masked byte is a 32-bit value, so the conversion to the image
                // width is a truncation below 32 bits and an extension above it.
                auto widened = byte;
                if (image_bits < 32u) {
                    widened = _builder.create_cast(luisa::dxil::CastOp::Trunc, byte,
                                                  image_type);
                } else if (image_bits > 32u) {
                    widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, byte,
                                                  image_type);
                }
                if (!widened) { return luisa::dxil::ValueId{}; }
                if (i != 0u) {
                    widened = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, widened,
                                                      _builder.make_int_constant(image_bits,
                                                                                 8u * i));
                }
                accumulator = accumulator ?
                                  _builder.create_bin_op(luisa::dxil::BinaryOp::Or,
                                                         accumulator, widened) :
                                  widened;
                if (!accumulator) { return luisa::dxil::ValueId{}; }
            }
            return accumulator;
        };
        auto unpack_byte_image = [&](luisa::dxil::ValueId image,
                                     const Type *type) noexcept -> luisa::dxil::ValueId {
            auto lanes = dxil_lane_count(type);
            auto *lane_type = type->is_scalar() ? type : type->element();
            auto bits = static_cast<uint32_t>(lanes) * 8u;
            auto image_bits = bits <= 8u ? 8u : bits <= 16u ? 16u : bits <= 32u ? 32u : 64u;
            luisa::vector<luisa::dxil::ValueId> values;
            values.reserve(lanes);
            for (auto i = 0u; i < lanes; ++i) {
                auto shifted = i == 0u ?
                                   image :
                                   _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, image,
                                                          _builder.make_int_constant(image_bits,
                                                                                     8u * i));
                if (!shifted) { return {}; }
                auto byte = _builder.create_bin_op(luisa::dxil::BinaryOp::And, shifted,
                                                   _builder.make_int_constant(image_bits,
                                                                              0xffu));
                if (!byte) { return {}; }
                // The narrowing helper works on a 32-bit value, so an image narrower or
                // wider than 32 bits is first brought to the working width.
                if (image_bits < 32u) {
                    byte = _builder.create_cast(luisa::dxil::CastOp::ZExt, byte,
                                                _builder.make_int_type(32u));
                } else if (image_bits > 32u) {
                    byte = _builder.create_cast(luisa::dxil::CastOp::Trunc, byte,
                                                _builder.make_int_type(32u));
                }
                if (!byte) { return {}; }
                auto narrowed = narrow_working_to_register(byte, lane_type);
                if (!narrowed) { return {}; }
                values.emplace_back(narrowed);
            }
            if (values.size() == 1u) { return values.front(); }
            auto vector_type = _types.register_type(type);
            if (!vector_type) { return {}; }
            return assemble_lanes(vector_type,
                                  luisa::span<const luisa::dxil::ValueId>{values.data(),
                                                                          values.size()});
        };
        auto source_byte_shaped = byte_shaped(source_type);
        auto target_byte_shaped = byte_shaped(target_type);
        if (source_byte_shaped && target_byte_shaped) {
            if (dxil_lane_count(source_type) == dxil_lane_count(target_type)) {
                // `int8N <-> uint8N`: the same bytes, re-normalized to the destination
                // signedness (an identity for a native `i8`).
                if (source_type->is_scalar() ||
                    dxil_scalar_bit_width(source_type) == dxil_scalar_bit_width(target_type)) {
                    return normalize_emulated_i8(source, target_type);
                }
            }
            auto image = pack_byte_image(source, source_type);
            if (!image) {
                add_error_at(instruction, "failed to pack an 8-bit bit image");
                return {};
            }
            return unpack_byte_image(image, target_type);
        }
        // One side is byte-shaped and the other is a plain integer/float of the same
        // total width: reinterpret through the packed integer image.
        auto scalar_other_side = [](const Type *type) noexcept {
            return type != nullptr && type->is_scalar() && !dxil_is_8bit_integer(type);
        };
        if (source_byte_shaped && scalar_other_side(target_type)) {
            auto image = pack_byte_image(source, source_type);
            if (!image) {
                add_error_at(instruction, "failed to pack an 8-bit bit image");
                return {};
            }
            if (dxil_scalar_bit_width(target_type) == 8u * dxil_lane_count(source_type)) {
                // A `bfloat16` target is an `i16` payload already, so the packed image
                // is the value itself (M4d-2).
                return dxil_has_float_register(target_type) ?
                           _builder.create_cast(luisa::dxil::CastOp::BitCast, image, target) :
                           image;
            }
        }
        if (target_byte_shaped && scalar_other_side(source_type)) {
            if (dxil_scalar_bit_width(source_type) == 8u * dxil_lane_count(target_type)) {
                auto image = dxil_has_float_register(source_type) ?
                                 _builder.create_cast(luisa::dxil::CastOp::BitCast, source,
                                                      _builder.make_int_type(
                                                          dxil_scalar_bit_width(source_type))) :
                                 source;
                if (!image) {
                    add_error_at(instruction, "failed to reinterpret the bit image");
                    return {};
                }
                return unpack_byte_image(image, target_type);
            }
        }
        // M4d-2: the exact 16-bit lane image. `bfloat16`, `ushort`, `int16` and `half`
        // all occupy one 16-bit lane, so a reinterpretation between a BF16 vector and a
        // 16/32/64-bit scalar of the same total width is an exact 16-bit pack/unpack
        // (`bfloat162 <-> uint`, `bfloat164 <-> uint64_t`) rather than a bitcast of a
        // scalar/vector pair DXIL does not accept.
        auto sixteen_bit_shaped = [](const Type *type) noexcept {
            if (type == nullptr || !(type->is_scalar() || type->is_vector())) { return false; }
            auto *element = type->is_scalar() ? type : type->element();
            return element != nullptr &&
                   (element->is_bfloat16() || element->is_int16() ||
                    element->is_uint16() || element->is_float16());
        };
        auto image_width_of = [](const Type *type) noexcept -> uint32_t {
            if (type == nullptr || !(type->is_scalar() || type->is_vector())) { return 0u; }
            return dxil_scalar_bit_width(type) * dxil_lane_count(type);
        };
        auto pack_sixteen_bit_image = [&](luisa::dxil::ValueId value,
                                          const Type *type) noexcept -> luisa::dxil::ValueId {
            auto lanes = dxil_lane_count(type);
            auto *element = type->is_scalar() ? type : type->element();
            auto total_bits = lanes * 16u;
            auto image_bits = total_bits <= 16u ? 16u : total_bits <= 32u ? 32u : 64u;
            auto image_type = _builder.make_int_type(image_bits);
            auto i16 = _builder.make_int_type(16u);
            auto accumulator = luisa::dxil::ValueId{};
            for (auto i = 0u; i < lanes; ++i) {
                auto lane = type->is_scalar() ?
                                value :
                                _builder.create_extract_element(
                                    value, _builder.make_int_constant(32u, i));
                if (!lane) { return luisa::dxil::ValueId{}; }
                if (element->is_float16()) {
                    lane = _builder.create_cast(luisa::dxil::CastOp::BitCast, lane, i16);
                    if (!lane) { return luisa::dxil::ValueId{}; }
                }
                auto image = lane;
                if (image_bits != 16u) {
                    image = _builder.create_cast(luisa::dxil::CastOp::ZExt, lane, image_type);
                    if (!image) { return luisa::dxil::ValueId{}; }
                }
                if (i != 0u) {
                    image = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, image,
                                                   _builder.make_int_constant(image_bits,
                                                                              16u * i));
                    if (!image) { return luisa::dxil::ValueId{}; }
                }
                accumulator = accumulator ?
                                  _builder.create_bin_op(luisa::dxil::BinaryOp::Or,
                                                         accumulator, image) :
                                  image;
                if (!accumulator) { return luisa::dxil::ValueId{}; }
            }
            return accumulator;
        };
        auto unpack_sixteen_bit_image = [&](luisa::dxil::ValueId image,
                                            const Type *type) noexcept -> luisa::dxil::ValueId {
            auto lanes = dxil_lane_count(type);
            auto *element = type->is_scalar() ? type : type->element();
            auto total_bits = lanes * 16u;
            auto image_bits = total_bits <= 16u ? 16u : total_bits <= 32u ? 32u : 64u;
            auto i16 = _builder.make_int_type(16u);
            auto f16 = _builder.make_float_type(16u);
            luisa::vector<luisa::dxil::ValueId> values;
            values.reserve(lanes);
            for (auto i = 0u; i < lanes; ++i) {
                auto shifted = i == 0u ?
                                   image :
                                   _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, image,
                                                          _builder.make_int_constant(image_bits,
                                                                                     16u * i));
                if (!shifted) { return {}; }
                auto bits = image_bits == 16u ?
                                shifted :
                                _builder.create_cast(luisa::dxil::CastOp::Trunc, shifted, i16);
                if (!bits) { return {}; }
                if (element->is_float16()) {
                    bits = _builder.create_cast(luisa::dxil::CastOp::BitCast, bits, f16);
                    if (!bits) { return {}; }
                }
                values.emplace_back(bits);
            }
            if (values.size() == 1u) { return values.front(); }
            auto vector_type = _types.register_type(type);
            if (!vector_type) { return {}; }
            return assemble_lanes(vector_type,
                                  luisa::span<const luisa::dxil::ValueId>{values.data(),
                                                                          values.size()});
        };
        if (sixteen_bit_shaped(source_type) && sixteen_bit_shaped(target_type) &&
            image_width_of(source_type) == image_width_of(target_type)) {
            auto image = pack_sixteen_bit_image(source, source_type);
            if (!image) {
                add_error_at(instruction, "failed to pack a 16-bit bit image");
                return {};
            }
            return unpack_sixteen_bit_image(image, target_type);
        }
        if (sixteen_bit_shaped(source_type) && scalar_other_side(target_type) &&
            image_width_of(source_type) == image_width_of(target_type)) {
            auto image = pack_sixteen_bit_image(source, source_type);
            if (!image) {
                add_error_at(instruction, "failed to pack a 16-bit bit image");
                return {};
            }
            // DXIL requires an integer image between a lane vector and a
            // floating scalar. Preserve the payload, including NaNs and -0.
            return dxil_has_float_register(target_type) ?
                       _builder.create_cast(luisa::dxil::CastOp::BitCast, image, target) :
                       image;
        }
        if (sixteen_bit_shaped(target_type) && scalar_other_side(source_type) &&
            image_width_of(source_type) == image_width_of(target_type)) {
            auto image = dxil_has_float_register(source_type) ?
                             _builder.create_cast(luisa::dxil::CastOp::BitCast, source,
                                                  _builder.make_int_type(image_width_of(source_type))) :
                             source;
            if (!image) {
                add_error_at(instruction, "failed to reinterpret a 16-bit lane image");
                return {};
            }
            return unpack_sixteen_bit_image(image, target_type);
        }
        auto source_scalar_width = source_type->is_scalar() || source_type->is_vector() ?
                                       dxil_scalar_bit_width(source_type) :
                                       0u;
        auto target_scalar_width = target_type->is_scalar() || target_type->is_vector() ?
                                       dxil_scalar_bit_width(target_type) :
                                       0u;
        auto source_lanes = dxil_lane_count(source_type);
        auto target_lanes = dxil_lane_count(target_type);
        // M4d-2: a `bfloat16` payload shares its exact 16-bit lane image with
        // `ushort`/`int16`, so a reinterpretation between the two is the identity
        // (the SSA value already *is* the `i16` image) - only a real DXIL float
        // (`half`) needs a `BitCast` on either side.
        auto *source_lane_element = source_type->is_scalar() ? source_type : source_type->element();
        auto *target_lane_element = target_type->is_scalar() ? target_type : target_type->element();
        if (source_scalar_width != 0u && target_scalar_width != 0u &&
            source_scalar_width == target_scalar_width && source_lanes == target_lanes) {
            if (dxil_has_float_register(source_lane_element) ==
                dxil_has_float_register(target_lane_element)) {
                return source;
            }
            return _builder.create_cast(luisa::dxil::CastOp::BitCast, source, target);
        }
        if (source_scalar_width != 0u && target_scalar_width != 0u &&
            source_layout.size * 8u == 128u) {
            // Scalar <-> two-lane vector of the same total width (e.g. `uint2` and
            // `uint64`, `float2` and `double`): pack/unpack through an integer of
            // the exact width instead of a scalar/vector bitcast, which DXIL does
            // not accept for every pair.
            auto bits = source_layout.size * 8u;
            auto int_type = _builder.make_int_type(bits == 64u ? 64u : 32u);
            auto to_int = [&](luisa::dxil::ValueId value, uint32_t width) noexcept {
                if (width == 32u) {
                    return _builder.create_cast(luisa::dxil::CastOp::BitCast, value,
                                                _builder.make_int_type(32u));
                }
                return _builder.create_cast(luisa::dxil::CastOp::BitCast, value,
                                            _builder.make_int_type(64u));
            };
            if (source_lanes == 1u && target_lanes == 2u) {
                auto source_int = to_int(source, source_scalar_width);
                if (!source_int) { return {}; }
                auto low = _builder.create_cast(luisa::dxil::CastOp::Trunc, source_int,
                                                _builder.make_int_type(32u));
                auto high = _builder.create_cast(
                    luisa::dxil::CastOp::Trunc,
                    _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, source_int,
                                           _builder.make_int_constant(
                                               bits == 64u ? 64u : 32u, 32u)),
                    _builder.make_int_type(32u));
                if (!low || !high) {
                    add_error_at(instruction, "failed to unpack a scalar bit image");
                    return {};
                }
                auto target_scalar = _types.register_type(target_type->element());
                if (target_scalar_width != 32u) {
                    low = _builder.create_cast(luisa::dxil::CastOp::BitCast, low, target_scalar);
                    high = _builder.create_cast(luisa::dxil::CastOp::BitCast, high, target_scalar);
                }
                if (!low || !high) {
                    add_error_at(instruction, "failed to reinterpret an unpacked lane");
                    return {};
                }
                std::array<luisa::dxil::ValueId, 2u> lanes{low, high};
                return assemble_lanes(target_type,
                                      luisa::span<const luisa::dxil::ValueId>{lanes.data(),
                                                                              lanes.size()});
            }
            if (source_lanes == 2u && target_lanes == 1u) {
                std::array<luisa::dxil::ValueId, 2u> lanes{};
                for (auto i = 0u; i < 2u; ++i) {
                    lanes[i] = _builder.create_extract_element(
                        source, _builder.make_int_constant(32u, i));
                    if (!lanes[i]) {
                        add_error_at(instruction, "failed to extract a packed lane");
                        return {};
                    }
                    if (source_scalar_width != 32u) {
                        lanes[i] = _builder.create_cast(luisa::dxil::CastOp::BitCast, lanes[i],
                                                        _builder.make_int_type(32u));
                    }
                }
                auto wide_width = bits == 64u ? 64u : 32u;
                auto low = _builder.create_cast(luisa::dxil::CastOp::ZExt, lanes[0],
                                                _builder.make_int_type(wide_width));
                auto high = _builder.create_cast(luisa::dxil::CastOp::ZExt, lanes[1],
                                                 _builder.make_int_type(wide_width));
                if (!low || !high) {
                    add_error_at(instruction, "failed to widen a packed lane");
                    return {};
                }
                auto shifted = bits == 64u ?
                                   _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, high,
                                                          _builder.make_int_constant(64u, 32u)) :
                                   luisa::dxil::ValueId{};
                auto merged = bits == 64u ?
                                  _builder.create_bin_op(luisa::dxil::BinaryOp::Or, low, shifted) :
                                  low;
                if (!merged) {
                    add_error_at(instruction, "failed to pack a scalar bit image");
                    return {};
                }
                if (target_scalar_width != wide_width) {
                    merged = _builder.create_cast(luisa::dxil::CastOp::BitCast, merged, target);
                }
                return merged;
            }
        }
        add_error_at(instruction,
                     luisa::format("BITWISE_CAST from '{}' to '{}' is not a supported "
                                   "reinterpretation (equal lane shape or an exact "
                                   "scalar/2-lane packing is required)",
                                   source_type->description(),
                                   target_type->description()));
        return {};
    }
    // STATIC_CAST: a numeric (or bool) conversion of identical lane counts.
    if (dxil_lane_count(source_type) != dxil_lane_count(target_type)) {
        add_error_at(instruction,
                     luisa::format("STATIC_CAST from '{}' to '{}' changes the lane count",
                                   source_type->description(),
                                   target_type->description()));
        return {};
    }
    if (source_type->is_matrix() || target_type->is_matrix() ||
        source_type->is_array() || source_type->is_cooperative_vector() ||
        target_type->is_array() || target_type->is_cooperative_vector() ||
        source_type->is_structure() || target_type->is_structure()) {
        add_error_at(instruction,
                     luisa::format("STATIC_CAST between aggregate types ('{}' -> '{}') "
                                   "has no defined element-wise conversion",
                                   source_type->description(),
                                   target_type->description()));
        return {};
    }
    auto *source_element = dxil_scalar_element(source_type);
    auto *target_element = dxil_scalar_element(target_type);
    if (source_element == nullptr || target_element == nullptr) {
        add_error_at(instruction, "the cast operand or result has no scalar element");
        return {};
    }
    auto source_kind = scalar_kind(source_element);
    auto target_kind = scalar_kind(target_element);
    if (source_kind == target_kind &&
        dxil_scalar_bit_width(source_element) == dxil_scalar_bit_width(target_element)) {
        return source;// identical register representation
    }
    auto int_type_of = [&](uint32_t bit_width, uint32_t lanes) noexcept {
        auto scalar = _builder.make_int_type(bit_width);
        return lanes > 1u ? _builder.make_vector_type(scalar, lanes) : scalar;
    };
    auto float_type_of = [&](uint32_t bit_width, uint32_t lanes) noexcept {
        auto scalar = _builder.make_float_type(bit_width);
        return lanes > 1u ? _builder.make_vector_type(scalar, lanes) : scalar;
    };
    auto lanes = dxil_lane_count(target_type);
    // M4d-2: `bfloat16` <-> numeric/bool conversions. The payload is a 16-bit word
    // whose numeric meaning is the widened binary32 value, so every numeric
    // conversion widens to `f32` (exact), converts there and narrows back with the
    // IEEE round-to-nearest-even/quiet-NaN rule of `emit_f32_to_bf16`.
    auto bf16_lane_map = [&](luisa::dxil::ValueId value, const Type *value_type,
                             luisa::dxil::TypeId result_type,
                             auto &&scalar_op) noexcept -> luisa::dxil::ValueId {
        auto value_lanes = dxil_lane_count(value_type);
        if (value_lanes <= 1u) { return scalar_op(value); }
        luisa::vector<luisa::dxil::ValueId> results;
        results.reserve(value_lanes);
        for (auto i = uint32_t{0u}; i < value_lanes; ++i) {
            auto lane = _builder.create_extract_element(
                value, _builder.make_int_constant(32u, i));
            if (!lane) { return {}; }
            auto converted = scalar_op(lane);
            if (!converted) { return {}; }
            results.emplace_back(converted);
        }
        return assemble_lanes(result_type,
                              luisa::span<const luisa::dxil::ValueId>{results.data(),
                                                                      results.size()});
    };
    if (target_kind == ScalarKind::BFloat16) {
        auto i16 = _builder.make_int_type(16u);
        if (source_kind == ScalarKind::Bool) {
            // `false` -> +0.0 (0x0000), `true` -> 1.0 (0x3f80).
            auto zero = _builder.make_int_constant(16u, 0x0000u, true);
            auto one = _builder.make_int_constant(16u, 0x3f80u, true);
            return bf16_lane_map(source, source_type, target, [&](luisa::dxil::ValueId lane) {
                return _builder.create_select(lane, one, zero);
            });
        }
        auto f32_type = float_type_of(32u, lanes);
        if (source_kind == ScalarKind::Float) {
            // `half`/`float`/`double` -> binary32 -> bfloat16.
            auto wide = source;
            if (dxil_scalar_bit_width(source_element) != 32u) {
                auto op = dxil_scalar_bit_width(source_element) < 32u ?
                              luisa::dxil::CastOp::FPExt :
                              luisa::dxil::CastOp::FPTrunc;
                wide = _builder.create_cast(op, source, f32_type);
            }
            if (!wide) {
                add_error_at(instruction, "failed to convert a float to binary32");
                return {};
            }
            return emit_f32_to_bf16(wide, target_type);
        }
        // Integer -> binary32 -> bfloat16 (an emulated 8-bit value is widened first so
        // the conversion always reads its canonical extension).
        auto widened = dxil_is_8bit_integer(source_element) ?
                           widen_8bit_to_word(source, source_type) :
                           source;
        if (!widened) {
            add_error_at(instruction, "failed to widen an 8-bit cast operand");
            return {};
        }
        auto op = source_kind == ScalarKind::SignedInt ?
                      luisa::dxil::CastOp::SIToFP :
                      luisa::dxil::CastOp::UIToFP;
        auto wide = _builder.create_cast(op, widened, f32_type);
        if (!wide) {
            add_error_at(instruction, "failed to convert an integer to binary32");
            return {};
        }
        return emit_f32_to_bf16(wide, target_type);
    }
    if (source_kind == ScalarKind::BFloat16) {
        if (target_kind == ScalarKind::Bool) {
            // Non-zero magnitude: `|x| != 0` (so -0.0 is false and any NaN is true).
            auto i16 = _builder.make_int_type(16u);
            auto mask = _builder.make_int_constant(16u, 0x7fffu, true);
            auto zero = _builder.make_int_constant(16u, 0u, true);
            return bf16_lane_map(source, source_type, target, [&](luisa::dxil::ValueId lane) {
                auto magnitude = _builder.create_bin_op(luisa::dxil::BinaryOp::And, lane, mask);
                if (!magnitude) { return luisa::dxil::ValueId{}; }
                return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, magnitude, zero);
            });
        }
        auto wide = emit_bf16_to_f32(source, source_type);
        if (!wide) {
            add_error_at(instruction, "failed to widen a bfloat16 cast operand");
            return {};
        }
        if (target_kind == ScalarKind::Float) {
            if (dxil_scalar_bit_width(target_element) == 32u) { return wide; }
            auto op = dxil_scalar_bit_width(target_element) > 32u ?
                          luisa::dxil::CastOp::FPExt :
                          luisa::dxil::CastOp::FPTrunc;
            return _builder.create_cast(op, wide, target);
        }
        auto op = target_kind == ScalarKind::SignedInt ?
                      luisa::dxil::CastOp::FPToSI :
                      luisa::dxil::CastOp::FPToUI;
        if (dxil_is_8bit_integer(target_element)) {
            auto converted = _builder.create_cast(op, wide, int_type_of(32u, lanes));
            if (!converted) {
                add_error_at(instruction, "failed to convert a bfloat16 to an 8-bit integer");
                return {};
            }
            return narrow_working_to_register(converted, target_type);
        }
        return _builder.create_cast(op, wide, target);
    }
    if (source_kind == ScalarKind::Bool) {
        // bool -> integer/float is a zero extension to the destination width.
        if (target_kind == ScalarKind::Float) {
            auto widened = _builder.create_cast(luisa::dxil::CastOp::ZExt, source,
                                               int_type_of(32u, lanes));
            return _builder.create_cast(luisa::dxil::CastOp::UIToFP, widened, target);
        }
        return _builder.create_cast(luisa::dxil::CastOp::ZExt, source,
                                    int_type_of(_types.register_bit_width(target_element),
                                                lanes));
    }
    if (target_kind == ScalarKind::Bool) {
        auto zero = _types.zero(source_type);
        auto predicate = source_kind == ScalarKind::Float ?
                             luisa::dxil::CmpPred::FCmpUNE :
                             luisa::dxil::CmpPred::ICmpNE;
        return _builder.create_cmp(predicate, source, zero);
    }
    if (target_kind == ScalarKind::Float) {
        if (source_kind == ScalarKind::Float) {
            auto op = dxil_scalar_bit_width(target_element) >
                              dxil_scalar_bit_width(source_element) ?
                          luisa::dxil::CastOp::FPExt :
                          luisa::dxil::CastOp::FPTrunc;
            return _builder.create_cast(op, source, target);
        }
        auto op = source_kind == ScalarKind::SignedInt ?
                      luisa::dxil::CastOp::SIToFP :
                      luisa::dxil::CastOp::UIToFP;
        // M4d-1: an emulated 8-bit value is already a canonical 32-bit integer; a
        // native `i8` is widened first so the conversion always reads the exact
        // canonical extension.
        auto widened = dxil_is_8bit_integer(source_element) ?
                           widen_8bit_to_word(source, source_type) :
                           source;
        if (!widened) {
            add_error_at(instruction, "failed to widen an 8-bit cast operand");
            return {};
        }
        return _builder.create_cast(op, widened, target);
    }
    if (source_kind == ScalarKind::Float) {
        auto op = target_kind == ScalarKind::SignedInt ?
                      luisa::dxil::CastOp::FPToSI :
                      luisa::dxil::CastOp::FPToUI;
        if (dxil_is_8bit_integer(target_element)) {
            // Convert into a 32-bit working value and narrow, so an out-of-range
            // binary32 never reaches `fptosi i8` (which would be undefined); the
            // wrap is the C `static_cast<int8_t>`/`uint8_t` result.
            auto converted = _builder.create_cast(op, source, int_type_of(32u, lanes));
            if (!converted) {
                add_error_at(instruction, "failed to convert a float to an 8-bit integer");
                return {};
            }
            return narrow_working_to_register(converted, target_type);
        }
        return _builder.create_cast(op, source, target);
    }
    // Integer -> integer: the *register* widths decide the exact cast pair. An
    // emulated 8-bit value lives in a canonical `i32`, so it is already sign/zero
    // extended for every wider target and only needs a truncation for a narrower one.
    auto source_register_bits = _types.register_bit_width(source_element);
    auto target_register_bits = _types.register_bit_width(target_element);
    auto source_byte = dxil_is_8bit_integer(source_element);
    auto target_byte = dxil_is_8bit_integer(target_element);
    if (source_register_bits == target_register_bits) {
        // Same register width: only the signedness of an 8-bit value can differ.
        return target_byte ? normalize_emulated_i8(source, target_type) : source;
    }
    if (source_register_bits > target_register_bits) {
        auto truncated = _builder.create_cast(luisa::dxil::CastOp::Trunc, source,
                                             int_type_of(target_register_bits, lanes));
        if (!truncated) { return {}; }
        if (target_byte && !native_8bit()) {
            // The truncation produced a 32-bit value; restore the canonical image.
            return narrow_working_to_register(truncated, target_type);
        }
        return truncated;
    }
    auto op = source_kind == ScalarKind::SignedInt ?
                  luisa::dxil::CastOp::SExt :
                  luisa::dxil::CastOp::ZExt;
    (void)source_byte;
    auto extended = _builder.create_cast(op, source,
                                         int_type_of(target_register_bits, lanes));
    if (!extended) { return {}; }
    if (target_byte && !native_8bit()) {
        // Widening a 16-bit integer to an emulated 8-bit integer (in `i32`) must
        // truncate and re-normalize the low 8 bits to the destination signedness.
        return normalize_emulated_i8(extended, target_type);
    }
    return extended;
}

// ---------------------------------------------------------------------------
// Calls
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_call(
    const xir::Instruction *instruction) noexcept {
    auto *call = static_cast<const xir::CallInst *>(instruction);
    auto *callee = call->callee();
    if (callee == nullptr) {
        add_error_at(instruction, "the call has no callee");
        return {};
    }
    auto it = _function_ids.find(callee);
    if (it == _function_ids.end()) {
        add_error_at(instruction,
                     "the call target was not predeclared as an internal DXIL "
                     "function; a call must target a reachable outlined callable");
        return {};
    }
    luisa::vector<const xir::Argument *> formals;
    for (auto *formal : callee->arguments()) { formals.emplace_back(formal); }
    if (formals.size() != call->argument_count()) {
        add_error_at(instruction,
                     luisa::format("the call passes {} argument(s) but its callee "
                                   "declares {}",
                                   call->argument_count(), formals.size()));
        return {};
    }
    luisa::vector<luisa::dxil::ValueId> arguments;
    arguments.reserve(formals.size() + 1u);
    if (auto flag = _current_scope->discarded) { arguments.emplace_back(flag); }
    for (auto i = size_t{0u}; i < formals.size(); ++i) {
        auto *actual = call->argument(i);
        if (actual == nullptr) {
            add_error_at(instruction, luisa::format("the call argument {} is missing", i));
            return {};
        }
        auto value = luisa::dxil::ValueId{};
        if (formals[i]->derived_argument_tag() == xir::DerivedArgumentTag::REFERENCE) {
            // A reference formal is a byte pointer into the caller's private
            // memory; the actual must be a planned local address.
            auto address_it = _addresses.find(actual);
            if (address_it == _addresses.end()) {
                add_error_at(instruction,
                             luisa::format("the reference call argument {} is not a "
                                           "planned local address",
                                           i));
                return {};
            }
            auto &address = address_it->second;
            if ((address.constant_bytes != 0u) ||
                static_cast<bool>(address.dynamic_words) ||
                (address.layout != DxilLayoutKind::Memory)) {
                add_error_at(instruction,
                             luisa::format("the reference call argument {} is not a "
                                           "whole private object",
                                           i));
                return {};
            }
            value = address.base;
        } else {
            value = emit_value(actual);
        }
        if (!value) {
            add_error_at(instruction,
                         luisa::format("the call argument {} is not available", i));
            return {};
        }
        arguments.emplace_back(value);
    }
    auto result = _builder.create_call(
        it->second, luisa::span<const luisa::dxil::ValueId>{arguments.data(),
                                                            arguments.size()});
    if (!result) {
        add_error_at(instruction, "failed to emit the call");
        return {};
    }
    return result;
}

void DxilCodegenContext::emit_return(const xir::Instruction *instruction) noexcept {
    auto *ret = static_cast<const xir::ReturnInst *>(instruction);
    if (_current_scope != nullptr && _current_scope->is_kernel) {
        if (_raster) {
            emit_raster_return(ret->return_value());
            return;
        }
        if (ret->return_value() != nullptr) {
            add_error_at(instruction, "a kernel return cannot carry a value");
            return;
        }
        if (!_exit_block) {
            add_error_at(instruction, "the kernel exit block is not available");
            return;
        }
        _builder.create_branch(_exit_block);
        return;
    }
    auto *value = ret->return_value();
    if (value == nullptr) {
        _builder.create_return();
        return;
    }
    auto emitted = emit_value(value);
    if (!emitted) {
        add_error_at(instruction, "the return value is not available");
        return;
    }
    _builder.create_return(emitted);
}

void DxilCodegenContext::emit_unreachable(const xir::Instruction *instruction) noexcept {
    // The DXIL compute profile does not allow the LLVM `unreachable` terminator
    // (validator rule `InstrAllowed`: opcode 7 is only accepted in library/mesh
    // profiles), and an unreachable path may be given any behavior. It is
    // therefore emitted as the function's ordinary exit.
    if (_current_scope != nullptr && _current_scope->is_kernel) {
        if (!_exit_block) {
            add_error_at(instruction, "the kernel exit block is not available");
            return;
        }
        _builder.create_branch(_exit_block);
        return;
    }
    auto *definition = _current_scope == nullptr ? nullptr : _current_scope->definition;
    auto *return_type = definition == nullptr ? nullptr : definition->type();
    if (return_type == nullptr) {
        _builder.create_return();
        return;
    }
    auto type = _types.register_type(return_type);
    if (!type) {
        add_error_at(instruction,
                     luisa::format("the return type '{}' of the outlined callable has "
                                   "no DXIL representation for an unreachable exit",
                                   return_type->description()));
        _builder.create_return();
        return;
    }
    // DXIL forbids returning `undef` (`InstrNoReadingUninitialized`) or
    // propagating `undef` into UAV stores after inlining.
    _builder.create_return(_builder.make_null_constant(type));
}

luisa::dxil::ValueId DxilCodegenContext::emit_indexed_branch(
    const xir::Instruction *instruction) noexcept {
    auto *branch = static_cast<const xir::IndexedBranchInst *>(instruction);
    auto *selector = branch->value();
    auto *selector_type = selector == nullptr ? nullptr : selector->type();
    auto *selector_element = dxil_scalar_element(selector_type);
    auto bit_width = dxil_scalar_bit_width(selector_type);
    if (bit_width != 8u && bit_width != 16u &&
        bit_width != 32u && bit_width != 64u) {
        add_error_at(instruction,
                     luisa::format("the multi-way branch selector '{}' is not an "
                                   "8/16/32/64-bit integer",
                                   selector_type == nullptr ?
                                       luisa::string_view{"<null>"} :
                                       luisa::string_view{selector_type->description()}));
        return {};
    }
    auto signed_selector = selector_element != nullptr && selector_element->is_int();
    // Case labels are stored masked to the selector width
    // (`IndexedBranchInst::canonicalize_case_value`), so a selector that gets
    // widened below must widen every label with the same signedness.
    auto narrow_width = bit_width < 32u ? bit_width : 0u;
    auto widen_label = [narrow_width, signed_selector](uint64_t label) noexcept {
        if (narrow_width == 0u) { return label; }
        if (signed_selector) {
            if (narrow_width == 8u) {
                return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(label)));
            }
            return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(label)));
        }
        return label;
    };
    auto selector_value = emit_value(selector);
    auto default_block = block_id(branch->default_block());
    if (!selector_value || !default_block) {
        add_error_at(instruction,
                     "the multi-way branch selector or default target is not available");
        return {};
    }
    // A narrow (i8/i16) discriminator gains nothing: the D3D12 driver only
    // lowers word-wide switches, so the selector is widened here instead of
    // emitting an i8/i16 `switch`. Under `emulate_8bit`, 8-bit registers already
    // live in a canonical sign/zero-extended `i32`, so only physically narrow
    // registers (`i8` in native-8bit mode, `i16`) need an explicit cast.
    if (narrow_width != 0u) {
        if (_types.register_bit_width(selector_type) < 32u) {
            selector_value = _builder.create_cast(
                signed_selector ? luisa::dxil::CastOp::SExt : luisa::dxil::CastOp::ZExt,
                selector_value, _builder.make_int_type(32u));
            if (!selector_value) {
                add_error_at(instruction, "failed to widen the multi-way branch selector");
                return {};
            }
        }
        bit_width = 32u;
    }
    luisa::vector<std::pair<uint64_t, luisa::dxil::BlockId>> distinct_cases;
    distinct_cases.reserve(branch->case_count());
    for (auto i = size_t{0u}; i < branch->case_count(); ++i) {
        if (branch->case_block(i) == branch->default_block()) {
            // A switch case that jumps to the default target is redundant and
            // would create a duplicate predecessor edge for LLVM PHI nodes.
            continue;
        }
        auto label = widen_label(branch->case_value(i));
        auto target = block_id(branch->case_block(i));
        if (!target) {
            add_error_at(instruction,
                         luisa::format("case {} of the multi-way branch has no "
                                       "reachable target",
                                       i));
            continue;
        }
        distinct_cases.emplace_back(label, target);
    }
    if (distinct_cases.empty()) {
        _builder.create_branch(default_block);
        return {};
    }
    auto switch_value = _builder.create_switch(
        selector_value, default_block,
        static_cast<uint32_t>(distinct_cases.size()));
    if (!switch_value) {
        add_error_at(instruction, "failed to emit the multi-way branch");
        return {};
    }
    for (auto &&[label, target] : distinct_cases) {
        auto case_value = _builder.make_int_constant(bit_width, label, signed_selector);
        if (!case_value) {
            add_error_at(instruction, "failed to build a switch case value");
            continue;
        }
        _builder.add_switch_case(switch_value, case_value, target);
    }
    return {};
}

}// namespace lc::dxil
