#include "raster.h"
#include "../../xir/read_only_projection.h"
#include <luisa/core/logging.h>
#include <luisa/xir/special_register.h>

namespace lc::spirv {
namespace {

using Op = spv::Op;
using Storage = spv::StorageClass;
using BuiltIn = spv::BuiltIn;
using Decoration = spv::Decoration;
using Mode = spv::ExecutionMode;

// Vulkan vertex fetch and color exports use 32-bit components. Widening a
// half here is exact and avoids imposing storageInputOutput16 on the device.
  [[nodiscard]] const Type *interface_type(const Type *type) noexcept {
      auto scalar = type->is_vector() ? type->element() : type;
      if (scalar->is_bfloat16()) {
          LUISA_ERROR(
              "Vulkan VUID-StandaloneSpirv-OpTypeFloat-10370 forbids "
              "BFloat16KHR in raster stage Input/Output interface variables.");
      }
      if (!scalar->is_float16()) { return type; }
      return type->is_vector() ? Type::vector(Type::of<float>(), type->dimension()) : Type::of<float>();
  }

void decorate_varying(spv::Builder &builder, spv::Id id, RasterInterpolation mode) noexcept {
    using I = RasterInterpolation;
    if (mode == I::FLAT) { builder.addDecoration(id, Decoration::Flat); }
    if (mode == I::CENTER_NO_PERSPECTIVE || mode == I::CENTROID_NO_PERSPECTIVE ||
        mode == I::SAMPLE_NO_PERSPECTIVE) {
        builder.addDecoration(id, Decoration::NoPerspective);
    }
    if (mode == I::CENTROID_PERSPECTIVE || mode == I::CENTROID_NO_PERSPECTIVE) {
        builder.addDecoration(id, Decoration::Centroid);
    }
    if (mode == I::SAMPLE_PERSPECTIVE || mode == I::SAMPLE_NO_PERSPECTIVE) {
        builder.addCapability(spv::Capability::SampleRateShading);
        builder.addDecoration(id, Decoration::Sample);
    }
}

}// namespace

  spv::Id SpirvCodegenEntry::_emit_raster_register(xir::DerivedSpecialRegisterTag tag) noexcept {
      using Tag = xir::DerivedSpecialRegisterTag;
      auto builtin = [&](spv::Id &variable, BuiltIn kind, spv::Id type, bool flat) noexcept {
          if (!variable) {
              variable = _builder.createVariable(spv::NoPrecision, Storage::Input, type, "raster_input");
              _builder.addDecoration(variable, Decoration::BuiltIn, static_cast<int32_t>(kind));
              if (flat) { _builder.addDecoration(variable, Decoration::Flat); }
              _register_entry_point_interface(variable);
          }
          return _builder.createLoad(variable, spv::NoPrecision);
      };
      auto load_subgroup_size_builtin = [&]() noexcept {
          auto uint_type = _builder.makeUintType(32u);
          _require_target_feature(target_feature::subgroup_basic,
                                  _target_features.subgroup_basic);
          _builder.addCapability(spv::Capability::GroupNonUniform);
          return _load_builtin(BuiltIn::SubgroupSize, uint_type);
      };
      auto load_lane_mask_builtin = [&](BuiltIn kind) noexcept {
          _require_target_feature(target_feature::subgroup_basic,
                                  _target_features.subgroup_basic);
          _require_target_feature(target_feature::subgroup_ballot,
                                  _target_features.subgroup_ballot);
          _builder.addCapability(spv::Capability::GroupNonUniform);
          _builder.addCapability(spv::Capability::GroupNonUniformBallot);
          auto uint_type = _builder.makeUintType(32u);
          auto mask_type = _builder.makeVectorType(uint_type, 4u);
          auto raw = _load_builtin(kind, mask_type);
          // SPIR-V leaves bits at or above SubgroupSize unspecified for the
          // lane-mask builtins. Clear them so unused lanes are always 0, as
          // required by the cross-backend mask contract.
          auto bool_type = _builder.makeBoolType();
          auto size = _load_builtin(BuiltIn::SubgroupSize, uint_type);
          auto all_ones = _builder.makeUintConstant(0xFFFFFFFFu);
          auto zero = _builder.makeUintConstant(0u);
          auto one = _builder.makeUintConstant(1u);
          std::vector<spv::Id> word_masks;
          word_masks.reserve(4u);
          for (auto i = 0u; i < 4u; ++i) {
              auto low = _builder.makeUintConstant(32u * i);
              auto high = _builder.makeUintConstant(32u * (i + 1u));
              auto full = _builder.createBinOp(
                  spv::Op::OpUGreaterThanEqual, bool_type, size, high);
              auto remainder = _builder.createBinOp(
                  spv::Op::OpISub, uint_type, size, low);
              auto less_than_32 = _builder.createBinOp(
                  spv::Op::OpULessThan, bool_type, remainder,
                  _builder.makeUintConstant(32u));
              auto shift_bits = _builder.createTriOp(
                  spv::Op::OpSelect, uint_type, less_than_32,
                  remainder, _builder.makeUintConstant(31u));
              auto shifted = _builder.createBinOp(
                  spv::Op::OpShiftLeftLogical, uint_type, one, shift_bits);
              auto partial = _builder.createBinOp(
                  spv::Op::OpISub, uint_type, shifted, one);
              spv::Id word_mask;
              if (i == 0u) {
                  word_mask = _builder.createTriOp(
                      spv::Op::OpSelect, uint_type, full, all_ones, partial);
              } else {
                  auto ge = _builder.createBinOp(
                      spv::Op::OpUGreaterThanEqual, bool_type, size, low);
                  auto partial_or_zero = _builder.createTriOp(
                      spv::Op::OpSelect, uint_type, ge, partial, zero);
                  word_mask = _builder.createTriOp(
                      spv::Op::OpSelect, uint_type, full, all_ones,
                      partial_or_zero);
              }
              word_masks.emplace_back(word_mask);
          }
          auto word_mask_vector =
              _builder.createCompositeConstruct(mask_type, word_masks);
          return _builder.createBinOp(
              spv::Op::OpBitwiseAnd, mask_type, raw, word_mask_vector);
      };
      switch (tag) {
          case Tag::RASTER_OBJECT_ID:
          case Tag::RASTER_BASE_INSTANCE: {
              auto zero = _builder.makeUintConstant(0u);
              auto index = _builder.makeUintConstant(tag == Tag::RASTER_OBJECT_ID ? 0u : 1u);
              auto ptr = _create_access_chain(Storage::PushConstant, _property_ids.front(), {zero, index});
              return _builder.createLoad(ptr, spv::NoPrecision);
          }
          case Tag::KERNEL_ID: {
              if (_raster->info.vertex()) { return _builder.makeUintConstant(0u); }
              _builder.addCapability(spv::Capability::Geometry);
              auto primitive = builtin(_raster->primitive, BuiltIn::PrimitiveId, _builder.makeIntType(32), true);
              return _builder.createUnaryOp(Op::OpBitcast, _builder.makeUintType(32), primitive);
          }
          case Tag::RASTER_FRONT_FACING:
              return builtin(_raster->front, BuiltIn::FrontFacing, _builder.makeBoolType(), true);
          case Tag::RASTER_BARYCENTRICS:
              _builder.addExtension("SPV_KHR_fragment_shader_barycentric");
              _builder.addCapability(spv::Capability::FragmentBarycentricKHR);
              return builtin(_raster->barycentrics, BuiltIn::BaryCoordKHR,
                             _builder.makeVectorType(_builder.makeFloatType(32), 3), false);
          case Tag::WARP_LANE_ID: {
              _require_target_feature(target_feature::subgroup_basic,
                                      _target_features.subgroup_basic);
              _builder.addCapability(spv::Capability::GroupNonUniform);
              return _load_builtin(BuiltIn::SubgroupLocalInvocationId,
                                   _builder.makeUintType(32u));
          }
          case Tag::WARP_SIZE:
              return load_subgroup_size_builtin();
          case Tag::WARP_LANE_MASK_EQ:
              return load_lane_mask_builtin(BuiltIn::SubgroupEqMask);
          case Tag::WARP_LANE_MASK_GE:
              return load_lane_mask_builtin(BuiltIn::SubgroupGeMask);
          case Tag::WARP_LANE_MASK_GT:
              return load_lane_mask_builtin(BuiltIn::SubgroupGtMask);
          case Tag::WARP_LANE_MASK_LE:
              return load_lane_mask_builtin(BuiltIn::SubgroupLeMask);
          case Tag::WARP_LANE_MASK_LT:
              return load_lane_mask_builtin(BuiltIn::SubgroupLtMask);
          case Tag::SUBGROUP_COUNT:
          case Tag::SUBGROUP_ID:
              LUISA_ERROR(
                  "Raster SPIR-V stage cannot read special register '{}': "
                  "BuiltIn SubgroupId/NumSubgroups is only valid in compute, "
                  "mesh, and task execution models.",
                  xir::to_string(tag));
          default: LUISA_ERROR("Invalid SPIR-V raster special register '{}'.", xir::to_string(tag));
      }
  }

void SpirvCodegenEntry::_emit_raster_interface(spv::Function *function) noexcept {
    auto &stage = *_raster;
    auto &plan = *stage.info.plan;
    auto arg = *stage.info.entry->arguments().begin();
    auto payload = arg->type();
    auto f32 = _builder.makeFloatType(32);
    auto f4 = _builder.makeVectorType(f32, 4);
    auto variable = [&](Storage storage, spv::Id type, Decoration decoration, uint32_t index, const char *name) {
        auto id = _builder.createVariable(spv::NoPrecision, storage, type, name);
        _builder.addDecoration(id, decoration, static_cast<int32_t>(index));
        _register_entry_point_interface(id);
        return id;
    };
    auto builtin = [&](Storage storage, spv::Id type, BuiltIn kind, const char *name) {
        return variable(storage, type, Decoration::BuiltIn, static_cast<uint32_t>(kind), name);
    };
    auto varying = [&](Storage storage, uint32_t i) {
        auto v = plan.varyings[i];
        auto id = variable(storage, _convert_type(interface_type(v.type), Usage::READ), Decoration::Location, i, "varying");
        decorate_varying(_builder, id, v.interpolation);
        return id;
    };
    auto load = [&](spv::Id id) { return _builder.createLoad(id, spv::NoPrecision); };
    if (stage.info.vertex()) {
        // Fill only the declared lanes. Vulkan's implicit missing fourth
        // component is one, whereas AppData requires every missing lane zero.
        auto &mapping = stage.info.vertex_inputs;
        std::vector<spv::Id> fields(payload->members().size());
        std::vector<spv::Id> uv(4u);
        for (auto input : plan.mesh.inputs()) {
            auto index = static_cast<uint32_t>(input.semantic);
            if (mapping.explicit_fields) {
                auto field = mapping.fields[index];
                if (field == UINT32_MAX) { continue; }
                auto type = _convert_type(payload->members()[field], Usage::READ);
                fields[field] = load(variable(Storage::Input, type, Decoration::Location, index, "attribute"));
                continue;
            }
            auto t = index < 4u ? payload->members()[index] : payload->members()[4u]->element();
            auto element = input.element();
            auto scalar = _convert_type(element, Usage::READ);
            auto count = std::min(t->dimension(), input.channels());
            auto type = count == 1u ? scalar : _builder.makeVectorType(scalar, static_cast<int32_t>(count));
            auto value = load(variable(Storage::Input, type, Decoration::Location, index, "attribute"));
            if (scalar != f32) {
                auto output = count == 1u ? f32 : _builder.makeVectorType(f32, static_cast<int32_t>(count));
                value = _builder.createUnaryOp(element->is_uint32() ? Op::OpConvertUToF : Op::OpConvertSToF, output, value);
            }
            if (count < t->dimension()) {
                std::vector<spv::Id> lanes(t->dimension(), _builder.makeFloatConstant(0.f));
                for (auto i = 0u; i < count; ++i) {
                    lanes[i] = count == 1u ? value : _builder.createCompositeExtract(value, f32, i);
                }
                value = _builder.createCompositeConstruct(_convert_type(t, Usage::READ), lanes);
            }
            (index < 4u ? fields[index] : uv[index - 4u]) = value;
        }
        if (!mapping.explicit_fields) {
            for (auto i = 0u; i < 4u; ++i) {
                if (!fields[i]) { fields[i] = _builder.makeNullConstant(_convert_type(payload->members()[i], Usage::READ)); }
                if (!uv[i]) { uv[i] = _builder.makeNullConstant(_builder.makeVectorType(f32, 2)); }
            }
            fields[4u] = _builder.createCompositeConstruct(_convert_type(payload->members()[4u], Usage::READ), uv);
        }
        auto id = [&](BuiltIn kind) {
            auto input = builtin(Storage::Input, _builder.makeIntType(32), kind, "draw_index");
            return _builder.createUnaryOp(Op::OpBitcast, _builder.makeUintType(32), load(input));
        };
        if (mapping.vertex_id != UINT32_MAX) { fields[mapping.vertex_id] = id(BuiltIn::VertexIndex); }
        if (mapping.instance_id != UINT32_MAX) { fields[mapping.instance_id] = id(BuiltIn::InstanceIndex); }
        _value_map.emplace(arg, _builder.createCompositeConstruct(_convert_type(payload, Usage::READ), fields));
        stage.outputs.emplace_back(builtin(Storage::Output, f4, BuiltIn::Position, "position"));
        auto point_size = builtin(Storage::Output, f32, BuiltIn::PointSize, "point_size");
        _builder.createStore(_builder.makeFloatConstant(1.f), point_size);
        for (auto i = 0u; i < plan.varyings.size(); ++i) {
            stage.outputs.emplace_back(varying(Storage::Output, i));
        }
    } else {
        _builder.addExecutionMode(function, Mode::OriginUpperLeft);
        auto position = load(builtin(Storage::Input, f4, BuiltIn::FragCoord, "position"));
        if (payload->is_structure()) {
            std::vector<spv::Id> fields{position};
            for (auto i = 0u; i < plan.varyings.size(); ++i) {
                auto value = load(varying(Storage::Input, i));
                auto type = _convert_type(plan.varyings[i].type, Usage::READ);
                if (type != _builder.getTypeId(value)) { value = _builder.createUnaryOp(Op::OpFConvert, type, value); }
                fields.emplace_back(value);
            }
            position = _builder.createCompositeConstruct(_convert_type(payload, Usage::READ), fields);
        }
        _value_map.emplace(arg, position);
        for (auto i = 0u; i < plan.colors.size(); ++i) {
            auto type = _convert_type(interface_type(plan.colors[i]), Usage::READ);
            stage.outputs.emplace_back(variable(Storage::Output, type, Decoration::Location, i, "color"));
        }
        if (stage.info.depth != raster::Depth::none) {
            if (!stage.depth) { stage.depth = builtin(Storage::Output, f32, BuiltIn::FragDepth, "depth"); }
            _builder.addExecutionMode(function, Mode::DepthReplacing);
            if (stage.info.depth == raster::Depth::greater_equal) { _builder.addExecutionMode(function, Mode::DepthGreater); }
            if (stage.info.depth == raster::Depth::less_equal) { _builder.addExecutionMode(function, Mode::DepthLess); }
        }
    }
}

spv::Id SpirvCodegenEntry::_raster_helper() noexcept {
    if (!_raster || _raster->info.vertex()) { return spv::NoResult; }
    // HelperInvocation describes the initial invocation. After a demote
    // the dynamic query includes both edge helpers and demoted lanes.
    if (_raster->info.discard && _target_features.shader_demote_to_helper_invocation) {
        _builder.addExtension("SPV_EXT_demote_to_helper_invocation");
        _builder.addCapability(spv::Capability::DemoteToHelperInvocation);
        return _builder.createOp(Op::OpIsHelperInvocationEXT, _builder.makeBoolType(), std::vector<spv::Id>{});
    }
    if (!_raster->helper) {
        _raster->helper = _builder.createVariable(spv::NoPrecision, Storage::Input, _builder.makeBoolType(), "helper");
        _builder.addDecoration(_raster->helper, Decoration::BuiltIn, static_cast<int32_t>(BuiltIn::HelperInvocation));
        _register_entry_point_interface(_raster->helper);
    }
    return _builder.createLoad(_raster->helper, spv::NoPrecision);
}

spv::Block *SpirvCodegenEntry::_begin_raster_write() noexcept {
    auto helper = _raster_helper();
    if (!helper) { return nullptr; }
    auto write = _create_physical_block();
    auto done = _create_physical_block();
    auto merge = luisa::make_unique<spv::Instruction>(Op::OpSelectionMerge);
    merge->addIdOperand(done->getId());
    merge->addImmediateOperand(spv::SelectionControlMask::MaskNone);
    _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(merge)));
    _builder.createConditionalBranch(helper, done, write);
    _set_current_tail(write);
    return done;
}

void SpirvCodegenEntry::_end_raster_write(spv::Block *merge) noexcept {
    if (merge) {
        _builder.createBranch(false, merge);
        _set_current_tail(merge);
    }
}

void SpirvCodegenEntry::_emit_raster_return(const xir::Value *value) noexcept {
    if (value) {
        auto result = _emit_value(value);
        auto merge = _raster->info.discard ? _begin_raster_write() : nullptr;
        auto t = value->type();
        for (auto i = 0u; i < _raster->outputs.size(); ++i) {
            auto type = t->is_structure() ? t->members()[i] : t;
            auto v = t->is_structure() ? _builder.createCompositeExtract(result, _convert_type(type, Usage::READ), i) : result;
            if (auto wire = interface_type(type); wire != type) {
                v = _builder.createUnaryOp(Op::OpFConvert, _convert_type(wire, Usage::READ), v);
            }
            _builder.createStore(v, _raster->outputs[i]);
        }
        _end_raster_write(merge);
    }
    _builder.makeReturn(false);
}

  void SpirvCodegenEntry::_emit_raster_op(const xir::ThreadGroupInst *inst) noexcept {
      auto op = inst->op();
      if (raster::depth_mode(op) != raster::Depth::none) {
          auto value = _emit_value(inst->operand(0u));
          if (!_raster->depth) {
              // Callable bodies are emitted before the entry. Register this
              // stage-global output now and attach its modes at the entry.
              _raster->depth = _builder.createVariable(spv::NoPrecision, Storage::Output, _builder.makeFloatType(32), "depth");
              _builder.addDecoration(_raster->depth, Decoration::BuiltIn, static_cast<int32_t>(BuiltIn::FragDepth));
              _register_entry_point_interface(_raster->depth);
          }
          auto merge = _raster->info.discard ? _begin_raster_write() : nullptr;
          _builder.createStore(value, _raster->depth);
          _end_raster_write(merge);
          return;
      }
      if (op == xir::ThreadGroupOp::RASTER_QUAD_DDX || op == xir::ThreadGroupOp::RASTER_QUAD_DDY) {
          auto value = _emit_value(inst->operand(0u));
          _builder.addCapability(spv::Capability::DerivativeControl);
          auto derivative_op = op == xir::ThreadGroupOp::RASTER_QUAD_DDX ? Op::OpDPdxFine : Op::OpDPdyFine;
          // Vulkan derivatives operate on 32-bit components. Keep the DSL's half
          // quantization on both sides, including the rounding of the difference.
          auto type = _convert_type(inst->type(), Usage::READ);
          auto wide = _convert_type(interface_type(inst->type()), Usage::READ);
          if (type != wide) { value = _builder.createUnaryOp(Op::OpFConvert, wide, value); }
          auto derivative = _builder.createUnaryOp(derivative_op, wide, value);
          if (type != wide) { derivative = _builder.createUnaryOp(Op::OpFConvert, type, derivative); }
          _value_map.emplace(inst, derivative);
          return;
      }
      if (raster::is_raster_subgroup_operation(op) ||
          op == xir::ThreadGroupOp::SHADER_EXECUTION_REORDER) {
          // Subgroup/quad collectives share the exact compute lowering (and
          // its capability/target checks); SHADER_EXECUTION_REORDER is the same
          // optimization-only no-op in every execution model.
          _emit_thread_group_inst(inst);
          return;
      }
      LUISA_ERROR("Invalid SPIR-V raster thread-group operation '{}'.",
                  xir::to_string(op));
  }

bool SpirvCodegenEntry::_defer_raster_projection(const xir::Value *value, spv::Id offset) noexcept {
    if (!xir_codegen::extraction_only(value)) { return false; }
    _raster->projections.emplace(value, offset);
    return true;
}

bool SpirvCodegenEntry::_emit_raster_projection(const xir::ArithmeticInst *inst) noexcept {
    auto base = inst->operand(0u);
    auto it = _raster->projections.find(base);
    if (it == _raster->projections.end()) { return false; }
    auto address = it->second;
    luisa::fixed_vector<const xir::Value *, 4u> indices;
    for (auto i = 1u; i < inst->operand_count(); ++i) { indices.emplace_back(inst->operand(i)); }
    auto plan = plan_spirv_aggregate_indices(base->type(), indices);
    LUISA_ASSERT(plan && plan.indexed_type == inst->type(), "Invalid raster root projection. {}", plan.diagnostic);
    auto u32 = _builder.makeUintType(32);
    auto constant = 0u;
    for (auto &step : plan.steps) {
        if (step.kind == SpirvAggregateIndexKind::STRUCTURE_MEMBER) {
            auto members = step.aggregate_type->members();
            size_t offset{};
            for (auto i = 0u; i < step.constant_index; ++i) {
                offset = luisa::align(offset, members[i]->alignment()) + members[i]->size();
            }
            constant += static_cast<uint32_t>(luisa::align(offset, step.indexed_type->alignment()));
        } else {
            auto stride = static_cast<uint32_t>(step.indexed_type->size());
            if (step.is_constant) {
                constant += stride * static_cast<uint32_t>(step.constant_index);
            } else {
                auto index = _ensure_type(_emit_value(step.index), u32);
                auto delta = _builder.createBinOp(Op::OpIMul, u32, index, _builder.makeUintConstant(stride));
                address = _builder.createBinOp(Op::OpIAdd, u32, address, delta);
            }
        }
    }
    if (constant) { address = _builder.createBinOp(Op::OpIAdd, u32, address, _builder.makeUintConstant(constant)); }
    if (!_defer_raster_projection(inst, address)) {
        auto value = _emit_buffer_read_impl(_argument_buffer_id, address, inst->type(), inst->type()->alignment());
        _value_map.emplace(inst, value);
    }
    return true;
}

void SpirvCodegenEntry::_emit_raster_print(const xir::PrintInst *inst) noexcept {
    auto &info = _print_info.at(inst);
    auto align = std::max<size_t>(4u, info.type->alignment());
    auto size = luisa::align(align + info.type->size(), 16u);
    if (size > raster::kPrintCapacity) { return _reject_stage("print", "Raster print record too large."); }
    auto counter = _property_ids[_property_ids.size() - 2u];
    auto data = _property_ids.back();
    auto u32 = _builder.makeUintType(32);
    auto zero = _builder.makeUintConstant(0u);
    auto scope = _builder.makeUintConstant(spv::Scope::Device);
    auto length = _builder.makeUintConstant(static_cast<uint32_t>(size));
    auto ptr = _create_access_chain(Storage::StorageBuffer, counter, {zero, zero});
    // Every successful reservation extends one contiguous prefix. Check the
    // subtraction bound before adding, and retry only with the value observed
    // by the failed CAS. Even an arbitrarily long draw cannot wrap this word.
    auto boolean = _builder.makeBoolType();
    auto limit = _builder.makeUintConstant(static_cast<uint32_t>(raster::kPrintCapacity - size));
    auto initial = _builder.createOp(Op::OpAtomicLoad, u32, {ptr, scope, zero});
    if (!_raster->info.vertex()) {
        // Helper invocations do not perform atomics and their returned
        // values are undefined. They must never enter a retry loop.
        auto helper = _raster_helper();
        initial = _builder.createTriOp(Op::OpSelect, u32, helper, _builder.makeUintConstant(raster::kPrintCapacity), initial);
    }
    auto preheader = _builder.getBuildPoint();
    auto header = _create_physical_block();
    auto attempt = _create_physical_block();
    auto retry = _create_physical_block();
    auto reserved = _create_physical_block();
    _builder.createBranch(false, header);
    _set_current_tail(header);
    auto phi = luisa::make_unique<spv::Instruction>(_builder.getUniqueId(), u32, Op::OpPhi);
    auto expected = phi.get();
    auto offset = expected->getResultId();
    expected->addIdOperand(initial);
    expected->addIdOperand(preheader->getId());
    header->addInstruction(to_std_unique_ptr(std::move(phi)));
    auto fits = _builder.createBinOp(Op::OpULessThanEqual, boolean, offset, limit);
    _builder.createLoopMerge(reserved, retry, spv::LoopControlMask::MaskNone, {});
    _builder.createConditionalBranch(fits, attempt, reserved);
    _set_current_tail(attempt);
    auto end = _builder.createBinOp(Op::OpIAdd, u32, offset, length);
    auto observed = _builder.createOp(Op::OpAtomicCompareExchange, u32, {ptr, scope, zero, zero, end, offset});
    auto success = _builder.createBinOp(Op::OpIEqual, boolean, observed, offset);
    _builder.createConditionalBranch(success, reserved, retry);
    _set_current_tail(retry);
    expected->addIdOperand(observed);
    expected->addIdOperand(retry->getId());
    _builder.createBranch(false, header);
    _set_current_tail(reserved);
    auto write = _create_physical_block();
    auto done = _create_physical_block();
    auto merge = luisa::make_unique<spv::Instruction>(Op::OpSelectionMerge);
    merge->addIdOperand(done->getId());
    merge->addImmediateOperand(spv::SelectionControlMask::MaskNone);
    _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(merge)));
    _builder.createConditionalBranch(fits, write, done);
    _set_current_tail(write);
    auto id = _builder.makeUintConstant(_raster->printer_offset + static_cast<uint32_t>(info.index));
    _emit_buffer_write_impl(data, offset, id, Type::of<uint32_t>(), 4u);
    size_t field = align;
    for (auto use : inst->operand_uses()) {
        auto type = use->value()->type();
        field = luisa::align(field, type->alignment());
        auto address = _builder.createBinOp(Op::OpIAdd, u32, offset, _builder.makeUintConstant(static_cast<uint32_t>(field)));
        _emit_buffer_write_impl(data, address, _emit_value(use->value()), type, type->alignment());
        field += type->size();
    }
    _builder.createBranch(false, done);
    _set_current_tail(done);
}

}// namespace lc::spirv
