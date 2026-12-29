#include "raster.h"
#include "emit.h"
#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/instructions/thread_group.h>

namespace lc::dxil {
using namespace luisa::compute;
namespace {
using luisa::dxil::CompType;
using luisa::dxil::InterpolationMode;
using luisa::dxil::SemanticKind;
using luisa::dxil::SignatureElementDesc;

[[nodiscard]] InterpolationMode interpolation(RasterInterpolation mode) noexcept {
    switch (mode) {
        case RasterInterpolation::CENTER_PERSPECTIVE: return InterpolationMode::Linear;
        case RasterInterpolation::CENTER_NO_PERSPECTIVE: return InterpolationMode::LinearNoperspective;
        case RasterInterpolation::CENTROID_PERSPECTIVE: return InterpolationMode::LinearCentroid;
        case RasterInterpolation::CENTROID_NO_PERSPECTIVE: return InterpolationMode::LinearNoperspectiveCentroid;
        case RasterInterpolation::SAMPLE_PERSPECTIVE: return InterpolationMode::LinearSample;
        case RasterInterpolation::SAMPLE_NO_PERSPECTIVE: return InterpolationMode::LinearNoperspectiveSample;
        case RasterInterpolation::FLAT: return InterpolationMode::Constant;
        default: return InterpolationMode::Undefined;
    }
}

[[nodiscard]] CompType component_type(const Type *type) noexcept {
    if (type->is_vector()) { type = type->element(); }
    if (type->is_uint32()) { return CompType::U32; }
    if (type->is_int32()) { return CompType::I32; }
    if (type->is_float16()) { return CompType::F16; }
    return CompType::F32;
}

[[nodiscard]] uint32_t columns(const Type *type) noexcept {
    return type->is_vector() ? static_cast<uint32_t>(type->dimension()) : 1u;
}

[[nodiscard]] SignatureElementDesc signature(const char *name, SemanticKind kind,
                                             const Type *type, uint32_t index = 0u,
                                             InterpolationMode mode = InterpolationMode::Undefined) noexcept {
    return {.semantic_name = name, .semantic_index = index, .kind = kind,
            .comp_type = component_type(type), .interp_mode = mode, .cols = columns(type)};
}

}// namespace

void DxilCodegenContext::emit_raster_inputs(luisa::dxil::ValueId draw) noexcept {
    using namespace luisa::dxil;
    using Reg = xir::DerivedSpecialRegisterTag;
    auto &stage = _raster->info;
    auto &plan = *stage.plan;
    auto payload = *_kernel.arguments().begin();
    auto type = payload->type();
    auto zero = _builder.make_int_constant(32u, 0u);
    auto uint_type = Type::of<uint32_t>();
    auto f32 = _builder.make_float_type(32u);
    auto add_reg = [&](Reg reg, ValueId value) noexcept {
        _special_registers.emplace(static_cast<uint32_t>(reg), value);
    };
    auto input = [&](const SignatureElementDesc &desc, const Type *result) noexcept {
        auto id = _builder.add_input_signature_element(desc);
        std::array<ValueId, 4u> lanes{};
        for (auto i = 0u; i < desc.cols; ++i) {
            lanes[i] = _builder.create_load_input(id, zero, static_cast<uint8_t>(i));
        }
        if (desc.kind == SemanticKind::Position) {
            // DXIL loadInput exposes the homogeneous w. The fragment
            // position ABI carries reciprocal w, as in Metal and FragCoord.
            lanes[3u] = _builder.create_bin_op(luisa::dxil::BinaryOp::FDiv, _builder.make_float_constant(1.f), lanes[3u]);
        }
        return assemble_lanes(result, luisa::span{lanes}.first(desc.cols));
    };
    auto system_id = [&](const char *name, SemanticKind kind) noexcept {
        return input(signature(name, kind, uint_type, 0u,
                               stage.vertex() ? InterpolationMode::Undefined : InterpolationMode::Constant),
                     uint_type);
    };
    auto position = signature("SV_Position", SemanticKind::Position, Type::of<luisa::float4>(),
                              0u, stage.depth == raster::Depth::greater_equal || stage.depth == raster::Depth::less_equal ?
                                      InterpolationMode::LinearNoperspectiveCentroid : InterpolationMode::LinearNoperspective);
    auto varying = [&](uint32_t i) noexcept {
        auto v = plan.varyings[i];
        return signature("TEXCOORD", SemanticKind::Arbitrary, v.type, i, interpolation(v.interpolation));
    };
    auto object = extract_value_at(draw, 0u);
    add_reg(Reg::RASTER_OBJECT_ID, object);
    if (stage.vertex()) {
        auto &mapping = stage.vertex_inputs;
        auto app = _builder.make_undef(_types.register_type(type));
        // The fixed AppData path pads missing components with zero.
        std::array<ValueId, 4u> fields{};
        std::array<ValueId, 4u> coords{};
        for (auto a : plan.mesh.inputs()) {
            auto semantic = static_cast<uint32_t>(a.semantic);
            if (mapping.explicit_fields) {
                auto field = mapping.fields[semantic];
                if (field == UINT32_MAX) { continue; }
                auto target = type->members()[field];
                auto value = input(signature("ATTR", SemanticKind::Arbitrary, target, semantic), target);
                app = insert_value_at(app, value, field);
                continue;
            }
            auto target = semantic < 4u ? type->members()[semantic] : type->members()[4u]->element();
            auto desc = signature("ATTR", SemanticKind::Arbitrary, a.element(), semantic);
            desc.cols = a.channels();
            auto id = _builder.add_input_signature_element(desc);
            auto count = columns(target);
            std::array<ValueId, 4u> lanes{};
            for (auto i = 0u; i < count; ++i) {
                if (i >= desc.cols) {
                    lanes[i] = _builder.make_float_constant(0.f);
                } else {
                    auto v = _builder.create_load_input(id, zero, static_cast<uint8_t>(i));
                    if (desc.comp_type != CompType::F32) {
                        v = _builder.create_cast(desc.comp_type == CompType::U32 ?
                                                     luisa::dxil::CastOp::UIToFP : luisa::dxil::CastOp::SIToFP, v, f32);
                    }
                    lanes[i] = v;
                }
            }
            (semantic < 4u ? fields[semantic] : coords[semantic - 4u]) =
                assemble_lanes(target, luisa::span{lanes}.first(count));
        }
        if (!mapping.explicit_fields) {
            // Initialize every AppData field, including absent texture coordinates.
            auto uv = _builder.make_undef(_types.register_type(type->members()[4u]));
            auto zero_uv = _builder.make_null_constant(_types.register_type(type->members()[4u]->element()));
            for (auto i = 0u; i < 4u; ++i) {
                auto field = fields[i] ? fields[i] : _builder.make_null_constant(_types.register_type(type->members()[i]));
                app = insert_value_at(app, field, i);
                uv = insert_value_at(uv, coords[i] ? coords[i] : zero_uv, i);
            }
            app = insert_value_at(app, uv, 4u);
        }
        auto base_instance = extract_value_at(draw, 1u);
        auto base_vertex = extract_value_at(draw, 2u);
        auto vertex_id = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, system_id("SV_VertexID", SemanticKind::VertexID), base_vertex);
        auto instance_id = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, system_id("SV_InstanceID", SemanticKind::InstanceID), base_instance);
        if (mapping.vertex_id != UINT32_MAX) { app = insert_value_at(app, vertex_id, mapping.vertex_id); }
        if (mapping.instance_id != UINT32_MAX) { app = insert_value_at(app, instance_id, mapping.instance_id); }
        _values.emplace(payload, app);
        add_reg(Reg::RASTER_BASE_INSTANCE, base_instance);
        add_reg(Reg::KERNEL_ID, zero);
        _thread_id[0] = vertex_id;
        _thread_id[1] = instance_id;
        _thread_id[2] = object;
        _raster->outputs.emplace_back(_builder.add_output_signature_element(position));
        for (auto i = 0u; i < plan.varyings.size(); ++i) {
            _raster->outputs.emplace_back(_builder.add_output_signature_element(varying(i)));
        }
    } else {
        auto pos = input(position, Type::of<luisa::float4>());
        auto values = pos;
        if (type->is_structure()) {
            values = insert_value_at(_builder.make_undef(_types.register_type(type)), pos, 0u);
            for (auto i = 0u; i < plan.varyings.size(); ++i) {
                values = insert_value_at(values, input(varying(i), plan.varyings[i].type), i + 1u);
            }
        }
        _values.emplace(payload, values);
        if (stage.primitive_id) {
            add_reg(Reg::KERNEL_ID, system_id("SV_PrimitiveID", SemanticKind::PrimitiveID));
        }
        if (stage.front_facing) {
            auto front = system_id("SV_IsFrontFace", SemanticKind::IsFrontFace);
            add_reg(Reg::RASTER_FRONT_FACING, _builder.create_cmp(CmpPred::ICmpNE, front, zero));
        }
        if (stage.barycentrics) {
            auto bary = Type::of<luisa::float3>();
            add_reg(Reg::RASTER_BARYCENTRICS,
                    input(signature("SV_Barycentrics", SemanticKind::Barycentrics, bary,
                                    0u, InterpolationMode::Linear), bary));
        }
        if (_has_printer_resources) {
            for (auto i = 0u; i < 2u; ++i) {
                auto lane = _builder.create_extract_element(pos, _builder.make_int_constant(32u, i));
                _thread_id[i] = _builder.create_cast(luisa::dxil::CastOp::FPToUI, lane, _builder.make_int_type(32u));
            }
            _thread_id[2] = object;
        }
        for (auto i = 0u; i < plan.colors.size(); ++i) {
            _raster->outputs.emplace_back(_builder.add_output_signature_element(
                signature("SV_Target", SemanticKind::Target, plan.colors[i], i)));
        }
        if (stage.depth != raster::Depth::none) {
            auto kind = SemanticKind::Depth;
            auto name = "SV_Depth";
            if (stage.depth == raster::Depth::greater_equal) {
                kind = SemanticKind::DepthGreaterEqual;
                name = "SV_DepthGreaterEqual";
            } else if (stage.depth == raster::Depth::less_equal) {
                kind = SemanticKind::DepthLessEqual;
                name = "SV_DepthLessEqual";
            }
            _raster->depth_signature = _builder.add_output_signature_element(signature(name, kind, Type::of<float>()));
            _raster->depth_address = _builder.create_alloca(f32, {}, 4u, "depth");
        }
    }
    if (!_builder.pack_signatures()) { add_error("raster", "Failed to pack DXIL graphics signatures."); }
}

void DxilCodegenContext::emit_raster_return(const xir::Value *value) noexcept {
    auto zero = _builder.make_int_constant(32u, 0u);
    if (value) {
        auto output = emit_value(value);
        auto type = value->type();
        for (auto i = 0u; i < _raster->outputs.size(); ++i) {
            auto v = type->is_structure() ? extract_value_at(output, i) : output;
            auto t = type->is_structure() ? type->members()[i] : type;
            for (auto j = 0u; j < columns(t); ++j) {
                auto lane = t->is_vector() ? _builder.create_extract_element(v, _builder.make_int_constant(32u, j)) : v;
                _builder.create_store_output(_raster->outputs[i], zero, static_cast<uint8_t>(j), lane);
            }
        }
    }
    if (_raster->depth_address) {
        _builder.create_store_output(_raster->depth_signature, zero, 0u,
                                     _builder.create_load(_raster->depth_address, 4u));
    }
    _builder.create_branch(_exit_block);
}

bool DxilCodegenContext::needs_discard_flag() const noexcept {
    return _raster && _raster->info.discard && !_shader_model.at_least(6u, 6u);
}

luisa::dxil::ValueId DxilCodegenContext::emit_is_pixel_helper_lane() noexcept {
    using namespace luisa::dxil;
    if (_shader_model.at_least(6u, 6u)) {
        return _builder.create_dxil_op(DxilOpCode::IsHelperLane, _builder.make_bool_type(), {});
    }
    // Coverage identifies original edge helpers. A discarded lane can
    // return from the outlined discard helper with its coverage intact.
    auto coverage = _builder.create_dxil_op(DxilOpCode::Coverage, _builder.make_int_type(32u), {});
    auto helper = _builder.create_cmp(CmpPred::ICmpEQ, coverage, _builder.make_int_constant(32u, 0u));
    if (auto flag = _current_scope->discarded) {
        helper = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, helper, _builder.create_cmp(CmpPred::ICmpNE, _builder.create_load(flag, 4u), _builder.make_int_constant(32u, 0u)));
    }
    return helper;
}

void DxilCodegenContext::emit_raster_discard() noexcept {
    auto args = std::array{_builder.make_int_constant(1u, 1u)};
    if (auto flag = _current_scope->discarded) { _builder.create_store(_builder.make_int_constant(32u, 1u), flag, 4u); }
    static_cast<void>(_builder.create_dxil_op(luisa::dxil::DxilOpCode::Discard, _builder.make_void_type(), args));
    if (_current_scope->is_kernel) {
        _builder.create_branch(_exit_block);
    } else if (!_current_scope->function->type()) {
        // Return the demoted lane to the selection merge for later derivatives.
        _builder.create_return();
    } else {
        add_error("raster", "A DXIL discard helper must return void.");
    }
}

  luisa::dxil::ValueId DxilCodegenContext::emit_raster_op(const xir::Instruction *inst) noexcept {
      using namespace luisa::dxil;
      auto op = static_cast<const xir::ThreadGroupInst *>(inst)->op();
      if (raster::depth_mode(op) != raster::Depth::none) {
          auto value = emit_value(inst->operand(0u));
          _builder.create_store(value, _raster->depth_address, 4u);
          return {};
      }
      if (op != xir::ThreadGroupOp::RASTER_QUAD_DDX &&
          op != xir::ThreadGroupOp::RASTER_QUAD_DDY) {
          // Every non-derivative thread-group instruction in a raster stage
          // (the subgroup/warp collectives, quad lane ops, ballot/mask queries
          // and the sync markers) uses the same DXIL wave/subgroup lowering as
          // the compute profile; enforce the exact DXIL stage mask here as well
          // as in the dialect validator:
          //  * `dx.op.wave*` (WaveGetLaneIndex/Count, WaveActive*, WavePrefix*,
          //    WaveReadLane*, WaveMatch/WaveMultiPrefix* on SM 6.5+) carry the
          //    full VS/PS/CS stage mask and require `enable_wave_ops`.
          //  * `dx.op.quadReadLaneAt`/`dx.op.quadOp` and SM 6.7 `dx.op.quadVote`
          //    are Pixel/Compute-only, never valid in a vertex shader.
          //  * `SYNCHRONIZE_BLOCK` needs a thread group/TGSM and is compute-only;
          //    `SHADER_EXECUTION_REORDER` is a semantic no-op scheduling hint in
          //    every stage (raster_stage.h accepts it as such).
          //  * `SYNCHRONIZE_SUBGROUP` remains the documented wave-reconvergence
          //    marker / no-op (wave.cpp) in both raster stages.
          auto is_quad_op = [](xir::ThreadGroupOp op) noexcept {
              switch (op) {
                  case xir::ThreadGroupOp::QUAD_READ_LANE_AT:
                  case xir::ThreadGroupOp::QUAD_SWAP_X:
                  case xir::ThreadGroupOp::QUAD_SWAP_Y:
                  case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL:
                  case xir::ThreadGroupOp::QUAD_ALL:
                  case xir::ThreadGroupOp::QUAD_ANY: return true;
                  default: return false;
              }
          };
          if (op == xir::ThreadGroupOp::SHADER_EXECUTION_REORDER) {
              // Scheduling hint only: semantic no-op in every stage.
              return emit_thread_group_op(inst);
          }
          if (op == xir::ThreadGroupOp::SYNCHRONIZE_BLOCK) {
              add_error_at(inst, "the thread-group barrier (`SYNCHRONIZE_BLOCK`) is not "
                                 "available in a raster stage: a vertex/pixel shader has no "
                                 "thread group or TGSM");
              return {};
          }
          if (is_quad_op(op) && _raster->info.vertex()) {
              add_error_at(inst,
                           luisa::format("quad operation '{}' is not valid in a DXIL vertex shader: "
                                         "dx.op.quadReadLaneAt/quadOp/quadVote have a "
                                         "pixel/compute-stage-only stage mask",
                                         xir::to_string(op)));
              return {};
          }
          if (!_target.enable_wave_ops) {
              add_error_at(inst,
                           luisa::format("thread-group operation '{}' is a wave/quad intrinsic in a "
                                         "raster stage, but the native XIR-to-DXIL target has "
                                         "enable_wave_ops == false",
                                         xir::to_string(op)));
              return {};
          }
          return emit_thread_group_op(inst);
      }
      auto value = emit_value(inst->operand(0u));
      auto opcode = op == xir::ThreadGroupOp::RASTER_QUAD_DDX ?
                        DxilOpCode::DerivFineX : DxilOpCode::DerivFineY;
      auto type = inst->type();
      auto scalar = _types.register_type(type->is_vector() ? type->element() : type);
      std::array<ValueId, 4u> lanes{};
      for (auto i = 0u; i < columns(type); ++i) {
          auto lane = type->is_vector() ? _builder.create_extract_element(value, _builder.make_int_constant(32u, i)) : value;
          lanes[i] = _builder.create_dxil_op(opcode, scalar, std::array{lane});
      }
      return assemble_lanes(type, luisa::span{lanes}.first(columns(type)));
  }

}// namespace lc::dxil
