// Function Code Generation

#include "../hlsl_codegen.h"
#include <luisa/vstl/string_utility.h>
#include <luisa/ast/constant_data.h>
#include <luisa/ast/type_registry.h>
#include <luisa/ast/function_builder.h>
#include "../struct_generator.h"
#include "../codegen_stack_data.h"
#include <luisa/core/dynamic_module.h>
#include <luisa/core/logging.h>
#include <luisa/ast/external_function.h>


namespace lc::hlsl {

namespace {

[[nodiscard]] bool is_validation_resource(Type const *type) noexcept {
    return type->is_buffer() || type->is_bindless_array() ||
           type->is_accel();
}

[[nodiscard]] bool usage_reads(Usage usage) noexcept {
    return (luisa::to_underlying(usage) &
            luisa::to_underlying(Usage::READ)) != 0u ||
           usage == Usage::NONE;
}

[[nodiscard]] bool usage_writes(Usage usage) noexcept {
    return (luisa::to_underlying(usage) &
            luisa::to_underlying(Usage::WRITE)) != 0u;
}

// Software BF16 (builtin/bfloat16_fallback.bytes): a BF16 value is a raw
// 16-bit pattern, so the operators and intrinsics of the native HLSL type do not
// apply to it.  Every BF16 call is emitted as a `_lc_bf16_*` helper from that
// header instead; an empty name means the call needs no BF16-specific emission.
[[nodiscard]] vstd::string_view bf16_call_helper_name(CallOp op) noexcept {
    switch (op) {
        case CallOp::SELECT: return "select"sv;
        case CallOp::ABS: return "abs"sv;
        case CallOp::MIN: return "min"sv;
        case CallOp::MAX: return "max"sv;
        case CallOp::CLAMP: return "clamp"sv;
        case CallOp::SATURATE: return "saturate"sv;
        case CallOp::LERP: return "lerp"sv;
        case CallOp::SMOOTHSTEP: return "smoothstep"sv;
        case CallOp::STEP: return "step"sv;
        case CallOp::FMA: return "fma"sv;
        case CallOp::COPYSIGN: return "copysign"sv;
        case CallOp::SIN: return "sin"sv;
        case CallOp::COS: return "cos"sv;
        case CallOp::TAN: return "tan"sv;
        case CallOp::ASIN: return "asin"sv;
        case CallOp::ACOS: return "acos"sv;
        case CallOp::ATAN: return "atan"sv;
        case CallOp::ATAN2: return "atan2"sv;
        case CallOp::SINH: return "sinh"sv;
        case CallOp::COSH: return "cosh"sv;
        case CallOp::TANH: return "tanh"sv;
        case CallOp::ASINH: return "asinh"sv;
        case CallOp::ACOSH: return "acosh"sv;
        case CallOp::ATANH: return "atanh"sv;
        case CallOp::EXP: return "exp"sv;
        case CallOp::EXP2: return "exp2"sv;
        case CallOp::EXP10: return "exp10"sv;
        case CallOp::LOG: return "log"sv;
        case CallOp::LOG2: return "log2"sv;
        case CallOp::LOG10: return "log10"sv;
        case CallOp::POW: return "pow"sv;
        case CallOp::SQRT: return "sqrt"sv;
        case CallOp::RSQRT: return "rsqrt"sv;
        case CallOp::CEIL: return "ceil"sv;
        case CallOp::FLOOR: return "floor"sv;
        case CallOp::FRACT: return "fract"sv;
        case CallOp::TRUNC: return "trunc"sv;
        case CallOp::ROUND: return "round"sv;
        case CallOp::RINT: return "rint"sv;
        case CallOp::ISNAN: return "isnan"sv;
        case CallOp::ISINF: return "isinf"sv;
        case CallOp::DOT: return "dot"sv;
        case CallOp::CROSS: return "cross"sv;
        case CallOp::LENGTH: return "length"sv;
        case CallOp::LENGTH_SQUARED: return "length_sqr"sv;
        case CallOp::NORMALIZE: return "normalize"sv;
        case CallOp::REFLECT: return "reflect"sv;
        case CallOp::FACEFORWARD: return "faceforward"sv;
        case CallOp::REDUCE_SUM: return "reduce_sum"sv;
        case CallOp::REDUCE_PRODUCT: return "reduce_prod"sv;
        case CallOp::REDUCE_MIN: return "reduce_min"sv;
        case CallOp::REDUCE_MAX: return "reduce_max"sv;
        default: return {};
    }
}

  void print_validation_bound_name(
      vstd::StringBuilder &str, Variable variable) noexcept {
      str << "_validation_bound_"sv;
      vstd::to_string(variable.uid(), str);
  }

  // HLSL wave intrinsics are scalar in DXIL; vector/matrix operands must be
  // scalarized per component (and matrices per row, preserving the padded 3x4
  // layout). These helpers drive generated one-off HLSL wrapper functions so
  // the argument expression is evaluated exactly once.
    // DXIL/HLSL quad-stage intrinsics (pixel/compute-only, not vertex).
  [[nodiscard]] bool is_quad_wave_call_op(CallOp op) noexcept {
      switch (op) {
          case CallOp::QUAD_READ_LANE_AT:
          case CallOp::QUAD_SWAP_X:
          case CallOp::QUAD_SWAP_Y:
          case CallOp::QUAD_SWAP_DIAGONAL:
          case CallOp::QUAD_ALL:
          case CallOp::QUAD_ANY: return true;
          default: return false;
      }
  }

  [[nodiscard]] bool is_scalarizable_wave_call_op(CallOp op) noexcept {
        switch (op) {
            case CallOp::WARP_ACTIVE_ALL_EQUAL:
            case CallOp::WARP_ACTIVE_BIT_AND:
            case CallOp::WARP_ACTIVE_BIT_OR:
            case CallOp::WARP_ACTIVE_BIT_XOR:
            case CallOp::WARP_ACTIVE_MAX:
            case CallOp::WARP_ACTIVE_MIN:
            case CallOp::WARP_ACTIVE_PRODUCT:
            case CallOp::WARP_ACTIVE_SUM:
            case CallOp::WARP_PREFIX_PRODUCT:
            case CallOp::WARP_PREFIX_SUM:
            case CallOp::WARP_READ_LANE:
            case CallOp::WARP_READ_FIRST_ACTIVE_LANE:
            // Tier 1/2 subgroup/warp operations whose HLSL helpers are scalar.
            case CallOp::WARP_BROADCAST:
            case CallOp::WARP_SHUFFLE_XOR:
            case CallOp::WARP_SHUFFLE_UP:
            case CallOp::WARP_SHUFFLE_DOWN:
            case CallOp::WARP_PREFIX_SUM_INCLUSIVE:
            case CallOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
            case CallOp::WARP_MATCH_ANY:
            case CallOp::WARP_MULTI_PREFIX_SUM:
            case CallOp::WARP_MULTI_PREFIX_PRODUCT:
            case CallOp::WARP_MULTI_PREFIX_BIT_AND:
            case CallOp::WARP_MULTI_PREFIX_BIT_OR:
            case CallOp::WARP_MULTI_PREFIX_BIT_XOR:
            case CallOp::WARP_CLUSTERED_SUM:
            case CallOp::WARP_CLUSTERED_PRODUCT:
            case CallOp::WARP_CLUSTERED_MIN:
            case CallOp::WARP_CLUSTERED_MAX:
            case CallOp::WARP_CLUSTERED_BIT_AND:
            case CallOp::WARP_CLUSTERED_BIT_OR:
            case CallOp::WARP_CLUSTERED_BIT_XOR:
            case CallOp::QUAD_READ_LANE_AT:
            case CallOp::QUAD_SWAP_X:
            case CallOp::QUAD_SWAP_Y:
            case CallOp::QUAD_SWAP_DIAGONAL:
            case CallOp::WARP_ROTATE: return true;
            default: return false;
        }
    }

    [[nodiscard]] vstd::string_view wave_scalar_intrinsic_name(CallOp op) noexcept {
        switch (op) {
            case CallOp::WARP_ACTIVE_ALL_EQUAL: return "WaveActiveAllEqual"sv;
            case CallOp::WARP_ACTIVE_BIT_AND: return "WaveActiveBitAnd"sv;
            case CallOp::WARP_ACTIVE_BIT_OR: return "WaveActiveBitOr"sv;
            case CallOp::WARP_ACTIVE_BIT_XOR: return "WaveActiveBitXor"sv;
            case CallOp::WARP_ACTIVE_MAX: return "WaveActiveMax"sv;
            case CallOp::WARP_ACTIVE_MIN: return "WaveActiveMin"sv;
            case CallOp::WARP_ACTIVE_PRODUCT: return "WaveActiveProduct"sv;
            case CallOp::WARP_ACTIVE_SUM: return "WaveActiveSum"sv;
            case CallOp::WARP_PREFIX_PRODUCT: return "WavePrefixProduct"sv;
            case CallOp::WARP_PREFIX_SUM: return "WavePrefixSum"sv;
            case CallOp::WARP_READ_LANE: return "WaveReadLaneAt"sv;
            case CallOp::WARP_READ_FIRST_ACTIVE_LANE: return "WaveReadLaneFirst"sv;
            case CallOp::WARP_BROADCAST: return "_warp_broadcast"sv;
            case CallOp::WARP_SHUFFLE_XOR: return "_warp_shuffle_xor"sv;
            case CallOp::WARP_SHUFFLE_UP: return "_warp_shuffle_up"sv;
            case CallOp::WARP_SHUFFLE_DOWN: return "_warp_shuffle_down"sv;
            case CallOp::WARP_PREFIX_SUM_INCLUSIVE: return "_warp_prefix_sum_inclusive"sv;
            case CallOp::WARP_PREFIX_PRODUCT_INCLUSIVE: return "_warp_prefix_product_inclusive"sv;
            case CallOp::WARP_MATCH_ANY: return "_warp_match_any"sv;
            case CallOp::WARP_MULTI_PREFIX_SUM: return "_warp_multi_prefix_sum"sv;
            case CallOp::WARP_MULTI_PREFIX_PRODUCT: return "_warp_multi_prefix_product"sv;
            case CallOp::WARP_MULTI_PREFIX_BIT_AND: return "_warp_multi_prefix_bit_and"sv;
            case CallOp::WARP_MULTI_PREFIX_BIT_OR: return "_warp_multi_prefix_bit_or"sv;
            case CallOp::WARP_MULTI_PREFIX_BIT_XOR: return "_warp_multi_prefix_bit_xor"sv;
            case CallOp::WARP_CLUSTERED_SUM: return "_warp_clustered_sum"sv;
            case CallOp::WARP_CLUSTERED_PRODUCT: return "_warp_clustered_product"sv;
            case CallOp::WARP_CLUSTERED_MIN: return "_warp_clustered_min"sv;
            case CallOp::WARP_CLUSTERED_MAX: return "_warp_clustered_max"sv;
            case CallOp::WARP_CLUSTERED_BIT_AND: return "_warp_clustered_bit_and"sv;
            case CallOp::WARP_CLUSTERED_BIT_OR: return "_warp_clustered_bit_or"sv;
            case CallOp::WARP_CLUSTERED_BIT_XOR: return "_warp_clustered_bit_xor"sv;
            case CallOp::QUAD_READ_LANE_AT: return "_quad_read_lane_at"sv;
            case CallOp::QUAD_SWAP_X: return "_quad_swap_x"sv;
            case CallOp::QUAD_SWAP_Y: return "_quad_swap_y"sv;
            case CallOp::QUAD_SWAP_DIAGONAL: return "_quad_swap_diagonal"sv;
            case CallOp::WARP_ROTATE: return "_warp_rotate"sv;
            default: return {};
        }
    }

}// namespace

// Generate function declaration
void CodegenUtility::GetFunctionDecl(Function func, vstd::StringBuilder &str) {
    vstd::StringBuilder data;
    uint64 tempIdx = 0;
    auto GetTemplateName = [&] {
        data << 'T';
        vstd::to_string(tempIdx, data);
        tempIdx++;
    };
    auto GetTypeName = [&](Type const *t, Usage usage) {
        if (t->is_texture() || t->is_buffer())
            GetTemplateName();
        else
            CodegenUtility::GetTypeName(*t, data, usage);
    };
    if (func.return_type()) {
        CodegenUtility::GetTypeName(*func.return_type(), data, Usage::READ);
    } else {
        data += "void"sv;
    }
    {
        data += " "sv;
        GetFunctionName(func, data);
        if (func.arguments().empty()) {
            data += "()"sv;
        } else {
            data += '(';
            bool has_emitted_arg = false;
            for (auto &&i : func.arguments()) {
                RegistStructType(i.type());
                if (opt->IsPromotedResourceArg(func, i)) {
                    continue;
                }
                Usage usage = func.variable_usage(i.uid());
                if (i.tag() == Variable::Tag::REFERENCE) {
                    if ((static_cast<uint32_t>(usage) & static_cast<uint32_t>(Usage::WRITE)) != 0) {
                        data += opt->isSpirv ? "[[vk::ext_reference]] inout "sv : "inout "sv;
                    }
                }

                vstd::StringBuilder varName;
                CodegenUtility::GetVariableName(func, i, varName);
                if (opt->isSpirv && i.type()->is_texture() &&
                    usage_reads(usage) && usage_writes(usage)) {
                    GetTemplateName();
                    data << ' ' << varName << ',';
                    GetTemplateName();
                    data << ' ' << varName << "_rw,"sv;
                } else if (i.type()->is_accel()) {
                    if ((to_underlying(usage) & to_underlying(Usage::WRITE)) == 0) {
                        CodegenUtility::GetTypeName(*i.type(), data, usage);
                        data << ' ' << varName << ',';
                    }
                    GetTemplateName();
                    data << ' ' << varName << "Inst,"sv;
                    if (opt->fallback_rtx) {
                        // Software ray tracing: the tree's region base is part of
                        // the acceleration view's frame of reference, so a
                        // callable takes it as a plain parameter and forwards it
                        // to whatever it calls (fallback_rtx_header.bytes).
                        data << "uint "sv << varName << "Base,"sv;
                    }
                    // The host-injected instance count for ACCEL_SIZE, exactly
                    // like the buffer validation bounds above.
                    if (opt->enable_debug_info &&
                        is_validation_resource(i.type())) {
                        data << ",uint "sv;
                        print_validation_bound_name(data, i);
                        data << ',';
                    }
                } else {
                    GetTypeName(i.type(), usage);
                    data << ' ';
                    data << varName;
                    if (!opt->isSpirv && i.type()->tag() == Type::Tag::CUSTOM &&
                        (i.type()->description() == "LC_RayQueryAll"sv ||
                         i.type()->description() == "LC_RayQueryAny"sv)) {
                        data << (i.tag() == Variable::Tag::REFERENCE ? ",inout float "sv : ",float "sv)
                             << varName << "_tmin"sv;
                    }
                    if (opt->enable_debug_info &&
                        is_validation_resource(i.type())) {
                        data << ",uint "sv;
                        print_validation_bound_name(data, i);
                    }
                    data << ',';
                }
                has_emitted_arg = true;
            }
            if (has_emitted_arg) {
                data[data.size() - 1] = ')';
            } else {
                data += ')';
            }
        }
    }
    if (tempIdx > 0) {
        str << "template<"sv;
        for (uint64 i : vstd::range(tempIdx)) {
            str << "typename T"sv;
            vstd::to_string(static_cast<int64_t>(i), str);
            str << ',';
        }
        *(str.end() - 1) = '>';
    }
    str << '\n'
        << data;
}

// Get callable function name
void CodegenUtility::GetFunctionName(Function callable, vstd::StringBuilder &str) {
    auto &&count_and_name = opt->GetFuncCountAndName(callable);
    str << (count_and_name.second.empty() ? "custom_"sv : luisa::string_view{count_and_name.second}) << luisa::format("{}", count_and_name.first);
}

void CodegenUtility::GetFunctionName(CallExpr const *expr, vstd::StringBuilder &str, StringStateVisitor &vis) {

    auto args = expr->arguments();
    auto IsNumVec3 = [&](Type const &t) {
        if (t.tag() != Type::Tag::VECTOR || t.dimension() != 3) return false;
        auto &&ele = *t.element();
        return ele.is_scalar();
    };
    auto PrintArgs = [&](size_t offset = 0) {
        if (args.empty()) return;
        auto last = args.size() - 1;
        for (auto i : vstd::range(static_cast<size_t>(offset), static_cast<size_t>(last))) {
            args[i]->accept(vis);
            str << ',';
        }
        args.back()->accept(vis);
    };
    auto PrintTypedBindlessBufferIndex = [&](Expression const *array,
                                             Expression const *slot) {
        str << "_TYPED_BUFFER_INDEX(";
        array->accept(vis);
        str << ',';
        slot->accept(vis);
        str << ')';
    };
    auto PrintTypedBindlessBufferOffset = [&](Expression const *array,
                                              Expression const *slot,
                                              Expression const *offset) {
        str << "(_TYPED_BUFFER_BIAS(";
        array->accept(vis);
        str << ',';
        slot->accept(vis);
        str << ")+";
        offset->accept(vis);
        str << ')';
    };
    auto PrintValidationBound = [&](Expression const *resource) {
        LUISA_ASSERT(
            resource != nullptr && resource->tag() == Expression::Tag::REF,
            "HLSL debug validation requires a referenced resource expression.");
        auto variable = static_cast<RefExpr const *>(resource)->variable();
        LUISA_ASSERT(
            is_validation_resource(variable.type()),
            "HLSL debug validation bound requested for non-buffer resource {}.",
            variable.type()->description());
        if (opt->funcType == CodegenStackData::FuncType::Callable) {
            print_validation_bound_name(str, variable);
            return;
        }
        auto key = CodegenStackData::ValidateKey{
            vis.f.hash(), variable.uid()};
        auto iter = opt->validate_index_map.find(key);
        LUISA_ASSERT(
            iter != opt->validate_index_map.end(),
            "Missing HLSL debug-validation slot for resource {} in function {}.",
            variable.uid(), vis.f.hash());
        str << "_Global[0]._validate_"sv;
        vstd::to_string(iter->second, str);
    };
    // Software ray tracing: the fallback entry points of
    // fallback_rtx_header.bytes take the acceleration view, the ray, the mask,
    // the instance view and the tree's region base, in that order.  The base is
    // the global (or parameter, inside a callable) named `<accel variable>Base`:
    // on the SPIR-V route the global is a field of the push-constant block
    // (`dsp_c.<accel variable>Base`, see entry_points.cpp), on DX a cbuffer the
    // command encoder writes through its root constants.  A callable receives
    // the base as a parameter and only forwards it.
    auto PrintFallbackAccelBase = [&](Expression const *accel) {
        if (opt->isSpirv && vis.f.tag() == Function::Tag::KERNEL) {
            str << "dsp_c."sv;
        }
        accel->accept(vis);
        str << "Base"sv;
    };
    auto PrintFallbackTraceArgs = [&](size_t mask_index) {
        args[0u]->accept(vis);// accel
        str << ',';
        args[1u]->accept(vis);// ray
        str << ',';
        args[mask_index]->accept(vis);// mask
        str << ',';
        args[0u]->accept(vis);
        str << "Inst,"sv;
        PrintFallbackAccelBase(args[0u]);
    };
    auto ReportFallbackUnsupported = [&](luisa::string_view what) {
        LUISA_ERROR(
            "{} is not available on the software ray-tracing fallback "
            "(DeviceConfigExt::use_fallback_rtx()): the fallback implements "
            "closest-hit and any-hit tracing over triangle meshes only.  Run on a "
            "device with hardware ray tracing (and leave use_fallback_rtx() "
            "false), or rewrite the shader without {}.",
            what, what);
    };
    auto PrintValidationBoundArgument = [&](Expression const *resource) {
        if (opt->enable_debug_info) {
            str << ',';
            PrintValidationBound(resource);
        }
    };
    auto IsSplitTextureView = [&](Expression const *resource) {
        if (!opt->isSpirv || !resource->type()->is_texture()) {
            return false;
        }
        LUISA_ASSERT(
            resource->tag() == Expression::Tag::REF,
            "HLSL texture-view selection requires a referenced texture.");
        auto variable = static_cast<RefExpr const *>(resource)->variable();
        auto usage = vis.f.variable_usage(variable.uid());
        return usage_reads(usage) && usage_writes(usage);
    };
    auto PrintTextureView = [&](Expression const *resource, bool writable) {
        resource->accept(vis);
        if (writable && IsSplitTextureView(resource)) {
            str << "_rw"sv;
        }
      };
      // DXIL/HLSL quad operations (`QuadReadLaneAt`, `QuadReadAcrossX/Y/Diagonal`,
      // `QuadAll`/`QuadAny`) are Pixel/Compute-stage intrinsics: a raster vertex
      // shader may not issue them (compute kernels keep the full surface).
      auto CheckQuadStage = [&]() noexcept {
          if (opt->isRaster) [[unlikely]] {
              LUISA_ASSERT(opt->isPixelShader, "quad ops can only be used in pixel shader");
          }
      };
      auto TypeToCoop = [](CoopRefVecType type, vstd::StringBuilder &sb) {
          switch (type) {
            case CoopRefVecType::UINT8:
                sb << "dx::linalg::DATA_TYPE_UINT8";
                break;
            case CoopRefVecType::INT8:
                sb << "dx::linalg::DATA_TYPE_SINT8";
                break;
            case CoopRefVecType::UINT32:
                sb << "dx::linalg::DATA_TYPE_UINT32";
                break;
            case CoopRefVecType::INT32:
                sb << "dx::linalg::DATA_TYPE_SINT32";
                break;
            case CoopRefVecType::FLOAT16:
                sb << "dx::linalg::DATA_TYPE_FLOAT16";
                break;
            case CoopRefVecType::FLOAT32:
                sb << "dx::linalg::DATA_TYPE_FLOAT32";
                break;
            case CoopRefVecType::FLOAT8_E4M3:
                sb << "dx::linalg::DATA_TYPE_FLOAT8_E4M3";
                break;
            case CoopRefVecType::FLOAT8_E5M2:
                sb << "dx::linalg::DATA_TYPE_FLOAT8_E5M2";
                break;
            default:
                LUISA_ERROR("Illegal coop type.");
        }
    };
    check_builtin_call_valid(expr->op(), expr->type(), args);
    auto mark_coherent = [&](Expression const *expr) {
        LUISA_DEBUG_ASSERT(expr->tag() == Expression::Tag::REF);
        auto buffer_expr = static_cast<RefExpr const *>(expr);
        opt->globallyCoherentBuffers.emplace(vis.f.builder()).value().emplace(buffer_expr->variable().uid());
        if (auto const *promoted = opt->FindPromotedResourceArg(vis.f, buffer_expr->variable())) {
            opt->globallyCoherentBuffers.emplace(opt->kernel.builder()).value().emplace(promoted->uid());
        }
    };
    // Software BF16: emit the `_lc_bf16_*` helper of builtin/bfloat16_fallback.bytes
    // instead of the native HLSL spelling whenever a BF16 value takes part in the
    // call (as its result or as one of its arguments).
    if (opt->bf16_fallback) {
        auto bf16_involved = CodegenUtility::IsBf16(expr->type());
        for (auto i = 0u; !bf16_involved && i < args.size(); ++i) {
            bf16_involved = CodegenUtility::IsBf16(args[i]->type());
        }
        if (bf16_involved) {
            if (auto helper = bf16_call_helper_name(expr->op());
                !helper.empty()) {
                str << "_lc_bf16_"sv << helper << '(';
                if (expr->op() == CallOp::SELECT) {
                    // The AST spells `select(false_value, true_value, condition)` and the
                    // generated HLSL `select(condition, true_value, false_value)`; the
                    // helper keeps that operand role order.
                    args[2]->accept(vis);
                    str << ',';
                    args[1]->accept(vis);
                    str << ',';
                    args[0]->accept(vis);
                } else {
                    PrintArgs();
                }
                str << ')';
                return;
            }
        }
    }
      if (!args.empty() && args[0] != nullptr && args[0]->type() != nullptr &&
          expr->type() != nullptr && opt->incrementalFunc != nullptr &&
          is_scalarizable_wave_call_op(expr->op())) {
            auto op = expr->op();
            if (is_quad_wave_call_op(op)) { CheckQuadStage(); }
            auto intrinsic = wave_scalar_intrinsic_name(op);
          auto *arg_type = args[0]->type();
          auto *ret_type = expr->type();
          auto is_match_any = op == CallOp::WARP_MATCH_ANY;
          auto vector_scalarizable =
              arg_type->is_vector() &&
              ((ret_type->is_vector() &&
                ret_type->dimension() == arg_type->dimension()) ||
               is_match_any);
          auto matrix_scalarizable =
              !is_match_any && arg_type->is_matrix() && ret_type->is_matrix() &&
              ret_type->dimension() == arg_type->dimension();
          if (!intrinsic.empty() && (vector_scalarizable || matrix_scalarizable)) {
              auto extra_hash = uint64_t{0u};
              for (auto i = size_t{1u}; i < args.size(); ++i) {
                  auto *extra_type = args[i] != nullptr ? args[i]->type() : nullptr;
                  extra_hash = luisa::hash_combine(
                      {extra_hash,
                       extra_type != nullptr ? extra_type->hash() : uint64_t{0u}});
              }
              auto key = luisa::hash_combine({static_cast<uint64_t>(op),
                                              arg_type->hash(),
                                              ret_type->hash()});
              key = luisa::hash_combine({key, extra_hash});
              auto helper_name = luisa::format("_lc_wave_{}_{:016x}",
                                               static_cast<uint32_t>(op), key);
              auto extra_arg_count = args.size() > 1u ? args.size() - 1u : size_t{0u};
              if (opt->wave_helper_funcs.emplace(key).second) {
                  auto &fn = *opt->incrementalFunc;
                  auto append_type = [&](const Type *t) {
                      GetTypeName(*t, fn, Usage::READ, true);
                  };
                  auto append_extra_call_args = [&]() noexcept {
                      for (auto i = size_t{0u}; i < extra_arg_count; ++i) {
                          fn << ",a" << (i + 1u);
                      }
                  };
                  fn << '\n';
                  append_type(ret_type);
                  fn << ' ' << helper_name << '(';
                  append_type(arg_type);
                  fn << " v";
                  for (auto i = size_t{0u}; i < extra_arg_count; ++i) {
                      fn << ',';
                      append_type(args[i + 1u]->type());
                      fn << " a" << (i + 1u);
                  }
                  fn << "){";
                  if (is_match_any) {
                      // A multi-component match mask is the component-wise AND
                      // of the scalar `_warp_match_any` masks.
                      static constexpr char components[] = "xyzw";
                      auto lanes = arg_type->dimension();
                      fn << "uint4 r=" << intrinsic << "(v." << components[0];
                      append_extra_call_args();
                      fn << ");";
                      for (uint32_t i = 1u; i < lanes; ++i) {
                          fn << "r=r&" << intrinsic << "(v." << components[i];
                          append_extra_call_args();
                          fn << ");";
                      }
                      fn << "return r;";
                  } else if (arg_type->is_vector()) {
                      static constexpr char components[] = "xyzw";
                      auto lanes = arg_type->dimension();
                      fn << "return ";
                      append_type(ret_type);
                      fn << '(';
                      for (uint32_t i = 0u; i < lanes; ++i) {
                          if (i != 0u) { fn << ','; }
                          fn << intrinsic << "(v." << components[i];
                          append_extra_call_args();
                          fn << ')';
                      }
                      fn << ");";
                  } else {
                      static constexpr char components[] = "xyzw";
                      auto dimension = arg_type->dimension();
                      auto emit_scalar = [&](char component, uint32_t row) {
                          fn << intrinsic << "(v[" << row << "]." << component;
                          append_extra_call_args();
                          fn << ')';
                      };
                      if (dimension == 2u) {
                          fn << "return _float2x2(";
                          for (uint32_t r = 0u; r < 2u; ++r) {
                              if (r != 0u) { fn << ','; }
                              fn << "float2(";
                              emit_scalar(components[0], r);
                              fn << ',';
                              emit_scalar(components[1], r);
                              fn << ')';
                          }
                          fn << ");";
                      } else if (dimension == 3u) {
                          fn << "return _float3x3(";
                          for (uint32_t r = 0u; r < 3u; ++r) {
                              if (r != 0u) { fn << ','; }
                              fn << "float3(";
                              emit_scalar(components[0], r);
                              fn << ',';
                              emit_scalar(components[1], r);
                              fn << ',';
                              emit_scalar(components[2], r);
                              fn << ')';
                          }
                          fn << ");";
                      } else {
                          fn << "return _float4x4(";
                          for (uint32_t r = 0u; r < 4u; ++r) {
                              if (r != 0u) { fn << ','; }
                              fn << "float4(";
                              emit_scalar(components[0], r);
                              fn << ',';
                              emit_scalar(components[1], r);
                              fn << ',';
                              emit_scalar(components[2], r);
                              fn << ',';
                              emit_scalar(components[3], r);
                              fn << ')';
                          }
                          fn << ");";
                      }
                  }
                  fn << "}\n";
              }
              str << helper_name << '(';
              args[0]->accept(vis);
              for (auto i = size_t{1u}; i < args.size(); ++i) {
                  str << ',';
                  args[i]->accept(vis);
              }
              str << ')';
              return;
          }
      }
      switch (expr->op()) {
          case CallOp::CUSTOM:
            GetFunctionName(expr->custom(), str);
            str << '(';
            {
                uint64 sz = 0;
                auto custom_arguments = expr->custom().arguments();
                LUISA_ASSERT(
                    custom_arguments.size() == args.size(),
                    "HLSL custom-call argument count mismatch: expected {}, got {}.",
                    custom_arguments.size(), args.size());
                auto iter = opt->globallyCoherentBuffers.find(expr->custom().builder());
                bool first_emitted = true;
                for (auto &&i : args) {
                    auto formal = custom_arguments[sz];
                    // globallycoherent propagated even when formal is promoted to kernel global
                    if (i->type()->is_buffer() && i->tag() == Expression::Tag::REF && iter) {
                        if (iter.value().contains(formal.uid())) {
                            auto actual_var = static_cast<RefExpr const *>(i)->variable();
                            opt->globallyCoherentBuffers.emplace(vis.f.builder()).value().emplace(actual_var.uid());
                            if (auto const *promoted = opt->FindPromotedResourceArg(vis.f, actual_var)) {
                                opt->globallyCoherentBuffers.emplace(opt->kernel.builder()).value().emplace(promoted->uid());
                            }
                        }
                    }
                    if (opt->IsPromotedResourceArg(expr->custom(), formal)) {
                        ++sz;
                        continue;
                    }
                    if (!first_emitted) {
                        str << ',';
                    }
                    first_emitted = false;
                    if (i->type()->is_accel()) {
                        if ((static_cast<uint>(expr->custom().variable_usage(formal.uid())) & static_cast<uint>(Usage::WRITE)) == 0) {
                            i->accept(vis);
                            str << ',';
                        }
                        i->accept(vis);
                        str << "Inst"sv;
                        if (opt->fallback_rtx) {
                            // The callee's acceleration view carries its own
                            // region base (see GetFunctionDecl).
                            str << ',';
                            PrintFallbackAccelBase(i);
                        }
                    } else {
                        if (opt->isSpirv && formal.type()->is_texture()) {
                            auto formal_usage =
                                expr->custom().variable_usage(formal.uid());
                            auto reads = usage_reads(formal_usage);
                            auto writes = usage_writes(formal_usage);
                            LUISA_ASSERT(
                                reads || writes,
                                "HLSL callable texture argument {} has no resource usage.",
                                formal.uid());
                            if (reads) {
                                PrintTextureView(i, false);
                            }
                            if (writes) {
                                if (reads) { str << ','; }
                                PrintTextureView(i, true);
                            }
                        } else {
                            i->accept(vis);
                            if (!opt->isSpirv && formal.type()->tag() == Type::Tag::CUSTOM &&
                                (formal.type()->description() == "LC_RayQueryAll"sv ||
                                 formal.type()->description() == "LC_RayQueryAny"sv)) {
                                str << ',';
                                i->accept(vis);
                                str << "_tmin"sv;
                            }
                        }
                        if (opt->enable_debug_info &&
                            is_validation_resource(formal.type())) {
                            str << ',';
                            PrintValidationBound(i);
                        }
                    }
                    ++sz;
                }
            }
            str << ')';
            return;
        case CallOp::EXTERNAL:
            str << expr->external()->name();
            break;
        case CallOp::ALL:
            str << "all"sv;
            break;
        case CallOp::ANY:
            str << "any"sv;
            break;
        case CallOp::SELECT:
            str << "select"sv;
            str << '(';
            args[2]->accept(vis);
            str << ',';
            args[1]->accept(vis);
            str << ',';
            args[0]->accept(vis);
            str << ')';
            return;
        case CallOp::CLAMP:
            str << "clamp"sv;
            break;
        case CallOp::SATURATE:
            str << "saturate"sv;
            break;
        case CallOp::LERP:
            str << "lerp"sv;
            break;
        case CallOp::STEP:
            str << "step"sv;
            break;
        case CallOp::SMOOTHSTEP:
            str << "smoothstep"sv;
            break;
        case CallOp::ABS: {
            auto elem = expr->type()->is_vector() ? expr->type()->element() : expr->type();
            if (opt->emulate_8bit && elem->is_int8()) {
                str << "_lc_wrap_i8(abs("sv;
                PrintArgs();
                str << "))"sv;
                return;
            }
            str << "abs"sv;
        } break;
        case CallOp::MAX:
            str << "max"sv;
            break;
        case CallOp::MIN:
            str << "min"sv;
            break;
        case CallOp::POW: {
            auto exponent_type = args[1]->type();
            auto element = exponent_type->is_vector() ? exponent_type->element() : exponent_type;
            if (element->is_int() || element->is_uint()) {
                auto vector_result = expr->type()->is_vector();
                auto lanes = vector_result ? expr->type()->dimension() : 1u;
                if (vector_result) {
                    GetTypeName(*expr->type(), str, Usage::READ);
                    str << '(';
                }
                for (auto lane = 0u; lane < lanes; lane++) {
                    if (lane != 0u) { str << ','; }
                    str << "_lc_powi("sv;
                    for (auto arg = 0u; arg < 2u; arg++) {
                        if (arg != 0u) { str << ','; }
                        str << '(';
                        args[arg]->accept(vis);
                        str << ')';
                        if (args[arg]->type()->is_vector()) {
                            str << '.' << "xyzw"[lane];
                        }
                    }
                    str << ')';
                }
                if (vector_result) { str << ')'; }
                return;
            }
            str << "pow"sv;
            break;
        }
        case CallOp::CLZ:
            LUISA_DEBUG_ASSERT(args.size() == 1);
            // CLZ always returns uint (32-bit) per DSL semantics,
            // so cast argument to uint and use 31 as the bit-width.
            str << "_clz("sv;
            if (args[0]->type()->is_vector()) {
                str << "uint"sv << args[0]->type()->dimension() << ",("sv;
                str << "uint"sv << args[0]->type()->dimension() << ")("sv;
                args[0]->accept(vis);
                str << "),31)"sv;
            } else if (args[0]->type()->size() < 4u) {
                str << "uint,("sv;
                str << "uint)("sv;
                args[0]->accept(vis);
                str << "),31)"sv;
            } else {
                str << "uint,"sv;
                args[0]->accept(vis);
                str << ",31)"sv;
            }
            return;
        case CallOp::CTZ:
            str << "_ctz"sv;
            break;
        case CallOp::POPCOUNT:
            str << "countbits"sv;
            break;
        case CallOp::REVERSE: {
            // REVERSE always returns uint (32-bit) per DSL semantics,
            // so cast argument to uint before reversing bits.
            LUISA_DEBUG_ASSERT(args.size() == 1);
            auto operand_type = args[0]->type();
            auto operand_is_vector = operand_type->is_vector();
            auto operand_element = operand_is_vector ? operand_type->element() : operand_type;
            // Only integer operands have a bitwise meaning; a float of the same
            // byte size must keep the legacy path.
            auto operand_is_integer = operand_element->is_int() || operand_element->is_uint();
            // VK_KHR_maintenance9 lifts the 32-bit operand restriction of
            // OpBitReverse, so a 16/64-bit operand can be reversed at its own width
            // instead of being widened to 32 bits (16-bit: widen, reverse, shift the
            // result back down) or split into two 32-bit halves (64-bit).  The DSL
            // result type stays uint/uintN, so the natural-width result is converted
            // explicitly afterwards.  8-bit operands keep the legacy widening: the
            // codegen has no 8-bit bitwise path, and DXIL / a device without the
            // extension must keep the pre-feature source byte for byte.
            auto natural_width = operand_element->size();
            auto use_natural_width =
                opt->isSpirv && opt->spirv_capabilities.maintenance9_bitwise &&
                operand_is_integer && (natural_width == 2u || natural_width == 8u);
            if (use_natural_width) {
                if (natural_width == 2u) { str << '('; }
                GetTypeName(*expr->type(), str, Usage::READ);
                str << "(reversebits("sv;
                args[0]->accept(vis);
                if (natural_width == 2u) {
                    // Preserve the established 32-bit reversal contract:
                    // reverse32(x) == uint(reverse16(x)) << 16.
                    str << ")) << 16)"sv;
                } else {
                    // The 64-bit intrinsic already has the legacy value; the
                    // outer uint/uintN conversion retains its low 32 bits.
                    str << "))"sv;
                }
                return;
            }
            str << "reversebits("sv;
            if (operand_is_vector) {
                str << "uint"sv << operand_type->dimension() << '(';
                args[0]->accept(vis);
                str << ")"sv;
            } else if (natural_width < 4u) {
                str << "uint("sv;
                args[0]->accept(vis);
                str << ")"sv;
            } else {
                args[0]->accept(vis);
            }
            str << ')';
            return;
        }
        case CallOp::ISINF:
            str << "isinf"sv;
            break;
        case CallOp::ISNAN:
            str << "isnan"sv;
            break;
        case CallOp::ACOS:
            if (opt->isSpirv &&
                !opt->enable_fast_math &&
                (expr->type()->is_float32() ||
                 (expr->type()->is_vector() &&
                  expr->type()->element()->is_float32()))) {
                str << "_lc_strict_acos"sv;
            } else {
                str << "acos"sv;
            }
            break;
        case CallOp::ACOSH:
            str << "_acosh"sv;
            break;
        case CallOp::ASIN:
            if (opt->isSpirv &&
                !opt->enable_fast_math &&
                (expr->type()->is_float32() ||
                 (expr->type()->is_vector() &&
                  expr->type()->element()->is_float32()))) {
                str << "_lc_strict_asin"sv;
            } else {
                str << "asin"sv;
            }
            break;
        case CallOp::ASINH:
            str << "_asinh"sv;
            break;
        case CallOp::ATAN:
            str << "atan"sv;
            break;
        case CallOp::ATAN2:
            str << "_atan2"sv;
            break;
        case CallOp::ATANH:
            str << "_atanh"sv;
            break;
        case CallOp::COS:
            str << "cos"sv;
            break;
        case CallOp::COSH:
            str << "cosh"sv;
            break;
        case CallOp::SIN_2PI:
            // Cyclic trig: the device header declares the portable
            // `_sin_2pi/_cos_2pi/_sincos_2pi` helpers, so both the DX and the
            // vk-HLSL route emit the same source and DXC lowers `sin`/`cos` on the
            // 2*pi-scaled angle.
            str << "_sin_2pi"sv;
            break;
        case CallOp::COS_2PI:
            str << "_cos_2pi"sv;
            break;
        case CallOp::SINCOS_2PI:
            str << "_sincos_2pi"sv;
            break;
        case CallOp::SIN:
            str << "sin"sv;
            break;
        case CallOp::SINH:
            str << "sinh"sv;
            break;
        case CallOp::TAN:
            str << "tan"sv;
            break;
        case CallOp::TANH:
            str << "tanh"sv;
            break;
        case CallOp::EXP:
            str << "exp"sv;
            break;
        case CallOp::EXP2:
            str << "exp2"sv;
            break;
        case CallOp::ERF:
        case CallOp::ERFC:
        case CallOp::EXPM1:
            LUISA_ERROR(
                "Unsupported builtin {} on the HLSL target (dx and the vk-HLSL route): "
                "the target has no erf/erfc/expm1 intrinsic and this backend does not "
                "emulate it. Use cuda, metal or a CPU backend for these ops; ldexp is "
                "supported here.",
                luisa::to_string(expr->op()));
            break;
        case CallOp::EXP10:
            str << "_exp10"sv;
            break;
        case CallOp::LOG:
            str << "log"sv;
            break;
        case CallOp::LOG2:
            str << "log2"sv;
            break;
        case CallOp::LOG10:
            str << "log10"sv;
            break;
        case CallOp::LDEXP:
            str << "ldexp"sv;
            break;
        case CallOp::SQRT:
            str << "sqrt"sv;
            break;
        case CallOp::RSQRT:
            str << "rsqrt"sv;
            break;
        case CallOp::CEIL:
            str << "ceil"sv;
            break;
        case CallOp::FLOOR:
            str << "floor"sv;
            break;
        case CallOp::FRACT:
            str << "_fract"sv;
            break;
        case CallOp::TRUNC:
            str << "trunc"sv;
            break;
        case CallOp::ROUND:
            str << "_round"sv;
            break;
        case CallOp::RINT:
            // HLSL round is the round-to-nearest-even intrinsic. ROUND uses
            // the separate _round helper to implement half-away-from-zero.
            str << "round"sv;
            break;
        case CallOp::FMA:
            // 32-bit float `mad()` lowers to FMad in DXIL and (with
            // VK_KHR_shader_fma) OpFmaKHR in SPIR-V. Non-float32 types and
            // SPIR-V devices without the extension keep `_fma`.
            if ((!opt->isSpirv || opt->spirv_capabilities.fma) &&
                (expr->type()->is_float32() ||
                 expr->type()->is_float32_vector())) {
                str << "mad"sv;
            } else {
                str << "_fma"sv;
            }
            break;
        case CallOp::COPYSIGN:
            str << "_copysign"sv;
            break;
        case CallOp::CROSS:
            str << "cross"sv;
            break;
        case CallOp::DOT:
            str << "dot"sv;
            break;
        case CallOp::DOT2ADD:
            // (half2, half2, float) -> float. dxc lowers `dot2add` to the fused
            // OpFDot2MixAcc32VALVE when SPV_VALVE_mixed_float_dot_product is
            // enabled, and to its unfused half-product/FP32-accumulation
            // sequence otherwise; DXIL has the intrinsic natively.
            str << "dot2add"sv;
            break;
        case CallOp::DOT4X8:
        case CallOp::DOT4X8_U:
        case CallOp::DOT4X8_SU: {
            // Exact DP4A from the device header. `dot4add_i8packed` needs shader
            // model 6.4 and, on the Vulkan route, a device that negotiated
            // VK_KHR_shader_integer_dot_product, so the header spells the
            // bitfield-extract multiply-accumulate itself: the same source
            // yields the identical 32-bit result on DXIL and on SPIR-V for
            // every shader model.
            auto op = expr->op();
            str << (op == CallOp::DOT4X8 ?
                        "_dot4x8"sv :
                        (op == CallOp::DOT4X8_U ? "_dot4x8_u"sv : "_dot4x8_su"sv));
            break;
        }
        case CallOp::LENGTH:
            str << "length"sv;
            break;
        case CallOp::LENGTH_SQUARED:
            str << "_length_sqr"sv;
            break;
        case CallOp::NORMALIZE:
            str << "normalize"sv;
            break;
        case CallOp::FACEFORWARD:
            str << "faceforward"sv;
            break;
        case CallOp::REFLECT:
            str << "reflect"sv;
            break;
        case CallOp::DETERMINANT:
            str << "_determinant"sv;
            break;
        case CallOp::TRANSPOSE:
            str << "_transpose"sv;
            break;
        case CallOp::INVERSE:
            str << "_inverse"sv;
            break;
        case CallOp::ATOMIC_EXCHANGE:
        case CallOp::ATOMIC_COMPARE_EXCHANGE:
        case CallOp::ATOMIC_FETCH_ADD:
        case CallOp::ATOMIC_FETCH_SUB:
        case CallOp::ATOMIC_FETCH_AND:
        case CallOp::ATOMIC_FETCH_OR:
        case CallOp::ATOMIC_FETCH_XOR:
        case CallOp::ATOMIC_FETCH_MIN:
        case CallOp::ATOMIC_FETCH_MAX: {
            auto rootVar = static_cast<RefExpr const *>(args[0]);
            if ((expr->type()->is_float() && expr->op() != CallOp::ATOMIC_EXCHANGE) || expr->op() == CallOp::ATOMIC_COMPARE_EXCHANGE) {
                mark_coherent(args[0]);
            }
            if (opt->isSpirv && expr->type()->is_float32() &&
                expr->op() != CallOp::ATOMIC_COMPARE_EXCHANGE) {
                // Keep the resource reference at the call site. Passing an
                // RWStructuredBuffer through a helper can leave DXC's synthetic
                // counter pointers in invalid logical-addressing SPIR-V.
                switch (expr->op()) {
                    case CallOp::ATOMIC_EXCHANGE: str << "_lc_spv_atomic_exchange("sv; break;
                    case CallOp::ATOMIC_FETCH_ADD:
                    case CallOp::ATOMIC_FETCH_SUB: str << "_lc_spv_atomic_add("sv; break;
                    case CallOp::ATOMIC_FETCH_MIN: str << "_lc_spv_atomic_min("sv; break;
                    case CallOp::ATOMIC_FETCH_MAX: str << "_lc_spv_atomic_max("sv; break;
                    default: LUISA_ERROR_WITH_LOCATION("Invalid floating-point atomic operation.");
                }
                CheckPackedAtomicTarget(args);
                AccessChain chain{expr->op(), rootVar->variable(), args.subspan(0u, args.size() - 1u), true};
                chain.emit_access(args, str, vis);
                // Workgroup/device scope and relaxed memory ordering.
                str << (rootVar->variable().is_shared() ? ",2u,0u,"sv : ",1u,0u,"sv);
                if (expr->op() == CallOp::ATOMIC_FETCH_SUB) { str << "-("sv; }
                args.back()->accept(vis);
                if (expr->op() == CallOp::ATOMIC_FETCH_SUB) { str << ')'; }
                str << ')';
                return;
            }
            if (opt->isSpirv &&
                (expr->type()->is_int32() || expr->type()->is_uint32() ||
                 expr->type()->is_int64() || expr->type()->is_uint64())) {
                // Keep the resource reference at the call site for integer atomics too:
                // passing RWStructuredBuffer<T> as a helper parameter triggers DXC to
                // materialize a function-scope ACSBuffer counter pointer, which is
                // invalid in Logical-addressing SPIR-V without VariablePointersStorageBuffer.
                const bool is_signed = expr->type()->is_int32() || expr->type()->is_int64();
                const bool is_cas = expr->op() == CallOp::ATOMIC_COMPARE_EXCHANGE;
                switch (expr->op()) {
                    case CallOp::ATOMIC_EXCHANGE: str << "_lc_spv_atomic_exchange("sv; break;
                    case CallOp::ATOMIC_COMPARE_EXCHANGE: str << "_lc_spv_atomic_cas("sv; break;
                    case CallOp::ATOMIC_FETCH_ADD: str << "_lc_spv_atomic_iadd("sv; break;
                    case CallOp::ATOMIC_FETCH_SUB: str << "_lc_spv_atomic_isub("sv; break;
                    case CallOp::ATOMIC_FETCH_MIN: str << (is_signed ? "_lc_spv_atomic_smin("sv : "_lc_spv_atomic_umin("sv); break;
                    case CallOp::ATOMIC_FETCH_MAX: str << (is_signed ? "_lc_spv_atomic_smax("sv : "_lc_spv_atomic_umax("sv); break;
                    case CallOp::ATOMIC_FETCH_AND: str << "_lc_spv_atomic_and("sv; break;
                    case CallOp::ATOMIC_FETCH_OR: str << "_lc_spv_atomic_or("sv; break;
                    case CallOp::ATOMIC_FETCH_XOR: str << "_lc_spv_atomic_xor("sv; break;
                    default: LUISA_ERROR_WITH_LOCATION("Invalid integer atomic operation.");
                }
                CheckPackedAtomicTarget(args);
                const size_t extra_arg_size = is_cas ? 2u : 1u;
                AccessChain chain{expr->op(), rootVar->variable(), args.subspan(0u, args.size() - extra_arg_size), true};
                chain.emit_access(args, str, vis);
                if (is_cas) {
                    // OpAtomicCompareExchange(Pointer, Scope, Equal, Unequal, Value, Comparator):
                    // Luisa AST passes (target..., expected, desired), so swap desired/expected.
                    str << (rootVar->variable().is_shared() ? ",2u,0u,0u,"sv : ",1u,0u,0u,"sv);
                    args[args.size() - 1u]->accept(vis);
                    str << ',';
                    args[args.size() - 2u]->accept(vis);
                } else {
                    // Workgroup/device scope and relaxed memory ordering.
                    str << (rootVar->variable().is_shared() ? ",2u,0u,"sv : ",1u,0u,"sv);
                    args.back()->accept(vis);
                }
                str << ')';
                return;
            }
            auto &chain = opt->GetAtomicFunc(vis.f, expr->op(), rootVar->variable(), expr->type(), args);
            chain.call_this_func(args, str, vis);
            return;
        }
        case CallOp::TEXTURE_READ:
            str << "_Readtx";
            break;
        case CallOp::TEXTURE_WRITE:
            str << "_Writetx";
            break;
        case CallOp::MAKE_LONG2:
        case CallOp::MAKE_LONG3:
        case CallOp::MAKE_LONG4:
        case CallOp::MAKE_ULONG2:
        case CallOp::MAKE_ULONG3:
        case CallOp::MAKE_ULONG4:
        case CallOp::MAKE_BOOL2:
        case CallOp::MAKE_BOOL3:
        case CallOp::MAKE_BOOL4:
        case CallOp::MAKE_UINT2:
        case CallOp::MAKE_UINT3:
        case CallOp::MAKE_UINT4:
        case CallOp::MAKE_INT2:
        case CallOp::MAKE_INT3:
        case CallOp::MAKE_INT4:
        case CallOp::MAKE_FLOAT2:
        case CallOp::MAKE_FLOAT3:
        case CallOp::MAKE_FLOAT4:
        case CallOp::MAKE_SHORT2:
        case CallOp::MAKE_SHORT3:
        case CallOp::MAKE_SHORT4:
        case CallOp::MAKE_USHORT2:
        case CallOp::MAKE_USHORT3:
        case CallOp::MAKE_USHORT4:
        case CallOp::MAKE_BYTE2:
        case CallOp::MAKE_BYTE3:
        case CallOp::MAKE_BYTE4:
        case CallOp::MAKE_UBYTE2:
        case CallOp::MAKE_UBYTE3:
        case CallOp::MAKE_UBYTE4:
        case CallOp::MAKE_HALF2:
        case CallOp::MAKE_HALF3:
        case CallOp::MAKE_HALF4:
        case CallOp::MAKE_BFLOAT16_2:
        case CallOp::MAKE_BFLOAT16_3:
        case CallOp::MAKE_BFLOAT16_4:
        case CallOp::MAKE_DOUBLE2:
        case CallOp::MAKE_DOUBLE3:
        case CallOp::MAKE_DOUBLE4: {
            if (args.size() == 1 && (args[0]->type() == expr->type())) {
                args[0]->accept(vis);
            } else {
                if (args.size() == 1) {//  && args[0]->type()->is_scalar()
                    str << "(("sv;
                    GetTypeName(*expr->type(), str, Usage::READ);
                    str << ")("sv;
                    args[0]->accept(vis);
                    str << "))"sv;
                } else {
                    GetTypeName(*expr->type(), str, Usage::READ);
                    str << '(';
                    for (auto &&i : args) {
                        i->accept(vis);
                        str << ',';
                    }
                    *(str.end() - 1) = ')';
                }
            }
            return;
        }
        case CallOp::MAKE_FLOAT2X2:
        case CallOp::MAKE_FLOAT4X4:
        case CallOp::MAKE_FLOAT3X3: {
            auto dim = expr->type()->dimension();
            if (args.size() == 1 && (args[0]->type() == expr->type())) {
                args[0]->accept(vis);
                return;
            } else {
                auto n = vstd::to_string(dim);
                str << "_float"sv << n << 'x' << n;
            }
        } break;
        case CallOp::BUFFER_READ: {
            auto elem = args[0]->type()->element();
            if (opt->emulate_8bit &&
                (elem->is_int8() || elem->is_uint8() || elem->is_bool())) {
                if (elem->is_bool()) { str << '('; }
                str << (elem->is_int8() ? "_lc_byte_bfread_i8("sv : "_lc_byte_bfread_u8("sv);
                PrintArgs();
                str << ')';
                if (elem->is_bool()) { str << " != 0u)"sv; }
                return;
            }
            bool aliasStruct = TypeIsAliased(expr->type());
            // Scalar bool is stored as a 1-byte uint8_t (see GetTypeName BUFFER path);
            // convert the loaded byte back into a shader bool.
            bool elem_is_bool = !aliasStruct && elem->is_bool();
            bool elem_is_f64_word =
                !aliasStruct && IsFloat64WordElement(elem, opt->isSpirv);
            if (elem_is_f64_word) { str << "_lc_f64_from_word("sv; }
            if (elem_is_bool) {
                str << '(';
            }
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_bfread"sv;
            if (IsNumVec3(*elem)) {
                str << "Vec3"sv;
            } else if (elem->is_matrix()) {
                str << "Mat";
            }
            str << '(';
            PrintArgs();
            if (opt->enable_debug_info) {
                str << ',';
                PrintValidationBound(args[0]);
            }
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            if (elem_is_bool) {
                str << " != 0)"sv;
            } else if (elem_is_f64_word) {
                str << ')';
            }
            return;
        }
        case CallOp::BUFFER_VOLATILE_READ: {
            mark_coherent(args[0]);
            auto elem = args[0]->type()->element();
            if (opt->emulate_8bit &&
                (elem->is_int8() || elem->is_uint8() || elem->is_bool())) {
                if (elem->is_bool()) { str << '('; }
                str << (elem->is_int8() ? "_lc_volatile_byte_bfread_i8("sv : "_lc_volatile_byte_bfread_u8("sv);
                PrintArgs();
                str << ')';
                if (elem->is_bool()) { str << " != 0u)"sv; }
                return;
            }
            bool aliasStruct = TypeIsAliased(expr->type());
            bool elem_is_bool = !aliasStruct && elem->is_bool();
            bool elem_is_f64_word =
                !aliasStruct && IsFloat64WordElement(elem, opt->isSpirv);
            if (elem_is_f64_word) { str << "_lc_f64_from_word("sv; }
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            if (elem_is_bool) {
                str << '(';
            }
            str << "_volatile_bfread"sv;
            if (IsNumVec3(*elem)) {
                str << "Vec3"sv;
            } else if (elem->is_matrix()) {
                str << "Mat";
            }
            str << '<';
            // Read the raw 1-byte storage and compare against zero so the result is
            // a shader bool; the buffer element itself is uint8_t, not bool.
            if (elem_is_bool) {
                str << "uint8_t"sv;
            } else if (elem_is_f64_word) {
                str << "uint64_t"sv;
            } else {
                GetTypeName(*expr->type(), str, Usage::NONE);
            }
            str << ">(";
            PrintArgs();
            // Note: volatile reads use template functions (not macros), so we skip the debug vid
            str << ')';
            if (elem_is_bool) {
                str << " != 0)"sv;
            } else if (aliasStruct) {
                str << ')';
            }
            if (elem_is_f64_word) { str << ')'; }
            return;
        }
        case CallOp::BUFFER_WRITE:
        case CallOp::BUFFER_VOLATILE_WRITE: {
            bool is_volatile = expr->op() == CallOp::BUFFER_VOLATILE_WRITE;
            auto elem = args[0]->type()->element();
            if (opt->emulate_8bit &&
                (elem->is_int8() || elem->is_uint8() || elem->is_bool())) {
                if (is_volatile) {
                    mark_coherent(args[0]);
                    str << "_lc_volatile_byte_bfwrite_u8("sv;
                } else {
                    str << "_lc_byte_bfwrite_u8("sv;
                }
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ',';
                if (elem->is_bool()) {
                    str << "(("sv;
                    args.back()->accept(vis);
                    str << ") ? 1u : 0u)"sv;
                } else {
                    str << "(uint)("sv;
                    args.back()->accept(vis);
                    str << ')';
                }
                str << ')';
                return;
            }
            if (is_volatile) {
                mark_coherent(args[0]);
                str << "_volatile"sv;
            }
            bool aliasStruct = TypeIsAliased(elem);
            str << "_bfwrite"sv;
            if (IsNumVec3(*elem)) {
                str << "Vec3("sv;
                PrintArgs();
                str << ',';
                GetTypeName(*elem->element(), str, Usage::NONE);
                if (opt->enable_debug_info && !is_volatile) {
                    str << ',';
                    PrintValidationBound(args[0]);
                }
                str << ')';
                return;
            } else if (elem->is_matrix()) {
                str << "Mat";
            }
            str << '(';
            auto last = args.size() - 1;
            for (auto i : vstd::range(static_cast<size_t>(0), static_cast<size_t>(last))) {
                args[i]->accept(vis);
                str << ',';
            }
            if (aliasStruct) {
                OriginToAliased(args.back()->type(), str);
                str << '(';
                args.back()->accept(vis);
                str << ')';
            } else if (IsFloat64WordElement(elem, opt->isSpirv)) {
                str << "_lc_f64_to_word("sv;
                args.back()->accept(vis);
                str << ')';
            } else if (elem->is_bool()) {
                // Store the shader bool into the 1-byte uint8_t element; any non-zero
                // value normalises to 0/1 so BUFFER_READ's `!= 0` round-trips it.
                str << "uint8_t("sv;
                args.back()->accept(vis);
                str << " != 0)"sv;
            } else {
                args.back()->accept(vis);
            }
            if (opt->enable_debug_info && !is_volatile) {
                str << ',';
                PrintValidationBound(args[0]);
            }
            str << ')';
            return;
        }
        case CallOp::BUFFER_SIZE: {
            // Element counts are host-injected through the validation slots
            // (GetDimensions is unavailable on the raw-pointer bindings this
            // codegen can emit); see resource_size.bytes.
            str << "_bfsize("sv;
            args[0]->accept(vis);
            str << ',';
            if (opt->enable_debug_info &&
                is_validation_resource(args[0]->type())) {
                PrintValidationBound(args[0]);
            } else {
                str << "0xFFFFFFFFu"sv;
            }
            str << ')';
        } return;
        case CallOp::BYTE_BUFFER_SIZE: {
            str << "_bytebfsize("sv;
            args[0]->accept(vis);
            str << ',';
            if (opt->enable_debug_info &&
                is_validation_resource(args[0]->type())) {
                PrintValidationBound(args[0]);
            } else {
                str << "0xFFFFFFFFu"sv;
            }
            str << ')';
        } return;
        case CallOp::ACCEL_SIZE: {
            // Hardware TLASes do not expose their instance count to device
            // code (and write-only acceleration arguments do not even declare
            // a TLAS view), so the count is host-injected through the
            // validation slots for both the hardware and the software
            // fallback paths; the encoders fill it from the TLAS descriptor
            // count / the fallback binding's instance count.
            str << "_AccelSize("sv;
            if (opt->enable_debug_info) {
                PrintValidationBound(args[0]);
            } else {
                str << "0xFFFFFFFFu"sv;
            }
            str << ')';
        } return;
        case CallOp::BYTE_BUFFER_VOLATILE_READ: {
            mark_coherent(args[0]);
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_volatile_bytebfread"sv;
            auto elem = expr->type();
            if (IsNumVec3(*elem)) {
                str << "Vec3"sv;
                str << '<';
                GetTypeName(*elem->element(), str, Usage::NONE);
                str << "4,"sv;
                GetTypeName(*expr->type(), str, Usage::NONE);
                str << ">("sv;
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                // Note: volatile byte buffer reads use template functions, skip debug vid
                str << ')';

            } else if (elem->is_matrix()) {
                str << "Mat"sv;
                str << '<';
                switch (elem->dimension()) {
                    case 2:
                        str << "_WrappedFloat2x2"sv;
                        break;
                    case 3:
                        str << "_WrappedFloat3x3"sv;
                        break;
                    case 4:
                        str << "_WrappedFloat4x4"sv;
                        break;
                }
                str << ',';
                GetTypeName(*expr->type(), str, Usage::NONE);
                str << ">("sv;
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ')';
            } else {
                str << '<';
                if (aliasStruct) {
                    str << opt->CreateAliasedStruct(elem).first;
                } else {
                    GetTypeName(*elem, str, Usage::NONE);
                }
                str << ">("sv;
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ')';
            }
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::BYTE_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            auto elem = expr->type();
            // A shader bool occupies one byte, but a byte-address buffer has no
            // byte-granular load: Load<bool> widens the aligned 32-bit word that
            // holds the byte, so a non-zero neighbour would turn a stored false
            // into true. The helper loads that word and tests only that byte.
            bool byte_bool = !aliasStruct && elem->is_bool() && !opt->isSpirv;
            str << (byte_bool ? "_lc_bytebfread_bool"sv : "_bytebfread"sv);
            if (IsNumVec3(*elem)) {
                str << "Vec3("sv;
                args[0]->accept(vis);
                str << ',';
                GetTypeName(*elem->element(), str, Usage::NONE);
                str << ',';
                args[1]->accept(vis);
                if (opt->enable_debug_info) {
                    str << ',';
                    PrintValidationBound(args[0]);
                }
                str << ')';

            } else if (elem->is_matrix()) {
                str << "Mat(";
                args[0]->accept(vis);
                str << ',';
                switch (elem->dimension()) {
                    case 2:
                        str << "_WrappedFloat2x2"sv;
                        break;
                    case 3:
                        str << "_WrappedFloat3x3"sv;
                        break;
                    case 4:
                        str << "_WrappedFloat4x4"sv;
                        break;
                }
                str << ',';
                args[1]->accept(vis);
                if (opt->enable_debug_info) {
                    str << ',';
                    PrintValidationBound(args[0]);
                }
                str << ')';
            } else if (byte_bool) {
                // The helper takes no type argument; it always loads one word.
                str << '(';
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                if (opt->enable_debug_info) {
                    str << ',';
                    PrintValidationBound(args[0]);
                }
                str << ')';
            } else {
                str << '(';
                args[0]->accept(vis);
                str << ',';
                if (aliasStruct) {
                    str << opt->CreateAliasedStruct(elem).first;
                } else {
                    GetTypeName(*elem, str, Usage::NONE);
                }
                str << ',';
                args[1]->accept(vis);
                if (opt->enable_debug_info) {
                    str << ',';
                    PrintValidationBound(args[0]);
                }
                str << ')';
            }
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::BYTE_BUFFER_WRITE:
        case CallOp::BYTE_BUFFER_VOLATILE_WRITE: {
            bool is_volatile = expr->op() == CallOp::BYTE_BUFFER_VOLATILE_WRITE;
            if (is_volatile) {
                mark_coherent(args[0]);
                str << "_volatile"sv;
            }
            str << "_bytebfwrite"sv;
            auto elem = args[2]->type();
            bool aliasStruct = TypeIsAliased(elem);
            if (elem == Type::of<float3>()) {
                str << "Vec3("sv;
                args[0]->accept(vis);
                str << ',';
                GetTypeName(*elem->element(), str, Usage::NONE);
                str << ',';
                args[1]->accept(vis);
                str << ',';
                args[2]->accept(vis);
                if (opt->enable_debug_info && !is_volatile) {
                    str << ',';
                    PrintValidationBound(args[0]);
                }
                str << ')';
                return;
            } else if (elem->is_matrix()) {
                str << "Mat(";
                args[0]->accept(vis);
                str << ',';
                switch (elem->dimension()) {
                    case 2:
                        str << "_WrappedFloat2x2"sv;
                        break;
                    case 3:
                        str << "_WrappedFloat3x3"sv;
                        break;
                    case 4:
                        str << "_WrappedFloat4x4"sv;
                        break;
                }
                str << ',';
                args[1]->accept(vis);
                str << ',';
                if (aliasStruct) {
                    OriginToAliased(args.back()->type(), str);
                    str << '(';
                    args[2]->accept(vis);
                    str << ')';
                } else {
                    args[2]->accept(vis);
                }
                if (opt->enable_debug_info && !is_volatile) {
                    str << ',';
                    PrintValidationBound(args[0]);
                }
                str << ')';
                return;
            }
        } break;
        case CallOp::TEXTURE_SIZE: {
            str << "_texsize"sv;
        } break;
        case CallOp::RAY_TRACING_TRACE_CLOSEST:
            if (opt->fallback_rtx) {
                str << "_FallbackTraceClosest("sv;
                PrintFallbackTraceArgs(2u);
                str << ')';
                return;
            }
            str << "_TraceClosest"sv;
            break;
        case CallOp::RAY_TRACING_TRACE_ANY:
            if (opt->fallback_rtx) {
                str << "_FallbackTraceAny("sv;
                PrintFallbackTraceArgs(2u);
                str << ')';
                return;
            }
            str << "_TraceAny"sv;
            break;
        case CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR: {
            if (opt->fallback_rtx) {
                ReportFallbackUnsupported("RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR"sv);
            }
            // Motion blur trace: args are (accel, ray, time, mask)
            if (opt->isRayTracing) {
                str << "_TraceClosestMotion("sv;
                args[0]->accept(vis);// accel
                str << ',';
                args[1]->accept(vis);// ray
                str << ',';
                args[2]->accept(vis);// time argument (was previously ignored)
                str << ',';
                args[3]->accept(vis);// mask
                str << ')';
            } else {
                // Fallback for devices without motion blur support:
                // ignore time and use standard _TraceClosest
                str << "_TraceClosest("sv;
                args[0]->accept(vis);// accel
                str << ',';
                args[1]->accept(vis);// ray
                str << ',';
                args[3]->accept(vis);// mask
                str << ')';
            }
            return;
        }
        // case CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
        //     // Motion blur trace any: args are (accel, ray, time, mask)
        //     // Map to non-motion _TraceAny(accel, ray, mask), ignoring time
        //     str << "_TraceAny("sv;
        //     args[0]->accept(vis);// accel
        //     str << ',';
        //     args[1]->accept(vis);// ray
        //     str << ',';
        //     args[3]->accept(vis);// mask (skip time at index 2)
        //     str << ')';
        //     return;
        case CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
            if (opt->fallback_rtx) {
                ReportFallbackUnsupported("RAY_TRACING_TRACE_ANY_MOTION_BLUR"sv);
            }
            LUISA_ERROR("RAY_TRACING_TRACE_ANY_MOTION_BLUR not supported.");
            break;
        case CallOp::RAY_TRACING_QUERY_ALL:
            if (opt->fallback_rtx) {
                ReportFallbackUnsupported("RAY_TRACING_QUERY_ALL"sv);
            }
            str << (opt->isSpirv ? "_QueryAll("sv : "_QueryAllT("sv);
            PrintArgs();
            return;
        case CallOp::RAY_TRACING_QUERY_ANY:
            if (opt->fallback_rtx) {
                ReportFallbackUnsupported("RAY_TRACING_QUERY_ANY"sv);
            }
            str << (opt->isSpirv ? "_QueryAny("sv : "_QueryAnyT("sv);
            PrintArgs();
            return;
        case CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
            if (opt->fallback_rtx) {
                ReportFallbackUnsupported("RAY_TRACING_QUERY_ALL_MOTION_BLUR"sv);
            }
            LUISA_ERROR("RAY_TRACING_QUERY_ALL_MOTION_BLUR not supported.");
            break;
        case CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
            if (opt->fallback_rtx) {
                ReportFallbackUnsupported("RAY_TRACING_QUERY_ANY_MOTION_BLUR"sv);
            }
            LUISA_ERROR("RAY_TRACING_QUERY_ANY_MOTION_BLUR not supported.");
            break;
        case CallOp::BINDLESS_BUFFER_SIZE: {
            str << "_bdlsBfSize"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            str << "bdls)"sv;
            return;
        }
        case CallOp::BINDLESS_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_READ_BUFFER"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            vstd::to_string(expr->type()->size(), str);
            str << ',';
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::BINDLESS_BYTE_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_READ_BUFFER_BYTES"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::TYPED_BINDLESS_BUFFER_SIZE: {
            str << "_typed_bdlsBfSize"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            str << "bdls)"sv;
            return;
        }
        case CallOp::TYPED_BINDLESS_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_typed_READ_BUFFER"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            vstd::to_string(expr->type()->size(), str);
            str << ',';
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::TYPED_BINDLESS_BYTE_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_typed_READ_BUFFER_BYTES"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::TYPED_UNIFORM_BINDLESS_BUFFER_SIZE: {
            str << "_typed_uniform_bdlsBfSize"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            str << "bdls)"sv;
            return;
        }
        case CallOp::TYPED_UNIFORM_BINDLESS_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_typed_uniform_READ_BUFFER"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            vstd::to_string(expr->type()->size(), str);
            str << ',';
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::TYPED_UNIFORM_BINDLESS_BYTE_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_typed_uniform_READ_BUFFER_BYTES"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::UNIFORM_BINDLESS_BUFFER_SIZE: {
            str << "_uniform_bdlsBfSize"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            str << "bdls)"sv;
            return;
        }
        case CallOp::UNIFORM_BINDLESS_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_uniform_READ_BUFFER"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            vstd::to_string(expr->type()->size(), str);
            str << ',';
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::UNIFORM_BINDLESS_BYTE_BUFFER_READ: {
            bool aliasStruct = TypeIsAliased(expr->type());
            if (aliasStruct) {
                AliasedToOrigin(expr->type(), str);
                str << '(';
            }
            str << "_uniform_READ_BUFFER_BYTES"sv;
            opt->useBufferBindless = true;
            str << '(';
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            if (aliasStruct) {
                str << opt->CreateAliasedStruct(expr->type()).first;
            } else {
                GetTypeName(*expr->type(), str, Usage::READ, true);
            }
            str << ",bdls"sv;
            PrintValidationBoundArgument(args[0]);
            str << ')';
            if (aliasStruct) {
                str << ')';
            }
            return;
        }
        case CallOp::ASSERT:
        case CallOp::ASSUME:
            return;
        case CallOp::UNREACHABLE: {
            if (auto t = expr->type()) {
                str << "("sv;
                GetTypeName(*t, str, Usage::READ, true);
                str << ")0"sv;
            }
            return;
        }
        case CallOp::FLATTEN:
            opt->cond_opt_value = (CodegenStackData::CondOptValue)(luisa::to_underlying(opt->cond_opt_value) | luisa::to_underlying(CodegenStackData::CondOptValue::Flatten));
            return;
        case CallOp::BRANCH:
            opt->cond_opt_value = (CodegenStackData::CondOptValue)(luisa::to_underlying(opt->cond_opt_value) | luisa::to_underlying(CodegenStackData::CondOptValue::Branch));
            return;
        case CallOp::FORCE_CASE:
            opt->cond_opt_value = (CodegenStackData::CondOptValue)(luisa::to_underlying(opt->cond_opt_value) | luisa::to_underlying(CodegenStackData::CondOptValue::ForceCase));
            return;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE:
            opt->useTex2DBindless = true;
            if (opt->isPixelShader) {
                str << "_SampleTex2DPixel"sv;
            } else {
                str << "_SampleTex2D"sv;
            }
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE:
            opt->useTex2DBindless = true;
            if (opt->isPixelShader) {
                str << "_uniform_SampleTex2DPixel"sv;
            } else {
                str << "_uniform_SampleTex2D"sv;
            }
            break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
            opt->useTex2DBindless = true;
            if (opt->isPixelShader) {
                str << "_SampleTex2DPixelSmp"sv;
            } else {
                str << "_SampleTex2DSmp"sv;
            }
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
            opt->useTex2DBindless = true;
            if (opt->isPixelShader) {
                str << "_uniform_SampleTex2DPixelSmp"sv;
            } else {
                str << "_uniform_SampleTex2DSmp"sv;
            }
            break;

        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
            opt->useTex2DBindless = true;
            str << "_SampleTex2DLevel"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_SampleTex2DLevelSmp"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD:
            opt->useTex2DBindless = true;
            str << "_SampleTex2DGrad"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_SampleTex2DGradSmp"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
            opt->useTex2DBindless = true;
            str << "_SampleTex2DGradLevel"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_SampleTex2DGradLevelSmp"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE:
            opt->useTex3DBindless = true;
            str << "_SampleTex3D"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_SampleTex3DSmp"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
            opt->useTex3DBindless = true;
            str << "_SampleTex3DLevel"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_SampleTex3DLevelSmp"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD:
            opt->useTex3DBindless = true;
            str << "_SampleTex3DGrad"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_SampleTex3DGradSmp"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
            opt->useTex3DBindless = true;
            str << "_SampleTex3DGradLevel"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_SampleTex3DGradLevelSmp"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_READ:
            opt->useTex2DBindless = true;
            str << "_ReadTex2D"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_READ_LEVEL:
            opt->useTex2DBindless = true;
            str << "_ReadTex2DLevel"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_READ:
            opt->useTex3DBindless = true;
            str << "_ReadTex3D"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_READ_LEVEL:
            opt->useTex3DBindless = true;
            str << "_ReadTex3DLevel"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_SIZE:
            opt->useTex2DBindless = true;
            str << "_Tex2DSize"sv;
            break;
        case CallOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
            opt->useTex2DBindless = true;
            str << "_Tex2DSizeLevel"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SIZE:
            opt->useTex3DBindless = true;
            str << "_Tex3DSize"sv;
            break;
        case CallOp::BINDLESS_TEXTURE3D_SIZE_LEVEL:
            opt->useTex3DBindless = true;
            str << "_Tex3DSizeLevel"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
            opt->useTex2DBindless = true;
            if (opt->isPixelShader) {
                str << "_typed_SampleTex2DPixelSmp"sv;
            } else {
                str << "_typed_SampleTex2DSmp"sv;
            }
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_typed_SampleTex2DLevelSmp"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_typed_SampleTex2DGradSmp"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_typed_SampleTex2DGradLevelSmp"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_SampleTex3DSmp"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_SampleTex3DLevelSmp"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_SampleTex3DGradSmp"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_SampleTex3DGradLevelSmp"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_READ:
            opt->useTex2DBindless = true;
            str << "_typed_ReadTex2D"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_READ_LEVEL:
            opt->useTex2DBindless = true;
            str << "_typed_ReadTex2DLevel"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_READ:
            opt->useTex3DBindless = true;
            str << "_typed_ReadTex3D"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_READ_LEVEL:
            opt->useTex3DBindless = true;
            str << "_typed_ReadTex3DLevel"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_SIZE:
            opt->useTex2DBindless = true;
            str << "_typed_Tex2DSize"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE2D_SIZE_LEVEL:
            opt->useTex2DBindless = true;
            str << "_typed_Tex2DSizeLevel"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_SIZE:
            opt->useTex3DBindless = true;
            str << "_typed_Tex3DSize"sv;
            break;
        case CallOp::TYPED_BINDLESS_TEXTURE3D_SIZE_LEVEL:
            opt->useTex3DBindless = true;
            str << "_typed_Tex3DSizeLevel"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
            opt->useTex2DBindless = true;
            if (opt->isPixelShader) {
                str << "_typed_uniform_SampleTex2DPixelSmp"sv;
            } else {
                str << "_typed_uniform_SampleTex2DSmp"sv;
            }
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_typed_uniform_SampleTex2DLevelSmp"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_typed_uniform_SampleTex2DGradSmp"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_typed_uniform_SampleTex2DGradLevelSmp"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_SampleTex3DSmp"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_SampleTex3DLevelSmp"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_SampleTex3DGradSmp"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_SampleTex3DGradLevelSmp"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_READ:
            opt->useTex2DBindless = true;
            str << "_typed_uniform_ReadTex2D"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_READ_LEVEL:
            opt->useTex2DBindless = true;
            str << "_typed_uniform_ReadTex2DLevel"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_READ:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_ReadTex3D"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_READ_LEVEL:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_ReadTex3DLevel"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SIZE:
            opt->useTex2DBindless = true;
            str << "_typed_uniform_Tex2DSize"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE2D_SIZE_LEVEL:
            opt->useTex2DBindless = true;
            str << "_typed_uniform_Tex2DSizeLevel"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_SIZE:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_Tex3DSize"sv;
            break;
        case CallOp::TYPED_UNIFORM_BINDLESS_TEXTURE3D_SIZE_LEVEL:
            opt->useTex3DBindless = true;
            str << "_typed_uniform_Tex3DSizeLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_uniform_SampleTex2DLevelSmp"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_uniform_SampleTex2DGradSmp"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex2DBindless = true;
            str << "_uniform_SampleTex2DGradLevelSmp"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3DSmp"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3DLevelSmp"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3DGradSmp"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3DGradLevelSmp"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_READ:
            opt->useTex2DBindless = true;
            str << "_uniform_ReadTex2D"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_READ_LEVEL:
            opt->useTex2DBindless = true;
            str << "_uniform_ReadTex2DLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_READ:
            opt->useTex3DBindless = true;
            str << "_uniform_ReadTex3D"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_READ_LEVEL:
            opt->useTex3DBindless = true;
            str << "_uniform_ReadTex3DLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SIZE:
            opt->useTex2DBindless = true;
            str << "_uniform_Tex2DSize"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SIZE_LEVEL:
            opt->useTex2DBindless = true;
            str << "_uniform_Tex2DSizeLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SIZE:
            opt->useTex3DBindless = true;
            str << "_uniform_Tex3DSize"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SIZE_LEVEL:
            opt->useTex3DBindless = true;
            str << "_uniform_Tex3DSizeLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
            opt->useTex2DBindless = true;
            str << "_uniform_SampleTex2DLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD:
            opt->useTex2DBindless = true;
            str << "_uniform_SampleTex2DGrad"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
            opt->useTex2DBindless = true;
            str << "_uniform_SampleTex2DGradLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3D"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3DLevel"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3DGrad"sv;
            break;
        case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
            opt->useTex3DBindless = true;
            str << "_uniform_SampleTex3DGradLevel"sv;
            break;
        case CallOp::SYNCHRONIZE_BLOCK:
            str << "GroupMemoryBarrierWithGroupSync()"sv;
            return;
        case CallOp::SPLIT_BARRIER_ARRIVE:
        case CallOp::SPLIT_BARRIER_WAIT: {
            // A split barrier is not a full barrier and never a no-op: only
            // a device that negotiated VK_EXT_shader_split_barrier may run
            // it, and only in a compute stage.  Refuse everything else
            // instead of silently degrading the arrive/wait semantics.
            if (!opt->isSpirv || !opt->spirv_capabilities.split_barrier) [[unlikely]] {
                LUISA_ERROR(
                    "split_barrier_arrive()/split_barrier_wait() require a Vulkan device "
                    "with VK_EXT_shader_split_barrier (shaderSplitBarrier) enabled and "
                    "the SPV_EXT_split_barrier HLSL-to-SPIR-V route; they are unsupported "
                    "on DXIL and on Vulkan devices without the extension. Use sync_block() "
                    "for a full workgroup barrier instead.");
            }
            if (opt->isRaster) [[unlikely]] {
                LUISA_ERROR(
                    "split_barrier_arrive()/split_barrier_wait() are compute-only: "
                    "the SplitBarrierEXT capability is illegal in raster stages.");
            }
            str << (expr->op() == CallOp::SPLIT_BARRIER_ARRIVE
                        ? "vk::SplitBarrierArrive()"sv
                        : "vk::SplitBarrierWait()"sv);
            return;
        }
        case CallOp::RASTER_DISCARD:
            LUISA_ASSERT(opt->isPixelShader, "Raster-Discard can only be used in pixel shader");
            str << "discard";
            return;
        case CallOp::RASTER_SET_Z_DEPTH:
            LUISA_ASSERT(opt->isPixelShader, "Raster-Discard can only be used in pixel shader");
            str << "_z_depth=";
            args[0]->accept(vis);
            return;
        case CallOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL:
            LUISA_ASSERT(opt->isPixelShader, "Raster-Discard can only be used in pixel shader");
            str << "_z_depth_gequal=";
            args[0]->accept(vis);
            return;
        case CallOp::RASTER_SET_Z_DEPTH_LESS_EQUAL:
            LUISA_ASSERT(opt->isPixelShader, "Raster-Discard can only be used in pixel shader");
            str << "_z_depth_lequal=";
            args[0]->accept(vis);
            return;
        case CallOp::DDX: {
            if (opt->isRaster) {
                LUISA_ASSERT(opt->isPixelShader, "ddx can only be used in pixel shader");
                str << "ddx"sv;
            } else {
                str << "_ddx"sv;
            }
        } break;
        case CallOp::DDY: {
            if (opt->isRaster) {
                LUISA_ASSERT(opt->isPixelShader, "ddy can only be used in pixel shader");
                str << "ddy"sv;
            } else {
                str << "_ddy"sv;
            }
        } break;
        case CallOp::RAY_TRACING_INSTANCE_TRANSFORM: {
            str << (opt->fallback_rtx ? "_FallbackInstMatrix("sv : "_InstMatrix("sv);
            args[0]->accept(vis);
            str << "Inst,"sv;
            args[1]->accept(vis);
            str << ')';
            return;
        }
        case CallOp::RAY_TRACING_INSTANCE_USER_ID: {
            str << (opt->fallback_rtx ? "_FallbackInstId("sv : "_InstId("sv);
            args[0]->accept(vis);
            str << "Inst,"sv;
            args[1]->accept(vis);
            str << ')';
            return;
        }
        case CallOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK: {
            str << (opt->fallback_rtx ? "_FallbackInstVis("sv : "_InstVis("sv);
            args[0]->accept(vis);
            str << "Inst,"sv;
            args[1]->accept(vis);
            str << ')';
            return;
        }
        case CallOp::RAY_TRACING_SET_INSTANCE_TRANSFORM: {
            str << (opt->fallback_rtx ? "_FallbackSetAccelTransform("sv : "_SetAccelTransform("sv);
            args[0]->accept(vis);
            str << "Inst,"sv;
            PrintArgs(1);
            str << ')';
            return;
        }
        case CallOp::RAY_TRACING_SET_INSTANCE_VISIBILITY: {
            str << (opt->fallback_rtx ? "_FallbackSetAccelVis("sv : "_SetAccelVis("sv);
            args[0]->accept(vis);
            str << "Inst,"sv;
            PrintArgs(1);
            str << ')';
            return;
        }
        case CallOp::RAY_TRACING_SET_INSTANCE_OPACITY: {
            str << (opt->fallback_rtx ? "_FallbackSetAccelOpaque("sv : "_SetAccelOpaque("sv);
            args[0]->accept(vis);
            str << "Inst,"sv;
            PrintArgs(1);
            str << ')';
            return;
        }
        case CallOp::RAY_TRACING_SET_INSTANCE_USER_ID: {
            str << (opt->fallback_rtx ? "_FallbackSetUserId("sv : "_SetUserId("sv);
            args[0]->accept(vis);
            str << "Inst,"sv;
            PrintArgs(1);
            str << ')';
            return;
        }
        case CallOp::INDIRECT_SET_DISPATCH_COUNT: {
            str << "_SetDispCount"sv;
        } break;
        case CallOp::INDIRECT_SET_DISPATCH_KERNEL: {
            str << "_SetDispInd"sv;
        } break;
        case CallOp::RAY_QUERY_WORLD_SPACE_RAY:
            if (!opt->isSpirv) {
                str << "_RayQueryGetWorldRayT<"sv;
                GetTypeName(*expr->type(), str, Usage::NONE, false);
                str << ',';
                GetTypeName(*args[0]->type(), str, Usage::NONE, false);
                str << ">("sv;
                args[0]->accept(vis);
                str << ',';
                args[0]->accept(vis);
                str << "_tmin)"sv;
                return;
            }
            str << "_RayQueryGetWorldRay<"sv;
            GetTypeName(*expr->type(), str, Usage::NONE, false);
            str << ',';
            GetTypeName(*args[0]->type(), str, Usage::NONE, false);
            str << '>';
            break;
        case CallOp::RAY_QUERY_OBJECT_SPACE_RAY:
            if (!opt->isSpirv) {
                str << "_RayQueryGetObjectRayT<"sv;
                GetTypeName(*expr->type(), str, Usage::NONE, false);
                str << ',';
                GetTypeName(*args[0]->type(), str, Usage::NONE, false);
                str << ">("sv;
                args[0]->accept(vis);
                str << ',';
                args[0]->accept(vis);
                str << "_tmin)"sv;
                return;
            }
            str << "_RayQueryGetObjectRay<"sv;
            GetTypeName(*expr->type(), str, Usage::NONE, false);
            str << ',';
            GetTypeName(*args[0]->type(), str, Usage::NONE, false);
            str << '>';
            break;
        case CallOp::RAY_QUERY_TRIANGLE_CANDIDATE_HIT:
            if (!opt->isSpirv) {
                str << "_GetTriangleCandidateHitT("sv;
                args[0]->accept(vis);
                str << ',';
                args[0]->accept(vis);
                str << "_tmin)"sv;
                return;
            }
            str << "_GetTriangleCandidateHit"sv;
            break;
        case CallOp::RAY_QUERY_PROCEDURAL_CANDIDATE_HIT:
            str << "_GetProceduralCandidateHit"sv;
            break;
        case CallOp::RAY_QUERY_COMMITTED_HIT:
            if (!opt->isSpirv) {
                str << "_GetCommitedHitT("sv;
                args[0]->accept(vis);
                str << ',';
                args[0]->accept(vis);
                str << "_tmin)"sv;
                return;
            }
            str << "_GetCommitedHit"sv;
            break;
        case CallOp::RAY_QUERY_COMMIT_TRIANGLE:
            args[0]->accept(vis);
            str << ".CommitNonOpaqueTriangleHit()"sv;
            return;
        case CallOp::RAY_QUERY_COMMIT_PROCEDURAL:
            if (!opt->isSpirv) {
                str << "_CommitProceduralT("sv;
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ',';
                args[0]->accept(vis);
                str << "_tmin)"sv;
                return;
            }
            str << "_CommitProcedural"sv;
            break;
        case CallOp::RAY_QUERY_TERMINATE:
            args[0]->accept(vis);
            str << ".Abort()"sv;
            return;
        case CallOp::RAY_QUERY_PROCEED:
            args[0]->accept(vis);
            str << ".Proceed()"sv;
            return;
        case CallOp::RAY_QUERY_IS_TRIANGLE_CANDIDATE:
            str << '(';
            args[0]->accept(vis);
            str << ".CandidateType()==CANDIDATE_NON_OPAQUE_TRIANGLE)"sv;
            return;
        case CallOp::RAY_QUERY_IS_PROCEDURAL_CANDIDATE:
            str << '(';
            args[0]->accept(vis);
            str << ".CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE)"sv;
            return;
        case CallOp::RAY_QUERY_CLUSTER_ID: {
            // SPV_NV_cluster_acceleration_structure: the cluster ID of one
            // intersection of the ray query, i.e.
            // OpRayQueryGetIntersectionClusterIdNV.  The selector operand of the
            // instruction has to be a constant 32-bit integer (SPIRV-Tools rejects
            // anything else), so the AST carries it as a literal and the header
            // bakes it into one of two wrappers - a computed selector can never
            // reach the instruction.
            if (!opt->isSpirv) {
                LUISA_ERROR(
                    "CallOp::RAY_QUERY_CLUSTER_ID is SPIR-V only: it lowers to "
                    "OpRayQueryGetIntersectionClusterIdNV "
                    "(SPV_NV_cluster_acceleration_structure), and DXIL has no "
                    "cluster acceleration structure, so there is no DXIL opcode "
                    "for it. Compile this kernel for the Vulkan backend on a "
                    "device whose clusterAccelerationStructure feature is enabled.");
            }
            if (!opt->spirv_capabilities.cluster_acceleration_structure) {
                LUISA_ERROR(
                    "CallOp::RAY_QUERY_CLUSTER_ID needs a SPIR-V device with "
                    "VK_NV_cluster_acceleration_structure: the accessor lowers to "
                    "OpRayQueryGetIntersectionClusterIdNV, whose module declares "
                    "the RayTracingClusterAccelerationStructureNV capability, and "
                    "a device that did not enable the extension rejects a module "
                    "that carries it. Enable the extension on the device (see "
                    "VulkanDeviceConfigExt) or do not read the cluster ID.");
            }
            LUISA_ASSERT(args.size() == 2u,
                         "RAY_QUERY_CLUSTER_ID takes the ray query and the "
                         "intersection selector, got {} argument(s).",
                         args.size());
            LUISA_ASSERT(args[1]->tag() == Expression::Tag::LITERAL,
                         "The intersection selector of RAY_QUERY_CLUSTER_ID must "
                         "be a constant 0 (candidate) or 1 (committed): SPIR-V "
                         "requires the operand of "
                         "OpRayQueryGetIntersectionClusterIdNV to be a constant "
                         "32-bit integer.");
            auto selector = static_cast<LiteralExpr const *>(args[1])->value();
            LUISA_ASSERT(luisa::holds_alternative<uint>(selector) ||
                             luisa::holds_alternative<int>(selector),
                         "The intersection selector of RAY_QUERY_CLUSTER_ID must "
                         "be a 32-bit integer constant.");
            auto selector_value = luisa::holds_alternative<uint>(selector) ?
                                      luisa::get<uint>(selector) :
                                      static_cast<uint>(luisa::get<int>(selector));
            switch (selector_value) {
                case 0u:
                    str << "vk::nv::RayQueryGetCandidateIntersectionClusterId("sv;
                    break;
                case 1u:
                    str << "vk::nv::RayQueryGetCommittedIntersectionClusterId("sv;
                    break;
                default:
                    LUISA_ERROR(
                        "The intersection selector of RAY_QUERY_CLUSTER_ID must be "
                        "0 (candidate intersection) or 1 (committed intersection), "
                        "got {}.",
                        selector_value);
            }
            args[0]->accept(vis);
            str << ')';
            return;
        }
        case CallOp::ZERO: {
            str << "_zero("sv;
            GetTypeName(*expr->type(), str, Usage::READ, true);
            str << ')';
            return;
        }
        case CallOp::UNDEFINED: {
            // Zero is a legal concrete refinement for direct AST codegen.
            str << "_zero("sv;
            GetTypeName(*expr->type(), str, Usage::READ, true);
            str << ')';
            return;
        }
        case CallOp::ONE: {
            str << "_one("sv;
            GetTypeName(*expr->type(), str, Usage::READ, true);
            str << ')';
            return;
        }
        case CallOp::REQUIRES_GRADIENT: {
            str << "_REQUIRES_GRAD("sv;
            for (auto &&i : args) {
                i->accept(vis);
                str << ',';
            }
            GetTypeName(*args[0]->type(), str, Usage::READ, true);
            str << ')';
            return;
        }
        case CallOp::GRADIENT:
            str << "_GRAD";
            break;
        case CallOp::GRADIENT_MARKER:
            str << "_MARK_GRAD";
            break;
        case CallOp::ACCUMULATE_GRADIENT:
            LUISA_ASSERT(args.size() == 2, "accumulate_gradient must have 2 arguments");
            str << "_accum_grad";
            if (args[0]->type()->is_structure() || args[0]->type()->is_array()) {
                str << luisa::format("_{:016X}", args[0]->type()->hash());
            }
            break;
        case CallOp::DETACH:
            str << "_detach";
            break;
        case CallOp::REDUCE_SUM: str << "_reduce_sum"; break;
        case CallOp::REDUCE_PRODUCT: str << "_reduce_prod"; break;
        case CallOp::REDUCE_MIN: str << "_reduce_min"; break;
        case CallOp::REDUCE_MAX: str << "_reduce_max"; break;
        case CallOp::OUTER_PRODUCT: str << "_outer_product"; break;
        case CallOp::MATRIX_COMPONENT_WISE_MULTIPLICATION: str << "_mat_comp_mul"; break;
        case CallOp::BINDLESS_BUFFER_TYPE: LUISA_NOT_IMPLEMENTED(); break;
        case CallOp::TYPED_BINDLESS_BUFFER_TYPE: LUISA_NOT_IMPLEMENTED(); break;
        case CallOp::WARP_IS_FIRST_ACTIVE_LANE:
            str << "WaveIsFirstLane"sv;
            break;
        case CallOp::WARP_ACTIVE_ALL_EQUAL:
            str << "WaveActiveAllEqual"sv;
            break;
        case CallOp::WARP_ACTIVE_BIT_AND:
            str << "WaveActiveBitAnd"sv;
            break;
        case CallOp::WARP_ACTIVE_BIT_OR:
            str << "WaveActiveBitOr"sv;
            break;
        case CallOp::WARP_ACTIVE_BIT_XOR:
            str << "WaveActiveBitXor"sv;
            break;
        case CallOp::WARP_ACTIVE_COUNT_BITS:
            str << "WaveActiveCountBits"sv;
            break;
        case CallOp::WARP_PREFIX_COUNT_BITS:
            str << "WavePrefixCountBits"sv;
            break;
        case CallOp::WARP_ACTIVE_MAX:
            str << "WaveActiveMax"sv;
            break;
        case CallOp::WARP_ACTIVE_MIN:
            str << "WaveActiveMin"sv;
            break;
        case CallOp::WARP_PREFIX_PRODUCT:
            str << "WavePrefixProduct"sv;
            break;
        case CallOp::WARP_ACTIVE_PRODUCT:
            str << "WaveActiveProduct"sv;
            break;
        case CallOp::WARP_PREFIX_SUM:
            str << "WavePrefixSum"sv;
            break;
        case CallOp::WARP_ACTIVE_SUM:
            str << "WaveActiveSum"sv;
            break;
        case CallOp::WARP_ACTIVE_ALL:
            str << "WaveActiveAllTrue"sv;
            break;
        case CallOp::WARP_ACTIVE_ANY:
            str << "WaveActiveAnyTrue"sv;
            break;
        case CallOp::WARP_ACTIVE_BIT_MASK:
            str << "WaveActiveBallot"sv;
            break;
        case CallOp::WARP_READ_LANE:
            str << "WaveReadLaneAt"sv;
            break;
          case CallOp::WARP_READ_FIRST_ACTIVE_LANE:
              str << "WaveReadLaneFirst"sv;
              break;
          // Tier 1 subgroup / warp helpers (SM 6.0 compatible header helpers).
          case CallOp::WARP_BROADCAST:
              str << "_warp_broadcast"sv;
              break;
          case CallOp::WARP_SHUFFLE_XOR:
              str << "_warp_shuffle_xor"sv;
              break;
          case CallOp::WARP_SHUFFLE_UP:
              str << "_warp_shuffle_up"sv;
              break;
          case CallOp::WARP_SHUFFLE_DOWN:
              str << "_warp_shuffle_down"sv;
              break;
          case CallOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
              str << "_warp_prefix_count_bits_inclusive"sv;
              break;
          case CallOp::WARP_PREFIX_SUM_INCLUSIVE:
              str << "_warp_prefix_sum_inclusive"sv;
              break;
          case CallOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
              str << "_warp_prefix_product_inclusive"sv;
              break;
          case CallOp::WARP_LAST_ACTIVE_LANE:
              str << "_warp_last_active_lane"sv;
              break;
          case CallOp::WARP_BALLOT_FIND_MSB:
              str << "_warp_ballot_find_msb"sv;
              break;
          case CallOp::WARP_BALLOT_BIT_EXTRACT:
              str << "_warp_ballot_bit_extract"sv;
              break;
          case CallOp::WARP_INVERSE_BALLOT:
              str << "_warp_inverse_ballot"sv;
              break;
          case CallOp::SYNCHRONIZE_SUBGROUP:
              str << "_sync_subgroup"sv;
              break;
          // Tier 2 subgroup / warp helpers.
          case CallOp::WARP_MATCH_ANY:
              str << "_warp_match_any"sv;
              break;
          case CallOp::WARP_MULTI_PREFIX_SUM:
              str << "_warp_multi_prefix_sum"sv;
              break;
          case CallOp::WARP_MULTI_PREFIX_PRODUCT:
              str << "_warp_multi_prefix_product"sv;
              break;
          case CallOp::WARP_MULTI_PREFIX_BIT_AND:
              str << "_warp_multi_prefix_bit_and"sv;
              break;
          case CallOp::WARP_MULTI_PREFIX_BIT_OR:
              str << "_warp_multi_prefix_bit_or"sv;
              break;
          case CallOp::WARP_MULTI_PREFIX_BIT_XOR:
              str << "_warp_multi_prefix_bit_xor"sv;
              break;
          case CallOp::WARP_MULTI_PREFIX_COUNT_BITS:
              str << "_warp_multi_prefix_count_bits"sv;
              break;
          case CallOp::WARP_CLUSTERED_SUM:
              str << "_warp_clustered_sum"sv;
              break;
          case CallOp::WARP_CLUSTERED_PRODUCT:
              str << "_warp_clustered_product"sv;
              break;
          case CallOp::WARP_CLUSTERED_MIN:
              str << "_warp_clustered_min"sv;
              break;
          case CallOp::WARP_CLUSTERED_MAX:
              str << "_warp_clustered_max"sv;
              break;
          case CallOp::WARP_CLUSTERED_BIT_AND:
              str << "_warp_clustered_bit_and"sv;
              break;
          case CallOp::WARP_CLUSTERED_BIT_OR:
              str << "_warp_clustered_bit_or"sv;
              break;
          case CallOp::WARP_CLUSTERED_BIT_XOR:
              str << "_warp_clustered_bit_xor"sv;
              break;
            case CallOp::QUAD_READ_LANE_AT:
                CheckQuadStage();
                str << "_quad_read_lane_at"sv;
                break;
            case CallOp::QUAD_SWAP_X:
                CheckQuadStage();
                str << "_quad_swap_x"sv;
                break;
            case CallOp::QUAD_SWAP_Y:
                CheckQuadStage();
                str << "_quad_swap_y"sv;
                break;
            case CallOp::QUAD_SWAP_DIAGONAL:
                CheckQuadStage();
                str << "_quad_swap_diagonal"sv;
                break;
            case CallOp::QUAD_ALL:
                CheckQuadStage();
                str << "_quad_all"sv;
                break;
            case CallOp::QUAD_ANY:
                CheckQuadStage();
                str << "_quad_any"sv;
                break;
          case CallOp::WARP_ROTATE:
              str << "_warp_rotate"sv;
              break;
        case CallOp::BACKWARD:
            LUISA_ERROR_WITH_LOCATION("`backward()` should not be called directly.");
            break;
            // TODO: save save hlsl
        case CallOp::PACK: LUISA_NOT_IMPLEMENTED();
        case CallOp::UNPACK: LUISA_NOT_IMPLEMENTED();
        case CallOp::BINDLESS_BUFFER_WRITE: LUISA_NOT_IMPLEMENTED();
        case CallOp::TYPED_BINDLESS_BUFFER_WRITE: LUISA_NOT_IMPLEMENTED();
        case CallOp::WARP_FIRST_ACTIVE_LANE:
            str << "_wave_first_active_lane"sv;
            break;
        case CallOp::TEXTURE2D_SAMPLE:
        case CallOp::TEXTURE3D_SAMPLE:
            if (opt->isPixelShader) {
                str << "_SmptxPixel"sv;
            } else {
                str << "_Smptx"sv;
            }
            break;
        case CallOp::TEXTURE2D_SAMPLE_LEVEL:
        case CallOp::TEXTURE3D_SAMPLE_LEVEL:
            str << "_SmptxLevel"sv;
            break;
        case CallOp::TEXTURE3D_SAMPLE_GRAD:
        case CallOp::TEXTURE2D_SAMPLE_GRAD:
            str << "_SmptxGrad"sv;
            break;
        case CallOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
            str << "_SmptxGrad2DLevel"sv;
            break;
        case CallOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
            str << "_SmptxGrad3DLevel"sv;
            break;
        case CallOp::SHADER_EXECUTION_REORDER:
            str << "(void)";
            break;
        case CallOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE: {
            auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            str << "dx::linalg::CoopOuterProductAccum<";
            GetTypeName(*args[0]->type(), str, args[0]->usage());
            str << ',';
            GetTypeName(*args[2]->type()->element(), str, args[2]->usage());
            str << luisa::format(",{},{},", matrix_dimension.x, matrix_dimension.y);
            TypeToCoop(args[1]->type()->coop_vec_ref_type(), str);
            str << '>';
        } break;
        case CallOp::COOPERATIVE_VECTOR_ACCUMULATE: {
            str << "dx::linalg::CoopVectorAccumulate<";
            GetTypeName(*args[2]->type()->element(), str, args[2]->usage());
            str << luisa::format(",{}>", args[2]->type()->dimension());
        } break;
        case CallOp::COOPERATIVE_VECTOR_LOAD: {
            str << "dx::linalg::CoopVecLoad<";
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << luisa::format(",{}>", expr->type()->dimension());
        } break;
        case CallOp::COOPERATIVE_VECTOR_STORE: {
            str << "dx::linalg::CoopVecStore<";
            GetTypeName(*args[2]->type()->element(), str, args[2]->usage());
            str << luisa::format(",{}>", args[2]->type()->dimension());
        } break;
        case CallOp::COOPERATIVE_VECTOR_SPLAT: {
            str << "dx::linalg::CoopVecSplat<";
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << luisa::format(",{}>", expr->type()->dimension());
        } break;
        case CallOp::COOPERATIVE_VECTOR_CAST: {
            str << "dx::linalg::CoopVecCast<";
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << ',';
            GetTypeName(*args[0]->type()->element(), str, Usage::NONE);
            str << luisa::format(",{}>", expr->type()->dimension());
        } break;
        case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD:
        case CallOp::BINDLESS_COOPERATIVE_VECTOR_LOAD: {
            opt->useBufferBindless = true;
            str << "dx::linalg::CoopVecLoad<";
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << luisa::format(",{}>(", expr->type()->dimension());
            str << "bdls[NonUniformResourceIndex(";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD) {
                PrintTypedBindlessBufferIndex(args[0], args[1]);
            } else {
                str << "_ReadBdlsBuffer(";
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ')';
            }
            str << ")],";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD) {
                PrintTypedBindlessBufferOffset(args[0], args[1], args[2]);
            } else {
                args[2]->accept(vis);
            }
            str << ')';
        }
            return;
        case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE:
        case CallOp::BINDLESS_COOPERATIVE_VECTOR_STORE: {
            opt->useBufferBindless = true;
            str << "dx::linalg::CoopVecStore<";
            GetTypeName(*args[3]->type()->element(), str, args[3]->usage());
            str << luisa::format(",{}>(", args[3]->type()->dimension());
            str << "bdls[NonUniformResourceIndex(";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE) {
                PrintTypedBindlessBufferIndex(args[0], args[1]);
            } else {
                str << "_ReadBdlsBuffer(";
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ')';
            }
            str << ")],";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE) {
                PrintTypedBindlessBufferOffset(args[0], args[1], args[2]);
            } else {
                args[2]->accept(vis);
            }
            str << ',';
            args[3]->accept(vis);
            str << ')';
        }
            return;
        case CallOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD: {
            str << "dx::linalg::CoopVecWorkgroupLoad<";
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << ',';
            str << luisa::format("{}", expr->type()->dimension());
            str << ',';
            GetTypeName(*args[0]->type(), str, args[0]->usage());
            str << '>';
        } break;
        case CallOp::COOPERATIVE_VECTOR_WORKGROUP_STORE: {
            str << "dx::linalg::CoopVecWorkgroupStore<";
            GetTypeName(*args[2]->type()->element(), str, args[2]->usage());
            str << ',';
            str << luisa::format("{}", args[2]->type()->dimension());
            str << ',';
            GetTypeName(*args[0]->type(), str, args[0]->usage());
            str << '>';
        } break;
        // Future cooperative-vector element-wise operations (native IR operators
        // reserved for backend implementation — TODO: implement in HLSL codegen).
        case CallOp::COOPERATIVE_VECTOR_DOT:
        case CallOp::COOPERATIVE_VECTOR_ABS:
        case CallOp::COOPERATIVE_VECTOR_SIGN:
        case CallOp::COOPERATIVE_VECTOR_FLOOR:
        case CallOp::COOPERATIVE_VECTOR_CEIL:
        case CallOp::COOPERATIVE_VECTOR_FRACT:
        case CallOp::COOPERATIVE_VECTOR_TRUNC:
        case CallOp::COOPERATIVE_VECTOR_ROUND:
        case CallOp::COOPERATIVE_VECTOR_RINT:
        case CallOp::COOPERATIVE_VECTOR_SQRT:
        case CallOp::COOPERATIVE_VECTOR_RSQRT:
        case CallOp::COOPERATIVE_VECTOR_EXP2:
        case CallOp::COOPERATIVE_VECTOR_EXP10:
        case CallOp::COOPERATIVE_VECTOR_LOG2:
        case CallOp::COOPERATIVE_VECTOR_LOG10:
        case CallOp::COOPERATIVE_VECTOR_SATURATE:
        case CallOp::COOPERATIVE_VECTOR_ISINF:
        case CallOp::COOPERATIVE_VECTOR_ISNAN:
        case CallOp::COOPERATIVE_VECTOR_SIN:
        case CallOp::COOPERATIVE_VECTOR_COS:
        case CallOp::COOPERATIVE_VECTOR_TAN:
        case CallOp::COOPERATIVE_VECTOR_ASIN:
        case CallOp::COOPERATIVE_VECTOR_ACOS:
        case CallOp::COOPERATIVE_VECTOR_SINH:
        case CallOp::COOPERATIVE_VECTOR_COSH:
        case CallOp::COOPERATIVE_VECTOR_ASINH:
        case CallOp::COOPERATIVE_VECTOR_ACOSH:
        case CallOp::COOPERATIVE_VECTOR_ATANH:
        case CallOp::COOPERATIVE_VECTOR_MIX:
        case CallOp::COOPERATIVE_VECTOR_LERP:
        case CallOp::COOPERATIVE_VECTOR_POW:
        case CallOp::COOPERATIVE_VECTOR_STEP:
        case CallOp::COOPERATIVE_VECTOR_SMOOTHSTEP:
        case CallOp::COOPERATIVE_VECTOR_ADD:
        case CallOp::COOPERATIVE_VECTOR_SUB:
        case CallOp::COOPERATIVE_VECTOR_MUL:
        case CallOp::COOPERATIVE_VECTOR_DIV:
        case CallOp::COOPERATIVE_VECTOR_LESS:
        case CallOp::COOPERATIVE_VECTOR_LESS_EQUAL:
        case CallOp::COOPERATIVE_VECTOR_GREATER:
        case CallOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
        case CallOp::COOPERATIVE_VECTOR_EQUAL:
        case CallOp::COOPERATIVE_VECTOR_NOT_EQUAL:
            LUISA_NOT_IMPLEMENTED("Cooperative-vector element-wise operations are not implemented in the HLSL backend yet.");
        case CallOp::COOPERATIVE_MUL_ADD: {
            auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            str << "dx::linalg::CoopMulAdd<";
            GetTypeName(*args[0]->type(), str, args[0]->usage());
            str << ',';
            GetTypeName(*args[2]->type(), str, args[2]->usage());
            str << ',';
            GetTypeName(*args[4]->type()->element(), str, Usage::NONE);
            str << ',';
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << ',';
            TypeToCoop(args[1]->type()->coop_vec_ref_type(), str);
            str << ',';
            TypeToCoop(args[3]->type()->coop_vec_ref_type(), str);
            str << luisa::format(",{},{}>", matrix_dimension.x, matrix_dimension.y);
        } break;
        case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD:
        case CallOp::BINDLESS_COOPERATIVE_MUL_ADD: {
            opt->useBufferBindless = true;
            auto matrix_dimension = args[2]->type()->coop_matrix_dimension();// weight is KxN
            str << "dx::linalg::CoopMulAdd<ByteAddressBuffer,ByteAddressBuffer,";
            GetTypeName(*args[5]->type()->element(), str, Usage::NONE);
            str << ',';
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << ',';
            TypeToCoop(args[2]->type()->coop_vec_ref_type(), str);
            str << ',';
            TypeToCoop(args[4]->type()->coop_vec_ref_type(), str);
            str << luisa::format(",{},{}>(", matrix_dimension.x, matrix_dimension.y);
            str << "bdls[NonUniformResourceIndex(";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD) {
                PrintTypedBindlessBufferIndex(args[0], args[1]);
            } else {
                str << "_ReadBdlsBuffer(";
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ')';
            }
            str << ")],";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD) {
                PrintTypedBindlessBufferOffset(args[0], args[1], args[2]);
            } else {
                args[2]->accept(vis);
            }
            str << ",bdls[NonUniformResourceIndex(";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD) {
                PrintTypedBindlessBufferIndex(args[0], args[3]);
            } else {
                str << "_ReadBdlsBuffer(";
                args[0]->accept(vis);
                str << ',';
                args[3]->accept(vis);
                str << ')';
            }
            str << ")],";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD) {
                PrintTypedBindlessBufferOffset(args[0], args[3], args[4]);
                str << ',';
                args[5]->accept(vis);
            } else {
                args[4]->accept(vis);
                str << ',';
                args[5]->accept(vis);
            }
            str << ')';
        }
            return;
        case CallOp::COOPERATIVE_MUL: {
            auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            str << "dx::linalg::CoopMul<";
            GetTypeName(*args[0]->type(), str, args[0]->usage());
            str << ',';
            GetTypeName(*args[2]->type()->element(), str, Usage::NONE);
            str << ',';
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << ',';
            TypeToCoop(args[1]->type()->coop_vec_ref_type(), str);
            str << luisa::format(",{},{}>", matrix_dimension.x, matrix_dimension.y);
        } break;
        case CallOp::ASYNC_COPY: {
            if (!opt->isSpirv) {
                LUISA_NOT_IMPLEMENTED();
            }
            // Emit per-thread copy from source buffer to workgroup scratch.
            // AST args: [scope, dst, src, elem_bytes, num, stride, event]
            str << "/* async_copy */ for(uint _i=0;_i<";
            args[4]->accept(vis);
            str << ";_i++)_vk_wg_copy_buf[(";
            args[1]->accept(vis);
            str << "+_i*";
            args[3]->accept(vis);
            str << ")>>2]=";
            if (opt->kernel) {
                auto kernel_args = opt->kernel.arguments();
                bool found = false;
                for (auto &&v : kernel_args) {
                    if (v.type()->is_buffer()) {
                        auto name = opt->kernel.get_variable_name(v.uid());
                        str << "_bfread(" << name << "_b";
                        vstd::to_string(v.uid(), str);
                        str << ",(";
                        args[2]->accept(vis);
                        str << "+_i*";
                        args[5]->accept(vis);
                        str << ")/";
                        args[3]->accept(vis);
                        str << ");";
                        found = true;
                        break;
                    }
                }
                if (!found) { str << "0/*no buf*/;"; }
            } else {
                str << "0/*null*/;";
            }
            str << "}";
            return;
        }
        case CallOp::PIPELINE_COMMIT:
            // SPIR-V: each OpGroupAsyncCopy is implicitly committed.
            // Pipeline tracking counter increment is handled in _vk_async_copy_impl.
            str << "/* pipeline_commit (no-op in SPIR-V) */";
            return;
        case CallOp::PIPELINE_WAIT_PRIOR:
            if (!opt->isSpirv) {
                LUISA_NOT_IMPLEMENTED();
            }
            // Emit workgroup barrier for synchronization.
            // In a full implementation this would use OpGroupWaitEvents with
            // event tracking. For now, a full memory barrier is correct for
            // pipeline_wait_prior(0) and conservative for N > 0.
            str << "GroupMemoryBarrierWithGroupSync()";
            return;
        case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL:
        case CallOp::BINDLESS_COOPERATIVE_MUL: {
            opt->useBufferBindless = true;
            auto matrix_dimension = args[2]->type()->coop_matrix_dimension();// weight is KxN
            str << "dx::linalg::CoopMul<ByteAddressBuffer,";
            GetTypeName(*args[3]->type()->element(), str, Usage::NONE);
            str << ',';
            GetTypeName(*expr->type()->element(), str, Usage::NONE);
            str << ',';
            TypeToCoop(args[2]->type()->coop_vec_ref_type(), str);
            str << luisa::format(",{},{}>(", matrix_dimension.x, matrix_dimension.y);

            str << "bdls[NonUniformResourceIndex(";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL) {
                PrintTypedBindlessBufferIndex(args[0], args[1]);
            } else {
                str << "_ReadBdlsBuffer(";
                args[0]->accept(vis);
                str << ',';
                args[1]->accept(vis);
                str << ')';
            }
            str << ")],";
            if (expr->op() == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL) {
                PrintTypedBindlessBufferOffset(args[0], args[1], args[2]);
                str << ',';
                args[3]->accept(vis);
            } else {
                args[2]->accept(vis);
                str << ',';
                args[3]->accept(vis);
            }
            str << ')';
        }
            return;
        // CUDA-only operations: fail closed in the HLSL/DXIL/SPIR-V codegen.
        case CallOp::CUDA_PREFETCH_L2:
        case CallOp::CUDA_SET_MAX_NREG:
            LUISA_ERROR(
                "Operation '{}' is CUDA-only and is not supported by the HLSL/DXIL/SPIR-V codegen.",
                luisa::to_string(expr->op()));
            break;
        default:
            LUISA_ERROR("Bad op. {}", luisa::to_string(expr->op()));
            break;
    }
    str << '(';
    if (expr->is_builtin() && !args.empty() &&
        args[0]->type()->is_texture()) {
        PrintTextureView(args[0], expr->op() == CallOp::TEXTURE_WRITE);
        for (auto argument : args.subspan(1u)) {
            str << ',';
            argument->accept(vis);
        }
    } else {
        PrintArgs();
    }
    if (opt->enable_debug_info) {
        // Append the byte-buffer validation bound for the generic path.
        auto op = expr->op();
        if (op == CallOp::BYTE_BUFFER_WRITE || op == CallOp::BYTE_BUFFER_READ) {
            str << ',';
            PrintValidationBound(args[0]);
        }
    }
    str << ')';
}

void CodegenUtility::CodegenVertex(Function vert, vstd::StringBuilder &result, bool cBufferNonEmpty) {
    CodegenFunction(vert, result, cBufferNonEmpty, false);
    auto args = vert.arguments();
    vstd::StringBuilder retName;
    auto retType = vert.return_type();
    GetTypeName(*retType, retName, Usage::READ);
    result << retName << " main("sv;
    GetTypeName(*args[0].type(), result, Usage::NONE);
    result << " vv){\n"sv;
    if (cBufferNonEmpty) {
        result << "_Args a = _Global[0];\n"sv;
    }
    opt->funcType = CodegenStackData::FuncType::Vert;
    opt->arguments.clear();
    opt->arguments.reserve(args.size() - 1);
    size_t idx = 0;
    for (auto &&i : vstd::make_ite_range(args.subspan(1))) {
        opt->arguments.try_emplace(i.uid(), idx);
        ++idx;
    }
    {
        StringStateVisitor vis(vert, result, this);
        vis.sharedVariables = &opt->sharedVariable;
        vis.VisitFunction(vert);
    }
    result << "}\n"sv;
}

void CodegenUtility::CodegenPixel(Function pixel, vstd::StringBuilder &result, bool cBufferNonEmpty) {
    opt->isPixelShader = true;
    opt->pixelUseBarycentric = false;
    opt->pixelUseFrontFacing = false;
    auto resetPixelShaderKey = vstd::scope_exit([&] { opt->isPixelShader = false; });
    CodegenFunction(pixel, result, cBufferNonEmpty, false);
    vstd::StringBuilder retName;
    auto retType = pixel.return_type();
    GetTypeName(*retType, retName, Usage::READ);
    auto set_depth = pixel.propagated_builtin_callables().test(CallOp::RASTER_SET_Z_DEPTH);
    auto set_depth_lequal = pixel.propagated_builtin_callables().test(CallOp::RASTER_SET_Z_DEPTH_LESS_EQUAL);
    auto set_depth_gequal = pixel.propagated_builtin_callables().test(CallOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL);
    result << retName << " pixel(v2p p,uint primId,float3 bary,bool front_facing"sv;
    if (set_depth) {
        result << ",out float _z_depth"sv;
    }
    if (set_depth_lequal) {
        result << ",out float _z_depth_lequal";
    }
    if (set_depth_gequal) {
        result << ",out float _z_depth_gequal";
    }
    result << "){\n"sv;
    if (cBufferNonEmpty) {
        result << "_Args a = _Global[0];\n"sv;
    }
    opt->funcType = CodegenStackData::FuncType::Pixel;
    opt->pixelFirstArgIsStruct = pixel.arguments()[0].type()->is_structure();
    opt->arguments.clear();
    opt->arguments.reserve(pixel.arguments().size());
    size_t idx = 0;
    for (auto &&i : pixel.arguments()) {
        opt->arguments.try_emplace(i.uid(), idx);
        ++idx;
    }
    {
        StringStateVisitor vis(pixel, result, this);
        vis.sharedVariables = &opt->sharedVariable;
        vis.VisitFunction(pixel);
    }
    result << "\n}\nvoid main(v2p p"sv;
    result << ",uint primId:SV_PrimitiveID"sv;
    if (opt->pixelUseBarycentric) {
        result << ",float3 bary:SV_Barycentrics"sv;
    }
    if (opt->pixelUseFrontFacing) {
        result << ",bool front_facing:SV_IsFrontFace"sv;
    }
    if (set_depth) {
        result << ",out float _z_depth:SV_Depth"sv;
    }
    if (set_depth_lequal) {
        result << ",out float _z_depth_lequal:SV_DepthLessEqual"sv;
    }
    if (set_depth_gequal) {
        result << ",out float _z_depth_gequal:SV_DepthGreaterEqual"sv;
    }
    auto write_arg = [&]() {
        if (opt->pixelUseBarycentric) {
            result << ",bary"sv;
        } else {
            result << ",float3(0,0,0)"sv;
        }
        if (opt->pixelUseFrontFacing) {
            result << ",front_facing"sv;
        } else {
            result << ",false"sv;
        }
        if (set_depth) {
            result << ",_z_depth"sv;
        }
        if (set_depth_lequal) {
            result << ",_z_depth_lequal"sv;
        }
        if (set_depth_gequal) {
            result << ",_z_depth_gequal"sv;
        }
    };
    if (retType->is_scalar() || retType->is_vector()) {
        result << ",out "sv;
        GetTypeName(*retType, result, Usage::READ);
        result << R"( o0:SV_TARGET0){
o0=pixel(p,primId)"sv;
        write_arg();
        result << ");\n}\n"sv;
    } else if (retType->is_structure()) {
        size_t idx = 0;
        for (auto &&i : retType->members()) {
            result << ",out "sv;
            GetTypeName(*i, result, Usage::READ);
            auto num = vstd::to_string(idx);
            result << " o"sv << num << ":SV_TARGET"sv << num;
            ++idx;
        }
        result << "){\n"sv;
        GetTypeName(*retType, result, Usage::READ);
        result << " o=pixel(p,primId"sv;
        write_arg();
        result << ");\n"sv;
        for (auto i : vstd::range(retType->members().size())) {
            auto num = vstd::to_string(static_cast<int64_t>(i));
            result << 'o' << num << "=o.v"sv << num << ";\n"sv;
        }
        result << "}\n"sv;
    } else {
        LUISA_ERROR("Illegal pixel shader return type!");
    }

    // TODO
    // pixel return value
    // value assignment
}
}// namespace lc::hlsl
