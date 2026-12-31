#include "dialect.h"
#include "../../xir/raster_stage.h"

#include <luisa/ast/type_registry.h>

#include <algorithm>
#include <utility>

#include <luisa/ast/type.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assert.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/print.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/verifier.h>
#include "aggregate_index.h"
#include "ray_query_lifetime.h"
#include "resource_plan.h"// `kDxPrintBufferCapacityBytes`
#include "type.h"
#include "type.h"

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

using Support = DxilDialectSupport;
using Classification = DxilDialectClassification;

[[nodiscard]] constexpr Classification supported() noexcept {
    return {Support::SUPPORTED, {}};
}

[[nodiscard]] constexpr Classification semantic_no_op(luisa::string_view reason) noexcept {
    return {Support::SEMANTIC_NO_OP, reason};
}

[[nodiscard]] constexpr Classification unsupported(luisa::string_view reason) noexcept {
    return {Support::UNSUPPORTED, reason};
}

[[nodiscard]] constexpr Classification unknown() noexcept {
    return {Support::UNKNOWN, {}};
}

// ---------------------------------------------------------------------------
// Shared reason strings (kept as literals so the classification stays a pure
// value with static storage duration).
// ---------------------------------------------------------------------------
constexpr auto k_reason_structured_control_flow =
      "structured control flow must be lowered to raw CFG (destructure_cfg) "
      "before the native DXIL handoff";
constexpr auto k_reason_ray_query =
      "ray-query loops and pipelines must be lowered before the native DXIL "
      "handoff (`reconstruct_ray_query_loop` + `lower_ray_query_to_loop`); the "
      "native profile emits the DXR 1.1 inline state machine only";
constexpr auto k_reason_autodiff =
    "automatic-differentiation constructs must be lowered before the native "
    "DXIL handoff";
constexpr auto k_reason_raster =
    "raster stage builtins are available only to the native DXIL raster stage "
    "pipeline, not to a compute kernel entry point";
constexpr auto k_reason_m3_query =
    "resource queries (sizes, sampling) are scheduled for M3";
constexpr auto k_reason_m3_texture =
    "texture and bindless resource operations are scheduled for M3";
constexpr auto k_reason_m4_rtx =
    "ray-tracing resource operations are scheduled for M4";
// M4d-3: cooperative vector/matrix operations need the SM 6.9 LinAlg
// (cooperative vector) feature set, which the native XIR-to-DXIL profile
// deliberately does not enable, so the refusal is a production limit.
constexpr auto k_reason_m4_coopvec =
    "cooperative vector/matrix operations require SM 6.9 LinAlg support, "
    "which is not enabled in the native XIR-to-DXIL target";
  // The runtime has no UAV-capable bindless slot or descriptor ABI, so an SRV
  // descriptor index must never be reinterpreted as a UAV handle (plan 04 §6.3).
  constexpr auto k_reason_bindless_write =
      "bindless buffer writes are rejected: the DX runtime binds bindless "
      "buffers as SRV-only descriptor tables and has no UAV-capable slot or "
      "descriptor ABI to write through";

template<typename Enum>
[[nodiscard]] luisa::string rejection_message(luisa::string_view family,
                                              Enum op,
                                              Classification info) noexcept {
    auto name = info.known() ? xir::to_string(op) : luisa::string_view{"<unknown>"};
    if (info.support == Support::UNKNOWN) {
        return luisa::format(
            "native XIR-to-DXIL rejected unknown {} '{}' (numeric value {}): the "
            "dialect support matrix is fail-closed",
            family, name, static_cast<int64_t>(op));
    }
    return luisa::format("native XIR-to-DXIL does not support {} '{}': {}",
                         family, name, info.reason);
}

// ---------------------------------------------------------------------------
// Kernel-reachable CFG walk (shared by the dialect validator and the planner).
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::vector<const xir::BasicBlock *>
collect_reachable_blocks(const xir::FunctionDefinition *definition) noexcept {
    luisa::vector<const xir::BasicBlock *> reachable;
    if (definition == nullptr || definition->body_block() == nullptr) {
        return reachable;
    }
    luisa::unordered_set<const xir::BasicBlock *> visited;
    luisa::vector<const xir::BasicBlock *> stack;
    stack.emplace_back(definition->body_block());
    visited.emplace(definition->body_block());
    while (!stack.empty()) {
        auto *block = stack.back();
        stack.pop_back();
        reachable.emplace_back(block);
        block->traverse_successors(false, [&](const xir::BasicBlock *successor) noexcept {
            if (successor != nullptr && visited.emplace(successor).second) {
                stack.emplace_back(successor);
            }
        });
    }
    return reachable;
}

// `Function::definition()` has a non-const definition in `FunctionDefinition`
// that hides the const overload, so a const-safe wrapper is used wherever a
// callable body must be inspected from a `const Function *`.
[[nodiscard]] const xir::FunctionDefinition *
function_definition(const xir::Function *function) noexcept {
    return function == nullptr ? nullptr :
                                 const_cast<xir::Function *>(function)->definition();
}

[[nodiscard]] const xir::Value *root_lvalue(const xir::Value *value) noexcept {
    while (value != nullptr && value->isa<xir::GEPInst>()) {
        value = static_cast<const xir::GEPInst *>(value)->base();
    }
    return value;
}

[[nodiscard]] bool is_constant_of_u32(const xir::Value *value, uint32_t &result) noexcept {
    if (value == nullptr || !value->isa<xir::Constant>()) { return false; }
    auto *constant = static_cast<const xir::Constant *>(value);
    auto type = constant->type();
    if (type == nullptr || !type->is_scalar()) { return false; }
    switch (type->tag()) {
        case Type::Tag::UINT32: {
            result = constant->as<uint32_t>();
            return true;
        }
        case Type::Tag::INT32: {
            auto signed_value = constant->as<int32_t>();
            if (signed_value < 0) { return false; }
            result = static_cast<uint32_t>(signed_value);
            return true;
        }
        default: return false;
    }
}

[[nodiscard]] uint32_t expected_arithmetic_operand_count(xir::ArithmeticOp op) noexcept {
    switch (op) {
        case xir::ArithmeticOp::UNARY_MINUS:
        case xir::ArithmeticOp::UNARY_BIT_NOT:
        case xir::ArithmeticOp::ALL:
        case xir::ArithmeticOp::ANY:
        case xir::ArithmeticOp::ABS:
        case xir::ArithmeticOp::SATURATE:
        case xir::ArithmeticOp::CLZ:
        case xir::ArithmeticOp::CTZ:
        case xir::ArithmeticOp::POPCOUNT:
        case xir::ArithmeticOp::REVERSE:
        case xir::ArithmeticOp::ISINF:
        case xir::ArithmeticOp::ISNAN:
        case xir::ArithmeticOp::ACOS:
        case xir::ArithmeticOp::ACOSH:
        case xir::ArithmeticOp::ASIN:
        case xir::ArithmeticOp::ASINH:
        case xir::ArithmeticOp::ATAN:
        case xir::ArithmeticOp::ATANH:
        case xir::ArithmeticOp::COS:
        case xir::ArithmeticOp::COSH:
        case xir::ArithmeticOp::SIN:
        case xir::ArithmeticOp::SINH:
        case xir::ArithmeticOp::TAN:
        case xir::ArithmeticOp::TANH:
        case xir::ArithmeticOp::EXP:
        case xir::ArithmeticOp::EXP2:
        case xir::ArithmeticOp::EXP10:
        case xir::ArithmeticOp::LOG:
        case xir::ArithmeticOp::LOG2:
        case xir::ArithmeticOp::LOG10:
        case xir::ArithmeticOp::SQRT:
        case xir::ArithmeticOp::RSQRT:
        case xir::ArithmeticOp::CEIL:
        case xir::ArithmeticOp::FLOOR:
        case xir::ArithmeticOp::FRACT:
        case xir::ArithmeticOp::TRUNC:
        case xir::ArithmeticOp::ROUND:
        case xir::ArithmeticOp::RINT:
        case xir::ArithmeticOp::LENGTH:
        case xir::ArithmeticOp::LENGTH_SQUARED:
        case xir::ArithmeticOp::NORMALIZE:
        case xir::ArithmeticOp::REDUCE_SUM:
        case xir::ArithmeticOp::REDUCE_PRODUCT:
        case xir::ArithmeticOp::REDUCE_MIN:
        case xir::ArithmeticOp::REDUCE_MAX:
        case xir::ArithmeticOp::MATRIX_COMP_NEG:
        case xir::ArithmeticOp::MATRIX_DETERMINANT:
        case xir::ArithmeticOp::MATRIX_TRANSPOSE:
        case xir::ArithmeticOp::MATRIX_INVERSE:
        case xir::ArithmeticOp::ERF:
        case xir::ArithmeticOp::ERFC:
        case xir::ArithmeticOp::EXPM1: return 1u;
          case xir::ArithmeticOp::SIN_2PI:
          case xir::ArithmeticOp::COS_2PI:
          case xir::ArithmeticOp::SINCOS_2PI: return 1u;
          case xir::ArithmeticOp::EXPECT: return 2u;
        case xir::ArithmeticOp::BINARY_ADD:
        case xir::ArithmeticOp::BINARY_SUB:
        case xir::ArithmeticOp::BINARY_MUL:
        case xir::ArithmeticOp::BINARY_DIV:
        case xir::ArithmeticOp::BINARY_MOD:
        case xir::ArithmeticOp::BINARY_BIT_AND:
        case xir::ArithmeticOp::BINARY_BIT_OR:
        case xir::ArithmeticOp::BINARY_BIT_XOR:
        case xir::ArithmeticOp::BINARY_SHIFT_LEFT:
        case xir::ArithmeticOp::BINARY_SHIFT_RIGHT:
        case xir::ArithmeticOp::BINARY_ROTATE_LEFT:
        case xir::ArithmeticOp::BINARY_ROTATE_RIGHT:
        case xir::ArithmeticOp::BINARY_LESS:
        case xir::ArithmeticOp::BINARY_GREATER:
        case xir::ArithmeticOp::BINARY_LESS_EQUAL:
        case xir::ArithmeticOp::BINARY_GREATER_EQUAL:
        case xir::ArithmeticOp::BINARY_EQUAL:
        case xir::ArithmeticOp::BINARY_NOT_EQUAL:
        case xir::ArithmeticOp::STEP:
        case xir::ArithmeticOp::MIN:
        case xir::ArithmeticOp::MAX:
        case xir::ArithmeticOp::ATAN2:
        case xir::ArithmeticOp::POW:
        case xir::ArithmeticOp::POW_INT:
        case xir::ArithmeticOp::COPYSIGN:
        case xir::ArithmeticOp::CROSS:
        case xir::ArithmeticOp::DOT:
        case xir::ArithmeticOp::REFLECT:
        case xir::ArithmeticOp::OUTER_PRODUCT:
        case xir::ArithmeticOp::MATRIX_COMP_ADD:
        case xir::ArithmeticOp::MATRIX_COMP_SUB:
        case xir::ArithmeticOp::MATRIX_COMP_MUL:
        case xir::ArithmeticOp::MATRIX_COMP_DIV:
        case xir::ArithmeticOp::MATRIX_LINALG_MUL:
        case xir::ArithmeticOp::LDEXP: return 2u;
        case xir::ArithmeticOp::SELECT:
        case xir::ArithmeticOp::CLAMP:
        case xir::ArithmeticOp::LERP:
        case xir::ArithmeticOp::SMOOTHSTEP:
        case xir::ArithmeticOp::FMA:
        case xir::ArithmeticOp::FACEFORWARD:
        case xir::ArithmeticOp::DOT2ADD:
        case xir::ArithmeticOp::DOT4X8:
        case xir::ArithmeticOp::DOT4X8_U:
        case xir::ArithmeticOp::DOT4X8_SU: return 3u;
        case xir::ArithmeticOp::AGGREGATE: return 0u;// one operand per lane
        case xir::ArithmeticOp::SHUFFLE: return 0u;  // base + one index per lane
        case xir::ArithmeticOp::INSERT: return 0u;   // aggregate + value + indices
        case xir::ArithmeticOp::EXTRACT: return 0u;  // aggregate + indices
    }
    return 0u;
}

}// namespace

// ---------------------------------------------------------------------------
// AST/XIR kernel ABI validation
// ---------------------------------------------------------------------------
DxilXirKernelAbiValidationResult
validate_dxil_xir_kernel_abi(luisa::compute::Function ast_kernel,
                            const xir::Module *module,
                            const DxilTarget &target) noexcept {
    auto result = DxilXirKernelAbiValidationResult{};
    auto fail = [&](DxilXirKernelAbiStatus status, luisa::string diagnostic,
                    size_t argument_index = ~size_t{0u}) noexcept {
        result.status = status;
        result.argument_index = argument_index;
        result.diagnostic = std::move(diagnostic);
        return result;
    };
    if (module == nullptr) {
        return fail(DxilXirKernelAbiStatus::NULL_MODULE,
                    "native DXIL kernel ABI received a null XIR module");
    }
    if (!ast_kernel) {
        return fail(DxilXirKernelAbiStatus::AST_FUNCTION_IS_NOT_A_KERNEL,
                    "native DXIL kernel ABI received an empty AST function");
    }
    if (ast_kernel.tag() != luisa::compute::Function::Tag::KERNEL) {
        return fail(DxilXirKernelAbiStatus::AST_FUNCTION_IS_NOT_A_KERNEL,
                    "native DXIL kernel ABI received a non-kernel AST function; "
                    "callables, raster stages and coroutines must be reached from a "
                    "kernel instead");
    }

    const xir::KernelFunction *xir_kernel = nullptr;
    auto kernel_count = size_t{0u};
    for (auto *function : module->function_list()) {
        if (function->derived_function_tag() != xir::DerivedFunctionTag::KERNEL) {
            continue;
        }
        xir_kernel = static_cast<const xir::KernelFunction *>(function);
        ++kernel_count;
    }
    if (kernel_count != 1u) {
        return fail(DxilXirKernelAbiStatus::KERNEL_DEFINITION_COUNT_MISMATCH,
                    luisa::format("native DXIL codegen requires exactly one XIR kernel "
                                  "definition; the module has {}",
                                  kernel_count));
    }

    auto ast_block_size = ast_kernel.block_size();
    auto xir_block_size = xir_kernel->block_size();
    if (xir_block_size.x != ast_block_size.x ||
        xir_block_size.y != ast_block_size.y ||
        xir_block_size.z != ast_block_size.z) {
        return fail(DxilXirKernelAbiStatus::BLOCK_SIZE_MISMATCH,
                    luisa::format("XIR kernel block size ({},{},{}) differs from the AST "
                                  "kernel block size ({},{},{})",
                                  xir_block_size.x, xir_block_size.y, xir_block_size.z,
                                  ast_block_size.x, ast_block_size.y, ast_block_size.z));
    }
    // [numthreads(x, y, z)] must stay inside the DX compute limits: every
    // dimension non-zero, x/y <= 1024, z <= 64 and at most 1024 threads total.
    auto block_size_ok =
        ast_block_size.x > 0u && ast_block_size.y > 0u && ast_block_size.z > 0u &&
        ast_block_size.x <= 1024u && ast_block_size.y <= 1024u &&
        ast_block_size.z <= 64u &&
        static_cast<uint64_t>(ast_block_size.x) *
                static_cast<uint64_t>(ast_block_size.y) *
                static_cast<uint64_t>(ast_block_size.z) <=
            1024ull;
    if (!block_size_ok) {
        return fail(DxilXirKernelAbiStatus::BLOCK_SIZE_OUT_OF_RANGE,
                    luisa::format("kernel block size ({},{},{}) is outside the DX compute "
                                  "limits: x,y <= 1024, z <= 64 and x*y*z <= 1024",
                                  ast_block_size.x, ast_block_size.y, ast_block_size.z));
    }

      // -----------------------------------------------------------------------
      // M3b/M1: the kernel-declared subgroup contract
      // -----------------------------------------------------------------------
      // Only a `Required` subgroup configuration is a hard contract. A single
      // required size becomes DXIL `WaveSize` metadata (SM 6.6+); below 6.6 the
      // only acceptable case is a device whose wave size is already fixed to
      // exactly the requested lane count. A required range is SM 6.8+ metadata.
      // Hints are resolved by the backend against the device and never fail here.
      auto subgroup_config = ast_kernel.subgroup_config();
      if (subgroup_config.mode == SubgroupSizeMode::Required) {
          if (subgroup_config.is_range()) {
              auto min_lanes = static_cast<uint32_t>(subgroup_config.min_lanes);
              auto max_lanes = static_cast<uint32_t>(subgroup_config.max_lanes);
              if (!luisa::dxil::WaveSize::is_valid_lane_count(min_lanes) ||
                  !luisa::dxil::WaveSize::is_valid_lane_count(max_lanes)) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_OUT_OF_RANGE,
                              luisa::format("the kernel requires wave size range [{}, {}], "
                                            "but a DXIL wave size must be a power of two "
                                            "in [4, 128]",
                                            min_lanes, max_lanes));
              }
              if (!target.enable_wave_ops) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_UNSUPPORTED_BY_TARGET,
                              luisa::format("the kernel requires wave size range [{}, {}], "
                                            "but the native XIR-to-DXIL target has "
                                            "enable_wave_ops == false",
                                            min_lanes, max_lanes));
              }
              if (!target.max_shader_model.at_least(6u, 8u)) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_UNSUPPORTED_BY_TARGET,
                              luisa::format("the kernel requires wave size range [{}, {}], "
                                            "but the target is Shader Model cs_6_{} and a "
                                            "ranged wave size requires SM 6.8+",
                                            min_lanes, max_lanes,
                                            target.max_shader_model.minor));
              }
              if (min_lanes < target.wave_lane_count_min ||
                  max_lanes > target.wave_lane_count_max) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_UNSUPPORTED_BY_TARGET,
                              luisa::format("the kernel requires wave size range [{}, {}], "
                                            "which is outside the device wave-size interval "
                                            "[{}, {}]",
                                            min_lanes, max_lanes,
                                            target.wave_lane_count_min,
                                            target.wave_lane_count_max));
              }
          } else if (auto allowed = ast_kernel.allowed_warp_size();
                     allowed.has_value() || subgroup_config.preferred_lanes != 0u) {
              auto lanes = allowed.has_value() ?
                               static_cast<uint32_t>(*allowed) :
                               static_cast<uint32_t>(subgroup_config.preferred_lanes);
              if (!luisa::dxil::WaveSize::is_valid_lane_count(lanes)) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_OUT_OF_RANGE,
                              luisa::format("the kernel requires wave size {}, but a DXIL wave "
                                            "size must be a power of two in [4, 128]",
                                            lanes));
              }
              if (!target.enable_wave_ops) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_UNSUPPORTED_BY_TARGET,
                              luisa::format("the kernel requires wave size {}, but the native "
                                            "XIR-to-DXIL target has enable_wave_ops == false",
                                            lanes));
              }
              if (lanes < target.wave_lane_count_min || lanes > target.wave_lane_count_max) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_UNSUPPORTED_BY_TARGET,
                              luisa::format("the kernel requires wave size {}, which is outside "
                                            "the device wave-size interval [{}, {}]",
                                            lanes, target.wave_lane_count_min,
                                            target.wave_lane_count_max));
              }
              if (!target.max_shader_model.at_least(6u, 6u) &&
                  !(target.wave_lane_count_min == lanes &&
                    target.wave_lane_count_max == lanes)) {
                  return fail(DxilXirKernelAbiStatus::WAVE_SIZE_UNSUPPORTED_BY_TARGET,
                              luisa::format("the kernel requires wave size {}, but the target "
                                            "is Shader Model cs_6_{} and its wave size is not "
                                            "fixed to {}; wave-size control requires SM 6.6+",
                                            lanes, target.max_shader_model.minor, lanes));
              }
          }
      }

    auto ast_arguments = ast_kernel.arguments();
    luisa::vector<const xir::Argument *> xir_arguments;
    for (auto *argument : xir_kernel->arguments()) {
        xir_arguments.emplace_back(argument);
    }
    if (ast_arguments.size() != xir_arguments.size()) {
        return fail(DxilXirKernelAbiStatus::ARGUMENT_COUNT_MISMATCH,
                    luisa::format("XIR kernel argument count ({}) differs from the AST "
                                  "kernel argument count ({})",
                                  xir_arguments.size(), ast_arguments.size()));
    }
    for (auto i = 0u; i < ast_arguments.size(); ++i) {
        auto ast_argument = ast_arguments[i];
        auto *xir_argument = xir_arguments[i];
        auto *ast_type = ast_argument.type();
        auto *xir_type = xir_argument == nullptr ? nullptr : xir_argument->type();
        if (ast_type == nullptr || xir_type == nullptr || ast_type != xir_type) {
            return fail(DxilXirKernelAbiStatus::ARGUMENT_TYPE_MISMATCH,
                        luisa::format("kernel argument {} type differs between AST ('{}') "
                                      "and XIR ('{}')",
                                      i,
                                      ast_type == nullptr ? "<null>" : ast_type->description(),
                                      xir_type == nullptr ? "<null>" : xir_type->description()),
                        i);
        }
        auto expected_kind = [&]() noexcept {
            if (ast_type->is_resource()) {
                return xir::DerivedArgumentTag::RESOURCE;
            }
            if (ast_argument.is_reference() || ast_type->is_custom()) {
                return xir::DerivedArgumentTag::REFERENCE;
            }
            return xir::DerivedArgumentTag::VALUE;
        }();
        if (xir_argument->derived_argument_tag() != expected_kind) {
            return fail(DxilXirKernelAbiStatus::ARGUMENT_KIND_MISMATCH,
                        luisa::format("kernel argument {} kind differs between AST "
                                      "(expected tag {}) and XIR (tag {})",
                                      i, static_cast<uint32_t>(expected_kind),
                                      static_cast<uint32_t>(
                                          xir_argument->derived_argument_tag())),
                        i);
        }
        if (xir_argument->derived_argument_tag() == xir::DerivedArgumentTag::REFERENCE) {
            // M3c: `IndirectDispatchBuffer` is the single opaque parameter a kernel
            // entry point may take. XIR has no resource argument tag for it (the AST
            // declares it as a `Variable::Tag::BUFFER` of a custom type, and
            // `create_argument` turns every custom type into a reference argument),
            // and the emitted DXIL binds it as an ordinary structured UAV, so the
            // reference tag carries no pointer semantics here.
            if (is_indirect_dispatch_buffer_type(ast_type)) { continue; }
            return fail(DxilXirKernelAbiStatus::KERNEL_REFERENCE_ARGUMENT_UNSUPPORTED,
                        luisa::format("kernel argument {} is a reference argument ('{}'); "
                                      "a kernel entry point can only take the opaque "
                                      "LC_IndirectDispatchBuffer by reference",
                                      i, ast_type == nullptr ? "<null>" :
                                                               ast_type->description()),
                        i);
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Operation-level classification
// ---------------------------------------------------------------------------
DxilDialectClassification classify_alloca_op(xir::AllocaOp op) noexcept {
    switch (op) {
        case xir::AllocaOp::LOCAL: return supported();
        case xir::AllocaOp::SHARED:
            // A thread-group allocation becomes a zero-initialized address-space-3
            // global; the per-workgroup byte budget is checked during emission.
            return supported();
    }
    return unknown();
}

DxilDialectClassification classify_arithmetic_op(xir::ArithmeticOp op) noexcept {
    switch (op) {
        case xir::ArithmeticOp::UNARY_MINUS:
        case xir::ArithmeticOp::UNARY_BIT_NOT:
        case xir::ArithmeticOp::BINARY_ADD:
        case xir::ArithmeticOp::BINARY_SUB:
        case xir::ArithmeticOp::BINARY_MUL:
        case xir::ArithmeticOp::BINARY_DIV:
        case xir::ArithmeticOp::BINARY_MOD:
        case xir::ArithmeticOp::BINARY_BIT_AND:
        case xir::ArithmeticOp::BINARY_BIT_OR:
        case xir::ArithmeticOp::BINARY_BIT_XOR:
        case xir::ArithmeticOp::BINARY_SHIFT_LEFT:
        case xir::ArithmeticOp::BINARY_SHIFT_RIGHT:
        case xir::ArithmeticOp::BINARY_ROTATE_LEFT:
        case xir::ArithmeticOp::BINARY_ROTATE_RIGHT:
        case xir::ArithmeticOp::BINARY_LESS:
        case xir::ArithmeticOp::BINARY_GREATER:
        case xir::ArithmeticOp::BINARY_LESS_EQUAL:
        case xir::ArithmeticOp::BINARY_GREATER_EQUAL:
        case xir::ArithmeticOp::BINARY_EQUAL:
        case xir::ArithmeticOp::BINARY_NOT_EQUAL:
        case xir::ArithmeticOp::ALL:
        case xir::ArithmeticOp::ANY:
        case xir::ArithmeticOp::SELECT:
        case xir::ArithmeticOp::CLAMP:
        case xir::ArithmeticOp::SATURATE:
        case xir::ArithmeticOp::LERP:
        case xir::ArithmeticOp::SMOOTHSTEP:
        case xir::ArithmeticOp::STEP:
        case xir::ArithmeticOp::ABS:
        case xir::ArithmeticOp::MIN:
        case xir::ArithmeticOp::MAX:
        case xir::ArithmeticOp::CLZ:
        case xir::ArithmeticOp::CTZ:
        case xir::ArithmeticOp::POPCOUNT:
        case xir::ArithmeticOp::REVERSE:
        case xir::ArithmeticOp::ISINF:
        case xir::ArithmeticOp::ISNAN:
        case xir::ArithmeticOp::ACOS:
        case xir::ArithmeticOp::ACOSH:
        case xir::ArithmeticOp::ASIN:
        case xir::ArithmeticOp::ASINH:
        case xir::ArithmeticOp::ATAN:
        case xir::ArithmeticOp::ATAN2:
        case xir::ArithmeticOp::ATANH:
        case xir::ArithmeticOp::COS:
        case xir::ArithmeticOp::COSH:
        case xir::ArithmeticOp::SIN:
        case xir::ArithmeticOp::SINH:
        case xir::ArithmeticOp::TAN:
        case xir::ArithmeticOp::TANH:
        case xir::ArithmeticOp::EXP:
        case xir::ArithmeticOp::EXP2:
        case xir::ArithmeticOp::EXP10:
        case xir::ArithmeticOp::LOG:
        case xir::ArithmeticOp::LOG2:
        case xir::ArithmeticOp::LOG10:
        case xir::ArithmeticOp::POW:
        case xir::ArithmeticOp::POW_INT:
        case xir::ArithmeticOp::SQRT:
        case xir::ArithmeticOp::RSQRT:
        case xir::ArithmeticOp::CEIL:
        case xir::ArithmeticOp::FLOOR:
        case xir::ArithmeticOp::FRACT:
        case xir::ArithmeticOp::TRUNC:
        case xir::ArithmeticOp::ROUND:
        case xir::ArithmeticOp::RINT:
        case xir::ArithmeticOp::FMA:
        case xir::ArithmeticOp::COPYSIGN:
        case xir::ArithmeticOp::CROSS:
        case xir::ArithmeticOp::DOT:
        case xir::ArithmeticOp::LENGTH:
        case xir::ArithmeticOp::LENGTH_SQUARED:
        case xir::ArithmeticOp::NORMALIZE:
        case xir::ArithmeticOp::FACEFORWARD:
        case xir::ArithmeticOp::REFLECT:
        case xir::ArithmeticOp::REDUCE_SUM:
        case xir::ArithmeticOp::REDUCE_PRODUCT:
        case xir::ArithmeticOp::REDUCE_MIN:
        case xir::ArithmeticOp::REDUCE_MAX:
        case xir::ArithmeticOp::OUTER_PRODUCT:
        case xir::ArithmeticOp::ERF:
        case xir::ArithmeticOp::ERFC:
        case xir::ArithmeticOp::EXPM1:
        case xir::ArithmeticOp::LDEXP:
        case xir::ArithmeticOp::MATRIX_COMP_NEG:
        case xir::ArithmeticOp::MATRIX_COMP_ADD:
        case xir::ArithmeticOp::MATRIX_COMP_SUB:
        case xir::ArithmeticOp::MATRIX_COMP_MUL:
        case xir::ArithmeticOp::MATRIX_COMP_DIV:
        case xir::ArithmeticOp::MATRIX_LINALG_MUL:
        case xir::ArithmeticOp::MATRIX_DETERMINANT:
        case xir::ArithmeticOp::MATRIX_TRANSPOSE:
        case xir::ArithmeticOp::MATRIX_INVERSE:
        case xir::ArithmeticOp::DOT2ADD:
        case xir::ArithmeticOp::DOT4X8:
        case xir::ArithmeticOp::DOT4X8_U:
        case xir::ArithmeticOp::DOT4X8_SU:
        case xir::ArithmeticOp::AGGREGATE:
        case xir::ArithmeticOp::SHUFFLE:
        case xir::ArithmeticOp::INSERT:
        case xir::ArithmeticOp::EXTRACT: return supported();
        // Cyclic trig (sin/cos of an angle in turns). DXIL has no 2pi unary form,
        // so every target lowers the portable `sin/cos(2*pi*x)` sequence: the op
        // is supported, only the emitted instruction count differs. The exact
        // operand/result shapes are checked per instruction in the element
        // validator.
          case xir::ArithmeticOp::SIN_2PI:
          case xir::ArithmeticOp::COS_2PI:
          case xir::ArithmeticOp::SINCOS_2PI: return supported();
          // EXPECT is a pure copy of operand(0); expected is only a hint.
          case xir::ArithmeticOp::EXPECT: return supported();
    }
    return unknown();
}

DxilDialectClassification classify_atomic_op(xir::AtomicOp op) noexcept {
    switch (op) {
        // M3b: every XIR atomic operation has a DXIL lowering. Integer and
        // 64-bit forms use `dx.op.atomicBinOp`/`dx.op.atomicCompareExchange`,
        // floating-point forms use an integer proxy (bitcast exchange) or a
        // compare-exchange loop, and sub-word forms update one word of the
        // surrounding 32-bit storage with a masked CAS loop. The *type*, resource
        // and shader-model requirements are per-instruction checks in the element
        // validator, not part of this op table.
        case xir::AtomicOp::EXCHANGE:
        case xir::AtomicOp::COMPARE_EXCHANGE:
        case xir::AtomicOp::FETCH_ADD:
        case xir::AtomicOp::FETCH_SUB:
        case xir::AtomicOp::FETCH_AND:
        case xir::AtomicOp::FETCH_OR:
        case xir::AtomicOp::FETCH_XOR:
        case xir::AtomicOp::FETCH_MIN:
        case xir::AtomicOp::FETCH_MAX: return supported();
    }
    return unknown();
}

DxilDialectClassification classify_cast_op(xir::CastOp op) noexcept {
    switch (op) {
        case xir::CastOp::STATIC_CAST:
        case xir::CastOp::BITWISE_CAST: return supported();
    }
    return unknown();
}

DxilDialectClassification classify_resource_query_op(xir::ResourceQueryOp op) noexcept {
    switch (op) {
        case xir::ResourceQueryOp::BUFFER_SIZE:
        case xir::ResourceQueryOp::BYTE_BUFFER_SIZE:
            // Answered by the host-injected `_Global` trailer word (plan 00 §3.3).
            return supported();
        // M4c: the instance count is answered from the host-injected `_Global`
        // validation word, exactly like `BUFFER_SIZE`.
        case xir::ResourceQueryOp::ACCEL_SIZE: return supported();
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
        // Bindless queries, reads and sampling (M3a). Whether the *target* can
        // serve them is a separate check (`enable_bindless`), and whether the slot
        // table layout can represent the access is decided per instruction.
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
            return supported();
        case xir::ResourceQueryOp::BUFFER_DEVICE_ADDRESS:
        case xir::ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS:
            return unsupported(k_reason_m3_texture);
        case xir::ResourceQueryOp::LOCAL_DEVICE_ADDRESS:
            return unsupported("host-JIT local addresses are not available in DXIL");
        // M4c: the hardware acceleration-structure surface. The three instance
        // accessors and `ACCEL_SIZE` read the 64-byte `_MeshInst` stream;
        // `TRACE_CLOSEST`/`TRACE_ANY` lower to a self-contained DXR 1.1 inline
        // ray query and `QUERY_ALL`/`QUERY_ANY` to a stateful one. Whether the
        // *target* can serve them is a separate per-instruction check
        // (`use_fallback_rtx`, `enable_ray_query`, SM 6.5+).
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM:
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK:
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY:
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY:
            return supported();
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX:
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_SRT:
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR:
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
            return unsupported(
            "motion-blur ray tracing has no DXIL contract: a DXR 1.1 inline "
            "ray query traces one `RayDesc` with a single time value, so a "
            "per-keyframe instance transform is not representable");
    }
    return unknown();
}

DxilDialectClassification classify_resource_read_op(xir::ResourceReadOp op) noexcept {
    switch (op) {
        case xir::ResourceReadOp::BUFFER_READ:
        case xir::ResourceReadOp::BYTE_BUFFER_READ:
        // A volatile read is the same raw-buffer access with the resource marked
        // globally coherent and aliasing enabled (plans 03 §3, 04 §5.1).
        case xir::ResourceReadOp::BUFFER_VOLATILE_READ:
        case xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ: return supported();
        case xir::ResourceReadOp::TEXTURE2D_READ:
        case xir::ResourceReadOp::TEXTURE3D_READ:
        case xir::ResourceReadOp::BINDLESS_BUFFER_READ:
        case xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ:
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ:
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL:
            return supported();
        case xir::ResourceReadOp::DEVICE_ADDRESS_READ:
            return unsupported(k_reason_m3_texture);
        case xir::ResourceReadOp::COOPERATIVE_MUL_ADD:
        case xir::ResourceReadOp::COOPERATIVE_MUL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOAD:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SPLAT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_CAST:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD:
            return supported();
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_DOT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ABS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SIGN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_FLOOR:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_CEIL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_FRACT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_TRUNC:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ROUND:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_RINT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SQRT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_RSQRT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EXP2:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EXP10:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOG2:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOG10:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SATURATE:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ISINF:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ISNAN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SIN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_COS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_TAN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ASIN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ACOS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SINH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_COSH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ASINH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ACOSH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ATANH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_MIX:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LERP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_POW:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_STEP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SMOOTHSTEP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ADD:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SUB:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_MUL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_DIV:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LESS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LESS_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_GREATER:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_NOT_EQUAL:
            return unsupported(k_reason_m4_coopvec);
    }
    return unknown();
}

DxilDialectClassification classify_resource_write_op(xir::ResourceWriteOp op) noexcept {
    switch (op) {
        case xir::ResourceWriteOp::BUFFER_WRITE:
        case xir::ResourceWriteOp::BYTE_BUFFER_WRITE:
        case xir::ResourceWriteOp::BUFFER_VOLATILE_WRITE:
        case xir::ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE: return supported();
        case xir::ResourceWriteOp::TEXTURE2D_WRITE:
        case xir::ResourceWriteOp::TEXTURE3D_WRITE: return supported();
        case xir::ResourceWriteOp::BINDLESS_BUFFER_WRITE:
        case xir::ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
            return unsupported(k_reason_bindless_write);
        case xir::ResourceWriteOp::DEVICE_ADDRESS_WRITE:
            return unsupported(k_reason_m3_texture);
        // M3c: GPU-authored indirect dispatch records. DirectX consumes the very
        // same `uint` source ABI through `ExecuteIndirect`, so a write is an
        // ordinary structured-buffer store plus the group-count arithmetic; the
        // operand/resource shape is validated per instruction.
        case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL:
        case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT: return supported();
        // M4c: the four `_MeshInst` record mutations. Each is an exact
        // read-modify-write of the 64-byte instance record (stride 64), matching
        // `_SetAccelTransform`/`_SetAccelVis`/`_SetAccelOpaque`/`_SetUserId`.
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID:
            return supported();
        // Motion blur has no per-keyframe instance record on DXR 1.1.
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX:
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT:
            return unsupported(
                "motion-blur instance transforms have no DXIL contract: a DXR "
                "1.1 inline ray query traces one `RayDesc` with a single time "
                "value, so a per-keyframe instance record is not representable");
        case xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE:
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE:
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_STORE:
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE:
            return supported();
        case xir::ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE:
            return unsupported(k_reason_m4_coopvec);
    }
    return unknown();
}

namespace {

// ---------------------------------------------------------------------------
// DXIL stage legality of the wave/quad thread-group surface
// ---------------------------------------------------------------------------
// The vendored DXIL opcode table (`OP::GetMinShaderModelAndMask` in
// `DxilOperations.cpp`) fixes the supported shader stages of every wave op:
//
//  * `dx.op.wave*` (`WaveGetLaneIndex`, `WaveGetLaneCount`, `WaveIsFirstLane`,
//    `WaveActive*`, `WavePrefix*`, `WaveReadLane*`, `WaveActiveBallot`) and the
//    SM 6.5 `WaveMatch` / `WaveMultiPrefix*` intrinsics carry the full stage
//    mask (VS/PS/CS), so they are legal in vertex, pixel and compute stages.
//  * `dx.op.quadReadLaneAt` / `dx.op.quadOp` and the SM 6.7 `dx.op.quadVote`
//    carry a `Library | Compute | Amplification | Mesh | Pixel | Node` mask:
//    they are legal in pixel (and compute) stages, NOT in a vertex shader.
//  * `dx.op.getGroupWaveIndex` / `dx.op.getGroupWaveCount` (SM 6.10) and
//    `dx.op.flattenedThreadIdInGroup` are `Compute | Mesh | Amplification |
//    Node` only: there is no concept of a thread group / `numthreads` in a
//    vertex or pixel shader, so `SUBGROUP_ID`/`SUBGROUP_COUNT` and the
//    workgroup barrier (`SYNCHRONIZE_BLOCK`) are compute-only.
[[nodiscard]] constexpr bool is_quad_only_thread_group_op(xir::ThreadGroupOp op) noexcept {
    switch (op) {
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT:
        case xir::ThreadGroupOp::QUAD_SWAP_X:
        case xir::ThreadGroupOp::QUAD_SWAP_Y:
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL:
        case xir::ThreadGroupOp::QUAD_ALL:
        case xir::ThreadGroupOp::QUAD_ANY: return true;
        default: return false;
    }
}

} // namespace

DxilDialectClassification classify_thread_group_op(xir::ThreadGroupOp op) noexcept {
    switch (op) {
        // Shader execution reordering has no compute-shader DXIL contract:
        // `dx.op.maybeReorderThread` is only legal in library/ray-generation
        // stages (the DXIL validator forbids it in `cs_6_*`), so the compute
        // profile lowers it as a documented semantic no-op - exactly like
        // HLSL, SPIR-V, Metal, CUDA and the fallback backend.
        case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER:
            return semantic_no_op(
                "shader execution reordering has no compute-shader DXIL contract "
                "(`dx.op.maybeReorderThread` is a library/ray-generation-only "
                "operation), so the hint is lowered as a semantic no-op");
        // Quad derivatives read a neighbour lane's value in the same quad, which
        // is exactly `dx.op.quadOp` (`ReadAcrossX`/`ReadAcrossY`) followed by a
        // subtraction - legal in compute shaders on every SM 6.0+ target.
        case xir::ThreadGroupOp::RASTER_QUAD_DDX:
        case xir::ThreadGroupOp::RASTER_QUAD_DDY: return supported();
        case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH:
        case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL:
        case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH_LESS_EQUAL:
            return unsupported(k_reason_raster);
        // M3b: the complete wave/subgroup surface. Each operation is emitted as a
        // `dx.op.wave*` intrinsic (scalarized per lane for vectors, per column for
        // matrices); the `enable_wave_ops` requirement is a target check in the
        // instruction validator.
        case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
        case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
        case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
        case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
        case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
        case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL:
        case xir::ThreadGroupOp::WARP_ACTIVE_ANY:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK:
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS:
        case xir::ThreadGroupOp::WARP_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT:
          case xir::ThreadGroupOp::WARP_READ_LANE:
          case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
          case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: return supported();
          // Tier 1 subgroup/warp operations. `SYNCHRONIZE_SUBGROUP` is supported
          // but lowered as a documented no-op wave-reconvergence marker because
          // DXIL `BarrierMode` has no wave-only barrier (see wave.cpp).
          case xir::ThreadGroupOp::WARP_BROADCAST:
          case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
          case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
          case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN:
          case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
          case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
          case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
          case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
          case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB:
          case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT:
          case xir::ThreadGroupOp::WARP_INVERSE_BALLOT:
          case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP:
          // Tier 2 subgroup/warp operations: multi-component collectives,
          // partitioned match/multi-prefix, clustered reductions, quad lane
          // operations and rotate. The SM 6.5/6.7 requirements are selected by
          // `select_required_shader_model` (with software fallbacks where noted).
          case xir::ThreadGroupOp::WARP_MATCH_ANY:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS:
          case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
          case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
          case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
          case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
          case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
          case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
          case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
          case xir::ThreadGroupOp::QUAD_READ_LANE_AT:
          case xir::ThreadGroupOp::QUAD_SWAP_X:
          case xir::ThreadGroupOp::QUAD_SWAP_Y:
          case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL:
          case xir::ThreadGroupOp::QUAD_ALL:
          case xir::ThreadGroupOp::QUAD_ANY:
          case xir::ThreadGroupOp::WARP_ROTATE: return supported();
        // Split barriers are a SPIR-V extension; DXIL has no arrive/wait pair.
        case xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
        case xir::ThreadGroupOp::SPLIT_BARRIER_WAIT:
            return unsupported(
                "split workgroup barriers (SPV_EXT_split_barrier) have no DXIL "
                "contract; use SYNCHRONIZE_BLOCK");
        case xir::ThreadGroupOp::GRAPH_SET_CONDITIONAL:
        case xir::ThreadGroupOp::GRAPH_LAUNCH:
        case xir::ThreadGroupOp::GET_CURRENT_GRAPH_EXEC:
        case xir::ThreadGroupOp::GRAPH_NODE_SET_PARAM:
        case xir::ThreadGroupOp::GRAPH_NODE_SET_GRID_DIM:
        case xir::ThreadGroupOp::GRAPH_NODE_SET_ENABLED:
        case xir::ThreadGroupOp::GRID_DEPENDENCY_SYNCHRONIZE:
        case xir::ThreadGroupOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION:
            return unsupported("device-side graph control has no DXIL contract");
        // CUDA-only thread-group hardware hints: no DXIL contract.
        case xir::ThreadGroupOp::PREFETCH_L2:
            return unsupported("thread-group operation 'prefetch_l2' is CUDA-only and has no DXIL contract");
        case xir::ThreadGroupOp::SET_MAX_NREG:
            return unsupported("thread-group operation 'set_max_nreg' is CUDA-only and has no DXIL contract");
    }
    return unknown();
}

DxilDialectClassification classify_ray_query_object_read_op(xir::RayQueryObjectReadOp op) noexcept {
    switch (op) {
        // M4c: every read is a `dx.op.rayQuery_*` getter on the live query
        // handle; the per-instruction contract (a live, dominating initializer
        // and a representable result type) is `_validate_ray_query_object_read`.
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE:
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED:
        return supported();
    }
    return unknown();
}

DxilDialectClassification classify_ray_query_object_write_op(xir::RayQueryObjectWriteOp op) noexcept {
    switch (op) {
        // M4c: `Proceed`/`CommitNonOpaqueTriangleHit`/
        // `CommitProceduralPrimitiveHit` (with the rejecting range test)/`Abort`
        // on the live query handle.
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_TRIANGLE:
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL:
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_TERMINATE:
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED:
            return supported();
    }
    return unknown();
}

DxilDialectClassification classify_autodiff_intrinsic_op(xir::AutodiffIntrinsicOp op) noexcept {
    switch (op) {
        case xir::AutodiffIntrinsicOp::AUTODIFF_REQUIRES_GRADIENT:
        case xir::AutodiffIntrinsicOp::AUTODIFF_GRADIENT:
        case xir::AutodiffIntrinsicOp::AUTODIFF_GRADIENT_MARKER:
        case xir::AutodiffIntrinsicOp::AUTODIFF_ACCUMULATE_GRADIENT:
        case xir::AutodiffIntrinsicOp::AUTODIFF_BACKWARD:
        case xir::AutodiffIntrinsicOp::AUTODIFF_DETACH:
        case xir::AutodiffIntrinsicOp::AUTODIFF_PROPAGATE_GRADIENT:
        case xir::AutodiffIntrinsicOp::AUTODIFF_OUTPUT_GRADIENT:
            return unsupported(k_reason_autodiff);
    }
    return unknown();
}

DxilDialectClassification classify_special_register_tag(xir::DerivedSpecialRegisterTag tag) noexcept {
    switch (tag) {
        case xir::DerivedSpecialRegisterTag::THREAD_ID:
        case xir::DerivedSpecialRegisterTag::BLOCK_ID:
        case xir::DerivedSpecialRegisterTag::DISPATCH_ID:
        case xir::DerivedSpecialRegisterTag::KERNEL_ID:
        case xir::DerivedSpecialRegisterTag::BLOCK_SIZE:
        case xir::DerivedSpecialRegisterTag::DISPATCH_SIZE: return supported();
          case xir::DerivedSpecialRegisterTag::WARP_LANE_ID:
          case xir::DerivedSpecialRegisterTag::WARP_SIZE:
              // M3b: `dx.op.waveGetLaneIndex` / `dx.op.waveGetLaneCount`. The
              // `enable_wave_ops` requirement is a target check in the special
              // register validator.
              return supported();
          case xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT:
          case xir::DerivedSpecialRegisterTag::SUBGROUP_ID:
              // SM 6.10 `dx.op.getGroupWaveCount`/`getGroupWaveIndex` when the
              // required shader model is 6.10+, otherwise the exact portable
              // `(block_threads + lane_count - 1) / lane_count` and
              // `flattened_thread_id / lane_count` arithmetic.
              return supported();
          case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ:
          case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GE:
          case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GT:
          case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LE:
          case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT:
              // The exact 128-bit lane masks are derived from
              // `WaveGetLaneIndex()`/`WaveGetLaneCount()` with the unused lanes
              // (`>= lane_count`) cleared to zero.
              return supported();
        case xir::DerivedSpecialRegisterTag::RASTER_OBJECT_ID:
        case xir::DerivedSpecialRegisterTag::RASTER_BARYCENTRICS:
        case xir::DerivedSpecialRegisterTag::RASTER_FRONT_FACING:
        case xir::DerivedSpecialRegisterTag::RASTER_BASE_INSTANCE:
            return unsupported(k_reason_raster);
    }
    return unknown();
}

DxilDialectClassification classify_instruction_tag(xir::DerivedInstructionTag tag) noexcept {
    switch (tag) {
        case xir::DerivedInstructionTag::ALLOCA:
        case xir::DerivedInstructionTag::LOAD:
        case xir::DerivedInstructionTag::STORE:
        case xir::DerivedInstructionTag::ARITHMETIC:
        case xir::DerivedInstructionTag::CAST:
        case xir::DerivedInstructionTag::RESOURCE_READ:
        case xir::DerivedInstructionTag::RESOURCE_WRITE:
        case xir::DerivedInstructionTag::BRANCH:
        case xir::DerivedInstructionTag::CONDITIONAL_BRANCH:
        // The raw multi-way branch (`destructure_cfg` turns a structured switch
        // into exactly this instruction) and the native PHI nodes are the M2a
        // raw-CFG form; their shape is validated instruction by instruction.
        case xir::DerivedInstructionTag::INDEXED_BRANCH:
        case xir::DerivedInstructionTag::RETURN:
        case xir::DerivedInstructionTag::UNREACHABLE:
        case xir::DerivedInstructionTag::PHI:
        // A call to a *defined*, non-recursive, reachable callable with a legal
        // parameter ABI is supported since M2a. The validator rejects recursion,
        // bodyless declarations, and resource/shared/opaque parameters that must
        // be specialized into the call site instead.
        case xir::DerivedInstructionTag::CALL: return supported();
        case xir::DerivedInstructionTag::ASSUME:
            return semantic_no_op(
                "assumptions are optimization-only hints whose false condition "
                "already has undefined behavior, so ignoring them preserves every "
                "defined shader result");
case xir::DerivedInstructionTag::ASSERT:
              // M4a: a debug assertion is a printer record plus an abort of the
              // invocation; the per-instruction contract (a scalar `bool` condition) is
              // `_validate_assert`, and the release lowering policy stays the
              // documented no-op handled by `_release_assertions_are_no_op`.
              return supported();
        case xir::DerivedInstructionTag::IF:
        case xir::DerivedInstructionTag::SWITCH:
        case xir::DerivedInstructionTag::LOOP:
        case xir::DerivedInstructionTag::SIMPLE_LOOP:
        case xir::DerivedInstructionTag::BREAK:
        case xir::DerivedInstructionTag::CONTINUE:
            return unsupported(k_reason_structured_control_flow);
        case xir::DerivedInstructionTag::GEP: return supported();
        case xir::DerivedInstructionTag::ATOMIC:
            // M3b: the element/resource/type/shader-model contract is validated
            // per instruction (`_validate_atomic`).
            return supported();
        case xir::DerivedInstructionTag::THREAD_GROUP:
            // M3b: wave operations, `SYNCHRONIZE_BLOCK`, the quad derivatives and
            // the semantic-no-op shader-execution-reorder hint; the per-op table is
            // `classify_thread_group_op`.
            return supported();
        case xir::DerivedInstructionTag::RESOURCE_QUERY:
            // The instruction is supported; `classify_resource_query_op` decides
            // which queries the native profile answers (the direct
            // buffer/byte-buffer sizes read the host-injected trailer word).
            return supported();
        // M4c: the stateful inline-ray-query state machine is supported; the
        // structured loop and its dispatch must already have been lowered to
        // ordinary control flow, and a ray-query *pipeline* has no
        // compute-shader DXIL contract at all.
        case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
            return supported();
        case xir::DerivedInstructionTag::RAY_QUERY_LOOP:
        case xir::DerivedInstructionTag::RAY_QUERY_DISPATCH:
        case xir::DerivedInstructionTag::RAY_QUERY_PIPELINE:
            return unsupported(k_reason_ray_query);
        case xir::DerivedInstructionTag::AUTODIFF_SCOPE:
        case xir::DerivedInstructionTag::AUTODIFF_INTRINSIC:
            return unsupported(k_reason_autodiff);
case xir::DerivedInstructionTag::PRINT:
              // M4a: a print site writes one record into the `_printBuffer` payload
              // allocated from the `_printCounter` UAV; the per-instruction contract
              // (representable operands, a record that fits the payload) is
              // `_validate_print`.
              return supported();
        case xir::DerivedInstructionTag::CLOCK:
            // M3b: `dx.op.cycleCounterLegacy` widened to the 64-bit Luisa `uint64`
            // clock of `CallOp::CLOCK`.
            return supported();
        case xir::DerivedInstructionTag::DEBUG_BREAK:
            return unsupported("the native DXIL path has no debug-break instruction "
                               "contract");
        case xir::DerivedInstructionTag::OUTLINE:
            return unsupported("outline regions must be inlined before the native "
                               "DXIL handoff");
        case xir::DerivedInstructionTag::RASTER_DISCARD:
            return unsupported(k_reason_raster);
        case xir::DerivedInstructionTag::AWAIT:
        case xir::DerivedInstructionTag::ASYNC:
        case xir::DerivedInstructionTag::SPAWN:
        case xir::DerivedInstructionTag::JOIN:
        case xir::DerivedInstructionTag::CORO_SUSPEND:
        case xir::DerivedInstructionTag::CORO_RESUME:
        case xir::DerivedInstructionTag::CORO_TERMINATE:
            return unsupported("coroutine state-machine lowering is not implemented "
                               "for the native DXIL target");
    }
    return unknown();
}

// ---------------------------------------------------------------------------
// Dialect validation walker
// ---------------------------------------------------------------------------
namespace {

class DialectValidator {

private:
    const DxilTarget &_target;
    bool _release_assertions_are_no_op;
    const raster::StageInfo *_raster;
    DxilDialectValidationResult _result;
    // Set while the walker is inside an outlined callable definition, so the
    // pointer/call rules can distinguish the kernel entry point from a callable
    // that legitimately owns reference parameters.
    bool _inside_outlined_callable{false};
    luisa::unordered_set<const xir::Function *> _reachable_callables;

private:
    void _error(const xir::Function *function,
                const xir::BasicBlock *block,
                const xir::Instruction *instruction,
                luisa::string message) noexcept {
        _result.diagnostics.emplace_back(DxilDialectDiagnostic{
            .function = function,
            .block = block,
            .instruction = instruction,
            .message = std::move(message)});
    }

    [[nodiscard]] bool _require_type(const xir::Function *function,
                                     const xir::BasicBlock *block,
                                     const xir::Instruction *instruction,
                                     const Type *type,
                                     luisa::string_view what) noexcept {
        if (is_dxil_value_type(type)) { return true; }
        _error(function, block, instruction,
               luisa::format("native XIR-to-DXIL cannot represent {} of type '{}': {}",
                             what, type == nullptr ? "<null>" : type->description(),
                             dxil_type_rejection_reason(type)));
        return false;
    }

    template<typename Enum>
    [[nodiscard]] bool _require_classified(const xir::Function *function,
                                           const xir::BasicBlock *block,
                                           const xir::Instruction *instruction,
                                           luisa::string_view family,
                                           Enum op,
                                           Classification info) noexcept {
        if (info.accepted()) { return true; }
        _error(function, block, instruction,
               rejection_message(family, op, info));
        return false;
    }

    [[nodiscard]] static const Type *buffer_element_type(const Type *type) noexcept {
        if (type == nullptr || !type->is_buffer()) { return nullptr; }
        return type->element();
    }

    void _validate_pointer_operand(const xir::Function *function,
                                   const xir::BasicBlock *block,
                                   const xir::Instruction *instruction,
                                   const xir::Value *pointer,
                                   luisa::string_view what) noexcept {
        if (pointer == nullptr) {
            _error(function, block, instruction,
                   luisa::format("{} has no pointer operand", what));
            return;
        }
        auto *root = root_lvalue(pointer);
        if (root != nullptr && root->isa<xir::AllocaInst>()) {
            auto *alloca = static_cast<const xir::AllocaInst *>(root);
            auto info = classify_alloca_op(alloca->op());
            (void)_require_classified(function, block, instruction, "alloca op",
                                      alloca->op(), info);
            return;
        }
        // A reference parameter of an outlined callable is a typed pointer into
        // the *caller's* thread-local storage: legal only inside the callable
        // that owns the parameter, never in the kernel entry point.
        if (root != nullptr && root->isa<xir::ReferenceArgument>()) {
            if (!_inside_outlined_callable) {
                _error(function, block, instruction,
                       luisa::format("{} accesses reference parameter '{}' from the "
                                     "kernel entry point; a kernel cannot take "
                                     "reference arguments",
                                     what,
                                     root->type() == nullptr ?
                                         "<null>" :
                                         root->type()->description()));
                return;
            }
            if (static_cast<const xir::ReferenceArgument *>(root)->parent_function() !=
                function) {
                _error(function, block, instruction,
                       luisa::format("{} accesses a reference parameter that belongs "
                                     "to another function",
                                     what));
                return;
            }
            (void)_require_type(function, block, instruction, root->type(),
                                "the reference parameter pointee");
            return;
        }
        _error(function, block, instruction,
               luisa::format("{} accesses a pointer that is not rooted in a LOCAL "
                             "alloca or in an incoming reference parameter",
                             what));
    }

    void _validate_resource_operand(const xir::Function *function,
                                    const xir::BasicBlock *block,
                                    const xir::Instruction *instruction,
                                    const xir::Instruction *resource_inst,
                                    luisa::string_view what) noexcept {
        if (resource_inst->operand_count() == 0u) {
            _error(function, block, instruction,
                   luisa::format("{} has no resource operand", what));
            return;
        }
        auto *resource = resource_inst->operand(0u);
        auto *type = resource == nullptr ? nullptr : resource->type();
        if (type == nullptr || !type->is_buffer()) {
            _error(function, block, instruction,
                   luisa::format("{} reads or writes resource '{}', which is not a "
                                 "buffer; the M1 slice binds kernel buffer arguments "
                                 "only",
                                 what, type == nullptr ? "<null>" : type->description()));
            return;
        }
        auto *element = buffer_element_type(type);
        if (element != nullptr) {
            (void)_require_type(function, block, instruction, element,
                                "the buffer element type");
            // A boolean is stored as one byte. Inside a structured element the
            // containing 32-bit word must stay inside that element, otherwise the
            // read/modify/write of one byte would cross an element boundary.
if ((dxil_contains_bool(element) || dxil_contains_byte_scalar(element)) &&
 element->size() != 1u && (element->size() % 4u) != 0u) {
 _error(function, block, instruction,
 luisa::format("the buffer element '{}' contains a one-byte scalar "
 "but its {} byte size is not a multiple of four; a "
 "sub-word write could not be confined to one element",
 element->description(), element->size()));
}
            }
        }

    // -----------------------------------------------------------------------
    // M3a resource surface: direct textures, samplers and bindless arrays.
    // -----------------------------------------------------------------------
    [[nodiscard]] static constexpr luisa::string_view resource_tag_name(Type::Tag tag) noexcept {
        switch (tag) {
            case Type::Tag::BUFFER: return "buffer";
            case Type::Tag::TEXTURE: return "texture";
            case Type::Tag::BINDLESS_ARRAY: return "bindless array";
            case Type::Tag::ACCEL: return "acceleration structure";
            default: return "resource";
        }
    }

    // Operand 0 of a resource instruction must be an argument of exactly the
    // resource family the operation belongs to (`03 §2`: one DX property per
    // argument, and its physical form is fixed by the family).
    [[nodiscard]] const Type *_require_resource_argument(
        const xir::Function *function,
        const xir::BasicBlock *block,
        const xir::Instruction *instruction,
        const xir::Instruction *resource_inst,
        luisa::string_view what,
        Type::Tag expected) noexcept {
        if (resource_inst->operand_count() == 0u) {
            _error(function, block, instruction,
                   luisa::format("{} has no resource operand", what));
            return nullptr;
        }
        auto *resource = resource_inst->operand(0u);
        auto *type = resource == nullptr ? nullptr : resource->type();
        if (type == nullptr || type->tag() != expected) {
            _error(function, block, instruction,
                   luisa::format("{} consumes resource '{}', which is not a {}; the "
                                 "native XIR-to-DXIL ABI binds one property per {} "
                                 "argument and an operation may only use its own family",
                                 what,
                                 type == nullptr ? "<null>" : type->description(),
                                 resource_tag_name(expected),
                                 resource_tag_name(expected)));
            return nullptr;
        }
        return type;
    }

    // A scalar integer index/offset/level operand. The emitter truncates or
    // extends it to the `i32` DXIL uses, so only the *shape* is checked here.
    void _validate_scalar_integer(const xir::Function *function,
                                  const xir::BasicBlock *block,
                                  const xir::Instruction *instruction,
                                  const xir::Value *value,
                                  luisa::string_view what) noexcept {
        auto *type = value == nullptr ? nullptr : value->type();
        if (type == nullptr || !type->is_scalar() ||
            !(type->is_int() || type->is_uint())) {
            _error(function, block, instruction,
                   luisa::format("{} must be a scalar integer, not '{}'",
                                 what,
                                 type == nullptr ? "<null>" : type->description()));
        }
    }

    // Coordinates are unsigned in XIR (`uint2`/`uint3`) and signed `i32` lanes in
    // DXIL; the bit pattern is preserved, the lane count must match the texture.
    void _validate_coordinate(const xir::Function *function,
                              const xir::BasicBlock *block,
                              const xir::Instruction *instruction,
                              const xir::Value *value,
                              uint32_t lanes,
                              luisa::string_view what) noexcept {
        auto *type = value == nullptr ? nullptr : value->type();
        if (type == nullptr || !type->is_vector() || type->dimension() != lanes ||
            type->element() == nullptr ||
            !(type->element()->is_uint32() || type->element()->is_int32())) {
            _error(function, block, instruction,
                   luisa::format("{} must be a {}-lane uint32 vector, not '{}'",
                                 what, lanes,
                                 type == nullptr ? "<null>" : type->description()));
        }
    }

    // `TEXTURE*_SIZE` / sample results and the exact element type of a texture.
    void _validate_texture_result(const xir::Function *function,
                                  const xir::BasicBlock *block,
                                  const xir::Instruction *instruction,
                                  const Type *texture_type,
                                  bool sampling) noexcept {
        auto *result = instruction->type();
        if (sampling) {
            // XIR always returns float4 from a sampling operation.
            if (result == nullptr || !result->is_vector() || result->dimension() != 4u ||
                result->element() == nullptr || !result->element()->is_float32()) {
                _error(function, block, instruction,
                       luisa::format("a texture sampling result must be float4, not '{}'",
                                     result == nullptr ? "<null>" : result->description()));
            }
            return;
        }
        auto *element = texture_type == nullptr ? nullptr : texture_type->element();
        if (result == nullptr || !result->is_vector() || result->dimension() != 4u ||
            result->element() != element) {
            _error(function, block, instruction,
                   luisa::format("a texture read of '{}' must return a four-lane vector "
                                 "of its element type, not '{}'",
                                 texture_type == nullptr ? "<null>" : texture_type->description(),
                                 result == nullptr ? "<null>" : result->description()));
        }
    }

    void _validate_texture_dimension(const xir::Function *function,
                                     const xir::BasicBlock *block,
                                     const xir::Instruction *instruction,
                                     const Type *texture_type,
                                     bool is_2d) noexcept {
        auto expected = is_2d ? 2u : 3u;
        if (texture_type != nullptr && texture_type->dimension() != expected) {
            _error(function, block, instruction,
                   luisa::format("a {}-D texture operation cannot consume '{}'",
                                 expected,
                                 texture_type->description()));
        }
    }

    // Bindless operations need a device that can bind unbounded descriptor
    // tables; on a target with `enable_bindless == false` they are rejected here
    // instead of producing a module the runtime cannot bind.
    void _validate_bindless_target(const xir::Function *function,
                                   const xir::BasicBlock *block,
                                   const xir::Instruction *instruction,
                                   luisa::string_view what) noexcept {
        if (_target.enable_bindless) { return; }
        _error(function, block, instruction,
               luisa::format("{} requires bindless descriptor heaps, but the native "
                             "XIR-to-DXIL target has enable_bindless == false",
                             what));
    }

    // The two configured-sampler selectors: `uint32`, and a *constant* selector
    // must stay inside the fixed 4x4 table (the emitter saturates a dynamic one).
    void _validate_sampler_selectors(const xir::Function *function,
                                     const xir::BasicBlock *block,
                                     const xir::Instruction *instruction,
                                     const xir::Value *filter,
                                     const xir::Value *address) noexcept {
        auto check = [&](const xir::Value *value, luisa::string_view what) noexcept {
            auto *type = value == nullptr ? nullptr : value->type();
            if (type == nullptr || !type->is_scalar() || !type->is_uint32()) {
                _error(function, block, instruction,
                       luisa::format("the sampler {} selector must be a uint32 scalar, "
                                     "not '{}'",
                                     what,
                                     type == nullptr ? "<null>" : type->description()));
                return;
            }
            auto constant = uint32_t{0u};
            if (is_constant_of_u32(value, constant) && constant >= 4u) {
                _error(function, block, instruction,
                       luisa::format("the sampler {} selector constant {} is outside "
                                     "the fixed 16-entry sampler table [0, 4)",
                                     what, constant));
            }
        };
        check(filter, "filter");
        check(address, "address");
    }

    void _validate_resource_read(const xir::Function *function,
                                 const xir::BasicBlock *block,
                                 const xir::ResourceReadInst *read) noexcept {
        auto op = read->op();
        if (!_require_classified(function, block, read, "resource read op", op,
                                 classify_resource_read_op(op))) {
            return;
        }
        auto what = xir::to_string(op);
        switch (op) {
            case xir::ResourceReadOp::BUFFER_READ:
            case xir::ResourceReadOp::BYTE_BUFFER_READ:
            case xir::ResourceReadOp::BUFFER_VOLATILE_READ:
            case xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ: {
                if (!_require_type(function, block, read, read->type(),
                                   "the read result")) {
                    return;
                }
                if (_require_resource_argument(function, block, read, read,
                                               what, Type::Tag::BUFFER) == nullptr) {
                    return;
                }
                if (read->operand_count() < 2u) {
                    _error(function, block, read,
                           luisa::format("buffer read '{}' needs a resource and an index",
                                         what));
                    return;
                }
                _validate_scalar_integer(function, block, read, read->operand(1u),
                                         "a buffer read index");
                return;
            }
            case xir::ResourceReadOp::TEXTURE2D_READ:
            case xir::ResourceReadOp::TEXTURE3D_READ: {
                auto is_2d = op == xir::ResourceReadOp::TEXTURE2D_READ;
                auto *texture_type = _require_resource_argument(
                    function, block, read, read, what, Type::Tag::TEXTURE);
                if (texture_type == nullptr) { return; }
                _validate_texture_dimension(function, block, read, texture_type, is_2d);
                if (!_require_type(function, block, read, read->type(),
                                   "the read result")) {
                    return;
                }
                _validate_texture_result(function, block, read, texture_type, false);
                if (read->operand_count() < 2u) {
                    _error(function, block, read,
                           luisa::format("texture read '{}' needs a texture and a "
                                         "coordinate",
                                         what));
                    return;
                }
                _validate_coordinate(function, block, read, read->operand(1u),
                                     is_2d ? 2u : 3u, "a texture read coordinate");
                return;
            }
            case xir::ResourceReadOp::BINDLESS_BUFFER_READ:
            case xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ: {
                _validate_bindless_target(function, block, read, what);
                if (_require_resource_argument(function, block, read, read,
                                               what, Type::Tag::BINDLESS_ARRAY) == nullptr) {
                    return;
                }
                if (!_require_type(function, block, read, read->type(),
                                   "the read result")) {
                    return;
                }
                if (read->operand_count() < 3u) {
                    _error(function, block, read,
                           luisa::format("bindless read '{}' needs a bindless array, a "
                                         "slot and an index/offset",
                                         what));
                    return;
                }
                _validate_scalar_integer(function, block, read, read->operand(1u),
                                         "a bindless slot index");
                _validate_scalar_integer(function, block, read, read->operand(2u),
                                         "a bindless element index/offset");
                return;
            }
            case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ:
            case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ:
            case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
            case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL: {
                _validate_bindless_target(function, block, read, what);
                auto is_2d = op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ ||
                             op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL;
                auto has_level = op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL ||
                                 op == xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL;
                if (_require_resource_argument(function, block, read, read,
                                               what, Type::Tag::BINDLESS_ARRAY) == nullptr) {
                    return;
                }
                auto *result = read->type();
                if (result == nullptr || !result->is_vector() || result->dimension() != 4u ||
                    result->element() == nullptr || !result->element()->is_float32()) {
                    _error(function, block, read,
                           luisa::format("a bindless texture read result must be float4, "
                                         "not '{}'",
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                if (read->operand_count() < (has_level ? 4u : 3u)) {
                    _error(function, block, read,
                           luisa::format("bindless texture read '{}' is missing an operand",
                                         what));
                    return;
                }
                _validate_scalar_integer(function, block, read, read->operand(1u),
                                         "a bindless slot index");
                _validate_coordinate(function, block, read, read->operand(2u),
                                     is_2d ? 2u : 3u, "a bindless texture coordinate");
                if (has_level) {
                    _validate_scalar_integer(function, block, read, read->operand(3u),
                                             "a bindless texture mip level");
                }
                return;
            }
            default: return;
        }
    }

    void _validate_resource_write(const xir::Function *function,
                                  const xir::BasicBlock *block,
                                  const xir::ResourceWriteInst *write) noexcept {
        auto op = write->op();
        if (!_require_classified(function, block, write, "resource write op", op,
                                 classify_resource_write_op(op))) {
            return;
        }
        auto what = xir::to_string(op);
        // M4c: the four `_MeshInst` instance-record mutations.
        switch (op) {
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID:
                _validate_accel_write(function, block, write, what);
                return;
            default: break;
        }
        switch (op) {
            case xir::ResourceWriteOp::BUFFER_WRITE:
            case xir::ResourceWriteOp::BYTE_BUFFER_WRITE:
            case xir::ResourceWriteOp::BUFFER_VOLATILE_WRITE:
            case xir::ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE: {
                if (write->operand_count() < 3u) {
                    _error(function, block, write,
                           luisa::format("resource write '{}' needs a resource, an index "
                                         "and a value but the instruction has {} operands",
                                         what, write->operand_count()));
                    return;
                }
                if (_require_resource_argument(function, block, write, write,
                                               what, Type::Tag::BUFFER) == nullptr) {
                    return;
                }
                _validate_scalar_integer(function, block, write, write->operand(1u),
                                         "a buffer write index");
                auto *value_type = write->operand(2u) == nullptr ?
                                       nullptr :
                                       write->operand(2u)->type();
                if (value_type != nullptr) {
                    (void)_require_type(function, block, write, value_type,
                                        "the written value");
                }
                // A one-byte `bool` buffer element is written with a per-byte
                // atomic compare-exchange loop, which never touches a neighbour
                // byte; nothing has to be rejected here.
                return;
            }
            case xir::ResourceWriteOp::TEXTURE2D_WRITE:
            case xir::ResourceWriteOp::TEXTURE3D_WRITE: {
                auto is_2d = op == xir::ResourceWriteOp::TEXTURE2D_WRITE;
                auto *texture_type = _require_resource_argument(
                    function, block, write, write, what, Type::Tag::TEXTURE);
                if (texture_type == nullptr) { return; }
                _validate_texture_dimension(function, block, write, texture_type, is_2d);
                if (write->operand_count() < 3u) {
                    _error(function, block, write,
                           luisa::format("texture write '{}' needs a texture, a "
                                         "coordinate and a value",
                                         what));
                    return;
                }
                _validate_coordinate(function, block, write, write->operand(1u),
                                     is_2d ? 2u : 3u, "a texture write coordinate");
                // `dx.op.textureStore` always carries exactly four values; a short
                // payload is a dialect error, never padded or smeared.
                auto *value_type = write->operand(2u) == nullptr ?
                                       nullptr :
                                       write->operand(2u)->type();
                auto *element = texture_type->element();
                if (value_type == nullptr || !value_type->is_vector() ||
                    value_type->dimension() != 4u || value_type->element() != element) {
                    _error(function, block, write,
                           luisa::format("a texture write of '{}' needs a four-lane value "
                                         "of its element type, not '{}'",
                                         texture_type->description(),
                                         value_type == nullptr ? "<null>" :
                                                                 value_type->description()));
                    return;
                }
                (void)_require_type(function, block, write, value_type,
                                    "the written value");
                return;
            }
            case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT:
            case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL: {
                auto is_record_write =
                    op == xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL;
                auto expected_operands = is_record_write ? 5u : 2u;
                if (write->operand_count() != expected_operands) {
                    _error(function, block, write,
                           luisa::format("indirect-dispatch write '{}' requires {} "
                                         "operands, got {}",
                                         what, expected_operands,
                                         write->operand_count()));
                    return;
                }
                if (write->type() != nullptr) {
                    _error(function, block, write,
                           luisa::format("indirect-dispatch write '{}' is a statement "
                                         "and must have no result type",
                                         what));
                    return;
                }
                auto *base = write->operand(0u);
                auto *base_type = base == nullptr ? nullptr : base->type();
                if (!is_indirect_dispatch_buffer_type(base_type)) {
                    _error(function, block, write,
                           luisa::format("the base operand of '{}' must be an "
                                         "LC_IndirectDispatchBuffer, not '{}'",
                                         what,
                                         base_type == nullptr ? "<null>" :
                                                                base_type->description()));
                    return;
                }
                // The dispatch-record buffer is specialized into the entry
                // point: XIR models the handle as a reference argument, and a
                // callable that took one is inlined by the normalizer, so the base
                // must be the entry point's own reference argument.
                auto *base_argument =
                    base->isa<xir::Argument>() ?
                        static_cast<const xir::Argument *>(base) :
                        nullptr;
                if (base_argument == nullptr || !base_argument->is_reference() ||
                    base_argument->parent_function() != function ||
                    (_raster ? function != _raster->entry :
                               function->derived_function_tag() != xir::DerivedFunctionTag::KERNEL)) {
                    _error(function, block, write,
                           luisa::format("'{}' requires the specialized "
                                         "LC_IndirectDispatchBuffer reference "
                                         "argument of the containing kernel; local "
                                         "values and callable parameters are not bound "
                                         "to the writable dispatch-record buffer",
                                         what));
                    return;
                }
    auto *uint_type = Type::of<uint32_t>();
    auto *uint3_type = Type::vector(uint_type, 3u);
                auto matches = [&](size_t index, const Type *expected) noexcept {
                    auto *operand = write->operand(index);
                    return operand != nullptr && operand->type() == expected;
                };
                auto types_valid = matches(1u, uint_type);
                if (is_record_write) {
                    types_valid = types_valid && matches(2u, uint3_type) &&
                                  matches(3u, uint3_type) && matches(4u, uint_type);
                }
                if (!types_valid) {
                    _error(function, block, write,
                           is_record_write ?
                               luisa::string{"native DXIL "
                                             "indirect_dispatch_set_kernel requires "
                                             "(LC_IndirectDispatchBuffer, uint, uint3, "
                                             "uint3, uint)"} :
                               luisa::string{"native DXIL "
                                             "indirect_dispatch_set_count requires "
                                             "(LC_IndirectDispatchBuffer, uint)"});
                    return;
                }
                // Every record word is a plain 32-bit store; the capacity clamp and
                // the out-of-range guard are emission details, not shape rules.
                return;
            }
            default: return;
        }
    }

    // -----------------------------------------------------------------------
    // M4c: hardware acceleration-structure and inline-ray-query contract
    // -----------------------------------------------------------------------

    // `Accel` is a resource family of its own: the runtime binds the TLAS SRV plus
    // the instance stream for a read-only argument, and only the instance-stream UAV
    // for a writable one, so an operation may only consume its own family.
    [[nodiscard]] const Type *_require_accel_argument(
        const xir::Function *function,
        const xir::BasicBlock *block,
        const xir::Instruction *instruction,
        const xir::Instruction *operand_owner,
        luisa::string_view what) noexcept {
        return _require_resource_argument(function, block, instruction,
                                          operand_owner, what, Type::Tag::ACCEL);
    }

    // The software fallback traversal has a different instance-buffer ABI, so even
    // the descriptor-only accel operations fail closed under it.
    [[nodiscard]] bool _require_hardware_accel(
        const xir::Function *function,
        const xir::BasicBlock *block,
        const xir::Instruction *instruction,
        luisa::string_view what) noexcept {
        if (_target.use_fallback_rtx) {
            _error(function, block, instruction,
                   luisa::format("{} reads an acceleration structure, but the native "
                                 "XIR-to-DXIL target selected the software fallback RTX "
                                 "traversal, whose instance-buffer ABI differs from the "
                                 "hardware DXR layout this compiler emits",
                                 what));
            return false;
        }
        return true;
    }

    // A traversal needs the real DXR 1.1 inline ray query: no fallback traversal,
    // the `enable_ray_query` capability and Shader Model 6.5+.
    [[nodiscard]] bool _require_inline_ray_query(
        const xir::Function *function,
        const xir::BasicBlock *block,
        const xir::Instruction *instruction,
        luisa::string_view what) noexcept {
        if (_target.use_fallback_rtx) {
            _error(function, block, instruction,
                   luisa::format("{} performs a ray traversal, but software fallback "
                                 "RTX traversal is unavailable in the native "
                                 "XIR-to-DXIL profile; a ray-tracing kernel requires "
                                 "hardware inline ray query",
                                 what));
            return false;
        }
        if (!_target.enable_ray_query) {
            _error(function, block, instruction,
                   luisa::format("{} performs a ray traversal, but the native "
                                 "XIR-to-DXIL target has enable_ray_query == false",
                                 what));
            return false;
        }
        if (!_target.max_shader_model.at_least(6u, 5u)) {
            _error(function, block, instruction,
                   luisa::format("{} performs a ray traversal, but the DXR 1.1 inline "
                                 "ray query requires shader model 6.5 and the target is "
                                 "cs_6_{}",
                                 what, _target.max_shader_model.minor));
            return false;
        }
        return true;
    }

        // The `Ray` structure the ray-query front end passes:
        // `{float3/array<float,3> origin, float t_min, float3/array<float,3>
        // direction, float t_max}`. Luisa reflects `std::array<T, N>` members as
        // fixed-size *arrays*, so both spellings are legal and the emitter follows
        // whichever one the declared structure carries.
        [[nodiscard]] bool _require_ray_argument(
            const xir::Function *function,
            const xir::BasicBlock *block,
            const xir::Instruction *instruction,
            const xir::Value *value,
            luisa::string_view what) noexcept {
            auto *type = value == nullptr ? nullptr : value->type();
            auto is_float3 = [](const Type *member) noexcept {
                if (member == nullptr) { return false; }
                if (member->is_vector()) {
                    return member->dimension() == 3u &&
                           member->element() != nullptr &&
                           member->element()->is_float32();
                }
                if (member->is_array() || member->is_cooperative_vector()) {
                    return member->dimension() == 3u &&
                           member->element() != nullptr &&
                           member->element()->is_float32();
                }
                return false;
            };
            auto ok = type != nullptr && type->is_structure();
            if (ok) {
                auto members = type->members();
                ok = members.size() == 4u && is_float3(members[0]) &&
                     members[1] != nullptr && members[1]->is_float32() &&
                     is_float3(members[2]) && members[3] != nullptr &&
                     members[3]->is_float32();
            }
            if (!ok) {
                _error(function, block, instruction,
                       luisa::format("{} consumes '{}', which is not the four-member Ray "
                                     "structure (three-lane float origin, float t_min, "
                                     "three-lane float direction, float t_max) an inline "
                                     "ray query traces from device code",
                                     what,
                                     type == nullptr ? "<null>" : type->description()));
            }
            return ok;
        }

    // An instance-buffer index: a 32-bit signed/unsigned scalar
    // (`Accel::instance_transform(Expr<int>/Expr<uint>)`).
    void _require_instance_index(const xir::Function *function,
                                 const xir::BasicBlock *block,
                                 const xir::Instruction *instruction,
                                 const xir::Value *value,
                                 luisa::string_view what) noexcept {
        auto *type = value == nullptr ? nullptr : value->type();
        if (type == nullptr || !type->is_scalar() ||
            !(type->is_int() || type->is_uint()) ||
            dxil_scalar_bit_width(type) != 32u) {
            _error(function, block, instruction,
                   luisa::format("{} must be a 32-bit integer instance index, not '{}'",
                                 what,
                                 type == nullptr ? "<null>" : type->description()));
        }
    }

    // A result record of `arity` members that the native type plan can represent.
    [[nodiscard]] bool _require_struct_result(
        const xir::Function *function,
        const xir::BasicBlock *block,
        const xir::Instruction *instruction,
        const Type *type,
        size_t arity,
        luisa::string_view what) noexcept {
        if (type == nullptr || !type->is_structure() ||
            type->members().size() != arity) {
            _error(function, block, instruction,
                   luisa::format("{} must be a {}-member structure, not '{}'",
                                 what, arity,
                                 type == nullptr ? "<null>" : type->description()));
            return false;
        }
        return _require_type(function, block, instruction, type, what);
    }

    // -----------------------------------------------------------------------
    // M4c: acceleration-structure queries and instance-record mutations
    // -----------------------------------------------------------------------
    void _validate_accel_query(const xir::Function *function,
                               const xir::BasicBlock *block,
                               const xir::ResourceQueryInst *query,
                               luisa::string_view what) noexcept {
        auto op = query->op();
        switch (op) {
            case xir::ResourceQueryOp::ACCEL_SIZE: {
                if (_require_accel_argument(function, block, query, query, what) ==
                    nullptr) { return; }
                if (!_require_hardware_accel(function, block, query, what)) { return; }
                auto *result = query->type();
                if (result == nullptr || !result->is_scalar() ||
                    !(result->is_uint32() || result->is_uint64())) {
                    _error(function, block, query,
                           luisa::format("an accel size query must return "
                                         "uint32/uint64, not '{}'",
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                return;
            }
            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM: {
                if (_require_accel_argument(function, block, query, query, what) ==
                    nullptr) { return; }
                if (!_require_hardware_accel(function, block, query, what)) { return; }
                if (query->operand_count() < 2u) {
                    _error(function, block, query,
                           luisa::format("'{}' needs an instance index", what));
                    return;
                }
                _require_instance_index(function, block, query, query->operand(1u),
                                        "the instance-transform index");
                auto *result = query->type();
                if (result == nullptr || !result->is_matrix() ||
                    result->dimension() != 4u || result->element() == nullptr ||
                    !result->element()->is_float32()) {
                    _error(function, block, query,
                           luisa::format("an instance transform must be float4x4, not "
                                         "'{}'",
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                return;
            }
            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK: {
                if (_require_accel_argument(function, block, query, query, what) ==
                    nullptr) { return; }
                if (!_require_hardware_accel(function, block, query, what)) { return; }
                if (query->operand_count() < 2u) {
                    _error(function, block, query,
                           luisa::format("'{}' needs an instance index", what));
                    return;
                }
                _require_instance_index(function, block, query, query->operand(1u),
                                        "the instance-record index");
                auto *result = query->type();
                if (result == nullptr || !result->is_uint32()) {
                    _error(function, block, query,
                           luisa::format("'{}' must return uint32, not '{}'",
                                         what,
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                return;
            }
            case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
            case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY: {
                if (!_require_inline_ray_query(function, block, query, what)) { return; }
                if (_require_accel_argument(function, block, query, query, what) ==
                    nullptr) { return; }
                if (query->operand_count() < 3u) {
                    _error(function, block, query,
                           luisa::format("'{}' needs (accel, ray, mask) operands but the "
                                         "instruction has {}",
                                         what, query->operand_count()));
                    return;
                }
                (void)_require_ray_argument(function, block, query, query->operand(1u),
                                            luisa::format("the ray of '{}'", what));
                _validate_scalar_integer(function, block, query, query->operand(2u),
                                         "a ray visibility mask");
                auto *result = query->type();
                if (op == xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY) {
                    if (result == nullptr || !result->is_bool()) {
                        _error(function, block, query,
                               luisa::format("'{}' must return bool, not '{}'",
                                             what,
                                             result == nullptr ? "<null>" :
                                                                 result->description()));
                    }
                } else {
                    (void)_require_struct_result(function, block, query, result, 4u,
                                                 luisa::format("the hit record of '{}'",
                                                               what));
                }
                return;
            }
            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY: {
                if (!_require_inline_ray_query(function, block, query, what)) { return; }
                if (_require_accel_argument(function, block, query, query, what) ==
                    nullptr) { return; }
                if (query->operand_count() < 3u) {
                    _error(function, block, query,
                           luisa::format("'{}' needs (accel, ray, mask) operands but the "
                                         "instruction has {}",
                                         what, query->operand_count()));
                    return;
                }
                (void)_require_ray_argument(function, block, query, query->operand(1u),
                                            luisa::format("the ray of '{}'", what));
                _validate_scalar_integer(function, block, query, query->operand(2u),
                                         "a ray visibility mask");
                // The result is the opaque query object; its lifetime contract is
                // checked by `validate_dxil_ray_query_lifetimes`.
                auto *result = query->type();
                auto expected_all = op == xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL;
                auto ok = is_dxil_ray_query_type(result) &&
                          (expected_all ? result->description() == "LC_RayQueryAll" :
                                          result->description() == "LC_RayQueryAny");
                if (!ok) {
                    _error(function, block, query,
                           luisa::format("'{}' must return '{}', not '{}'",
                                         what,
                                         expected_all ? "LC_RayQueryAll" :
                                                        "LC_RayQueryAny",
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                return;
            }
            default: return;
        }
    }

    void _validate_accel_write(const xir::Function *function,
                               const xir::BasicBlock *block,
                               const xir::ResourceWriteInst *write,
                               luisa::string_view what) noexcept {
        if (_require_accel_argument(function, block, write, write, what) == nullptr) {
            return;
        }
        if (!_require_hardware_accel(function, block, write, what)) { return; }
        if (write->operand_count() < 3u) {
            _error(function, block, write,
                   luisa::format("'{}' needs (accel, index, value) operands but the "
                                 "instruction has {}",
                                 what, write->operand_count()));
            return;
        }
        _require_instance_index(function, block, write, write->operand(1u),
                                "the instance-record index");
        auto *value_type = write->operand(2u) == nullptr ?
                               nullptr :
                               write->operand(2u)->type();
        switch (write->op()) {
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM: {
                if (value_type == nullptr || !value_type->is_matrix() ||
                    value_type->dimension() != 4u ||
                    value_type->element() == nullptr ||
                    !value_type->element()->is_float32()) {
                    _error(function, block, write,
                           luisa::format("'{}' needs a float4x4 value, not '{}'",
                                         what,
                                         value_type == nullptr ?
                                             "<null>" :
                                             value_type->description()));
                }
                break;
            }
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID: {
                if (value_type == nullptr || !value_type->is_uint32()) {
                    _error(function, block, write,
                           luisa::format("'{}' needs a uint32 value, not '{}'",
                                         what,
                                         value_type == nullptr ?
                                             "<null>" :
                                             value_type->description()));
                }
                break;
            }
            case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY: {
                if (value_type == nullptr || !value_type->is_bool()) {
                    _error(function, block, write,
                           luisa::format("'{}' needs a bool value, not '{}'",
                                         what,
                                         value_type == nullptr ?
                                             "<null>" :
                                             value_type->description()));
                }
                break;
            }
            default: break;
        }
    }

    // -----------------------------------------------------------------------
    // M4c: ray-query object state machine
    // -----------------------------------------------------------------------
    void _validate_ray_query_object_read(
        const xir::Function *function,
        const xir::BasicBlock *block,
        const xir::RayQueryObjectReadInst *read) noexcept {
        auto op = read->op();
        auto what = xir::to_string(op);
        if (!_require_classified(function, block, read, "ray-query object read op", op,
                                 classify_ray_query_object_read_op(op))) {
            return;
        }
        if (!_require_inline_ray_query(function, block, read, what)) { return; }
        if (read->operand_count() != 1u) {
            _error(function, block, read,
                   luisa::format("'{}' takes exactly one ray-query object operand but the "
                                 "instruction has {}",
                                 what, read->operand_count()));
            return;
        }
        auto *owner = read->operand(0u);
        auto *owner_type = owner == nullptr ? nullptr : owner->type();
        if (!is_dxil_ray_query_type(owner_type)) {
            _error(function, block, read,
                   luisa::format("'{}' consumes '{}', which is not an opaque ray-query "
                                 "object",
                                 what,
                                 owner_type == nullptr ? "<null>" :
                                                         owner_type->description()));
            return;
        }
        auto *result = read->type();
        switch (op) {
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY:
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY:
                (void)_require_ray_argument(function, block, read, read,
                                            luisa::format("'{}'", what));
                break;
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT:
                (void)_require_struct_result(function, block, read, result, 4u,
                                             luisa::format("'{}'", what));
                break;
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT:
                (void)_require_struct_result(function, block, read, result, 2u,
                                             luisa::format("'{}'", what));
                break;
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT:
                (void)_require_struct_result(function, block, read, result, 5u,
                                             luisa::format("'{}'", what));
                break;
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE:
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE:
            case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED:
                if (result == nullptr || !result->is_bool()) {
                    _error(function, block, read,
                           luisa::format("'{}' must return bool, not '{}'",
                                         what,
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                break;
        }
    }

    void _validate_ray_query_object_write(
        const xir::Function *function,
        const xir::BasicBlock *block,
        const xir::RayQueryObjectWriteInst *write) noexcept {
        auto op = write->op();
        auto what = xir::to_string(op);
        if (!_require_classified(function, block, write, "ray-query object write op", op,
                                 classify_ray_query_object_write_op(op))) {
            return;
        }
        if (!_require_inline_ray_query(function, block, write, what)) { return; }
        auto expected_operands =
            op == xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL ?
                2u :
                1u;
        if (write->operand_count() != expected_operands) {
            _error(function, block, write,
                   luisa::format("'{}' takes exactly {} operand(s) but the instruction "
                                 "has {}",
                                 what, expected_operands, write->operand_count()));
            return;
        }
        auto *owner = write->operand(0u);
        auto *owner_type = owner == nullptr ? nullptr : owner->type();
        if (!is_dxil_ray_query_type(owner_type)) {
            _error(function, block, write,
                   luisa::format("'{}' consumes '{}', which is not an opaque ray-query "
                                 "object",
                                 what,
                                 owner_type == nullptr ? "<null>" :
                                                         owner_type->description()));
            return;
        }
        if (op == xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL) {
            auto *distance_type = write->operand(1u) == nullptr ?
                                      nullptr :
                                      write->operand(1u)->type();
            if (distance_type == nullptr || !distance_type->is_float32()) {
                _error(function, block, write,
                       luisa::format("'{}' needs a float32 distance, not '{}'",
                                     what,
                                     distance_type == nullptr ?
                                         "<null>" :
                                         distance_type->description()));
            }
        }
    }


    void _validate_resource_query(const xir::Function *function,
                                  const xir::BasicBlock *block,
                                  const xir::ResourceQueryInst *query) noexcept {
        auto op = query->op();
        if (!_require_classified(function, block, query, "resource query op", op,
                                 classify_resource_query_op(op))) {
            return;
        }
        auto what = xir::to_string(op);
        // M4c: the hardware acceleration-structure surface has its own
        // per-operation contract (`_validate_accel_query`).
        switch (op) {
            case xir::ResourceQueryOp::ACCEL_SIZE:
            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM:
            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK:
            case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
            case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY:
            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY:
                _validate_accel_query(function, block, query, what);
                return;
            default: break;
        }
        switch (op) {
            case xir::ResourceQueryOp::BUFFER_SIZE:
            case xir::ResourceQueryOp::BYTE_BUFFER_SIZE: {
                if (_require_resource_argument(function, block, query, query,
                                               what, Type::Tag::BUFFER) == nullptr) {
                    return;
                }
                auto *result = query->type();
                if (result == nullptr || !result->is_scalar() ||
                    !(result->is_uint32() || result->is_uint64())) {
                    _error(function, block, query,
                           luisa::format("a buffer size query must return uint32/uint64, "
                                         "not '{}'",
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                return;
            }
            case xir::ResourceQueryOp::TEXTURE2D_SIZE:
            case xir::ResourceQueryOp::TEXTURE3D_SIZE: {
                auto is_2d = op == xir::ResourceQueryOp::TEXTURE2D_SIZE;
                auto *texture_type = _require_resource_argument(
                    function, block, query, query, what, Type::Tag::TEXTURE);
                if (texture_type == nullptr) { return; }
                _validate_texture_dimension(function, block, query, texture_type, is_2d);
                auto *result = query->type();
                auto expected = is_2d ? 2u : 3u;
                if (result == nullptr || !result->is_vector() ||
                    result->dimension() != expected || result->element() == nullptr ||
                    !result->element()->is_uint32()) {
                    _error(function, block, query,
                           luisa::format("a {}-D texture size query must return uint{}, "
                                         "not '{}'",
                                         expected, expected,
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                return;
            }
            case xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE:
            case xir::ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE: {
                _validate_bindless_target(function, block, query, what);
                if (_require_resource_argument(function, block, query, query,
                                               what, Type::Tag::BINDLESS_ARRAY) == nullptr) {
                    return;
                }
                auto *result = query->type();
                if (result == nullptr || !result->is_scalar() ||
                    !(result->is_uint32() || result->is_uint64())) {
                    _error(function, block, query,
                           luisa::format("a bindless buffer size query must return "
                                         "uint32/uint64, not '{}'",
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                if (query->operand_count() < 2u) {
                    _error(function, block, query,
                           luisa::format("bindless size query '{}' needs a bindless array "
                                         "and a slot",
                                         what));
                    return;
                }
                _validate_scalar_integer(function, block, query, query->operand(1u),
                                         "a bindless slot index");
                if (op == xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE) {
                    if (query->operand_count() < 3u) {
                        _error(function, block, query,
                               "a bindless buffer size query needs the element stride");
                        return;
                    }
                    _validate_scalar_integer(function, block, query, query->operand(2u),
                                             "a bindless buffer element stride");
                }
                return;
            }
            case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE:
            case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE:
            case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
            case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL: {
                _validate_bindless_target(function, block, query, what);
                auto is_2d = op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE ||
                             op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL;
                auto has_level = op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL ||
                                 op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL;
                if (_require_resource_argument(function, block, query, query,
                                               what, Type::Tag::BINDLESS_ARRAY) == nullptr) {
                    return;
                }
                auto expected = is_2d ? 2u : 3u;
                auto *result = query->type();
                if (result == nullptr || !result->is_vector() ||
                    result->dimension() != expected || result->element() == nullptr ||
                    !result->element()->is_uint32()) {
                    _error(function, block, query,
                           luisa::format("a bindless {}-D texture size query must return "
                                         "uint{}, not '{}'",
                                         expected, expected,
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                if (query->operand_count() < (has_level ? 3u : 2u)) {
                    _error(function, block, query,
                           luisa::format("bindless size query '{}' is missing an operand",
                                         what));
                    return;
                }
                _validate_scalar_integer(function, block, query, query->operand(1u),
                                         "a bindless slot index");
                if (has_level) {
                    _validate_scalar_integer(function, block, query, query->operand(2u),
                                             "a bindless texture mip level");
                }
                return;
            }
            default: break;
        }
        // Sampling: direct or bindless, with slot-authored or explicit samplers.
        auto sampling = (op >= xir::ResourceQueryOp::TEXTURE2D_SAMPLE &&
                         op <= xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL) ||
                        (op >= xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE &&
                         op <= xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER);
        if (!sampling) { return; }
        auto bindless = xir::is_bindless_resource_op(op);
        if (bindless) { _validate_bindless_target(function, block, query, what); }
        auto *resource_type = _require_resource_argument(
            function, block, query, query, what,
            bindless ? Type::Tag::BINDLESS_ARRAY : Type::Tag::TEXTURE);
        if (resource_type == nullptr) { return; }
        auto is_2d = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE ||
                     op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL ||
                     op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD ||
                     op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER ||
                     op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER;
        if (!bindless) {
            _validate_texture_dimension(function, block, query, resource_type, is_2d);
        }
        auto *result = query->type();
        if (result == nullptr || !result->is_vector() || result->dimension() != 4u ||
            result->element() == nullptr || !result->element()->is_float32()) {
            _error(function, block, query,
                   luisa::format("a texture sampling result must be float4, not '{}'",
                                 result == nullptr ? "<null>" : result->description()));
        }
        auto gradients = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD ||
                         op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD ||
                         op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER;
        auto explicit_lod = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL ||
                            op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL ||
                            op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL ||
                            op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL ||
                            op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER ||
                            op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER;
        auto lod_clamp = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER;
        auto explicit_sampler = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE ||
                                op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL ||
                                op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD ||
                                op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                                op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE ||
                                op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL ||
                                op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD ||
                                op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER ||
                                op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER;
        // Operand layout: [array,] [slot,] uv, [level | ddx, ddy], [mip_clamp,]
        // [filter, address].
        auto base = bindless ? 2u : 1u;
        auto required = base + 1u + (gradients ? 2u : 0u) + (explicit_lod ? 1u : 0u) +
                        (lod_clamp ? 1u : 0u) + (explicit_sampler ? 2u : 0u);
        if (query->operand_count() < required) {
            _error(function, block, query,
                   luisa::format("sampling operation '{}' needs at least {} operands but "
                                 "the instruction has {}",
                                 what, required, query->operand_count()));
            return;
        }
        if (bindless) {
            _validate_scalar_integer(function, block, query, query->operand(1u),
                                     "a bindless slot index");
        }
        auto *uv = query->operand(base);
        auto *uv_type = uv == nullptr ? nullptr : uv->type();
        auto lanes = is_2d ? 2u : 3u;
        if (uv_type == nullptr || !uv_type->is_vector() || uv_type->dimension() != lanes ||
            uv_type->element() == nullptr || !uv_type->element()->is_float32()) {
            _error(function, block, query,
                   luisa::format("a sampling coordinate must be a {}-lane float vector, "
                                 "not '{}'",
                                 lanes,
                                 uv_type == nullptr ? "<null>" : uv_type->description()));
        }
        auto cursor = base + 1u;
        if (gradients) {
            for (auto i = 0u; i < 2u; ++i) {
                auto *operand = query->operand(cursor + i);
                auto *type = operand == nullptr ? nullptr : operand->type();
                if (type == nullptr || !type->is_vector() || type->dimension() != lanes ||
                    type->element() == nullptr || !type->element()->is_float32()) {
                    _error(function, block, query,
                           luisa::format("a sampling gradient must be a {}-lane float "
                                         "vector, not '{}'",
                                         lanes,
                                         type == nullptr ? "<null>" : type->description()));
                }
            }
            cursor += 2u;
        } else if (explicit_lod) {
            auto *type = query->operand(cursor) == nullptr ?
                             nullptr :
                             query->operand(cursor)->type();
            if (type == nullptr || !type->is_float32()) {
                _error(function, block, query,
                       luisa::format("a sampling LOD must be float32, not '{}'",
                                     type == nullptr ? "<null>" : type->description()));
            }
            cursor += 1u;
        }
        if (lod_clamp) {
            auto *type = query->operand(cursor) == nullptr ?
                             nullptr :
                             query->operand(cursor)->type();
            if (type == nullptr || !type->is_float32()) {
                _error(function, block, query,
                       luisa::format("a sampling LOD clamp must be float32, not '{}'",
                                     type == nullptr ? "<null>" : type->description()));
            }
            cursor += 1u;
        }
        if (explicit_sampler) {
            _validate_sampler_selectors(function, block, query,
                                       query->operand(cursor),
                                       query->operand(cursor + 1u));
        }
    }

    // Validates the exact shape of a raw multi-way branch: integer selector,
    // default target, one target per case label, and no duplicate case label
    // (LLVM rejects duplicate switch cases, so a duplicate must fail here with a
    // shader diagnostic instead of a low-level builder error).
    void _validate_indexed_branch(const xir::Function *function,
                                  const xir::BasicBlock *block,
                                  const xir::IndexedBranchInst *instruction) noexcept {
        auto *selector = instruction->value();
        auto *selector_type = selector == nullptr ? nullptr : selector->type();
        if (!is_dxil_switch_selector_type(selector_type)) {
            _error(function, block, instruction,
                   luisa::format("the multi-way branch selector must be an "
                                 "8/16/32/64-bit integer scalar, not '{}'",
                                 selector_type == nullptr ?
                                     "<null>" :
                                     selector_type->description()));
            return;
        }
        if (instruction->default_block() == nullptr) {
            _error(function, block, instruction,
                   "the multi-way branch has no default target block");
        }
        auto cases = instruction->case_values();
        luisa::unordered_set<uint64_t> labels;
        for (auto i = size_t{0u}; i < cases.size(); ++i) {
            if (instruction->case_block(i) == nullptr) {
                _error(function, block, instruction,
                       luisa::format("case {} of the multi-way branch has no target "
                                     "block",
                                     i));
            }
            if (!labels.emplace(cases[i]).second) {
                _error(function, block, instruction,
                       luisa::format("the multi-way branch repeats the case label "
                                     "{}; a shared target block is legal, a "
                                     "duplicate label is not",
                                     cases[i]));
            }
        }
    }

    // A PHI must carry exactly one incoming value per *actual* CFG predecessor.
    void _validate_phi(const xir::Function *function,
                       const xir::BasicBlock *block,
                       const xir::PhiInst *instruction) noexcept {
        if (!_require_type(function, block, instruction, instruction->type(),
                           "the PHI value")) {
            return;
        }
        auto *definition = function->definition();
        if (definition != nullptr && block == definition->body_block()) {
            _error(function, block, instruction,
                   "the function entry block must not contain PHI nodes: it has no "
                   "predecessor");
            return;
        }
        if (instruction->incoming_count() == 0u) {
            _error(function, block, instruction, "PHI has no incoming edge");
            return;
        }
        luisa::vector<const xir::BasicBlock *> predecessors;
        block->traverse_predecessors(
            false, [&predecessors](const xir::BasicBlock *predecessor) noexcept {
                predecessors.emplace_back(predecessor);
            });
        if (predecessors.empty()) {
            _error(function, block, instruction,
                   "PHI belongs to a block that has no CFG predecessor");
            return;
        }
        if (instruction->incoming_count() != predecessors.size()) {
            _error(function, block, instruction,
                   luisa::format("PHI has {} incoming edge(s) but the block has {} "
                                 "actual CFG predecessor(s); every PHI needs exactly "
                                 "one incoming value per predecessor",
                                 instruction->incoming_count(),
                                 predecessors.size()));
            return;
        }
        luisa::unordered_set<const xir::BasicBlock *> seen;
        for (auto i = size_t{0u}; i < instruction->incoming_count(); ++i) {
            auto incoming = instruction->incoming(i);
            if (incoming.block == nullptr) {
                _error(function, block, instruction,
                       luisa::format("PHI incoming edge {} has no predecessor block",
                                     i));
                continue;
            }
            if (!seen.emplace(incoming.block).second) {
                _error(function, block, instruction,
                       luisa::format("PHI has more than one incoming edge from the "
                                     "same predecessor block (edge {})",
                                     i));
                continue;
            }
            auto is_predecessor = false;
            for (auto *predecessor : predecessors) {
                if (predecessor == incoming.block) {
                    is_predecessor = true;
                    break;
                }
            }
            if (!is_predecessor) {
                _error(function, block, instruction,
                       luisa::format("PHI incoming edge {} names a block that is not an "
                                     "actual CFG predecessor of this block",
                                     i));
                continue;
            }
            if (incoming.value == nullptr) {
                _error(function, block, instruction,
                       luisa::format("PHI incoming edge {} has no value", i));
                continue;
            }
            if (incoming.value->type() != instruction->type()) {
                _error(function, block, instruction,
                       luisa::format("PHI incoming value {} has type '{}' but the PHI "
                                     "produces '{}'",
                                     i,
                                     incoming.value->type() == nullptr ?
                                         "<null>" :
                                         incoming.value->type()->description(),
                                     instruction->type() == nullptr ?
                                         "<null>" :
                                         instruction->type()->description()));
            }
        }
    }

    // Validates one call against the outlined-callable ABI (M2a, plan 02 §5.2):
    // defined, non-recursive, reachable callables with value parameters and
    // local typed reference parameters only. Resource/opaque formals must have
    // been specialized into their call sites by the normalizer.
    void _validate_call(const xir::Function *function,
                        const xir::BasicBlock *block,
                        const xir::CallInst *instruction) noexcept {
        auto *callee = instruction->callee();
        if (callee == nullptr) {
            _error(function, block, instruction, "the call has no callee");
            return;
        }
        if (callee->derived_function_tag() == xir::DerivedFunctionTag::EXTERNAL ||
            function_definition(callee) == nullptr) {
            _error(function, block, instruction,
                   "the call target is a bodyless external callable declaration; the "
                   "native DXIL compiler needs an in-module definition (external "
                   "callable linkage is not part of the M2a ABI)");
            return;
        }
        if (callee->derived_function_tag() != xir::DerivedFunctionTag::CALLABLE) {
            _error(function, block, instruction,
                   luisa::format("the call target '{}' is not a callable function",
                                 xir::to_string(callee->derived_function_tag())));
            return;
        }
        auto *callable = static_cast<const xir::CallableFunction *>(callee);
        if (_reachable_callables.count(callable) == 0u) {
            _error(function, block, instruction,
                   "the call target is not reachable from the kernel entry point");
            return;
        }
        luisa::vector<const xir::Argument *> formals;
        for (auto *formal : callable->arguments()) { formals.emplace_back(formal); }
        if (formals.size() != instruction->argument_count()) {
            _error(function, block, instruction,
                   luisa::format("the call passes {} argument(s) but the callee "
                                 "declares {}",
                                 instruction->argument_count(), formals.size()));
            return;
        }
        for (auto i = size_t{0u}; i < formals.size(); ++i) {
            auto *formal = formals[i];
            auto *actual = instruction->argument(i);
            if (actual == nullptr) {
                _error(function, block, instruction,
                       luisa::format("the call argument {} is missing", i));
                continue;
            }
            switch (formal->derived_argument_tag()) {
                case xir::DerivedArgumentTag::VALUE: {
                    (void)_require_type(function, block, instruction, formal->type(),
                                        "the call parameter");
                    if (actual->type() != formal->type()) {
                        _error(function, block, instruction,
                               luisa::format("the call argument {} has type '{}' but "
                                             "the parameter is '{}'",
                                             i,
                                             actual->type() == nullptr ?
                                                 "<null>" :
                                                 actual->type()->description(),
                                             formal->type() == nullptr ?
                                                 "<null>" :
                                                 formal->type()->description()));
                    }
                    break;
                }
                case xir::DerivedArgumentTag::REFERENCE: {
                    // A reference formal keeps a typed local-pointer ABI: the
                    // actual must be an lvalue rooted in a LOCAL alloca (or in an
                    // incoming reference parameter of the same function), never a
                    // resource handle, a shared-memory pointer or a value.
                    if (!actual->is_lvalue()) {
                        _error(function, block, instruction,
                               luisa::format("the call argument {} is not an lvalue, so "
                                             "it cannot bind the reference parameter",
                                             i));
                        break;
                    }
                    if (actual->type() != formal->type()) {
                        _error(function, block, instruction,
                               luisa::format("the reference call argument {} points to "
                                             "'{}' but the parameter is '{}'",
                                             i,
                                             actual->type() == nullptr ?
                                                 "<null>" :
                                                 actual->type()->description(),
                                             formal->type() == nullptr ?
                                                 "<null>" :
                                                 formal->type()->description()));
                        break;
                    }
                    _validate_pointer_operand(function, block, instruction, actual,
                                              "a reference call argument");
                    if (root_lvalue(actual) != actual) {
                        _error(function, block, instruction,
                               luisa::format("the reference call argument {} is a "
                                             "sub-object reference; a DXIL reference "
                                             "parameter must name a whole private "
                                             "object, so the call must be inlined",
                                             i));
                    }
                    break;
                }
                case xir::DerivedArgumentTag::RESOURCE:
                    _error(function, block, instruction,
                           "the callee declares a resource parameter; resource and "
                           "opaque arguments must be specialized into their call sites "
                           "before the native DXIL handoff (the AST normalizer inlines "
                           "them, and exact-XIR must not contain them)");
                    break;
            }
        }
    }

    // A reachable outlined callable must have a legal DXIL function signature and
    // a fully terminated reachable CFG of its own.
    void _validate_outlined_callable(const xir::CallableFunction *callable) noexcept {
        if (function_definition(callable) == nullptr) { return; }// reported at the call site
        if (auto *return_type = callable->type()) {
            if (_require_type(callable, nullptr, nullptr, return_type,
                              "the callable return value") &&
                (return_type->is_matrix() || return_type->is_array() || return_type->is_cooperative_vector() ||
                 return_type->is_structure())) {
                _error(callable, nullptr, nullptr,
                       luisa::format("outlined callable returns the aggregate type "
                                     "'{}'; DXIL cannot return an aggregate from an "
                                     "internal function, so the call must be inlined by "
                                     "the normalizer",
                                     return_type->description()));
            }
        }
        for (auto *argument : callable->arguments()) {
            if (argument == nullptr) { continue; }
            switch (argument->derived_argument_tag()) {
                case xir::DerivedArgumentTag::VALUE: {
                    auto *type = argument->type();
                    if (!_require_type(callable, nullptr, nullptr, type,
                                       "the callable value parameter")) { break; }
                    // DXIL validator rule `DeclFnFlattenParam` forbids aggregate
                    // parameters on internal functions.
                    if (type->is_matrix() || type->is_array() || type->is_cooperative_vector() || type->is_structure()) {
                        _error(callable, nullptr, nullptr,
                               luisa::format("outlined callable declares the aggregate "
                                             "value parameter '{}'; DXIL cannot pass an "
                                             "aggregate to an internal function, so the "
                                             "call must be inlined by the normalizer",
                                             type->description()));
                    }
                    break;
                }
                case xir::DerivedArgumentTag::REFERENCE:
                    (void)_require_type(callable, nullptr, nullptr, argument->type(),
                                        "the callable reference parameter pointee");
                    break;
                case xir::DerivedArgumentTag::RESOURCE:
                    _error(callable, nullptr, nullptr,
                           "outlined callable declares a resource parameter, which has "
                           "no DXIL function ABI; its call sites must be specialized "
                           "into the caller instead");
                    break;
            }
        }
        auto blocks = collect_reachable_blocks(callable);
        if (blocks.empty()) {
            _error(callable, nullptr, nullptr,
                   "the outlined callable has no reachable basic block");
            return;
        }
        _inside_outlined_callable = true;
        for (auto *block : blocks) {
            if (!block->is_terminated()) {
                _error(callable, block, nullptr,
                       "a callable-reachable basic block is not terminated");
            }
            for (auto *instruction : block->instructions()) {
                _validate_instruction(callable, block, instruction);
                _validate_constants(callable, block, instruction);
                for (auto i = 0u; i < instruction->operand_count(); ++i) {
                    _validate_special_registers(callable, block,
                                                instruction->operand(i));
                }
            }
        }
        // M4c: the same opaque ray-query lifetime contract the kernel body obeys.
        {
            auto lifetime = validate_dxil_ray_query_lifetimes(callable);
            for (auto &&diagnostic : lifetime.diagnostics) {
                _result.diagnostics.emplace_back(DxilDialectDiagnostic{
                    .function = callable,
                    .block = diagnostic.block,
                    .instruction = diagnostic.instruction,
                    .message = std::move(diagnostic.message)});
            }
        }
        _inside_outlined_callable = false;
    }

    // Freezes the callable graph reachable from the kernel and rejects recursion:
    // DXIL has no recursive or indirect function call ABI, so a cycle in the
    // reachable call graph is a hard error rather than an emitter surprise.
    void _collect_callable_graph(const xir::FunctionDefinition *kernel) noexcept {
        struct Frame {
            const xir::FunctionDefinition *definition{nullptr};
            luisa::vector<const xir::CallableFunction *> callees;
            size_t next{0u};
        };
        luisa::unordered_set<const xir::Function *> on_stack;
        luisa::unordered_set<const xir::Function *> visited;
        luisa::vector<Frame> stack;
        auto callees_of = [](const xir::FunctionDefinition *definition) noexcept {
            luisa::vector<const xir::CallableFunction *> callees;
            if (definition == nullptr) { return callees; }
            definition->traverse_basic_blocks(
                xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
                [&callees](const xir::BasicBlock *block) noexcept {
                    for (auto *instruction : block->instructions()) {
                        if (instruction->derived_instruction_tag() !=
                            xir::DerivedInstructionTag::CALL) {
                            continue;
                        }
                        auto *call =
                            static_cast<const xir::CallInst *>(instruction);
                        auto *callee = call->callee();
                        if (callee == nullptr ||
                            callee->derived_function_tag() !=
                                xir::DerivedFunctionTag::CALLABLE) {
                            continue;
                        }
                        callees.emplace_back(
                            static_cast<const xir::CallableFunction *>(callee));
                    }
                });
            return callees;
        };
        visited.emplace(kernel);
        on_stack.emplace(kernel);
        stack.emplace_back(Frame{kernel, callees_of(kernel), 0u});
        while (!stack.empty()) {
            auto &frame = stack.back();
            if (frame.next < frame.callees.size()) {
                auto *callee = frame.callees[frame.next++];
                if (function_definition(callee) == nullptr) { continue; }
                if (on_stack.count(callee) != 0u) {
                    _error(callee, nullptr, nullptr,
                           "the reachable call graph is recursive: this callable is "
                           "reachable from itself, and DXIL has no recursive function "
                           "call ABI");
                    continue;
                }
                if (visited.emplace(callee).second) {
                    on_stack.emplace(callee);
                    stack.emplace_back(Frame{callee, callees_of(callee), 0u});
                }
                continue;
            }
            auto *definition = frame.definition;
            stack.pop_back();
            on_stack.erase(definition);
            if (definition != kernel) {
                _reachable_callables.emplace(definition);
            }
        }
    }

    void _validate_arithmetic(const xir::Function *function,
                              const xir::BasicBlock *block,
                              const xir::ArithmeticInst *instruction) noexcept {
        auto op = instruction->op();
        auto info = classify_arithmetic_op(op);
        if (!_require_classified(function, block, instruction, "arithmetic op", op, info)) {
            return;
        }
        auto *result_type = instruction->type();
        if (!_require_type(function, block, instruction, result_type, "the result")) {
            return;
        }
        auto expected = expected_arithmetic_operand_count(op);
        if (expected != 0u && instruction->operand_count() != expected) {
            _error(function, block, instruction,
                   luisa::format("arithmetic op '{}' expects {} operands but the "
                                 "instruction has {}",
                                 xir::to_string(op), expected,
                                 instruction->operand_count()));
            return;
        }
          switch (op) {
                case xir::ArithmeticOp::EXPECT: {
                    if (instruction->operand_count() != 2u) { break; }
                    auto *value = instruction->operand(0u);
                    auto *expected = instruction->operand(1u);
                    auto *value_type = value == nullptr ? nullptr : value->type();
                    auto *expected_type = expected == nullptr ? nullptr : expected->type();
                      if (!(result_type->is_scalar() || result_type->is_vector()) ||
                          value_type != result_type || expected_type != result_type ||
                          !(result_type->is_bool_or_bool_vector() ||
                            result_type->is_int_or_int_vector() ||
                            result_type->is_uint_or_uint_vector())) {
                        _error(function, block, instruction,
                               luisa::format("EXPECT requires identical scalar/vector "
                                             "bool or integer operands and result, not '{}'",
                                             result_type->description()));
                    }
                    break;
                }
              case xir::ArithmeticOp::SELECT: {
                if (instruction->operand_count() != 3u) { break; }
                auto *condition = instruction->operand(2u);
                auto *condition_type = condition == nullptr ? nullptr : condition->type();
                if (condition_type == nullptr ||
                    !(condition_type->is_bool() || condition_type->is_bool_vector())) {
                    _error(function, block, instruction,
                           luisa::format("SELECT condition must be bool or bool-vector, "
                                         "not '{}'",
                                         condition_type == nullptr ? "<null>" :
                                                                     condition_type->description()));
                    break;
                }
                // A vector result needs either a scalar bool (broadcast) or a
                // bool vector of exactly the same lane count; anything else would
                // be an emitter-side repair.
                auto result_lanes = dxil_lane_count(result_type);
                auto condition_lanes = dxil_lane_count(condition_type);
                if (condition_lanes != 1u && condition_lanes != result_lanes) {
                    _error(function, block, instruction,
                           luisa::format("SELECT of '{}' needs a scalar bool or a "
                                         "{}-lane bool condition, not a {}-lane one",
                                         result_type->description(),
                                         result_lanes,
                                         condition_lanes));
                    break;
                }
                for (auto index : {0u, 1u}) {
                    auto *operand = instruction->operand(index);
                    auto *operand_type = operand == nullptr ? nullptr : operand->type();
                    if (operand_type != result_type) {
                        _error(function, block, instruction,
                               luisa::format("SELECT operand {} has type '{}' but the "
                                             "instruction produces '{}'",
                                             index,
                                             operand_type == nullptr ?
                                                 "<null>" :
                                                 operand_type->description(),
                                             result_type->description()));
                        break;
                    }
                }
                break;
            }
            case xir::ArithmeticOp::BINARY_MOD: {
                // The integer form is a native SRem/URem; the floating form must be the
                // exact C `fmod` software reduction (plan 04 3.2 and 4), so both operands
                // have to carry exactly the result type.
                for (auto index : {0u, 1u}) {
                    auto *operand = instruction->operand(index);
                    auto *operand_type = operand == nullptr ? nullptr : operand->type();
                    if (operand_type != result_type) {
                        _error(function, block, instruction,
                               luisa::format("BINARY_MOD operand {} has type '{}' but the "
                                             "instruction produces '{}'",
                                             index,
                                             operand_type == nullptr ? "<null>" :
                                                                       operand_type->description(),
                                             result_type->description()));
                    }
                }
                break;
            }
            case xir::ArithmeticOp::BINARY_BIT_AND:
            case xir::ArithmeticOp::BINARY_BIT_OR:
            case xir::ArithmeticOp::BINARY_BIT_XOR:
            case xir::ArithmeticOp::BINARY_SHIFT_LEFT:
            case xir::ArithmeticOp::BINARY_SHIFT_RIGHT:
            case xir::ArithmeticOp::UNARY_BIT_NOT: {
                auto *element = dxil_scalar_element(result_type);
                if (element != nullptr && element->is_float()) {
                    _error(function, block, instruction,
                           luisa::format("arithmetic op '{}' requires an integer result "
                                         "but the instruction produces '{}'",
                                         xir::to_string(op), result_type->description()));
                }
                break;
            }
            case xir::ArithmeticOp::AGGREGATE: {
                auto count = result_type->is_vector() || result_type->is_matrix() ||
                                     result_type->is_array() || result_type->is_cooperative_vector() ?
                                 result_type->dimension() :
                                 result_type->is_structure() ?
                                     static_cast<uint32_t>(result_type->members().size()) :
                                     0u;
                if (count == 0u) {
                    _error(function, block, instruction,
                           luisa::format("AGGREGATE must produce a vector, matrix, "
                                         "array or structure, not '{}'",
                                         result_type->description()));
                } else if (instruction->operand_count() != count) {
                    _error(function, block, instruction,
                           luisa::format("AGGREGATE of '{}' needs {} operands but the "
                                         "instruction has {}",
                                         result_type->description(), count,
                                         instruction->operand_count()));
                }
                for (auto i = 0u; i < instruction->operand_count(); ++i) {
                    auto *operand = instruction->operand(i);
                    auto *member_type = static_cast<const Type *>(nullptr);
                    auto offset = uint32_t{0u};
                    if (count == 0u ||
                        !dxil_aggregate_member(result_type, i, DxilLayoutKind::Physical,
                                               offset, member_type)) {
                        break;
                    }
                    if (operand == nullptr || operand->type() != member_type) {
                        _error(function, block, instruction,
                               luisa::format("AGGREGATE operand {} has type '{}' but "
                                             "member {} of '{}' is '{}'",
                                             i,
                                             operand == nullptr ?
                                                 "<null>" :
                                                 operand->type()->description(),
                                             i, result_type->description(),
                                             member_type->description()));
                        break;
                    }
                }
                break;
            }
            case xir::ArithmeticOp::SHUFFLE: {
                if (instruction->operand_count() < 2u) {
                    _error(function, block, instruction,
                           "SHUFFLE needs a base value and at least one index");
                    break;
                }
                auto *base_type = instruction->operand(0u) == nullptr ?
                                      nullptr :
                                      instruction->operand(0u)->type();
                if (base_type == nullptr || !base_type->is_vector()) {
                    _error(function, block, instruction,
                           luisa::format("SHUFFLE base must be a vector, not '{}'",
                                         base_type == nullptr ? "<null>" :
                                                                base_type->description()));
                    break;
                }
                if (instruction->operand_count() - 1u !=
                    dxil_lane_count(result_type)) {
                    _error(function, block, instruction,
                           luisa::format("SHUFFLE of '{}' needs {} indices but the "
                                         "instruction has {}",
                                         result_type->description(),
                                         dxil_lane_count(result_type),
                                         instruction->operand_count() - 1u));
                    break;
                }
                auto base_dimension = base_type->dimension();
                for (auto i = 1u; i < instruction->operand_count(); ++i) {
                    auto index = uint32_t{0u};
                    if (!dxil_constant_index(instruction->operand(i), index)) {
                        _error(function, block, instruction,
                               "SHUFFLE indices must be constant non-negative "
                               "integers");
                        break;
                    }
                    if (index >= base_dimension) {
                        _error(function, block, instruction,
                               luisa::format("SHUFFLE index {} is out of bounds for a "
                                             "{}-lane base",
                                             index, base_dimension));
                        break;
                    }
                }
                break;
            }
            case xir::ArithmeticOp::EXTRACT: {
                if (instruction->operand_count() < 2u) {
                    _error(function, block, instruction,
                           "EXTRACT needs a base value and one index");
                    break;
                }
                auto *base_type = instruction->operand(0u) == nullptr ?
                                      nullptr :
                                      instruction->operand(0u)->type();
                luisa::vector<const xir::Value *> indices;
                for (auto i = 1u; i < instruction->operand_count(); ++i) {
                    indices.emplace_back(instruction->operand(i));
                }
                auto walk = DxilAggregateWalk{};
                auto diagnostic = luisa::string{};
                if (!plan_aggregate_index(base_type,
                                          luisa::span<const xir::Value *const>{
                                              indices.data(), indices.size()},
                                          result_type, DxilLayoutKind::Physical,
                                          walk, diagnostic)) {
                    _error(function, block, instruction,
                           luisa::format("invalid EXTRACT index path: {}", diagnostic));
                }
                break;
            }
            case xir::ArithmeticOp::INSERT: {
                if (instruction->operand_count() < 3u) {
                    _error(function, block, instruction,
                           "INSERT needs an aggregate, a value and one index");
                    break;
                }
                auto *base_type = instruction->operand(0u) == nullptr ?
                                      nullptr :
                                      instruction->operand(0u)->type();
                if (base_type != result_type) {
                    _error(function, block, instruction,
                           luisa::format("INSERT produces '{}' but its base is '{}'",
                                         result_type->description(),
                                         base_type == nullptr ?
                                             "<null>" :
                                             base_type->description()));
                    break;
                }
                luisa::vector<const xir::Value *> indices;
                for (auto i = 2u; i < instruction->operand_count(); ++i) {
                    indices.emplace_back(instruction->operand(i));
                }
                auto dynamic = false;
                for (auto *index_value : indices) {
                    auto index = uint32_t{0u};
                    if (!dxil_constant_index(index_value, index)) { dynamic = true; }
                }
                if (dynamic) {
                    _error(function, block, instruction,
                           "INSERT needs constant indices: a dynamic index into an "
                           "SSA aggregate has no writable register image; store the "
                           "aggregate into local memory and index it there");
                    break;
                }
                auto walk = DxilAggregateWalk{};
                auto diagnostic = luisa::string{};
                if (!plan_aggregate_index(base_type,
                                          luisa::span<const xir::Value *const>{
                                              indices.data(), indices.size()},
                                          nullptr, DxilLayoutKind::Physical,
                                          walk, diagnostic)) {
                    _error(function, block, instruction,
                           luisa::format("invalid INSERT index path: {}", diagnostic));
                    break;
                }
                auto *value = instruction->operand(1u);
                if (value == nullptr || value->type() != walk.pointee) {
                    _error(function, block, instruction,
                           luisa::format("INSERT value has type '{}' but the indexed "
                                         "member is '{}'",
                                         value == nullptr ? "<null>" :
                                                            value->type()->description(),
                                         walk.pointee == nullptr ?
                                             "<null>" :
                                             walk.pointee->description()));
                }
                break;
            }

// -------------------------------------------------------------------
    {
// M2c: complete math / matrix / mixed-dot shape contract
// -------------------------------------------------------------------
// Every helper below is a *shape* rule, not a support decision: the op
// itself is classified SUPPORTED above, and a construct that does not
// have one of the documented shapes is rejected here so the emitter can
// never produce a legal-but-different lowering.
auto element_of = [](const Type *type) noexcept { return dxil_scalar_element(type); };
auto lanes_of = [](const Type *type) noexcept { return dxil_lane_count(type); };
// M4d-2: the software `bfloat16` payload (an `i16` register image) takes the
// same math surface as binary16/binary32: the emitter widens it to binary32,
// runs the documented sequence there and narrows back once.
auto is_math_float = [](const Type *element) noexcept {
    return element != nullptr && element->is_float() &&
           (element->is_float16() || element->is_float32() ||
            element->is_bfloat16());
};
// A matrix element must be a *native* DXIL float: there is no BF16 matrix
// form (`bfloat16` has no `f16`/`f32` DXIL type to widen a column from).
auto is_matrix_float = [](const Type *element) noexcept {
    return element != nullptr && element->is_float() &&
           !element->is_bfloat16();
};
auto require_operand = [&](size_t index) noexcept -> const Type * {
    auto *operand = instruction->operand(index);
    return operand == nullptr ? nullptr : operand->type();
};
auto error_shape = [&](luisa::string message) noexcept {
    _error(function, block, instruction, std::move(message));
};
auto require_element_wise = [&](bool float_only) noexcept {
    auto *element = element_of(result_type);
    if (element == nullptr) {
        error_shape(luisa::format("arithmetic op '{}' needs a scalar element type",
                                 xir::to_string(op)));
        return;
    }
    if (float_only && !element->is_float()) {
        error_shape(luisa::format("arithmetic op '{}' needs a floating-point element "
                                 "type but the instruction produces '{}'",
                                 xir::to_string(op), result_type->description()));
        return;
    }
    for (auto index = size_t{0u}; index < instruction->operand_count(); ++index) {
        auto *operand_type = require_operand(index);
        if (operand_type != result_type) {
            error_shape(luisa::format("arithmetic op '{}' operand {} has type '{}' but "
                                     "the instruction produces '{}'",
                                     xir::to_string(op), index,
                                     operand_type == nullptr ? "<null>" :
                                                               operand_type->description(),
                                     result_type->description()));
        }
    }
};
switch (op) {
    case xir::ArithmeticOp::ALL:
    case xir::ArithmeticOp::ANY: {
        // Lane-wise `And`/`Or` reduction of a `bool`/`boolN` operand, not a
        // wave operation.
        if (!result_type->is_bool()) {
            error_shape(luisa::format("arithmetic op '{}' must produce a bool, not '{}'",
                                     xir::to_string(op), result_type->description()));
        }
        auto *operand_type = require_operand(0u);
        if (operand_type == nullptr || !operand_type->is_bool_vector()) {
            error_shape(luisa::format("arithmetic op '{}' needs a bool or bool-vector "
                                     "operand, not '{}'",
                                     xir::to_string(op),
                                     operand_type == nullptr ? "<null>" :
                                                               operand_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::CLZ:
    case xir::ArithmeticOp::CTZ:
    case xir::ArithmeticOp::POPCOUNT:
    case xir::ArithmeticOp::REVERSE: {
        // The generic XIR contract of this family is 32-bit unsigned scalars and
        // vectors only; the native profile serves exactly that shape.
        auto *element = element_of(result_type);
        if (element == nullptr || !element->is_uint32()) {
            error_shape(luisa::format("arithmetic op '{}' needs a uint32/unint32-vector "
                                     "result, not '{}'",
                                     xir::to_string(op), result_type->description()));
            break;
        }
        require_element_wise(false);
        break;
    }
    case xir::ArithmeticOp::BINARY_ROTATE_LEFT:
    case xir::ArithmeticOp::BINARY_ROTATE_RIGHT: {
        auto *element = element_of(result_type);
        if (element == nullptr || !(element->is_int() || element->is_uint())) {
            error_shape(luisa::format("arithmetic op '{}' needs an integer result, not '{}'",
                                     xir::to_string(op), result_type->description()));
            break;
        }
        auto *shift_type = require_operand(1u);
        auto *shift_element = element_of(shift_type);
        if (shift_element == nullptr ||
            !(shift_element->is_int() || shift_element->is_uint()) ||
            dxil_lane_count(shift_type) != lanes_of(result_type)) {
            error_shape(luisa::format("arithmetic op '{}' needs an integer shift operand "
                                     "of the same shape, not '{}'",
                                     xir::to_string(op),
                                     shift_type == nullptr ? "<null>" :
                                                             shift_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::ISNAN:
    case xir::ArithmeticOp::ISINF: {
        auto *operand_type = require_operand(0u);
        auto *element = element_of(operand_type);
        if (element == nullptr || !element->is_float()) {
            error_shape(luisa::format("arithmetic op '{}' needs a floating-point "
                                     "operand, not '{}'",
                                     xir::to_string(op),
                                     operand_type == nullptr ? "<null>" :
                                                               operand_type->description()));
            break;
        }
        if (!(result_type->is_bool() || result_type->is_bool_vector()) ||
            lanes_of(result_type) != lanes_of(operand_type)) {
            error_shape(luisa::format("arithmetic op '{}' must produce a matching "
                                     "bool/bool-vector, not '{}'",
                                     xir::to_string(op), result_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::SATURATE:
    case xir::ArithmeticOp::LERP:
    case xir::ArithmeticOp::STEP:
    case xir::ArithmeticOp::SMOOTHSTEP:
    case xir::ArithmeticOp::FMA:
    case xir::ArithmeticOp::COPYSIGN:
    case xir::ArithmeticOp::NORMALIZE:
    case xir::ArithmeticOp::FACEFORWARD:
    case xir::ArithmeticOp::REFLECT:
    case xir::ArithmeticOp::ERF:
    case xir::ArithmeticOp::ERFC:
    case xir::ArithmeticOp::EXPM1:
    case xir::ArithmeticOp::EXP:
    case xir::ArithmeticOp::EXP2:
    case xir::ArithmeticOp::EXP10:
    case xir::ArithmeticOp::LOG:
    case xir::ArithmeticOp::LOG2:
    case xir::ArithmeticOp::LOG10:
    case xir::ArithmeticOp::SIN:
    case xir::ArithmeticOp::COS:
    case xir::ArithmeticOp::TAN:
    case xir::ArithmeticOp::ASIN:
    case xir::ArithmeticOp::ACOS:
    case xir::ArithmeticOp::ATAN:
    case xir::ArithmeticOp::ATAN2:
    case xir::ArithmeticOp::SINH:
    case xir::ArithmeticOp::COSH:
    case xir::ArithmeticOp::TANH:
    case xir::ArithmeticOp::ASINH:
    case xir::ArithmeticOp::ACOSH:
    case xir::ArithmeticOp::ATANH:
    case xir::ArithmeticOp::POW: require_element_wise(true); break;
    case xir::ArithmeticOp::SQRT:
    case xir::ArithmeticOp::RSQRT:
    case xir::ArithmeticOp::CEIL:
    case xir::ArithmeticOp::FLOOR:
    case xir::ArithmeticOp::TRUNC:
    case xir::ArithmeticOp::RINT:
    case xir::ArithmeticOp::ROUND:
    case xir::ArithmeticOp::FRACT: {
        // `dx.op.unary` holds the half/float rounding and `Sqrt`/`Rsqrt`
        // overloads only: binary64 has no native form.
        if (!is_math_float(element_of(result_type))) {
            error_shape(luisa::format("arithmetic op '{}' needs a binary16 or binary32 "
                                     "result (DXIL has no double-precision form), not '{}'",
                                     xir::to_string(op), result_type->description()));
            break;
        }
        require_element_wise(true);
        break;
    }
    case xir::ArithmeticOp::POW_INT: {
        if (!is_math_float(element_of(result_type))) {
            error_shape(luisa::format("arithmetic op '{}' needs a binary16 or binary32 "
                                     "result, not '{}'",
                                     xir::to_string(op), result_type->description()));
            break;
        }
        auto *base_type = require_operand(0u);
        auto *exponent_type = require_operand(1u);
        auto *exponent_element = element_of(exponent_type);
        if (base_type != result_type || exponent_element == nullptr ||
            !(exponent_element->is_int() || exponent_element->is_uint()) ||
            lanes_of(exponent_type) != lanes_of(result_type)) {
            error_shape(luisa::format("arithmetic op '{}' needs a float base and an "
                                     "integer exponent of the same shape",
                                     xir::to_string(op)));
        }
        break;
    }
    case xir::ArithmeticOp::LDEXP: {
        auto *value_type = require_operand(0u);
        auto *exponent_type = require_operand(1u);
        auto *exponent_element = element_of(exponent_type);
        if (value_type != result_type || !is_math_float(element_of(result_type)) ||
            exponent_element == nullptr ||
            !(exponent_element->is_int() || exponent_element->is_uint()) ||
            lanes_of(exponent_type) != lanes_of(result_type)) {
            error_shape(luisa::format("arithmetic op '{}' needs a binary16/binary32 "
                                     "value and an integer exponent of the same shape",
                                     xir::to_string(op)));
        }
        break;
    }
    case xir::ArithmeticOp::SIN_2PI:
    case xir::ArithmeticOp::COS_2PI: {
        // Cyclic trig is a binary32-only operation in its exact unary shape:
        // the operand and the result are the same float32 scalar or float2/3/4
        // vector. The emitter scales the turn count by an exactly typed 2*pi
        // binary32 constant and evaluates `dx.op.unary` Sin/Cos on it, which is
        // where the half/float-only overload restriction comes from.
        auto *value_type = require_operand(0u);
        auto *element = element_of(result_type);
        if (value_type != result_type ||
            element == nullptr || !element->is_float32()) {
            error_shape(luisa::format(
                "arithmetic op '{}' needs one binary32 scalar/vector operand "
                "and produces the same type, not '{}'",
                xir::to_string(op), result_type->description()));
            break;
        }
        break;
    }
    case xir::ArithmeticOp::SINCOS_2PI: {
        // The scalar (float) -> float2 form: one binary32 angle, two results.
        auto *value_type = require_operand(0u);
        if (result_type != Type::of<float2>() ||
            value_type != Type::of<float>()) {
            error_shape(luisa::format(
                "arithmetic op '{}' needs the exact (float x) -> float2 shape, "
                "not '{}'",
                xir::to_string(op), result_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::CROSS: {
        if (!is_math_float(element_of(result_type)) || lanes_of(result_type) != 3u) {
            error_shape(luisa::format("arithmetic op '{}' needs an exact three-lane "
                                     "float vector, not '{}'",
                                     xir::to_string(op), result_type->description()));
            break;
        }
        require_element_wise(true);
        break;
    }
    case xir::ArithmeticOp::DOT: {
        auto *lhs_type = require_operand(0u);
        auto *rhs_type = require_operand(1u);
        auto *element = element_of(lhs_type);
        if (element == nullptr || !element->is_float() || lhs_type != rhs_type ||
            lanes_of(lhs_type) < 2u || lanes_of(lhs_type) > 4u ||
            result_type != element) {
            error_shape(luisa::format("arithmetic op '{}' needs two equally shaped "
                                     "2/3/4-lane float vectors and produces their "
                                     "scalar element, not '{}'",
                                     xir::to_string(op), result_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::LENGTH:
    case xir::ArithmeticOp::LENGTH_SQUARED: {
        auto *operand_type = require_operand(0u);
        auto *element = element_of(operand_type);
        if (!is_math_float(element) || operand_type == nullptr ||
            !operand_type->is_vector() || result_type != element) {
            error_shape(luisa::format("arithmetic op '{}' needs a binary16/binary32 "
                                     "vector and produces its scalar element, not '{}'",
                                     xir::to_string(op), result_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::REDUCE_SUM:
    case xir::ArithmeticOp::REDUCE_PRODUCT:
    case xir::ArithmeticOp::REDUCE_MIN:
    case xir::ArithmeticOp::REDUCE_MAX: {
        auto *operand_type = require_operand(0u);
        auto *element = element_of(operand_type);
        if (element == nullptr || result_type != element ||
            !(operand_type->is_vector() || operand_type->is_scalar())) {
            error_shape(luisa::format("arithmetic op '{}' reduces a scalar or vector "
                                     "operand to its scalar element, not '{}'",
                                     xir::to_string(op), result_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::DOT2ADD: {
        auto *a_type = require_operand(0u);
        auto *b_type = require_operand(1u);
        auto *acc_type = require_operand(2u);
            auto is_half2 = [](const Type *t) noexcept {
                return t != nullptr && t->is_vector() && t->dimension() == 2u &&
                       t->element() != nullptr && t->element()->is_float16();
            };
            if (!is_half2(a_type) || !is_half2(b_type) ||
                acc_type != Type::of<float>() || result_type != Type::of<float>()) {
            error_shape("DOT2ADD requires the exact (half2, half2, float) -> float shape");
        }
        break;
    }
    case xir::ArithmeticOp::DOT4X8:
    case xir::ArithmeticOp::DOT4X8_SU: {
        auto *a_type = require_operand(0u);
        auto *b_type = require_operand(1u);
        auto *acc_type = require_operand(2u);
        if (a_type != Type::of<uint>() || b_type != Type::of<uint>() ||
            acc_type != Type::of<int>() || result_type != Type::of<int>()) {
            error_shape(luisa::format("arithmetic op '{}' requires the exact "
                                     "(uint, uint, int) -> int shape",
                                     xir::to_string(op)));
        }
        break;
    }
    case xir::ArithmeticOp::DOT4X8_U: {
        auto *a_type = require_operand(0u);
        auto *b_type = require_operand(1u);
        auto *acc_type = require_operand(2u);
        if (a_type != Type::of<uint>() || b_type != Type::of<uint>() ||
            acc_type != Type::of<uint>() || result_type != Type::of<uint>()) {
            error_shape("DOT4X8_U requires the exact (uint, uint, uint) -> uint shape");
        }
        break;
    }
    case xir::ArithmeticOp::OUTER_PRODUCT: {
        auto *lhs_type = require_operand(0u);
        auto *rhs_type = require_operand(1u);
        if (result_type == nullptr || !result_type->is_matrix() ||
            lhs_type == nullptr || rhs_type == nullptr ||
            result_type->dimension() < 2u || result_type->dimension() > 4u ||
            !(lhs_type->is_vector() || lhs_type->is_matrix()) ||
            !(rhs_type->is_vector() || rhs_type->is_matrix()) ||
            lanes_of(lhs_type) != result_type->dimension() ||
            lanes_of(rhs_type) != result_type->dimension()) {
            error_shape(luisa::format("arithmetic op '{}' needs two equally sized "
                                     "2/3/4-lane vectors or matrices and produces a "
                                     "matching square matrix, not '{}'",
                                     xir::to_string(op), result_type->description()));
        }
        break;
    }
    case xir::ArithmeticOp::MATRIX_COMP_NEG:
    case xir::ArithmeticOp::MATRIX_TRANSPOSE:
    case xir::ArithmeticOp::MATRIX_DETERMINANT:
    case xir::ArithmeticOp::MATRIX_INVERSE:
    case xir::ArithmeticOp::MATRIX_COMP_ADD:
    case xir::ArithmeticOp::MATRIX_COMP_SUB:
    case xir::ArithmeticOp::MATRIX_COMP_MUL:
    case xir::ArithmeticOp::MATRIX_COMP_DIV:
    case xir::ArithmeticOp::MATRIX_LINALG_MUL: {
        // The per-op shapes are checked (and reported) by `matrix.cpp`; the
        // validator only insists that the operand/result types are declared
        // square matrices with a floating-point element and a legal size.
        auto require_matrix = [&](bool is_result, const Type *type,
                                  size_t index) noexcept {
            if (type == nullptr || !type->is_matrix() ||
                type->dimension() < 2u || type->dimension() > 4u ||
                !is_matrix_float(type->element())) {
                error_shape(luisa::format("arithmetic op '{}' {} {} must be a "
                                         "2x2/3x3/4x4 floating-point matrix, not '{}'",
                                         xir::to_string(op),
                                         is_result ? "result" : "operand",
                                         index,
                                         type == nullptr ? "<null>" :
                                                           type->description()));
            }
        };
        require_matrix(true, result_type, 0u);
        for (auto index = size_t{0u}; index < instruction->operand_count(); ++index) {
            auto *operand_type = require_operand(index);
            if (op == xir::ArithmeticOp::MATRIX_COMP_ADD ||
                op == xir::ArithmeticOp::MATRIX_COMP_SUB ||
                op == xir::ArithmeticOp::MATRIX_COMP_MUL ||
                op == xir::ArithmeticOp::MATRIX_COMP_DIV) {
                if (operand_type != nullptr && operand_type->is_scalar()) {
                    if (op == xir::ArithmeticOp::MATRIX_COMP_DIV && index == 0u) {
                        error_shape("MATRIX_COMP_DIV cannot take a scalar dividend");
                    }
                    continue;
                }
            }
            require_matrix(false, operand_type, index);
        }
        break;
    }
    default: break;
}

        }
            default: break;
        }
        }

    void _validate_cast(const xir::Function *function,
                        const xir::BasicBlock *block,
                        const xir::CastInst *instruction) noexcept {
        auto op = instruction->op();
        auto info = classify_cast_op(op);
        if (!_require_classified(function, block, instruction, "cast op", op, info)) {
            return;
        }
        auto *source = instruction->value();
        auto *source_type = source == nullptr ? nullptr : source->type();
        auto *target_type = instruction->type();
        if (!_require_type(function, block, instruction, source_type, "the cast operand")) {
            return;
        }
        if (!_require_type(function, block, instruction, target_type, "the cast result")) {
            return;
        }
        if (op == xir::CastOp::BITWISE_CAST) {
            // A reinterpretation keeps the physical bit width: either the same lane
            // shape, an exact scalar/2-lane packing, or two aggregates with the same
            // byte size (which the emitter materializes through a physical image).
            auto *target_element = dxil_scalar_element(target_type);
            auto *source_element = dxil_scalar_element(source_type);
            if ((target_element != nullptr && dxil_contains_bool(source_type)) ||
                (target_element != nullptr && dxil_contains_bool(target_type)) ||
                (source_element != nullptr && source_element->is_bool())) {
                _error(function, block, instruction,
                       "BITWISE_CAST cannot reinterpret a boolean value; use "
                       "STATIC_CAST");
                return;
            }
            auto source_layout = DxilTypeLayout{};
            auto target_layout = DxilTypeLayout{};
            auto diagnostic = luisa::string{};
            if (!dxil_type_layout(source_type, DxilLayoutKind::Physical,
                                  source_layout, diagnostic) ||
                !dxil_type_layout(target_type, DxilLayoutKind::Physical,
                                  target_layout, diagnostic)) {
                _error(function, block, instruction,
                       luisa::format("BITWISE_CAST layout failed: {}", diagnostic));
                return;
            }
            if (source_layout.size != target_layout.size) {
                _error(function, block, instruction,
                       luisa::format("BITWISE_CAST from '{}' ({} bytes) to '{}' ({} "
                                     "bytes) changes the physical size",
                                     source_type->description(), source_layout.size,
                                     target_type->description(), target_layout.size));
            }
            return;
        }
        if (dxil_lane_count(source_type) != dxil_lane_count(target_type)) {
            _error(function, block, instruction,
                   luisa::format("cast from '{}' to '{}' changes the lane count, which "
                                 "a STATIC_CAST never does",
                                 source_type->description(),
                                 target_type->description()));
            return;
        }
        if (source_type->is_matrix() || target_type->is_matrix() ||
            source_type->is_array() || source_type->is_cooperative_vector() ||
            target_type->is_array() || target_type->is_cooperative_vector() ||
            source_type->is_structure() || target_type->is_structure()) {
            _error(function, block, instruction,
                   luisa::format("STATIC_CAST between the aggregate types '{}' and '{}' "
                                 "has no defined element-wise conversion",
                                 source_type->description(),
                                 target_type->description()));
        }
    }

    // -----------------------------------------------------------------------
    // M3b: buffer / thread-group atomics, wave operations, barriers, clocks and
    // quad derivatives.
    // -----------------------------------------------------------------------

    // True for a 64-bit integer/float atomic leaf: every one of its DXIL forms is
    // a Shader Model 6.6 64-bit atomic (a float64 value is lowered through its
    // `i64` bit proxy).
    [[nodiscard]] static bool is_64bit_atomic_leaf(const Type *leaf) noexcept {
        if (leaf == nullptr || !leaf->is_scalar()) { return false; }
        return leaf->is_int64() || leaf->is_uint64() || leaf->is_float64();
    }

    void _validate_atomic(const xir::Function *function,
                          const xir::BasicBlock *block,
                          const xir::AtomicInst *atomic) noexcept {
        if (!_require_classified(function, block, atomic, "atomic op", atomic->op(),
                                 classify_atomic_op(atomic->op()))) {
            return;
        }
        // The atomic value is one scalar leaf: vectors, matrices, arrays and
        // structures have no atomic DXIL form.
        auto *leaf = atomic->type();
        if (leaf == nullptr || !leaf->is_scalar()) {
            _error(function, block, atomic,
                   luisa::format("an atomic operation must produce one scalar value, not "
                                 "'{}'",
                                 leaf == nullptr ? "<null>" : leaf->description()));
            return;
        }
        if (!_require_type(function, block, atomic, leaf, "the atomic value")) { return; }
        // M4d-2: there is no DXIL atomic form that takes a BF16 payload (and no
        // widening atomic either), so a `bfloat16` leaf fails closed.
        if (dxil_is_bfloat16(leaf)) {
            _error(function, block, atomic,
                   "a bfloat16 atomic is not supported by the native XIR-to-DXIL "
                   "target: no DXIL atomic form takes a BF16 payload");
            return;
        }
        // 64-bit leaves (including float64, which is lowered through its `i64` bit
        // proxy) need the SM 6.6 64-bit atomic forms.
        if (is_64bit_atomic_leaf(leaf)) {
            if (!_target.max_shader_model.at_least(6u, 6u) ||
                !_target.enable_int64_atomics) {
                _error(function, block, atomic,
                       luisa::format("a {}-bit atomic requires Shader Model 6.6 64-bit "
                                     "atomics, which the native XIR-to-DXIL target does "
                                     "not provide (max_shader_model cs_6_{}, "
                                     "enable_int64_atomics == {})",
                                     dxil_scalar_bit_width(leaf),
                                     _target.max_shader_model.minor,
                                     _target.enable_int64_atomics));
                return;
            }
        }
        auto *base = atomic->base();
        if (base == nullptr) {
            _error(function, block, atomic,
                   "an atomic operation has no base operand");
            return;
        }
        auto *base_type = base->type();
        luisa::vector<const xir::Value *> indices;
        indices.reserve(atomic->index_count());
        for (auto i = size_t{0u}; i < atomic->index_count(); ++i) {
            indices.emplace_back(atomic->operand(1u + i));
        }
        auto diagnostic = luisa::string{};
        if (base_type != nullptr && base_type->is_buffer()) {
            auto *element = buffer_element_type(base_type);
            if (element == nullptr || !_require_type(function, block, atomic, element,
                                                     "the buffer element type")) {
                return;
            }
            if (indices.empty()) {
                _error(function, block, atomic,
                       "an atomic operation on a buffer needs one element index");
                return;
            }
            // The element index selects one buffer element; every further index is
            // the in-element path the shared address walk validates.
            auto walk = DxilAggregateWalk{};
            auto in_element = luisa::span<const xir::Value *const>{
                indices.data() + 1u, indices.size() - 1u};
            if (!plan_aggregate_index(element, in_element, leaf,
                                      DxilLayoutKind::Physical, walk, diagnostic)) {
                _error(function, block, atomic,
                       luisa::format("invalid atomic element index: {}", diagnostic));
                return;
            }
            // A dynamic sub-element index of a structured element is a run-time byte
            // offset inside the DXIL element coordinate, so it is representable as
            // long as every dynamic stride keeps the access aligned: the scaled index
            // must land on a multiple of the atomic access alignment. A sub-word leaf
            // (one or two bytes) still requires four bytes, so that the containing
            // 32-bit word offset `(offset & 3) * 8` stays a compile-time constant.
            // A one-byte element is byte-address arithmetic and needs no such proof.
            if (element->size() != 1u) {
                auto const required_stride_align =
                    (leaf != nullptr && leaf->size() >= 8u) ? 8u : 4u;
                for (auto &&step : walk.steps) {
                    if (!step.dynamic) { continue; }
                    if (step.stride == 0u ||
                        (step.stride % required_stride_align) != 0u) {
                        _error(function, block, atomic,
                               luisa::format("the dynamic sub-element index of the "
                                             "structured buffer element '{}' has a "
                                             "stride of {} byte(s), which is not a "
                                             "multiple of the {}-byte atomic access "
                                             "alignment; use a byte-address buffer or a "
                                             "constant sub-element index",
                                             element->description(), step.stride,
                                             required_stride_align));
                        return;
                    }
                }
            }
            // A sub-word atomic (a 16-bit value or one byte) updates the *containing*
            // 32-bit word, so that word must stay inside one aligned element: a
            // byte-sized element view addresses the word through `address & ~3`, and a
            // bigger element must be a multiple of four bytes wide. Anything else could
            // reach into the neighbouring element or issue a misaligned 32-bit atomic.
            if (dxil_scalar_bit_width(leaf) < 32u && element->size() != 1u &&
                (element->size() % 4u) != 0u) {
                _error(function, block, atomic,
                       luisa::format("the buffer element '{}' is {} byte(s) wide, so the "
                                     "containing 32-bit word of a sub-word atomic cannot "
                                     "be confined to one aligned element; use a "
                                     "byte-address buffer or a 4-byte-multiple element",
                                     element->description(), element->size()));
            }
            return;
        }
        // A thread-group base must be rooted in a SHARED alloca. Private
        // (function-local) objects have no DXIL atomic contract at all: atomics
        // exist only on UAVs and on TGSM memory.
        auto *root = root_lvalue(base);
        if (root == nullptr || !root->isa<xir::AllocaInst>()) {
            _error(function, block, atomic,
                   luisa::format("the atomic base must be a kernel buffer argument or a "
                                 "shared-memory object, not '{}'",
                                 base_type == nullptr ? "<null>" :
                                                        base_type->description()));
            return;
        }
        auto *alloca = static_cast<const xir::AllocaInst *>(root);
        if (!alloca->is_shared()) {
            _error(function, block, atomic,
                   "a private function-local object has no DXIL atomic contract (atomics "
                   "exist only on buffer UAVs and on shared (TGSM) memory)");
            return;
        }
        auto *object_type = alloca->type();
        if (!_require_type(function, block, atomic, object_type,
                           "the shared-memory object type")) {
            return;
        }
        auto walk = DxilAggregateWalk{};
        if (!plan_aggregate_index(object_type, luisa::span<const xir::Value *const>{
                                                  indices.data(), indices.size()},
                                  leaf, DxilLayoutKind::Memory, walk, diagnostic)) {
            _error(function, block, atomic,
                   luisa::format("invalid atomic shared-memory index: {}", diagnostic));
            return;
        }
        // A 64-bit thread-group atomic is the SM 6.6 TGSM 64-bit form, which a
        // device may lack even when it supports 64-bit UAV atomics.
        if (is_64bit_atomic_leaf(leaf) && !_target.enable_int64_group_shared_atomics) {
            _error(function, block, atomic,
                   luisa::format("a 64-bit atomic on shared memory requires the SM 6.6 "
                                 "thread-group 64-bit atomic capability, which the native "
                                 "XIR-to-DXIL target does not provide "
                                 "(enable_int64_group_shared_atomics == false)"));
            return;
        }
        // Even on a capable device the DXIL toolchain has no pointer form for a wider
        // thread-group slot: the TGSM image is 32-bit word granular, a pointer
        // `BitCast` to `i64 addrspace(3)*` is rejected by the DXIL validator
        // (`InstrPtrBitCast`) and a GEP whose source element type differs from the
        // pointee is rejected by LLVM. Fail closed with that exact diagnostic instead
        // of emitting a module the validator would reject.
        if (is_64bit_atomic_leaf(leaf)) {
            _error(function, block, atomic,
                   luisa::format("a {}-bit thread-group atomic has no DXIL pointer form: "
                                 "the TGSM image is 32-bit word granular and neither a "
                                 "pointer bitcast nor a mismatched GEP to a wider slot "
                                 "is legal. Use a buffer UAV atomic instead",
                                 dxil_scalar_bit_width(leaf)));
        }
    }

    [[nodiscard]] static bool is_wave_operation(xir::ThreadGroupOp op) noexcept {
        switch (op) {
            case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER:
            case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK:
            case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH:
            case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL:
            case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH_LESS_EQUAL:
            case xir::ThreadGroupOp::GRAPH_SET_CONDITIONAL:
            case xir::ThreadGroupOp::GRAPH_LAUNCH:
            case xir::ThreadGroupOp::GET_CURRENT_GRAPH_EXEC:
            case xir::ThreadGroupOp::GRAPH_NODE_SET_PARAM:
            case xir::ThreadGroupOp::GRAPH_NODE_SET_GRID_DIM:
            case xir::ThreadGroupOp::GRAPH_NODE_SET_ENABLED:
            case xir::ThreadGroupOp::GRID_DEPENDENCY_SYNCHRONIZE:
            case xir::ThreadGroupOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION:
            case xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
            case xir::ThreadGroupOp::PREFETCH_L2:
            case xir::ThreadGroupOp::SET_MAX_NREG:
            case xir::ThreadGroupOp::SPLIT_BARRIER_WAIT: return false;
            // Both wave/subgroup collectives and the compute quad derivatives
            // (`dx.op.quadOp`) require the device wave-operation capability.
            default: return true;
        }
    }

    // Result-shape contract of one operand that is copied lane by lane.
    void _require_same_shape(const xir::Function *function,
                             const xir::BasicBlock *block,
                             const xir::Instruction *instruction,
                             const Type *operand,
                             luisa::string_view what) noexcept {
        auto *result = instruction->type();
        if (result == nullptr || operand == nullptr) {
            _error(function, block, instruction,
                   luisa::format("{} has no operand or result type", what));
            return;
        }
        if (result->is_matrix() || result->is_array() || result->is_cooperative_vector() || result->is_structure()) {
            _error(function, block, instruction,
                   luisa::format("{} cannot produce the aggregate type '{}'",
                                 what, result->description()));
            return;
        }
        if (dxil_lane_count(result) != dxil_lane_count(operand)) {
            _error(function, block, instruction,
                   luisa::format("{} must produce the operand shape '{}', not '{}'",
                                 what, operand->description(), result->description()));
            return;
        }
        auto *result_element = dxil_scalar_element(result);
        auto *operand_element = dxil_scalar_element(operand);
        if (result_element == nullptr || operand_element == nullptr ||
            *result_element != *operand_element) {
            _error(function, block, instruction,
                   luisa::format("{} must produce the operand element type '{}', not '{}'",
                                 what, operand->description(), result->description()));
        }
    }

        // Raster stages share the wave/subgroup/quad lowering with the compute
        // profile, but the DXIL stage mask restricts which operations a vertex or
        // pixel shader may issue (see `is_quad_only_thread_group_op`). The
        // compute-only workgroup barrier fails closed here; the
        // shader-execution-reorder hint stays the documented semantic no-op and
        // everything else goes through `_validate_thread_group` for the
        // operand-shape and `enable_wave_ops` checks.
        void _validate_raster_thread_group(const xir::Function *function,
                                         const xir::BasicBlock *block,
                                         const xir::ThreadGroupInst *group) noexcept {
          auto op = group->op();
          switch (op) {
              case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER:
                  // Scheduling hint only: a semantic no-op in every stage
                  // (raster_stage.h accepts it as such; `_validate_thread_group`
                  // still checks the shape of the optional hint operands).
                  break;
              case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK:
                  _error(function, block, group,
                         "the thread-group barrier (`SYNCHRONIZE_BLOCK`) is not available in a "
                         "raster stage: a vertex/pixel shader has no thread group or TGSM");
                  return;
              default: break;
          }
          if (is_quad_only_thread_group_op(op) && _raster->vertex()) {
              _error(function, block, group,
                     luisa::format("quad operation '{}' is not valid in a DXIL vertex shader: "
                                   "dx.op.quadReadLaneAt/quadOp/quadVote have a "
                                   "pixel/compute-stage-only stage mask",
                                   xir::to_string(op)));
              return;
          }
          _validate_thread_group(function, block, group);
      }

      void _validate_thread_group(const xir::Function *function,
                                const xir::BasicBlock *block,
                                const xir::ThreadGroupInst *group) noexcept {
        auto op = group->op();
        if (!_require_classified(function, block, group, "thread-group op", op,
                                 classify_thread_group_op(op))) {
            return;
        }
          // M4d-1/M4d-2: the 8-bit integers and BF16 payloads are implemented by
          // widening in the emitter (`int8`/`uint8` -> canonical 32-bit image,
          // `bfloat16` -> binary32 for arithmetic/comparison and the 16-bit payload
          // for bit-preserving moves), so they are accepted here. The quantized
          // sub-byte types (`int4`/`fp4`) and FP8 stay explicitly rejected so a
          // packed nibble/byte is never silently mis-lowered as an 8-bit integer.
          if (is_wave_operation(op)) {
              auto contains_quantized_subbyte = [](const Type *type, auto &&self) noexcept -> bool {
                  if (type == nullptr) { return false; }
                  if (type->is_scalar()) { return type->is_quantized(); }
                  if (type->is_vector() || type->is_matrix() ||
                      type->is_array() || type->is_cooperative_vector()) {
                      return self(type->element(), self);
                  }
                  if (type->is_structure()) {
                      for (auto *member : type->members()) {
                          if (self(member, self)) { return true; }
                      }
                  }
                  return false;
              };
              for (auto i = size_t{0u}; i < group->operand_count(); ++i) {
                  auto *value = group->operand(i);
                  auto *type = value == nullptr ? nullptr : value->type();
                  if (contains_quantized_subbyte(type, contains_quantized_subbyte)) {
                      _error(function, block, group,
                             luisa::format("thread-group operation '{}' consumes the "
                                           "sub-byte quantized value '{}'; packed "
                                           "int4/fp4 values have no wave/quad DXIL "
                                           "lowering",
                                           xir::to_string(op), type->description()));
                      return;
                  }
                  // M4d-3: 8-bit float payloads have no DXIL wave/quad overload either;
                  // reject them explicitly instead of letting the emitter fail later.
                  if (type != nullptr && dxil_contains_float8_scalar(type)) {
                      _error(function, block, group,
                             luisa::format("thread-group operation '{}' consumes the FP8 "
                                           "(8-bit float) value '{}'; no wave/quad DXIL "
                                           "intrinsic has an 8-bit float overload",
                                           xir::to_string(op), type->description()));
                      return;
                  }
              }
          }
        // Every wave intrinsic requires a device with wave-operation support.
        if (is_wave_operation(op) && !_target.enable_wave_ops) {
            _error(function, block, group,
                   luisa::format("thread-group operation '{}' is a wave/subgroup "
                                 "intrinsic, but the native XIR-to-DXIL target has "
                                 "enable_wave_ops == false",
                                 xir::to_string(op)));
            return;
        }
        auto operand = [&](size_t index) noexcept -> const Type * {
            auto *value = index < group->operand_count() ? group->operand(index) : nullptr;
            auto *type = value == nullptr ? nullptr : value->type();
            return type;
        };
            auto *result = group->type();
              auto require_bool_scalar = [&](const Type *type, luisa::string_view what) noexcept {
                if (type != nullptr && type->is_bool()) { return true; }
                _error(function, block, group,
                       luisa::format("{} must be a scalar bool, not '{}'", what,
                                     type == nullptr ? "<null>" : type->description()));
                return false;
            };
            auto require_uint32 = [&](const Type *type, luisa::string_view what) noexcept {
                if (type != nullptr && type->is_uint32()) { return true; }
                _error(function, block, group,
                       luisa::format("{} must be a uint32, not '{}'", what,
                                     type == nullptr ? "<null>" : type->description()));
                return false;
            };
            auto require_uint4 = [&](const Type *type, luisa::string_view what) noexcept {
                if (type != nullptr && type->is_uint32_vector() && type->dimension() == 4u) {
                    return true;
                }
                _error(function, block, group,
                       luisa::format("{} must be a uint4, not '{}'", what,
                                     type == nullptr ? "<null>" : type->description()));
                return false;
            };
            // A value operand copied into a same-shaped result (scalar/vector, or
            // scalar/vector/matrix for the lane-copy operations).
            auto require_value = [&](const Type *type, bool allow_matrix, bool allow_bool,
                                     luisa::string_view what) noexcept {
                if (type == nullptr ||
                    !(type->is_scalar() || type->is_vector() ||
                      (allow_matrix && type->is_matrix()))) {
                    _error(function, block, group,
                           luisa::format("{} operand must be a {}scalar or vector, not '{}'",
                                         what, allow_matrix ? "matrix/" : "",
                                         type == nullptr ? "<null>" : type->description()));
                    return false;
                }
                auto *element = type->element();
                if (element == nullptr || (!allow_bool && element->is_bool())) {
                    _error(function, block, group,
                           luisa::format("{} operand must be a numeric scalar or vector, not '{}'",
                                         what, type->description()));
                    return false;
                }
                if (!is_dxil_value_type(type)) {
                    _error(function, block, group,
                           luisa::format("{} value type '{}' is not representable: {}",
                                         what, type->description(),
                                         dxil_type_rejection_reason(type)));
                    return false;
                }
                if (result != type) {
                    _error(function, block, group,
                           luisa::format("{} must reproduce its operand type '{}', not '{}'",
                                         what, type->description(),
                                         result == nullptr ? "<null>" : result->description()));
                }
                return true;
            };
            auto require_integral_value = [&](const Type *type, luisa::string_view what) noexcept {
                if (type == nullptr ||
                    !(type->is_int_or_int_vector() || type->is_uint_or_uint_vector())) {
                    _error(function, block, group,
                           luisa::format("{} operand must be an integer scalar or vector, not '{}'",
                                         what, type == nullptr ? "<null>" : type->description()));
                    return false;
                }
                if (!is_dxil_value_type(type)) {
                    _error(function, block, group,
                           luisa::format("{} value type '{}' is not representable: {}",
                                         what, type->description(),
                                         dxil_type_rejection_reason(type)));
                    return false;
                }
                if (result != type) {
                    _error(function, block, group,
                           luisa::format("{} must reproduce its operand type '{}', not '{}'",
                                         what, type->description(),
                                         result == nullptr ? "<null>" : result->description()));
                }
                return true;
            };
            auto require_cluster_size = [&](size_t operand_index, bool allow_zero,
                                            luisa::string_view what) noexcept {
                uint64_t raw = 0u;
                if (operand_index >= group->operand_count() ||
                    !xir::try_decode_constant_nonnegative_integer(group->operand(operand_index),
                                                                  raw) ||
                    raw > 128u ||
                    (!(allow_zero && raw == 0u) &&
                     (raw == 0u || (raw & (raw - 1u)) != 0u))) {
                    _error(function, block, group,
                           luisa::format("{} cluster size must be a constant power of two in "
                                         "[1, 128]{}",
                                         what, allow_zero ? " (or 0 for the full wave)" : ""));
                    return false;
                }
                return true;
            };
          switch (op) {
            case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER: {
                // Lowered as a documented semantic no-op, so only the shape of the
                // (ignored) hint operands is checked.
                if (group->operand_count() == 2u) {
                    for (auto i = 0u; i < 2u; ++i) {
                        auto *type = operand(i);
                        if (type == nullptr || !type->is_uint32()) {
                            _error(function, block, group,
                                   luisa::format("shader-execution-reorder hint {} must be "
                                                 "a uint32, not '{}'",
                                                 i, type == nullptr ? "<null>" :
                                                                     type->description()));
                        }
                    }
                }
                break;
            }
            case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: break;
            case xir::ThreadGroupOp::PREFETCH_L2:
            case xir::ThreadGroupOp::SET_MAX_NREG:
                // Rejected by classify_thread_group_op above; unreachable.
                break;
            case xir::ThreadGroupOp::RASTER_QUAD_DDX:
            case xir::ThreadGroupOp::RASTER_QUAD_DDY: {
                auto *type = operand(0u);
                if (type == nullptr || !(type->is_scalar() || type->is_vector()) ||
                    type->element() == nullptr ||
                    !(type->element()->is_float16() ||
                      type->element()->is_float32() ||
                      type->element()->is_float64())) {
                    _error(function, block, group,
                           luisa::format("quad derivative operand must be a float16/"
                                         "float32/float64 scalar or vector, not '{}'",
                                         type == nullptr ? "<null>" : type->description()));
                    break;
                }
                _require_same_shape(function, block, group, type, "a quad derivative");
                break;
            }
            case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
            case xir::ThreadGroupOp::WARP_ACTIVE_ALL:
            case xir::ThreadGroupOp::WARP_ACTIVE_ANY: {
                if (op != xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE &&
                    !require_bool_scalar(operand(0u), "the wave vote predicate")) {
                    break;
                }
                if (result == nullptr || !result->is_bool()) {
                    _error(function, block, group,
                           luisa::format("'{}' must produce a scalar bool, not '{}'",
                                         xir::to_string(op),
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                break;
            }
            case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
            case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
            case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS: {
                if (op != xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE &&
                    !require_bool_scalar(operand(0u), "the wave bit-count predicate")) {
                    break;
                }
                if (result == nullptr || !result->is_uint32()) {
                    _error(function, block, group,
                           luisa::format("'{}' must produce a uint32, not '{}'",
                                         xir::to_string(op),
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                break;
            }
            case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK: {
                if (!require_bool_scalar(operand(0u), "the wave ballot predicate")) { break; }
                if (result == nullptr || !result->is_uint32_vector() ||
                    result->dimension() != 4u) {
                    _error(function, block, group,
                           luisa::format("WARP_ACTIVE_BIT_MASK must produce a uint4, not "
                                         "'{}'",
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                break;
            }
            case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL: {
                auto *type = operand(0u);
                if (type == nullptr || !(type->is_scalar() || type->is_vector())) {
                    _error(function, block, group,
                           luisa::format("WARP_ACTIVE_ALL_EQUAL operand must be a scalar or "
                                         "vector, not '{}'",
                                         type == nullptr ? "<null>" : type->description()));
                    break;
                }
                // One bool per lane: a scalar result for a scalar operand, a `boolN` for
                // an N-lane vector.
                auto lanes = dxil_lane_count(type);
                auto result_ok = result != nullptr &&
                                 (lanes <= 1u ?
                                      result->is_bool() :
                                      (result->is_bool_vector() &&
                                       result->dimension() == lanes));
                if (!result_ok) {
                    _error(function, block, group,
                           luisa::format("WARP_ACTIVE_ALL_EQUAL must produce one bool per "
                                         "lane ({}), not '{}'",
                                         lanes,
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                break;
            }
            case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND:
            case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR:
            case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR: {
                auto *type = operand(0u);
                if (type == nullptr || !(type->is_int_or_int_vector() ||
                                         type->is_uint_or_uint_vector())) {
                    _error(function, block, group,
                           luisa::format("'{}' operand must be an integer scalar or vector, "
                                         "not '{}'",
                                         xir::to_string(op),
                                         type == nullptr ? "<null>" : type->description()));
                    break;
                }
                _require_same_shape(function, block, group, type,
                                    "a wave bitwise reduction");
                break;
            }
            case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
            case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
            case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
            case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
            case xir::ThreadGroupOp::WARP_PREFIX_SUM:
            case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT: {
                auto *type = operand(0u);
                auto *element = type == nullptr ? nullptr : type->element();
                if (type == nullptr || !(type->is_scalar() || type->is_vector()) ||
                    element == nullptr || element->is_bool()) {
                    _error(function, block, group,
                           luisa::format("'{}' operand must be a numeric scalar or vector, "
                                         "not '{}'",
                                         xir::to_string(op),
                                         type == nullptr ? "<null>" : type->description()));
                    break;
                }
                _require_same_shape(function, block, group, type,
                                    "a wave arithmetic reduction");
                break;
            }
            case xir::ThreadGroupOp::WARP_READ_LANE: {
                auto *type = operand(0u);
                if (type == nullptr || !is_dxil_value_type(type)) {
                    _error(function, block, group,
                           luisa::format("WARP_READ_LANE value type '{}' is not "
                                         "representable: {}",
                                         type == nullptr ? "<null>" : type->description(),
                                         dxil_type_rejection_reason(type)));
                    break;
                }
                auto *lane = operand(1u);
                if (lane == nullptr || !lane->is_uint32()) {
                    _error(function, block, group,
                           luisa::format("WARP_READ_LANE lane index must be a uint32, not "
                                         "'{}'",
                                         lane == nullptr ? "<null>" : lane->description()));
                }
                if (result != type) {
                    _error(function, block, group,
                           luisa::format("WARP_READ_LANE must reproduce its operand type "
                                         "'{}', not '{}'",
                                         type->description(),
                                         result == nullptr ? "<null>" :
                                                             result->description()));
                }
                break;
            }
              case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE: {
                  auto *type = operand(0u);
                  if (type == nullptr || !is_dxil_value_type(type)) {
                      _error(function, block, group,
                             luisa::format("WARP_READ_FIRST_ACTIVE_LANE value type '{}' is not "
                                           "representable: {}",
                                           type == nullptr ? "<null>" : type->description(),
                                           dxil_type_rejection_reason(type)));
                      break;
                  }
                  if (result != type) {
                      _error(function, block, group,
                             luisa::format("WARP_READ_FIRST_ACTIVE_LANE must reproduce its "
                                           "operand type '{}', not '{}'",
                                           type->description(),
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              // -----------------------------------------------------------------
              // Tier 1 subgroup / warp operations
              // -----------------------------------------------------------------
              case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP: {
                  if (group->operand_count() != 0u || result != nullptr) {
                      _error(function, block, group,
                             "SYNCHRONIZE_SUBGROUP takes no operands and produces no result");
                  }
                  break;
              }
              case xir::ThreadGroupOp::WARP_BROADCAST:
              case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
              case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
              case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN: {
                  if (group->operand_count() != 2u) {
                      _error(function, block, group,
                             luisa::format("'{}' expects (value, uint) operands",
                                           xir::to_string(op)));
                      break;
                  }
                  (void)require_value(operand(0u), true, true, xir::to_string(op));
                  (void)require_uint32(operand(1u), "the wave shuffle/broadcast lane/delta");
                  break;
              }
              case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE: {
                  if (!require_bool_scalar(operand(0u), "the inclusive prefix bit-count predicate")) {
                      break;
                  }
                  if (result == nullptr || !result->is_uint32()) {
                      _error(function, block, group,
                             luisa::format("'{}' must produce a uint32, not '{}'",
                                           xir::to_string(op),
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
              case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE: {
                  (void)require_value(operand(0u), false, false, xir::to_string(op));
                  break;
              }
              case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE: {
                  if (group->operand_count() != 0u) {
                      _error(function, block, group,
                             "WARP_LAST_ACTIVE_LANE takes no operands");
                      break;
                  }
                  if (result == nullptr || !result->is_uint32()) {
                      _error(function, block, group,
                             luisa::format("WARP_LAST_ACTIVE_LANE must produce a uint32, not '{}'",
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB: {
                  if (!require_uint4(operand(0u), "the ballot find-MSB mask")) { break; }
                  if (result == nullptr || !result->is_uint32()) {
                      _error(function, block, group,
                             luisa::format("WARP_BALLOT_FIND_MSB must produce a uint32, not '{}'",
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT: {
                  if (!require_uint4(operand(0u), "the ballot bit-extract mask")) { break; }
                  (void)require_uint32(operand(1u), "the ballot bit-extract lane");
                  if (result == nullptr || !result->is_bool()) {
                      _error(function, block, group,
                             luisa::format("WARP_BALLOT_BIT_EXTRACT must produce a bool, not '{}'",
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              case xir::ThreadGroupOp::WARP_INVERSE_BALLOT: {
                  if (!require_uint4(operand(0u), "the inverse ballot mask")) { break; }
                  if (result == nullptr || !result->is_bool()) {
                      _error(function, block, group,
                             luisa::format("WARP_INVERSE_BALLOT must produce a bool, not '{}'",
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              // -----------------------------------------------------------------
              // Tier 2 subgroup / warp operations
              // -----------------------------------------------------------------
              case xir::ThreadGroupOp::WARP_MATCH_ANY: {
                  if (group->operand_count() != 1u) {
                      _error(function, block, group,
                             "WARP_MATCH_ANY expects one (value) operand");
                      break;
                  }
                  auto *type = operand(0u);
                  if (type == nullptr || !(type->is_scalar() || type->is_vector()) ||
                      !is_dxil_value_type(type)) {
                      _error(function, block, group,
                             luisa::format("WARP_MATCH_ANY operand must be a representable "
                                           "scalar or vector, not '{}'",
                                           type == nullptr ? "<null>" : type->description()));
                      break;
                  }
                  if (!require_uint4(result, "the WARP_MATCH_ANY result")) { break; }
                  break;
              }
              case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
              case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT: {
                  if (group->operand_count() != 2u) {
                      _error(function, block, group,
                             luisa::format("'{}' expects (value, uint4 mask) operands",
                                           xir::to_string(op)));
                      break;
                  }
                  (void)require_value(operand(0u), false, false, xir::to_string(op));
                  (void)require_uint4(operand(1u), "the multi-prefix mask");
                  break;
              }
              case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
              case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
              case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR: {
                  if (group->operand_count() != 2u) {
                      _error(function, block, group,
                             luisa::format("'{}' expects (value, uint4 mask) operands",
                                           xir::to_string(op)));
                      break;
                  }
                  (void)require_integral_value(operand(0u), xir::to_string(op));
                  (void)require_uint4(operand(1u), "the multi-prefix mask");
                  break;
              }
              case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS: {
                  if (group->operand_count() != 2u) {
                      _error(function, block, group,
                             "WARP_MULTI_PREFIX_COUNT_BITS expects (bool, uint4 mask) operands");
                      break;
                  }
                  if (!require_bool_scalar(operand(0u), "the multi-prefix bit-count predicate")) {
                      break;
                  }
                  (void)require_uint4(operand(1u), "the multi-prefix mask");
                  if (result == nullptr || !result->is_uint32()) {
                      _error(function, block, group,
                             luisa::format("WARP_MULTI_PREFIX_COUNT_BITS must produce a uint32, "
                                           "not '{}'",
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
              case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
              case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
              case xir::ThreadGroupOp::WARP_CLUSTERED_MAX: {
                  if (group->operand_count() != 2u) {
                      _error(function, block, group,
                             luisa::format("'{}' expects (value, literal cluster_size) operands",
                                           xir::to_string(op)));
                      break;
                  }
                  (void)require_value(operand(0u), false, false, xir::to_string(op));
                  (void)require_cluster_size(1u, false, xir::to_string(op));
                  break;
              }
              case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
              case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
              case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR: {
                  if (group->operand_count() != 2u) {
                      _error(function, block, group,
                             luisa::format("'{}' expects (value, literal cluster_size) operands",
                                           xir::to_string(op)));
                      break;
                  }
                  (void)require_integral_value(operand(0u), xir::to_string(op));
                  (void)require_cluster_size(1u, false, xir::to_string(op));
                  break;
              }
              case xir::ThreadGroupOp::QUAD_READ_LANE_AT: {
                  if (group->operand_count() != 2u) {
                      _error(function, block, group,
                             "QUAD_READ_LANE_AT expects (value, uint lane_in_quad) operands");
                      break;
                  }
                  (void)require_value(operand(0u), true, true, "QUAD_READ_LANE_AT");
                  (void)require_uint32(operand(1u), "the quad lane index");
                  break;
              }
              case xir::ThreadGroupOp::QUAD_SWAP_X:
              case xir::ThreadGroupOp::QUAD_SWAP_Y:
              case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL: {
                  if (group->operand_count() != 1u) {
                      _error(function, block, group,
                             luisa::format("'{}' expects one (value) operand",
                                           xir::to_string(op)));
                      break;
                  }
                  (void)require_value(operand(0u), true, true, xir::to_string(op));
                  break;
              }
              case xir::ThreadGroupOp::QUAD_ALL:
              case xir::ThreadGroupOp::QUAD_ANY: {
                  if (!require_bool_scalar(operand(0u), "the quad vote predicate")) { break; }
                  if (result == nullptr || !result->is_bool()) {
                      _error(function, block, group,
                             luisa::format("'{}' must produce a scalar bool, not '{}'",
                                           xir::to_string(op),
                                           result == nullptr ? "<null>" :
                                                               result->description()));
                  }
                  break;
              }
              case xir::ThreadGroupOp::WARP_ROTATE: {
                  if (group->operand_count() != 2u && group->operand_count() != 3u) {
                      _error(function, block, group,
                             "WARP_ROTATE expects (value, uint delta[, literal cluster_size]) "
                             "operands");
                      break;
                  }
                  (void)require_value(operand(0u), true, true, "WARP_ROTATE");
                  (void)require_uint32(operand(1u), "the wave rotate delta");
                  if (group->operand_count() == 3u) {
                      (void)require_cluster_size(2u, true, "WARP_ROTATE");
                  }
                  break;
              }
              default: break;
        }
    }

    void _validate_clock(const xir::Function *function,
                         const xir::BasicBlock *block,
                         const xir::ClockInst *clock) noexcept {
        auto *result = clock->type();
        if (result == nullptr || !result->is_uint64()) {
            _error(function, block, clock,
                   luisa::format("a kernel clock must produce a uint64, not '{}'",
                                 result == nullptr ? "<null>" : result->description()));
        }
    }

void _validate_assert(const xir::Function *function,
                              const xir::BasicBlock *block,
                              const xir::AssertInst *assert_inst) noexcept {
        // The condition is the *only* operand of an assertion and it must be one
        // scalar `bool`: the emitter branches on it directly, so any other type would
        // produce an invalid `conditional branch` in the emitted module.
        auto *condition = assert_inst->condition();
        auto *condition_type = condition == nullptr ? nullptr : condition->type();
        if (condition_type == nullptr || !condition_type->is_bool()) {
            _error(function, block, assert_inst,
                   luisa::format("an assertion condition must be a scalar bool, not '{}'",
                                 condition_type == nullptr ?
                                     "<null>" :
                                     condition_type->description()));
        }
    }

    void _validate_print(const xir::Function *function,
                         const xir::BasicBlock *block,
                         const xir::PrintInst *print) noexcept {
        // Every operand becomes one field of the printer payload, so it must be a
        // representable *value* type: resources, custom types and the deferred M4d
        // scalars have no payload layout the host formatter could decode.
        luisa::vector<const Type *> arg_types;
        arg_types.reserve(print->operand_count());
        for (auto i = 0u; i < print->operand_count(); ++i) {
            auto *operand = print->operand(i);
            if (operand == nullptr) {
                _error(function, block, print,
                       luisa::format("print operand {} does not exist", i));
                continue;
            }
            auto *type = operand->type();
            if (!_require_type(function, block, print, type, "print operand")) {
                continue;
            }
            arg_types.emplace_back(type);
        }
        // The exact host-side records size: one `align16(max(align, 4) + size)`
        // record per site, decoded by `ShaderPrintFormatter` from
        // `Type::structure(argument_types)`.
        auto *struct_type = Type::structure(
            luisa::span<const Type *const>{arg_types.data(), arg_types.size()});
        auto align = std::max<size_t>(4u, struct_type->alignment());
        auto record_bytes = (align + struct_type->size() + 15ull) & ~15ull;
        if (record_bytes > kDxPrintBufferCapacityBytes) {
            _error(function, block, print,
                   luisa::format("one print record needs {} byte(s) but the printer "
                                 "payload holds {} byte(s); reduce the number or the "
                                 "size of the printed arguments (an aggregate is "
                                 "passed by value and contributes its whole layout)",
                                 record_bytes, kDxPrintBufferCapacityBytes));
        }
    }

    void _validate_instruction(const xir::Function *function,
                               const xir::BasicBlock *block,
                               const xir::Instruction *instruction) noexcept {
          auto tag = instruction->derived_instruction_tag();
          // analyze_stage already checked the operand/result types and the
          // all-paths depth rule for the raster-only operations, but the
          // wave/quad thread-group surface is validated here against the exact
          // DXIL stage mask (VS/PS wave ops, PS-only quad ops).
          if (_raster && (tag == xir::DerivedInstructionTag::RASTER_DISCARD ||
                          tag == xir::DerivedInstructionTag::THREAD_GROUP)) {
              if (_inside_outlined_callable) {
                  if (tag == xir::DerivedInstructionTag::RASTER_DISCARD && function->type()) {
                      _error(function, block, instruction, "A discard helper must return void.");
                  } else if (tag == xir::DerivedInstructionTag::THREAD_GROUP &&
                             raster::depth_mode(static_cast<const xir::ThreadGroupInst *>(instruction)->op()) != raster::Depth::none) {
                      _error(function, block, instruction, "A depth write cannot remain in an outlined callable.");
                  }
              }
              if (tag == xir::DerivedInstructionTag::THREAD_GROUP) {
                  auto *group = static_cast<const xir::ThreadGroupInst *>(instruction);
                  auto op = group->op();
                  auto fragment_only =
                      raster::depth_mode(op) != raster::Depth::none ||
                      op == xir::ThreadGroupOp::RASTER_QUAD_DDX ||
                      op == xir::ThreadGroupOp::RASTER_QUAD_DDY;
                  if (fragment_only) {
                      if (_raster->vertex()) {
                          _error(function, block, instruction,
                                 luisa::format("thread-group operation '{}' is fragment-only "
                                               "in a raster stage",
                                               xir::to_string(op)));
                      }
                  } else {
                      _validate_raster_thread_group(function, block, group);
                  }
              }
              return;
          }
        auto info = classify_instruction_tag(tag);
        if (!info.known()) {
            _error(function, block, instruction,
                   rejection_message("instruction", tag, info));
            return;
        }
        if (tag == xir::DerivedInstructionTag::ASSERT) {
            // Malformed XIR is rejected in *both* modes: the release no-op policy
            // decides what an assertion lowers to, never whether it is well-formed.
            _validate_assert(function, block,
                             static_cast<const xir::AssertInst *>(instruction));
            if (_release_assertions_are_no_op) {
                // Release lowering policy: assertions are documented no-ops.
                return;
            }
        }
        if (!info.accepted()) {
            _error(function, block, instruction,
                   rejection_message("instruction", tag, info));
            return;
        }
        switch (tag) {
            case xir::DerivedInstructionTag::ALLOCA: {
                auto *alloca = static_cast<const xir::AllocaInst *>(instruction);
                auto op = alloca->op();
                if (!_require_classified(function, block, instruction, "alloca op", op,
                                         classify_alloca_op(op))) {
                    return;
                }
                // M4c: an opaque ray-query object has no DXIL value type at all;
                // it lives as the `i32` handle of `dx.op.allocateRayQuery` inside
                // one function body, so only a LOCAL object is meaningful.
                if (is_dxil_ray_query_type(alloca->type())) {
                    if (op != xir::AllocaOp::LOCAL) {
                        _error(function, block, instruction,
                               luisa::format("the opaque ray-query object '{}' cannot "
                                             "live in thread-group memory",
                                             alloca->type()->description()));
                    }
                    break;
                }
                (void)_require_type(function, block, instruction, alloca->type(),
                                    "the allocated element");
                break;
            }
            case xir::DerivedInstructionTag::GEP: {
                auto *gep = static_cast<const xir::GEPInst *>(instruction);
                auto *base = gep->base();
                if (base == nullptr) {
                    _error(function, block, instruction, "the GEP has no base operand");
                    return;
                }
                _validate_pointer_operand(function, block, instruction, base, "GEP");
                luisa::vector<const xir::Value *> indices;
                indices.reserve(gep->index_count());
                for (auto i = size_t{0u}; i < gep->index_count(); ++i) {
                    indices.emplace_back(gep->index(i));
                }
                auto walk = DxilAggregateWalk{};
                auto diagnostic = luisa::string{};
                if (!plan_aggregate_index(base->type(),
                                          luisa::span<const xir::Value *const>{
                                              indices.data(), indices.size()},
                                          gep->type(), DxilLayoutKind::Memory,
                                          walk, diagnostic)) {
                    _error(function, block, instruction,
                           luisa::format("invalid aggregate index: {}", diagnostic));
                }
                break;
            }
            case xir::DerivedInstructionTag::LOAD: {
                auto *load = static_cast<const xir::LoadInst *>(instruction);
                if (!_require_type(function, block, instruction, load->type(),
                                   "the loaded value")) {
                    return;
                }
                _validate_pointer_operand(function, block, instruction,
                                          load->variable(), "LOAD");
                break;
            }
            case xir::DerivedInstructionTag::STORE: {
                auto *store = static_cast<const xir::StoreInst *>(instruction);
                // M4c: storing a query initializer into its LOCAL object is the
                // *binding* step of the query, not a memory write: DXIL has no
                // ray-query memory form. The lifetime validator proved the stored
                // value is exactly one `RAY_TRACING_QUERY_ALL/ANY` initializer and
                // that the object is a LOCAL alloca, so the shape rule is already
                // enforced and only the pointer operand stays to be checked.
                if (store->value() != nullptr &&
                    is_dxil_ray_query_type(store->value()->type())) {
                    _validate_pointer_operand(function, block, instruction,
                                              store->variable(), "STORE");
                    break;
                }
                if (!_require_type(function, block, instruction,
                                   store->value() == nullptr ? nullptr :
                                                               store->value()->type(),
                                   "the stored value")) {
                    return;
                }
                _validate_pointer_operand(function, block, instruction,
                                          store->variable(), "STORE");
                break;
            }
            case xir::DerivedInstructionTag::ARITHMETIC: {
                _validate_arithmetic(function, block,
                                     static_cast<const xir::ArithmeticInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::CAST: {
                _validate_cast(function, block,
                               static_cast<const xir::CastInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::RESOURCE_READ: {
                _validate_resource_read(function, block,
                                        static_cast<const xir::ResourceReadInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::RESOURCE_WRITE: {
                _validate_resource_write(function, block,
                                         static_cast<const xir::ResourceWriteInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::RESOURCE_QUERY: {
                _validate_resource_query(function, block,
                                         static_cast<const xir::ResourceQueryInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::PHI: {
                _validate_phi(function, block,
                              static_cast<const xir::PhiInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::INDEXED_BRANCH: {
                _validate_indexed_branch(
                    function, block,
                    static_cast<const xir::IndexedBranchInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::CALL: {
                _validate_call(function, block,
                               static_cast<const xir::CallInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::ATOMIC: {
                _validate_atomic(function, block,
                                 static_cast<const xir::AtomicInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::THREAD_GROUP: {
                _validate_thread_group(
                    function, block,
                    static_cast<const xir::ThreadGroupInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::CLOCK: {
                _validate_clock(function, block,
                                static_cast<const xir::ClockInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::PRINT: {
                _validate_print(function, block,
                                static_cast<const xir::PrintInst *>(instruction));
                break;
            }
            // M4c: the stateful inline-ray-query state machine.
            case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ: {
                _validate_ray_query_object_read(
                    function, block,
                    static_cast<const xir::RayQueryObjectReadInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE: {
                _validate_ray_query_object_write(
                    function, block,
                    static_cast<const xir::RayQueryObjectWriteInst *>(instruction));
                break;
            }
            case xir::DerivedInstructionTag::CONDITIONAL_BRANCH: {
                auto *branch =
                    static_cast<const xir::ConditionalBranchInst *>(instruction);
                auto *condition = branch->condition();
                auto *condition_type = condition == nullptr ? nullptr : condition->type();
                if (condition_type == nullptr || !condition_type->is_bool()) {
                    _error(function, block, instruction,
                           luisa::format("conditional branch condition must be a "
                                         "scalar bool, not '{}'",
                                         condition_type == nullptr ? "<null>" :
                                                                     condition_type->description()));
                }
                break;
            }
            default: break;
        }
    }

void _validate_special_registers(const xir::Function *function,
                                       const xir::BasicBlock *block,
                                       const xir::Value *value) noexcept {
          if (value == nullptr) { return; }
          // Operands form a graph, not a tree: a loop-carried PHI (or any
          // instruction used by a PHI that feeds it back) closes a cycle, so the
          // walk must be a visited-set worklist. A recursive walk would overflow
          // the stack on the very first raw-CFG loop.
          luisa::unordered_set<const xir::Value *> visited;
          luisa::vector<const xir::Value *> worklist;
          worklist.emplace_back(value);
          while (!worklist.empty()) {
              auto *current = worklist.back();
              worklist.pop_back();
              if (current == nullptr || !visited.emplace(current).second) {
                  continue;
              }
              switch (current->derived_value_tag()) {
                  case xir::DerivedValueTag::SPECIAL_REGISTER: {
                      auto *reg = static_cast<const xir::SpecialRegister *>(current);
                      auto tag = reg->derived_special_register_tag();
                      if (_inside_outlined_callable) {
                          _error(function, block, nullptr,
                                 luisa::format("special register '{}' is read inside an "
                                               "outlined callable; a callable using "
                                               "dispatch/thread builtins must be inlined "
                                               "before the native DXIL handoff",
                                               xir::to_string(tag)));
                          continue;
                      }
                        auto info = classify_special_register_tag(tag);
                        if (_raster) {
                            // `analyze_stage` admits only the stage-valid raster special
                            // registers; the compute-only registers have no VS/PS DXIL
                            // contract at all, so fail closed with an exact reason instead
                            // of letting emission reach an illegal compute instruction.
                            switch (tag) {
                                case xir::DerivedSpecialRegisterTag::THREAD_ID:
                                case xir::DerivedSpecialRegisterTag::BLOCK_ID:
                                case xir::DerivedSpecialRegisterTag::DISPATCH_ID:
                                case xir::DerivedSpecialRegisterTag::BLOCK_SIZE:
                                case xir::DerivedSpecialRegisterTag::DISPATCH_SIZE:
                                    _error(function, block, nullptr,
                                           luisa::format("special register '{}' is compute-only and "
                                                         "has no DXIL vertex/pixel stage equivalent",
                                                         xir::to_string(tag)));
                                    continue;
                                case xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT:
                                case xir::DerivedSpecialRegisterTag::SUBGROUP_ID:
                                    // `dx.op.getGroupWaveIndex/Count` (SM 6.10) has a
                                    // Compute|Mesh|Amplification|Node stage mask, and the
                                    // portable fallback relies on
                                    // `FlattenedThreadIdInGroup` / `numthreads`, neither of
                                    // which exists in a vertex or pixel shader.
                                    _error(function, block, nullptr,
                                           luisa::format("special register '{}' is compute-only in "
                                                         "DXIL: group-relative wave queries and "
                                                         "SV_GroupIndex/numthreads do not exist in a "
                                                         "vertex or pixel shader",
                                                         xir::to_string(tag)));
                                    continue;
                                case xir::DerivedSpecialRegisterTag::RASTER_OBJECT_ID:
                                case xir::DerivedSpecialRegisterTag::RASTER_BARYCENTRICS:
                                case xir::DerivedSpecialRegisterTag::RASTER_FRONT_FACING:
                                case xir::DerivedSpecialRegisterTag::RASTER_BASE_INSTANCE:
                                    // Supplied from the raster signature prologue; the
                                    // raster stage analyzer already checked the stage rules.
                                    info = supported();
                                    break;
                                default: break;
                            }
                            if (tag == xir::DerivedSpecialRegisterTag::RASTER_BASE_INSTANCE &&
                                !_raster->vertex()) {
                                _error(function, block, nullptr,
                                       "special register 'base_instance' is vertex-only in a "
                                       "raster stage");
                                continue;
                            }
                            if ((tag == xir::DerivedSpecialRegisterTag::RASTER_FRONT_FACING ||
                                 tag == xir::DerivedSpecialRegisterTag::RASTER_BARYCENTRICS) &&
                                _raster->vertex()) {
                                _error(function, block, nullptr,
                                       luisa::format("special register '{}' is fragment-only in a "
                                                     "raster stage",
                                                     xir::to_string(tag)));
                                continue;
                            }
                        }
                        if (!_require_classified(function, block, nullptr,
                                                 "special register", tag, info)) {
                            continue;
                        }
                        if ((tag == xir::DerivedSpecialRegisterTag::WARP_LANE_ID ||
                             tag == xir::DerivedSpecialRegisterTag::WARP_SIZE ||
                             tag == xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT ||
                             tag == xir::DerivedSpecialRegisterTag::SUBGROUP_ID ||
                             tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ ||
                             tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GE ||
                             tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GT ||
                             tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LE ||
                             tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT) &&
                            !_target.enable_wave_ops) {
                            _error(function, block, nullptr,
                                   luisa::format("special register '{}' is a wave "
                                                 "intrinsic, but the native XIR-to-DXIL "
                                                 "target has enable_wave_ops == false",
                                                 xir::to_string(tag)));
                            continue;
                        }
                        auto *type = reg->type();
                        auto expects_uint3 =
                            tag == xir::DerivedSpecialRegisterTag::THREAD_ID ||
                            tag == xir::DerivedSpecialRegisterTag::BLOCK_ID ||
                            tag == xir::DerivedSpecialRegisterTag::DISPATCH_ID ||
                            tag == xir::DerivedSpecialRegisterTag::BLOCK_SIZE ||
                            tag == xir::DerivedSpecialRegisterTag::DISPATCH_SIZE;
                          auto expects_uint4 =
                              tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ ||
                              tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GE ||
                              tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GT ||
                              tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LE ||
                              tag == xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT;
                          auto expects_bool =
                              tag == xir::DerivedSpecialRegisterTag::RASTER_FRONT_FACING;
                          auto expects_float3 =
                              tag == xir::DerivedSpecialRegisterTag::RASTER_BARYCENTRICS;
                          auto ok = expects_uint4 ?
                                        (type != nullptr && type->is_uint32_vector() &&
                                         type->dimension() == 4u) :
                                    expects_uint3 ?
                                        (type != nullptr && type->is_uint32_vector() &&
                                         type->dimension() == 3u) :
                                    expects_bool ?
                                        (type != nullptr && type->is_bool()) :
                                    expects_float3 ?
                                        (type != nullptr && type->is_vector() &&
                                         type->dimension() == 3u &&
                                         type->element() != nullptr &&
                                         type->element()->is_float32()) :
                                        (type != nullptr && type->is_uint32());
                      if (!ok) {
                          _error(function, block, nullptr,
                                 luisa::format("special register '{}' has type '{}', which "
                                               "does not match its DXIL contract",
                                               xir::to_string(tag),
                                               type == nullptr ? "<null>" :
                                                                 type->description()));
                      }
                      break;
                  }
                  case xir::DerivedValueTag::CONSTANT:
                  case xir::DerivedValueTag::UNDEFINED: break;
                  case xir::DerivedValueTag::INSTRUCTION: {
                      auto *instruction = static_cast<const xir::Instruction *>(current);
                      for (auto i = 0u; i < instruction->operand_count(); ++i) {
                          worklist.emplace_back(instruction->operand(i));
                      }
                      break;
                  }
                  case xir::DerivedValueTag::ARGUMENT:
                  case xir::DerivedValueTag::FUNCTION:
                  case xir::DerivedValueTag::BASIC_BLOCK: break;
              }
          }
      }

    // Validates the constant operand of a supported instruction: constants must
    // be representable by the M1 type plan, otherwise emission would fail late.
    void _validate_constants(const xir::Function *function,
                             const xir::BasicBlock *block,
                             const xir::Instruction *instruction) noexcept {
        for (auto i = 0u; i < instruction->operand_count(); ++i) {
            auto *operand = instruction->operand(i);
            if (operand == nullptr ||
                operand->derived_value_tag() != xir::DerivedValueTag::CONSTANT) {
                continue;
            }
auto *constant = static_cast<const xir::Constant *>(operand);
              // A `switch` discriminant is an integer constant of the selector's
              // width, so a 64-bit selector constant is legal even though 64-bit
              // values are not part of the general value contract.
              if (instruction->derived_instruction_tag() ==
                      xir::DerivedInstructionTag::INDEXED_BRANCH &&
                  i == xir::IndexedBranchTerminatorInstruction::operand_index_value) {
                  if (!is_dxil_switch_selector_type(constant->type())) {
                      _error(function, block, instruction,
                             luisa::format("the multi-way branch selector constant "
                                           "has type '{}', not an 8/16/32/64-bit "
                                           "integer",
                                           constant->type() == nullptr ?
                                               "<null>" :
                                               constant->type()->description()));
                  }
                  continue;
              }
              if (!is_dxil_value_type(constant->type())) {
                  _error(function, block, instruction,
                         luisa::format("constant operand of type '{}' is not "
                                       "representable in the native DXIL slice",
                                       constant->type() == nullptr ? "<null>" :
                                                                     constant->type()->description()));
                  return;
              }
        }
    }

public:
    DialectValidator(const DxilTarget &target, bool release_assertions_are_no_op,
                     const raster::StageInfo *raster_stage) noexcept
        : _target{target},
          _release_assertions_are_no_op{release_assertions_are_no_op}, _raster{raster_stage} {}

    [[nodiscard]] DxilDialectValidationResult validate(const xir::Module *module) noexcept {
        if (module == nullptr) {
            _error(nullptr, nullptr, nullptr,
                   "cannot validate a null XIR module for native DXIL codegen");
            return std::move(_result);
        }
        // Generic XIR well-formedness is a *whole-module* property: an unused
        // callable or an orphan block that emission never touches must still be
        // a valid definition, otherwise the module is not a legal XIR module.
        auto verification = xir::xir_verify_module(module);
        if (!verification.succeeded()) {
            for (auto &&error : verification.errors) {
                _result.diagnostics.emplace_back(DxilDialectDiagnostic{
                    .function = error.function,
                    .block = error.block,
                    .instruction = error.instruction,
                    .message = luisa::format("generic XIR verification failed: {}",
                                             error.message)});
            }
            return std::move(_result);
        }
        auto target_reason = _target.validate_reason();
        if (!target_reason.empty()) {
            _error(nullptr, nullptr, nullptr,
                   luisa::format("invalid DxilTarget for native DXIL codegen: {}",
                                 target_reason));
            return std::move(_result);
        }
        if (!_target.max_shader_model.is_compute() ||
            !_target.max_shader_model.at_least(6u, 0u)) {
            _error(nullptr, nullptr, nullptr,
                   "the native DXIL compiler emits compute shaders of at least "
                   "shader model 6.0");
            return std::move(_result);
        }

        // From here on only the kernel-reachable contract is validated, so valid
        // but unused definitions (and true orphan blocks) create neither a
        // descriptor nor a dialect error (plan 06 §2).
        const xir::FunctionDefinition *kernel = nullptr;
        for (auto *function : module->function_list()) {
            if (_raster ? function == _raster->entry :
                          function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL) {
                kernel = function->definition();
                break;
            }
        }
        if (kernel == nullptr) {
            _error(nullptr, nullptr, nullptr,
                   "the XIR module has no kernel definition, so no DXIL entry point "
                   "can be emitted");
            return std::move(_result);
        }
        // Kernel argument contract.
        for (auto *argument : kernel->arguments()) {
            if (argument == nullptr) { continue; }
            auto *type = argument->type();
            switch (argument->derived_argument_tag()) {
                case xir::DerivedArgumentTag::VALUE:
                    (void)_require_type(kernel, nullptr, nullptr, type,
                                        "the kernel argument");
                    break;
case xir::DerivedArgumentTag::RESOURCE: {
                      if (type == nullptr) {
                          _error(kernel, nullptr, nullptr,
                                 "a kernel resource argument has no type; the native "
                                 "XIR-to-DXIL profile can only bind buffers, "
                                 "textures, bindless arrays and acceleration "
                                 "structures");
                          break;
                      }
                      if (type->is_bindless_array()) {
                          if (!_target.enable_bindless) {
                              _error(kernel, nullptr, nullptr,
                                  luisa::format("kernel argument '{}' is a bindless array, but the "
                                                "native XIR-to-DXIL target has enable_bindless == "
                                                "false",
                                                type->description()));
                          }
                          break;
                      }
                      if (type->is_texture()) {
                          auto *element = type->element();
                          if (element == nullptr || !_require_type(
                                                        kernel, nullptr, nullptr, element,
                                                        "the kernel texture element type")) {
                              break;
                          }
                          if (!element->is_float32() && !element->is_int32() &&
                              !element->is_uint32()) {
                              _error(kernel, nullptr, nullptr,
                                     luisa::format("kernel texture argument '{}' has "
                                                   "element type '{}'; a DX texture "
                                                   "channel must be float32, int32 or "
                                                   "uint32",
                                                   type->description(),
                                                   element->description()));
                          }
                          break;
                      }
                      // M4c: a hardware acceleration structure binds the TLAS SRV
                      // plus the `_MeshInst` instance stream, exactly like the legacy
                      // path; the software fallback traversal uses another ABI and is
                      // rejected instead of being bound with the wrong layout.
                      if (type->is_accel()) {
                          if (_target.use_fallback_rtx) {
                              _error(kernel, nullptr, nullptr,
                                     luisa::format("kernel argument '{}' is an "
                                                   "acceleration structure, but the "
                                                   "native XIR-to-DXIL target selected "
                                                   "the software fallback RTX "
                                                   "traversal, whose instance-buffer "
                                                   "ABI differs from the hardware DXR "
                                                   "layout this compiler emits",
                                                   type->description()));
                          }
                          break;
                      }
                      if (!type->is_buffer()) {
                          _error(kernel, nullptr, nullptr,
                                 luisa::format("kernel argument '{}' is a resource "
                                               "the native XIR-to-DXIL profile does not "
                                               "bind; only buffers, textures, bindless "
                                               "arrays and acceleration structures have "
                                               "a descriptor form",
                                               type->description()));
                          break;
                      }
                      auto *element = type->element();
                      if (element != nullptr) {
                          (void)_require_type(kernel, nullptr, nullptr, element,
                                              "the kernel buffer element type");
                      }
                      break;
                  }
                case xir::DerivedArgumentTag::REFERENCE:
                    // M3c: the only reference-shaped kernel parameter the native
                    // DXIL profile exposes is the opaque `IndirectDispatchBuffer`
                    // (bound as a structured UAV); every other reference parameter
                    // would need a pointer ABI a kernel entry point does not have.
                    if (!is_indirect_dispatch_buffer_type(type)) {
                        _error(kernel, nullptr, nullptr,
                               luisa::format("kernel argument '{}' is a reference "
                                             "argument; a kernel entry point can only "
                                             "take the opaque "
                                             "LC_IndirectDispatchBuffer by reference",
                                             type == nullptr ? "<null>" :
                                                               type->description()));
                    }
                    break;
            }
        }
        auto blocks = collect_reachable_blocks(kernel);
        if (blocks.empty()) {
            _error(kernel, nullptr, nullptr,
                   "the kernel has no reachable basic block, so no entry body can be "
                   "emitted");
            return std::move(_result);
        }
        // Freeze the outlined-callable graph first: the per-call checks below
        // need to know which callables are actually reachable, and a recursive
        // reachable graph has no DXIL lowering at all.
        _collect_callable_graph(kernel);
        for (auto *block : blocks) {
            if (!block->is_terminated()) {
                _error(kernel, block, nullptr,
                       "a kernel-reachable basic block is not terminated");
            }
            for (auto *instruction : block->instructions()) {
                  _validate_instruction(kernel, block, instruction);
                  _validate_constants(kernel, block, instruction);
                  for (auto i = 0u; i < instruction->operand_count(); ++i) {
                      _validate_special_registers(kernel, block, instruction->operand(i));
                  }
            }
        }
        // M4c: the opaque ray-query representation/lifetime contract of the kernel
        // body. Each reachable *function* owns its queries (the DXIL validator rule
        // `DeclRayQueryInFnSig` forbids a query object in a signature), so the same
        // check runs once per emitted definition below.
        {
            auto lifetime = validate_dxil_ray_query_lifetimes(kernel);
            for (auto &&diagnostic : lifetime.diagnostics) {
                _result.diagnostics.emplace_back(DxilDialectDiagnostic{
                    .function = kernel,
                    .block = diagnostic.block,
                    .instruction = diagnostic.instruction,
                    .message = std::move(diagnostic.message)});
            }
        }
        // Every reachable outlined callable is part of the emitted module, so its
        // own signature and reachable CFG are validated exactly like the kernel's.
        // The iteration order follows the module's function list, which keeps the
        // diagnostic order stable.
        for (auto *function : module->function_list()) {
            if (function->derived_function_tag() != xir::DerivedFunctionTag::CALLABLE) {
                continue;
            }
            auto *callable = static_cast<const xir::CallableFunction *>(function);
            if (_reachable_callables.count(callable) == 0u) { continue; }
            _validate_outlined_callable(callable);
        }
        return std::move(_result);
    }
};

}// namespace

DxilDialectValidationResult
validate_dxil_xir_dialect(const xir::Module *module,
                         const DxilTarget &target,
                         bool release_assertions_are_no_op,
                         const raster::StageInfo *raster_stage) noexcept {
    return DialectValidator{target, release_assertions_are_no_op, raster_stage}.validate(module);
}

}// namespace lc::dxil
