#pragma once

#include <cstdint>

#include <luisa/ast/function.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/module.h>
#include <luisa/xir/op.h>

#include "target.h"

// Native XIR -> DXIL dialect support matrix and validators.
//
// The classification functions below are the *single* operation-level support
// contract of the native XIR-to-DXIL compiler: emission, the dialect validator
// and the host tests all consume the same table, so a construct can never be
// accepted by one and rejected by another. Every function switches explicitly
// on every currently declared XIR enumerator and returns `UNKNOWN` for an
// out-of-range value, so a forged enum can never inherit a support decision
// (plans 05 §2, 06 §2).
namespace lc::raster { struct StageInfo; }
namespace lc::dxil {

namespace xir = luisa::compute::xir;

enum class DxilDialectSupport : uint8_t {
    SUPPORTED,
    SEMANTIC_NO_OP,
    UNSUPPORTED,
    UNKNOWN,
};

struct DxilDialectClassification {
    DxilDialectSupport support{DxilDialectSupport::UNKNOWN};
    luisa::string_view reason;

    [[nodiscard]] constexpr bool accepted() const noexcept {
        return support == DxilDialectSupport::SUPPORTED ||
               support == DxilDialectSupport::SEMANTIC_NO_OP;
    }
    [[nodiscard]] constexpr bool known() const noexcept {
        return support != DxilDialectSupport::UNKNOWN;
    }
};

// ---------------------------------------------------------------------------
// Operation-level support matrix (M1 executable slice)
// ---------------------------------------------------------------------------
//
// Only the constructs the M1 emitter really lowers are `SUPPORTED`. Everything
// else is `UNSUPPORTED` with an actionable reason that names the milestone that
// owns the construct: a silent no-op is never an option, because dropping an
// observable side effect would change shader results.

[[nodiscard]] DxilDialectClassification classify_alloca_op(xir::AllocaOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_arithmetic_op(xir::ArithmeticOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_atomic_op(xir::AtomicOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_cast_op(xir::CastOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_resource_query_op(xir::ResourceQueryOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_resource_read_op(xir::ResourceReadOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_resource_write_op(xir::ResourceWriteOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_thread_group_op(xir::ThreadGroupOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_ray_query_object_read_op(xir::RayQueryObjectReadOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_ray_query_object_write_op(xir::RayQueryObjectWriteOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_autodiff_intrinsic_op(xir::AutodiffIntrinsicOp op) noexcept;
[[nodiscard]] DxilDialectClassification classify_special_register_tag(xir::DerivedSpecialRegisterTag tag) noexcept;
[[nodiscard]] DxilDialectClassification classify_instruction_tag(xir::DerivedInstructionTag tag) noexcept;

// ---------------------------------------------------------------------------
// AST/XIR kernel ABI validation
// ---------------------------------------------------------------------------

enum class DxilXirKernelAbiStatus : uint8_t {
    SUCCESS = 0u,
    NULL_MODULE,
    AST_FUNCTION_IS_NOT_A_KERNEL,
    KERNEL_DEFINITION_COUNT_MISMATCH,
    BLOCK_SIZE_MISMATCH,
    BLOCK_SIZE_OUT_OF_RANGE,
    ARGUMENT_COUNT_MISMATCH,
    ARGUMENT_TYPE_MISMATCH,
    ARGUMENT_KIND_MISMATCH,
    KERNEL_REFERENCE_ARGUMENT_UNSUPPORTED,
    // M3b: the kernel's `allowed_warp_size()` is not a legal DXIL wave size, or the
    // target cannot honour it.
    WAVE_SIZE_OUT_OF_RANGE,
    WAVE_SIZE_UNSUPPORTED_BY_TARGET,
};

struct DxilXirKernelAbiValidationResult {
    DxilXirKernelAbiStatus status{DxilXirKernelAbiStatus::SUCCESS};
    size_t argument_index{~size_t{0u}};
    luisa::string diagnostic;

    [[nodiscard]] bool succeeded() const noexcept {
        return status == DxilXirKernelAbiStatus::SUCCESS;
    }
    [[nodiscard]] explicit operator bool() const noexcept { return succeeded(); }
};

// The two entries receive the source AST function (for the persisted runtime
// ABI metadata: bindings, argument usages, type identity) *and* the transformed
// XIR module (for emission). Validate that the pair still describes exactly one
// identical kernel before either side is consumed by a different subsystem,
// including the kernel's `allowed_warp_size()` (M3b: a legal DXIL wave size that
// the target can really honour).
[[nodiscard]] DxilXirKernelAbiValidationResult
validate_dxil_xir_kernel_abi(luisa::compute::Function ast_kernel,
                            const xir::Module *module,
                            const DxilTarget &target = DxilTarget{}) noexcept;

// ---------------------------------------------------------------------------
// Native dialect validation
// ---------------------------------------------------------------------------

struct DxilDialectDiagnostic {
    const xir::Function *function{nullptr};
    const xir::BasicBlock *block{nullptr};
    const xir::Instruction *instruction{nullptr};
    luisa::string message;
};

struct DxilDialectValidationResult {
    luisa::vector<DxilDialectDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept { return diagnostics.empty(); }
    [[nodiscard]] explicit operator bool() const noexcept { return succeeded(); }
};

// Validates whole-module generic XIR well-formedness first (so even definitions
// and blocks emission never touches are checked), then the narrower native DXIL
// contract for exactly the kernel-reachable definitions/blocks that emission
// consumes. A valid but unused callable therefore cannot create a descriptor or
// a dialect error, while an *invalid* unused definition still fails the generic
// verification stage (plan 06 §2).
//
// `release_assertions_are_no_op` makes the release-build assertion lowering
// policy explicit at the handoff boundary: device assertions have no
// failure-reporting contract in the native profile yet, so they are either
// rejected (debug) or accepted as a documented no-op (release).
[[nodiscard]] DxilDialectValidationResult
validate_dxil_xir_dialect(const xir::Module *module,
                         const DxilTarget &target,
                         bool release_assertions_are_no_op = false,
                         const raster::StageInfo *raster_stage = nullptr) noexcept;

}// namespace lc::dxil