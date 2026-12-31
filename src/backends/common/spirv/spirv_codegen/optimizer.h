#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include <spirv-tools/libspirv.h>

#include "target_feature_mask.h"

namespace lc::spirv {

struct SpirvOptimizerOptions {
    int level{2};
    luisa::string preset;
    // Explicit numeric policy, forwarded from ShaderOption::enable_fast_math.
    // It gates the DECISION to run the two DXC-parity stages that are not
    // bit-exact IEEE transforms: the tail FloatDivOptPass and the
    // post-convergence FMA contraction stage. It does not fold either decision
    // into the emitted module's decorations, and it does not override them:
    // FmaContractionPass still reads NoContraction as a per-instruction veto and
    // still propagates RelaxedPrecision, and strict math is never inferred back
    // from those decorations.
    bool enable_fast_math{false};
    // Output form of the post-convergence contraction stage, forwarded from
    // SpirvTargetFeatures::shader_fma_float32. True selects OpFmaKHR
    // (SPV_KHR_fma), false selects GLSL.std.450 Fma; this mirrors DXC's
    // useKhrFma argument.
    bool use_khr_fma{false};
    bool protect_quad_operations{false};
    // Identity used by the on-error artifact dump (see dump.h). A failed stage
    // writes `spv_error_<debug_name>.<debug_hash>.<stage>.spvasm`/`.spv`, so the
    // kernel that produced a rejected module stays identifiable on disk. The
    // fields are appended (not interleaved) so every existing aggregate
    // initializer keeps working, and they default to a kernel-less identity for
    // direct unit-test calls of `optimize_spirv`.
    luisa::string debug_name{"spirv"};
    uint64_t debug_hash{0};
    // SPIR-V target environment used by the optimizer and by the commit
    // validator. Defaults to Vulkan 1.2 so ordinary shaders keep their existing
    // version contract; modules that require newer SPIR-V versions pass the
    // matching environment explicitly.
    spv_target_env target_env{SPV_ENV_VULKAN_1_2};
};

struct SpirvOptimizerReport {
    int requested_level{2};
    luisa::string requested_preset;
    luisa::string effective_preset;
    luisa::string diagnostics;
    size_t input_word_count{0u};
    size_t output_word_count{0u};
    bool attempted{false};
    bool succeeded{true};
    bool changed{false};
    // For `compute` and, since the W0.3 convergence fix, for `full` as well,
    // reports whether the input module carries explicit `Unroll` loop control,
    // which is the only condition that registers the explicit-`Unroll`-only
    // LoopUnrollPass(true). Neither preset registers loop-unroll for a module
    // without explicit `Unroll` loop control.
    bool loop_unroll_registered{false};
    bool capability_trim_registered{false};
    bool output_validated{false};
    // Post-convergence FMA contraction stage: a second optimizer runs
    // CreateFmaContractionPass -> CreateEliminateDeadConstantPass ->
    // CreateCompactIdsPass, once and outside the fixed-point loop, for
    // `compute` and `full` when explicit fast-math policy is enabled.
    // These passes are not part of `registered_passes`, which lists the
    // iterated pipeline only.
    //
    // `fma_contraction_attempted` records that the stage ran; it is therefore
    // true in fast-math mode even when nothing is contractable. Since the
    // contraction pass honors NoContraction and RelaxedPrecision, a successful
    // stage is not proof of a change, so `fma_contraction_applied` is true only
    // when the stage's output bytes differ from the pre-stage optimized bytes.
    // `applied` is cleared whenever the stage itself, or the final validation,
    // rolls the whole optimization back to the caller's input; `attempted`
    // keeps recording that the stage ran.
    bool fma_contraction_attempted{false};
    bool fma_contraction_applied{false};
    // Fixed-point iteration state (capped at <= 5 iterations by default).
    size_t iterations{0u};
    bool converged{false};
    size_t max_iterations{5u};
    // Every registered pass name of the iterated pipeline in registration
    // order (observability).
    luisa::vector<luisa::string> registered_passes;
};

struct SpirvValidationReport {
    luisa::string diagnostics;
    bool valid{false};
    bool has_warning{false};
};

struct SpirvTransformCommitReport {
    luisa::string diagnostics;
    size_t input_word_count{0u};
    size_t candidate_word_count{0u};
    size_t output_word_count{0u};
    bool succeeded{false};
    bool changed{false};
    bool output_validated{false};
};

// Validates a complete SPIR-V module for `env` (default Vulkan 1.2, the
// environment used by this backend). Keeping this beside the optimizer gives
// code generation and cache/AOT loading one validation contract instead of
// subtly different checks at each boundary.
[[nodiscard]] SpirvValidationReport
validate_spirv(const uint32_t *words, size_t word_count,
               spv_target_env env = SPV_ENV_VULKAN_1_2);

// SPIR-V version words (the encoding of the SPIR-V header word 1:
// (major << 16) | (minor << 8)).
inline constexpr uint32_t spirv_version_1_2 = 0x00010200u;
inline constexpr uint32_t spirv_version_1_3 = 0x00010300u;
inline constexpr uint32_t spirv_version_1_6 = 0x00010600u;

  // Per-module minimum SPIR-V version required by the extensions declared in the
  // module, bounded below by the module header and SPIR-V 1.2 (Vulkan 1.2).
  // SPV_QCOM_cooperative_matrix_conversion and
  // SPV_EXT_cooperative_matrix_maintenance1 require 1.3; the NV
  // cooperative-matrix2 family requires 1.6.
[[nodiscard]] uint32_t
spirv_min_version_for_module(const uint32_t *words, size_t word_count) noexcept;

// Selects the optimizer/validator target environment for a minimum SPIR-V
// version. Modules up to SPIR-V 1.5 stay under the default Vulkan 1.2
// environment; SPIR-V 1.6 requires Vulkan 1.3.
[[nodiscard]] spv_target_env
spv_target_env_for_spirv_min_version(uint32_t min_spirv_version) noexcept;

// Transactional boundary for transformed SPIR-V artifacts. The candidate is
// committed only after validation for `env` (default Vulkan 1.2) succeeds;
// otherwise the caller's artifact remains byte-exact and the report retains
// validation diagnostics.
//
// `rejected_candidate`, when given, receives the exact candidate that failed
// validation (moved, never copied) so the caller can write the on-error
// disassembly dump of the bytes the validator rejected. It is left empty on
// success, and passing it changes neither the rollback nor the commit
// semantics.
[[nodiscard]] SpirvTransformCommitReport
validate_and_commit_spirv_transform(
    std::vector<uint32_t> &artifact,
    std::vector<uint32_t> candidate,
    std::vector<uint32_t> *rejected_candidate = nullptr,
    spv_target_env env = SPV_ENV_VULKAN_1_2);

[[nodiscard]] SpirvOptimizerOptions
spirv_optimizer_options_from_environment() noexcept;

[[nodiscard]] SpirvOptimizerReport
optimize_spirv(std::vector<uint32_t> &words,
               SpirvOptimizerOptions options);

// Returns true only when every requested bit has a one-to-one OpCapability
// representation and may therefore defer availability validation to the final
// artifact boundary.
[[nodiscard]] bool spirv_target_feature_is_capability_owned(
    SpirvTargetFeatureMask feature) noexcept;

// Reconciles requirements recorded while emitting instructions with the
// capabilities declared by the final, validated SPIR-V artifact. Capability-
// backed features are owned by the final binary: optimization may remove the
// last instruction that needs one, and the capability-trimming pass may then
// remove its declaration. Requirements that describe runtime layout or other
// semantics not recoverable from OpCapability remain emission-owned.
// This reconciliation happens after lowering; it does not promise that a
// feature-dependent planner can emit an unsupported source operation merely
// because later DCE might remove it.
[[nodiscard]] SpirvTargetFeatureMask
reconcile_spirv_target_features(
    const uint32_t *words, size_t word_count,
    SpirvTargetFeatureMask emitted_requirements,
    SpirvRasterFeatureMask *raster_requirements = nullptr) noexcept;

// Multi-stage artifacts use the union of capability-owned requirements from
// every validated module, while emission-owned requirements are retained once
// from the common artifact contract.
[[nodiscard]] SpirvTargetFeatureMask
reconcile_spirv_target_features(
    luisa::span<const luisa::span<const uint32_t>> modules,
    SpirvTargetFeatureMask emitted_requirements,
    SpirvRasterFeatureMask *raster_requirements = nullptr) noexcept;

// Reconciles capability- and extension-backed v2 subgroup requirements
// recorded during emission against the final, validated SPIR-V artifact.
// Non-capability policy bits (subgroup_rotate_clustered,
// subgroup_uniform_control_flow, maximal_reconvergence, subgroup_clock) remain
// emission-owned.
[[nodiscard]] SpirvTargetFeatureMask2
reconcile_spirv_target_features2(
    const uint32_t *words, size_t word_count,
    SpirvTargetFeatureMask2 emitted_requirements2) noexcept;

[[nodiscard]] SpirvTargetFeatureMask2
reconcile_spirv_target_features2(
    luisa::span<const luisa::span<const uint32_t>> modules,
    SpirvTargetFeatureMask2 emitted_requirements2) noexcept;

}// namespace lc::spirv
