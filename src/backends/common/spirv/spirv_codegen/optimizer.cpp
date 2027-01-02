#include "optimizer.h"

#include "../../dump_artifact.h"
#include "../../env_flag.h"
#include "../../spirv_fma_rewrite.h"
#include "dump.h"
#include "spirv_opt_ext_rewrite.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <utility>

#include <spirv-tools/optimizer.hpp>
#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp11>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/format.h>

namespace lc::spirv {

namespace {

[[nodiscard]] luisa::string effective_preset(
    const SpirvOptimizerOptions &options) noexcept {
    if (!options.preset.empty()) { return options.preset; }
    if (options.level <= 0) { return "none"; }
    if (options.level == 1) { return "lightweight"; }
    if (options.level == 2) { return "compute"; }
    return "full";
}

[[nodiscard]] bool has_unroll_loop_control(
    const uint32_t *words, size_t word_count) noexcept {
    constexpr auto header_word_count = 5u;
    constexpr auto loop_merge_min_word_count = 4u;
    constexpr auto loop_control_word_index = 3u;
    constexpr auto unroll_mask =
        static_cast<uint32_t>(spv::LoopControlMask::Unroll);
    if (words == nullptr || word_count < header_word_count) { return false; }
    for (auto offset = header_word_count; offset < word_count;) {
        auto instruction = words[offset];
        auto instruction_word_count =
            static_cast<size_t>(instruction >> 16u);
        auto opcode = static_cast<spv::Op>(instruction & 0xffffu);
        if (instruction_word_count == 0u ||
            instruction_word_count > word_count - offset) {
            return false;
        }
        if (opcode == spv::Op::OpLoopMerge &&
            instruction_word_count >= loop_merge_min_word_count &&
            (words[offset + loop_control_word_index] & unroll_mask) != 0u) {
            return true;
        }
        offset += instruction_word_count;
    }
    return false;
}

// Records the pass name for report observability and consumes the token.
void register_pass(spvtools::Optimizer &optimizer,
                   SpirvOptimizerReport &report,
                   luisa::string name,
                   spvtools::Optimizer::PassToken pass) {
    report.registered_passes.emplace_back(std::move(name));
    optimizer.RegisterPass(std::move(pass));
}

// LUISA_SPIRV_OPT_MAX_ITERATIONS: fixed-point cap, bounded 1..10, default 5.
// Invalid or out-of-range values keep the default, mirroring the strict
// LUISA_SPIRV_OPT_LEVEL parsing.
[[nodiscard]] size_t
spirv_opt_max_iterations_from_environment() noexcept {
    if (auto env = luisa::get_environment_variable("LUISA_SPIRV_OPT_MAX_ITERATIONS")) {
        char *end = nullptr;
        errno = 0;
        auto value = std::strtol(env->c_str(), &end, 10);
        if (errno == 0 && end != env->c_str() && *end == '\0' &&
            value >= 1 && value <= 10) {
            return static_cast<size_t>(value);
        }
    }
    return 5u;
}

// LUISA_SPIRV_OPT_SROA_LIMIT: ScalarReplacement composite-size limit. Default
// 100 preserves the bounded compute behavior; 0 means unlimited. Values must
// fit the uint32_t factory argument.
[[nodiscard]] uint32_t
spirv_opt_sroa_limit_from_environment() noexcept {
    if (auto env = luisa::get_environment_variable("LUISA_SPIRV_OPT_SROA_LIMIT")) {
        char *end = nullptr;
        errno = 0;
        auto value = std::strtol(env->c_str(), &end, 10);
        if (errno == 0 && end != env->c_str() && *end == '\0' &&
            value >= 0 && value <= std::numeric_limits<int>::max()) {
            return static_cast<uint32_t>(value);
        }
    }
    return 100u;
}

// LUISA_SPIRV_OPT_PASS_FLAGS: optional comma/space separated --pass flags
// appended after the preset (policy #5, -Oconfig-style). Returns false when
// the flag list is present but contains an invalid entry; the caller then
// fails closed and retains the input binary.
[[nodiscard]] bool register_custom_pass_flags(
    spvtools::Optimizer &optimizer, SpirvOptimizerReport &report,
    luisa::string_view flags) noexcept {
    std::vector<std::string> parsed;
    auto text = flags;
    while (true) {
        while (!text.empty() &&
               (text.front() == ' ' || text.front() == '\t' ||
                text.front() == ',')) {
            text.remove_prefix(1u);
        }
        if (text.empty()) { break; }
        auto split = text.find_first_of(" \t,");
        if (split == luisa::string_view::npos) {
            parsed.emplace_back(text);
            break;
        }
        parsed.emplace_back(text.substr(0u, split));
        text.remove_prefix(split);
    }
    if (parsed.empty()) { return true; }
    report.registered_passes.emplace_back(
        luisa::format("custom-pass-flags[{}]", flags));
    return optimizer.RegisterPassesFromFlags(parsed);
}

// `full` is SPIRV-Tools' stock performance pipeline with the three structural
// passes that violate spirv_codegen's invocation-convergence contract removed,
// and with loop-unroll registration gated on explicit `Unroll` control instead
// of the stock unconditional LoopUnrollPass(true) registration.
//
// Why the omissions (see also register_compute_passes below):
// * `wrap-op-kill` rewrites OpKill into an OpDemoteToHelperInvocation region and
//   is meaningless for compute-only modules.
// * `merge-return` restructures every multi-return function into one exit. It
//   runs immediately before exhaustive inlining in the stock pipeline and only
//   exists to enable it; without inlining it just rewrites control flow that
//   the XIR CFG restore already canonicalized.
// * `inline-exhaustive` inlines every call. spirv_codegen emits outlined
//   callables that keep a loop body in one invocation-convergence domain; the
//   inliner re-materializes an early-return callable inside an enclosing loop
//   that contains OpControlBarrier / subgroup collectives, which changes how
//   many invocations reach the barrier and is then rejected (or, worse,
//   mis-executed) by the driver. Exhaustive inlining also inflates register
//   pressure because the callee's locals join the caller's live ranges.
//   `--inline-entry-points-exhaustive` / `--inline-entry-points-opaque` remain
//   available through LUISA_SPIRV_OPT_PASS_FLAGS for explicit A/B experiments.
// * unconditional `loop-unroll` registration: the stock pipeline registers
//   LoopUnrollPass(true) even when no loop carries explicit `Unroll` control.
//   `full` instead registers the same pass as `compute` only when
//   `has_unroll_loop_control()` is true.
void register_full_convergence_safe_passes(spvtools::Optimizer &optimizer,
                                           SpirvOptimizerReport &report,
                                           bool register_loop_unroll) {
    // Structural normalization (skipping wrap-op-kill/merge-return/inline-exhaustive).
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "eliminate-dead-functions",
                  spvtools::CreateEliminateDeadFunctionsPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "private-to-local",
                  spvtools::CreatePrivateToLocalPass());
    // Local memory, aggregates, and scalar SSA. `full` keeps the stock
    // unlimited ScalarReplacement composite-size limit.
    register_pass(optimizer, report, "local-single-block-load-store-elim",
                  spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    register_pass(optimizer, report, "local-single-store-elim",
                  spvtools::CreateLocalSingleStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "scalar-replacement",
                  spvtools::CreateScalarReplacementPass());
    register_pass(optimizer, report, "local-access-chain-convert",
                  spvtools::CreateLocalAccessChainConvertPass());
    register_pass(optimizer, report, "local-single-block-load-store-elim",
                  spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    register_pass(optimizer, report, "local-single-store-elim",
                  spvtools::CreateLocalSingleStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "local-multi-store-elim",
                  spvtools::CreateLocalMultiStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "ccp",
                  spvtools::CreateCCPPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    // Only analyze loops when the input carries explicit Unroll control bits.
    if (register_loop_unroll) {
        register_pass(optimizer, report, "loop-unroll",
                      spvtools::CreateLoopUnrollPass(true));
    }
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "redundancy-elimination",
                  spvtools::CreateRedundancyEliminationPass());
    register_pass(optimizer, report, "combine-access-chains",
                  spvtools::CreateCombineAccessChainsPass());
    // Wave 2a (B01): reuse a dominating load instead of re-issuing it when
    // nothing in between can have written the location. Runs before the
    // value-level cleanup so the redundant loads never reach it.
    register_pass(optimizer, report, "load-cse",
                  spvtools::CreateLoadCSEPass());
    register_pass(optimizer, report, "simplification",
                  spvtools::CreateSimplificationPass());
    // Wave 2a (A13): drop the integer computations whose demanded bits are all
    // known to be zero. Runs after `simplification` so the folded masks and
    // shifts above are already in their cheapest form.
    register_pass(optimizer, report, "bit-tracking-dce",
                  spvtools::CreateBitTrackingDCEPass());
    register_pass(optimizer, report, "scalar-replacement",
                  spvtools::CreateScalarReplacementPass());
    register_pass(optimizer, report, "local-access-chain-convert",
                  spvtools::CreateLocalAccessChainConvertPass());
    register_pass(optimizer, report, "local-single-block-load-store-elim",
                  spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    register_pass(optimizer, report, "local-single-store-elim",
                  spvtools::CreateLocalSingleStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "ssa-rewrite",
                  spvtools::CreateSSARewritePass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "vector-dce",
                  spvtools::CreateVectorDCEPass());
    register_pass(optimizer, report, "dead-insert-elim",
                  spvtools::CreateDeadInsertElimPass());
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "simplification",
                  spvtools::CreateSimplificationPass());
    // Hoist address arithmetic first so load-store-motion sees identical
    // header-defined indices, then hoist common ALU feeding from those loads
    // before if-conversion flattens the remaining pure-ALU diamond.
    register_pass(optimizer, report, "gvn-hoist",
                  spvtools::CreateGVNHoistPass());
    register_pass(optimizer, report, "load-store-motion",
                  spvtools::CreateLoadStoreMotionPass());
    register_pass(optimizer, report, "gvn-hoist",
                  spvtools::CreateGVNHoistPass());
    register_pass(optimizer, report, "if-conversion",
                  spvtools::CreateIfConversionPass());
    register_pass(optimizer, report, "copy-propagate-arrays",
                  spvtools::CreateCopyPropagateArraysPass());
    // Wave 2a (A08): a store that a later same-type store in the same block
    // completely overwrites is dead. Runs after `copy-propagate-arrays` (which
    // is what materializes most of the copy and zero-initialization stores) and
    // before `reduce-load-size`, so the dead stores never feed a load that gets
    // narrowed.
    register_pass(optimizer, report, "dead-store-elim",
                  spvtools::CreateDeadStoreElimPass());
    register_pass(optimizer, report, "reduce-load-size",
                  spvtools::CreateReduceLoadSizePass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "block-merge",
                  spvtools::CreateBlockMergePass());
    register_pass(optimizer, report, "redundancy-elimination",
                  spvtools::CreateRedundancyEliminationPass());
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "block-merge",
                  spvtools::CreateBlockMergePass());
    register_pass(optimizer, report, "simplification",
                  spvtools::CreateSimplificationPass());
}

// Mirrors DXC's RegisterPerformancePasses ordering minus the four structural
// passes covered at XIR level (WrapOpKill, MergeReturn, InlineExhaustive,
// EliminateDeadFunctions), keeping the conditional explicit-Unroll gate and
// bounded sroa_limit, plus safe value-level tail passes (and fast-math-only
// FloatDivOptPass). Target-independent `loop-unswitch` and automatic
// `CreateLoopUnrollPass(false, 0)` are deliberately omitted by default to avoid
// 2^k loop cloning and code blowup; `--loop-unswitch` remains opt-in via
// `LUISA_SPIRV_OPT_PASS_FLAGS`.
void register_compute_passes(spvtools::Optimizer &optimizer,
                             SpirvOptimizerReport &report,
                             bool register_loop_unroll,
                             uint32_t sroa_limit,
                             bool enable_fast_math) {
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "private-to-local",
                  spvtools::CreatePrivateToLocalPass());
    register_pass(optimizer, report, "local-single-block-load-store-elim",
                  spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    register_pass(optimizer, report, "local-single-store-elim",
                  spvtools::CreateLocalSingleStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "scalar-replacement",
                  spvtools::CreateScalarReplacementPass(sroa_limit));
    register_pass(optimizer, report, "local-access-chain-convert",
                  spvtools::CreateLocalAccessChainConvertPass());
    register_pass(optimizer, report, "local-single-block-load-store-elim",
                  spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    register_pass(optimizer, report, "local-single-store-elim",
                  spvtools::CreateLocalSingleStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "local-multi-store-elim",
                  spvtools::CreateLocalMultiStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "ccp",
                  spvtools::CreateCCPPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    // Only analyze loops when the input carries explicit Unroll control bits.
    if (register_loop_unroll) {
        register_pass(optimizer, report, "loop-unroll",
                      spvtools::CreateLoopUnrollPass(true));
    }
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "redundancy-elimination",
                  spvtools::CreateRedundancyEliminationPass());
    register_pass(optimizer, report, "combine-access-chains",
                  spvtools::CreateCombineAccessChainsPass());
    // Wave 2a (B01): reuse a dominating load instead of re-issuing it when
    // nothing in between can have written the location. Runs before the
    // value-level cleanup so the redundant loads never reach it.
    register_pass(optimizer, report, "load-cse",
                  spvtools::CreateLoadCSEPass());
    register_pass(optimizer, report, "simplification",
                  spvtools::CreateSimplificationPass());
    // Wave 2a (A13): drop the integer computations whose demanded bits are all
    // known to be zero. Runs after `simplification` so the folded masks and
    // shifts above are already in their cheapest form.
    register_pass(optimizer, report, "bit-tracking-dce",
                  spvtools::CreateBitTrackingDCEPass());
    register_pass(optimizer, report, "scalar-replacement",
                  spvtools::CreateScalarReplacementPass(sroa_limit));
    register_pass(optimizer, report, "local-access-chain-convert",
                  spvtools::CreateLocalAccessChainConvertPass());
    register_pass(optimizer, report, "local-single-block-load-store-elim",
                  spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    register_pass(optimizer, report, "local-single-store-elim",
                  spvtools::CreateLocalSingleStoreElimPass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "ssa-rewrite",
                  spvtools::CreateSSARewritePass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "vector-dce",
                  spvtools::CreateVectorDCEPass());
    register_pass(optimizer, report, "dead-insert-elim",
                  spvtools::CreateDeadInsertElimPass());
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "simplification",
                  spvtools::CreateSimplificationPass());
    // Hoist address arithmetic first so load-store-motion sees identical
    // header-defined indices, then hoist common ALU feeding from those loads
    // before if-conversion flattens the remaining pure-ALU diamond.
    register_pass(optimizer, report, "gvn-hoist",
                  spvtools::CreateGVNHoistPass());
    register_pass(optimizer, report, "load-store-motion",
                  spvtools::CreateLoadStoreMotionPass());
    register_pass(optimizer, report, "gvn-hoist",
                  spvtools::CreateGVNHoistPass());
    register_pass(optimizer, report, "if-conversion",
                  spvtools::CreateIfConversionPass());
    register_pass(optimizer, report, "copy-propagate-arrays",
                  spvtools::CreateCopyPropagateArraysPass());
    // Wave 2a (A08): a store that a later same-type store in the same block
    // completely overwrites is dead. Runs after `copy-propagate-arrays` (which
    // is what materializes most of the copy and zero-initialization stores) and
    // before `reduce-load-size`, so the dead stores never feed a load that gets
    // narrowed.
    register_pass(optimizer, report, "dead-store-elim",
                  spvtools::CreateDeadStoreElimPass());
    register_pass(optimizer, report, "reduce-load-size",
                  spvtools::CreateReduceLoadSizePass());
    register_pass(optimizer, report, "adce",
                  spvtools::CreateAggressiveDCEPass());
    register_pass(optimizer, report, "block-merge",
                  spvtools::CreateBlockMergePass());
    // SPIRV-Tools' own `RegisterPerformancePasses` (the `full` preset
    // below) deliberately omits LICM: SPIR-V loop-invariant code motion
    // has no GPU register-pressure model, so hoisting an address chain
    // into a preheader lengthens the live range across the whole loop and
    // costs the driver its memory-level parallelism. Measured on the
    // Vulkan backend (Qwen bf16 prefill GEMM, RTX 4080 SUPER), inserting
    // exactly this one pass into `compute` is a 1.7-2.0x slowdown on the
    // `bf16` multi-row GEMM while `q8`/`fp8` and the decode kernels stay
    // within noise. It stays available opt-in through
    // `LUISA_SPIRV_OPT_PASS_FLAGS=--loop-invariant-code-motion`.
    register_pass(optimizer, report, "redundancy-elimination",
                  spvtools::CreateRedundancyEliminationPass());
    register_pass(optimizer, report, "dead-branch-elim",
                  spvtools::CreateDeadBranchElimPass());
    register_pass(optimizer, report, "block-merge",
                  spvtools::CreateBlockMergePass());
    register_pass(optimizer, report, "simplification",
                  spvtools::CreateSimplificationPass());
    register_pass(optimizer, report, "cfg-cleanup",
                  spvtools::CreateCFGCleanupPass());
    // Bounded value-level and cleanup tail.
    register_pass(optimizer, report, "strength-reduction",
                  spvtools::CreateStrengthReductionPass());
    register_pass(optimizer, report, "boolean-simplify",
                  spvtools::CreateBooleanSimplifyPass());
    if (enable_fast_math) {
        register_pass(optimizer, report, "float-div-opt",
                      spvtools::CreateFloatDivOptPass());
    }
    register_pass(optimizer, report, "insert-extract-elim",
                  spvtools::CreateInsertExtractElimPass());
    // Tail dead-function elimination (B11): a call whose only site was removed
    // by the passes above (dead branch, constant-folded select, ...) leaves an
    // unreachable function body behind. Running the reachability-based pass
    // once at the end of the iterated pipeline removes it and its
    // OpTypeFunction in the same iteration, before compact-ids renumbers.
    register_pass(optimizer, report, "eliminate-dead-functions",
                  spvtools::CreateEliminateDeadFunctionsPass());
    // strip-dead-prototypes (A16): eliminate-dead-functions never removes a
    // declaration (it is a root of the reachable call tree), and XIR can leave
    // an outlined callable that is no longer called as a declaration. Any
    // declaration that still has a semantic user (OpFunctionCall,
    // OpEntryPoint, OpExecutionMode, ...) is preserved.
    register_pass(optimizer, report, "strip-dead-prototypes",
                  spvtools::CreateStripDeadPrototypesPass());
    register_pass(optimizer, report, "eliminate-dead-members",
                  spvtools::CreateEliminateDeadMembersPass());
    // Value-level cleanup (B10/B09). unify-const merges structurally identical
    // constants (the second half of the win only materializes once
    // eliminate-dead-constant runs again, hence the order), and
    // nonwritable-propagation hoists the all-members-NonWritable proof from the
    // struct type to the OpVariable, which is what makes the descriptor
    // read-only for the driver.
    register_pass(optimizer, report, "unify-const",
                  spvtools::CreateUnifyConstantPass());
    register_pass(optimizer, report, "eliminate-dead-constant",
                  spvtools::CreateEliminateDeadConstantPass());
    register_pass(optimizer, report, "dead-variable-elimination",
                  spvtools::CreateDeadVariableEliminationPass());
    register_pass(optimizer, report, "nonwritable-propagation",
                  spvtools::CreateNonWritablePropagationPass());
    register_pass(optimizer, report, "spread-volatile-semantics",
                  spvtools::CreateSpreadVolatileSemanticsPass());
    // infer-alignment (B04) only ever upgrades the literal `Aligned` operand of an
    // existing OpLoad/OpStore whose address is provably aligned; it never adds an
    // `Alignment` decoration. It runs after every pass that creates or moves
    // loads/stores and before compact-ids renumbers the ids.
    register_pass(optimizer, report, "infer-alignment",
                  spvtools::CreateInferAlignmentPass());
    register_pass(optimizer, report, "compact-ids",
                  spvtools::CreateCompactIdsPass());
}

void register_full_safe_tail(spvtools::Optimizer &optimizer,
                             SpirvOptimizerReport &report,
                             bool enable_fast_math) {
    register_pass(optimizer, report, "private-to-local",
                  spvtools::CreatePrivateToLocalPass());
    register_pass(optimizer, report, "copy-propagate-arrays",
                  spvtools::CreateCopyPropagateArraysPass());
    register_pass(optimizer, report, "strength-reduction",
                  spvtools::CreateStrengthReductionPass());
    register_pass(optimizer, report, "boolean-simplify",
                  spvtools::CreateBooleanSimplifyPass());
    if (enable_fast_math) {
        register_pass(optimizer, report, "float-div-opt",
                      spvtools::CreateFloatDivOptPass());
    }
    register_pass(optimizer, report, "insert-extract-elim",
                  spvtools::CreateInsertExtractElimPass());
    // Mirrors the compute tail: the stock pipeline's structural passes can
    // leave an unreachable definition and, after inlining was removed from
    // `full`, an unreferenced declaration behind.
    register_pass(optimizer, report, "eliminate-dead-functions",
                  spvtools::CreateEliminateDeadFunctionsPass());
    register_pass(optimizer, report, "strip-dead-prototypes",
                  spvtools::CreateStripDeadPrototypesPass());
    register_pass(optimizer, report, "unify-const",
                  spvtools::CreateUnifyConstantPass());
    register_pass(optimizer, report, "eliminate-dead-constant",
                  spvtools::CreateEliminateDeadConstantPass());
    register_pass(optimizer, report, "nonwritable-propagation",
                  spvtools::CreateNonWritablePropagationPass());
    register_pass(optimizer, report, "spread-volatile-semantics",
                  spvtools::CreateSpreadVolatileSemanticsPass());
    register_pass(optimizer, report, "infer-alignment",
                  spvtools::CreateInferAlignmentPass());
    register_pass(optimizer, report, "compact-ids",
                  spvtools::CreateCompactIdsPass());
}

// DXC's post-convergence contraction stage (SpirvEmitter.cpp L20322-20337):
// exactly three passes, registered once on a second optimizer. Leaves
// contraction out of the iterated pipeline so the fixed point is not disturbed
// and the contraction decision stays a single explicit fast-math effect.
void register_post_convergence_fma_passes(spvtools::Optimizer &optimizer,
                                          bool use_khr_fma) {
    optimizer.RegisterPass(spvtools::CreateFmaContractionPass(use_khr_fma));
    optimizer.RegisterPass(spvtools::CreateEliminateDeadConstantPass());
    optimizer.RegisterPass(spvtools::CreateCompactIdsPass());
}

// SPIRV-Tools' trim-capabilities pass is intentionally incomplete: its own
// contract warns that modules containing unsupported capabilities may produce
// incorrect results. Keep this allowlist narrower than the SPIR-V grammar and
// update it only after auditing the exact pass revision vendored here.
//
// UniformAndStorageBuffer16BitAccess needs one additional guard. The vendored
// pass only recognizes that capability on an OpTypePointer when Float16 or
// Int16 is also declared. SPIR-V permits storage-only 16-bit Uniform blocks
// without either arithmetic capability, so trimming such a module would
// remove a live capability and invalidate the result.
[[nodiscard]] bool module_has_subgroup_barrier(
    const uint32_t *words, size_t word_count) noexcept {
    constexpr auto header_word_count = 5u;
    if (words == nullptr || word_count < header_word_count) { return false; }
    luisa::unordered_set<uint32_t> int32_types;
    luisa::unordered_set<uint32_t> subgroup_scope_consts;
    for (size_t offset = header_word_count; offset < word_count;) {
        auto instruction = words[offset];
        auto instruction_word_count =
            static_cast<size_t>(instruction >> 16u);
        auto opcode = static_cast<spv::Op>(instruction & 0xffffu);
        if (instruction_word_count == 0u ||
            instruction_word_count > word_count - offset) {
            return false;
        }
        auto w = words + offset;
        if (opcode == spv::Op::OpTypeInt && instruction_word_count == 4u && w[2] == 32u) {
            int32_types.emplace(w[1]);
        } else if (opcode == spv::Op::OpConstant && instruction_word_count == 4u &&
                   int32_types.contains(w[1]) &&
                   w[3] == static_cast<uint32_t>(spv::Scope::Subgroup)) {
            subgroup_scope_consts.emplace(w[2]);
        } else if (opcode == spv::Op::OpControlBarrier && instruction_word_count == 4u) {
            if (subgroup_scope_consts.contains(w[1]) ||
                subgroup_scope_consts.contains(w[2])) {
                return true;
            }
        } else if (opcode == spv::Op::OpMemoryBarrier && instruction_word_count == 3u) {
            if (subgroup_scope_consts.contains(w[1])) {
                return true;
            }
        }
        offset += instruction_word_count;
    }
    return false;
}

[[nodiscard]] bool can_safely_trim_capabilities(
    const uint32_t *words, size_t word_count) noexcept {
    constexpr auto header_word_count = 5u;
    if (words == nullptr || word_count < header_word_count) { return false; }
    auto has_uniform_storage_16 = false;
    auto has_16bit_arithmetic = false;
    auto has_group_non_uniform = false;
    for (size_t offset = header_word_count; offset < word_count;) {
        auto instruction = words[offset];
        auto instruction_word_count =
            static_cast<size_t>(instruction >> 16u);
        auto opcode = static_cast<spv::Op>(instruction & 0xffffu);
        if (instruction_word_count == 0u ||
            instruction_word_count > word_count - offset) {
            return false;
        }
        if (opcode == spv::Op::OpCapability) {
            if (instruction_word_count != 2u) { return false; }
            auto capability =
                static_cast<spv::Capability>(words[offset + 1u]);
            switch (capability) {
                case spv::Capability::Shader:
                case spv::Capability::Float64:
                case spv::Capability::Int64:
                case spv::Capability::MinLod:
                case spv::Capability::GroupNonUniformVote:
                case spv::Capability::GroupNonUniformArithmetic:
                case spv::Capability::StorageBuffer16BitAccess:
                case spv::Capability::StorageImageReadWithoutFormat:
                case spv::Capability::StorageImageWriteWithoutFormat:
                case spv::Capability::RayQueryKHR:
                    break;
                case spv::Capability::GroupNonUniform:
                    has_group_non_uniform = true;
                    break;
                case spv::Capability::Float16:
                case spv::Capability::Int16:
                    has_16bit_arithmetic = true;
                    break;
                case spv::Capability::UniformAndStorageBuffer16BitAccess:
                    has_uniform_storage_16 = true;
                    break;
                default:
                    // This includes Int8/Float8, 8-bit storage, descriptor
                    // indexing, subgroup ballot/shuffle, image-query, and
                    // atomic capabilities. The vendored trim pass does not
                    // claim all of them, so leave every declaration intact.
                    return false;
            }
        }
        offset += instruction_word_count;
    }
    if (has_group_non_uniform && module_has_subgroup_barrier(words, word_count)) {
        // OpControlBarrier/OpMemoryBarrier with Scope::Subgroup has no
        // grammar-level GroupNonUniform dependency, so trim-capabilities would
        // strip the sole capability backing target_feature::subgroup_basic.
        return false;
    }
    return !has_uniform_storage_16 || has_16bit_arithmetic;
}

// These requirements are owned entirely by OpCapability: if optimization
// removes the declaration, reconciliation may remove the provisional bit.
// A runtime-owned requirement may still be implied by a present capability
// in target_feature_from_capability() below. That lets artifact validation
// detect an omitted bit without treating capability absence as proof that a
// semantic or descriptor-layout requirement disappeared.
//
// NOTE: shader_64bit_indexing is deliberately NOT capability-owned.
// VK_EXT_shader_64bit_indexing also requires Vulkan pipeline/shader creation
// flags and the Shader64BitIndexingEXT execution mode, so its requirement is
// not fully described by OpCapability alone. target_feature_from_capability()
// still maps Shader64BitIndexingEXT to shader_64bit_indexing so a present
// declaration always recovers an omitted bit, while removing the declaration
// is not proof that the runtime requirement disappeared.
constexpr auto capability_owned_target_features =
    target_feature::sampled_image_array_dynamic_indexing |
    target_feature::sampled_image_array_non_uniform_indexing |
    target_feature::shader_resource_min_lod |
    target_feature::subgroup_basic |
    target_feature::subgroup_vote |
    target_feature::subgroup_arithmetic |
    target_feature::subgroup_ballot |
    target_feature::subgroup_shuffle |
    target_feature::storage_image_read_without_format |
    target_feature::storage_image_write_without_format |
    target_feature::shader_float8 |
    target_feature::shader_bfloat16 |
    target_feature::shader_float16 |
    target_feature::shader_float64 |
    target_feature::shader_int8 |
    target_feature::shader_int16 |
    target_feature::shader_int64 |
    target_feature::storage_buffer_8bit_access |
    target_feature::uniform_storage_buffer_8bit_access |
    target_feature::storage_buffer_16bit_access |
    target_feature::uniform_storage_buffer_16bit_access |
    target_feature::storage_buffer_array_non_uniform_indexing |
    target_feature::storage_buffer_array_dynamic_indexing |
    target_feature::shader_device_clock |
    target_feature::cooperative_vector |
    // VK_EXT_cooperative_vector is its own Vulkan feature with its own
    // capability set, so it owns its bit independently of the NV extension.
    target_feature::cooperative_vector_ext |
    target_feature::shader_fma_float32 |
    // The optional shader capability extensions below own their artifacts
    // solely through their OpCapability declarations. The vendored
    // trim-capabilities pass does not list any of them, so
    // can_safely_trim_capabilities() keeps every declaration of a module that
    // uses one; reconciliation therefore never observes a trimmed live
    // extension.
    target_feature::shader_long_vector |
    target_feature::shader_subgroup_partitioned |
    target_feature::shader_ocp_microscaling_types |
    target_feature::shader_constant_data |
    target_feature::shader_abort |
    target_feature::shader_mixed_float_dot_product_float16_acc_float32 |
    target_feature::shader_split_barrier |
    target_feature::shader_replicated_composites |
    target_feature::shader_expect_assume |
    // DotProductKHR/DotProductInput4x8BitPackedKHR own nothing but the integer
    // dot-product instructions, so the declared capability is an exact
    // requirement. The vendored trim pass does not know these capabilities, so
    // can_safely_trim_capabilities() keeps the declaration (and this bit) live.
    target_feature::shader_integer_dot_product |
    // CooperativeMatrixKHR/CooperativeMatrixNV likewise own only their own
    // opcodes, and the trim allowlist excludes them as well.
    target_feature::cooperative_matrix;

  constexpr auto capability_owned_target_features2 =
      target_feature_v2::subgroup_shuffle_relative |
      target_feature_v2::subgroup_clustered |
      target_feature_v2::subgroup_quad |
      target_feature_v2::subgroup_rotate |
      target_feature_v2::subgroup_quad_control |
      target_feature_v2::subgroup_partitioned_ext |
      // OpCapability FMAKHR is shared by f16/f32/f64; the per-width v2 bits are
      // owned by the actual OpFmaKHR result types observed in the final binary.
      target_feature_v2::shader_fma_float16 |
      target_feature_v2::shader_fma_float64 |
      target_feature_v2::shader_bfloat16_dot_product;

  [[nodiscard]] constexpr SpirvTargetFeatureMask2
  target_feature2_from_capability(spv::Capability capability) noexcept {
      switch (capability) {
          case spv::Capability::GroupNonUniformShuffleRelative:
              return target_feature_v2::subgroup_shuffle_relative;
          case spv::Capability::GroupNonUniformClustered:
              return target_feature_v2::subgroup_clustered;
          case spv::Capability::GroupNonUniformQuad:
              return target_feature_v2::subgroup_quad;
          case spv::Capability::GroupNonUniformRotateKHR:
              return target_feature_v2::subgroup_rotate;
          case spv::Capability::QuadControlKHR:
              return target_feature_v2::subgroup_quad_control;
          case spv::Capability::BFloat16DotProductKHR:
              return target_feature_v2::shader_bfloat16_dot_product;
          default:
              return 0u;
      }
  }

[[nodiscard]] constexpr SpirvTargetFeatureMask
target_feature_from_capability(spv::Capability capability) noexcept {
    switch (capability) {
        case spv::Capability::SampledImageArrayDynamicIndexing:
            return target_feature::sampled_image_array_dynamic_indexing;
        case spv::Capability::SampledImageArrayNonUniformIndexing:
            return target_feature::sampled_image_array_non_uniform_indexing;
        case spv::Capability::MinLod:
            return target_feature::shader_resource_min_lod;
        case spv::Capability::GroupNonUniform:
            return target_feature::subgroup_basic;
        case spv::Capability::GroupNonUniformVote:
            // GroupNonUniform is an implicit capability dependency. The
            // trim-capabilities pass may therefore remove its redundant
            // explicit declaration while retaining this child capability,
            // but Vulkan still needs both subgroup operation classes.
            return target_feature::subgroup_basic |
                   target_feature::subgroup_vote;
        case spv::Capability::GroupNonUniformArithmetic:
            return target_feature::subgroup_basic |
                   target_feature::subgroup_arithmetic;
        case spv::Capability::GroupNonUniformBallot:
            return target_feature::subgroup_basic |
                   target_feature::subgroup_ballot;
        case spv::Capability::GroupNonUniformShuffle:
            return target_feature::subgroup_basic |
                   target_feature::subgroup_shuffle;
        case spv::Capability::StorageImageReadWithoutFormat:
            return target_feature::storage_image_read_without_format;
        case spv::Capability::StorageImageWriteWithoutFormat:
            return target_feature::storage_image_write_without_format;
        case spv::Capability::Float8EXT:
            return target_feature::shader_float8;
        case spv::Capability::BFloat16TypeKHR:
            return target_feature::shader_bfloat16;
        case spv::Capability::Float16:
            return target_feature::shader_float16;
        case spv::Capability::Float64:
            return target_feature::shader_float64;
        case spv::Capability::Int8:
            return target_feature::shader_int8;
        case spv::Capability::Int16:
            return target_feature::shader_int16;
        case spv::Capability::Int64:
            return target_feature::shader_int64;
        case spv::Capability::StorageBuffer8BitAccess:
            return target_feature::storage_buffer_8bit_access;
        case spv::Capability::UniformAndStorageBuffer8BitAccess:
            return target_feature::uniform_storage_buffer_8bit_access;
        case spv::Capability::StorageBuffer16BitAccess:
            return target_feature::storage_buffer_16bit_access;
        case spv::Capability::UniformAndStorageBuffer16BitAccess:
            return target_feature::uniform_storage_buffer_16bit_access;
        case spv::Capability::StorageBufferArrayNonUniformIndexing:
            return target_feature::storage_buffer_array_non_uniform_indexing;
        case spv::Capability::StorageBufferArrayDynamicIndexing:
            return target_feature::storage_buffer_array_dynamic_indexing;
        case spv::Capability::RuntimeDescriptorArray:
            return target_feature::runtime_descriptor_array;
        case spv::Capability::RayQueryKHR:
            return target_feature::ray_query;
        case spv::Capability::ShaderClockKHR:
            return target_feature::shader_device_clock;
        case spv::Capability::CooperativeVectorNV:
        case spv::Capability::CooperativeVectorTrainingNV:
            return target_feature::cooperative_vector;
        case spv::Capability::CooperativeVectorEXT:
        case spv::Capability::CooperativeVectorTrainingEXT:
            // SPV_EXT_cooperative_vector is a distinct Vulkan feature and
            // SPIR-V encoding from the NV prototype, so it never collapses
            // onto target_feature::cooperative_vector.
            return target_feature::cooperative_vector_ext;
        case spv::Capability::LongVectorEXT:
            return target_feature::shader_long_vector;
        case spv::Capability::Shader64BitIndexingEXT:
            // Runtime-owned (see the note above): the capability maps to the
            // bit so an omitted artifact requirement is recovered, but
            // capability absence does not drop it.
            return target_feature::shader_64bit_indexing;
        case spv::Capability::GroupNonUniformPartitionedEXT:
            return target_feature::shader_subgroup_partitioned;
        case spv::Capability::Float4EXT:
        case spv::Capability::Float6EXT:
        case spv::Capability::Float8UnsignedE8M0EXT:
        case spv::Capability::MXInt8EXT:
        case spv::Capability::BitcastExtractEXT:
            // SPV_EXT_ocp_microscaling_types: one capability per scalar type
            // plus the bitcast/extract form, all behind the single negotiated
            // shader capability feature bit.
            return target_feature::shader_ocp_microscaling_types;
        case spv::Capability::ConstantDataKHR:
            return target_feature::shader_constant_data;
        case spv::Capability::AbortKHR:
            return target_feature::shader_abort;
          case spv::Capability::FMAKHR:
              // OpCapability FMAKHR is shared by f16/f32/f64. The exact width
              // requirement is recovered from the result types of the OpFmaKHR
              // instructions present in the binary (see
              // reconcile_spirv_target_features{,2}); the capability alone must
              // never claim shaderFmaFloat32.
              return 0u;
        case spv::Capability::DotProductFloat16AccFloat32VALVE:
            return target_feature::shader_mixed_float_dot_product_float16_acc_float32;
        case spv::Capability::SplitBarrierEXT:
            // OpControlBarrierArriveEXT/OpControlBarrierWaitEXT are the only
            // instructions this capability owns. The vendored trim pass does
            // not support SplitBarrierEXT, so can_safely_trim_capabilities()
            // keeps every declaration of a module that uses it; reconciliation
            // therefore never observes a trimmed live split barrier.
            return target_feature::shader_split_barrier;
        case spv::Capability::ReplicatedCompositesEXT:
            // SPV_EXT_replicated_composites owns both the capability and the
            // Op*CompositeReplicateEXT instructions, so a module that still
            // declares it really contains a replicated composite. The vendored
            // trim pass does not list this capability either, which keeps the
            // declaration (and therefore this bit) live.
            return target_feature::shader_replicated_composites;
        case spv::Capability::DotProductKHR:
        case spv::Capability::DotProductInput4x8BitPackedKHR:
        case spv::Capability::DotProductInputAllKHR:
        case spv::Capability::DotProductInput4x8BitKHR:
            // SPV_KHR_integer_dot_product: every one of the four capabilities
            // describes the same device feature, and Vulkan requires
            // shaderIntegerDotProduct for each of them.
            return target_feature::shader_integer_dot_product;
        case spv::Capability::CooperativeMatrixKHR:
        case spv::Capability::CooperativeMatrixNV:
            // VK_KHR_cooperative_matrix (Vulkan 1.3 core) and the NV prototype
            // are separate device features; both are published through the one
            // artifact bit, so a cooperative-matrix module cannot load on a
            // device that negotiated neither.
            return target_feature::cooperative_matrix;
        case spv::Capability::ExpectAssumeKHR:
 // SPV_KHR_expect_assume owns OpExpectKHR/OpAssumeTrueKHR. Both the
 // backend-owned dispatch-bounds predicate and user-level expect/assume
 // lowerings declare the capability, so a declared capability is an exact
 // requirement.
            return target_feature::shader_expect_assume;
        default: return 0u;
    }
}

}// namespace

  uint32_t spirv_min_version_for_module(
      const uint32_t *words, size_t word_count) noexcept {
      constexpr auto header_word_count = 5u;
      if (words == nullptr || word_count < header_word_count) {
          return spirv_version_1_2;
      }
      auto required = std::max(words[1], spirv_version_1_2);
      for (size_t offset = header_word_count; offset < word_count;) {
          auto instruction = words[offset];
          auto instruction_word_count =
              static_cast<size_t>(instruction >> 16u);
          auto opcode = static_cast<spv::Op>(instruction & 0xffffu);
          if (instruction_word_count == 0u ||
              instruction_word_count > word_count - offset) {
              break;
          }
          if (opcode == spv::Op::OpExtension &&
              instruction_word_count > 1u) {
              auto max_bytes =
                  (instruction_word_count - 1u) * sizeof(uint32_t);
              auto raw = reinterpret_cast<const char *>(words + offset + 1u);
              auto len = strnlen(raw, max_bytes);
              luisa::string_view extension{raw, len};
              if (extension == "SPV_NV_cooperative_matrix2" ||
                  extension == "SPV_NV_tensor_addressing" ||
                  extension == "SPV_NV_cooperative_matrix_decode_vector") {
                  return std::max(required, spirv_version_1_6);
              }
                if (extension == "SPV_QCOM_cooperative_matrix_conversion" ||
                    extension == "SPV_EXT_cooperative_matrix_maintenance1") {
                    required = std::max(required, spirv_version_1_3);
                }
          }
          offset += instruction_word_count;
      }
      return required;
  }

  spv_target_env spv_target_env_for_spirv_min_version(
      uint32_t min_spirv_version) noexcept {
      return min_spirv_version >= spirv_version_1_6 ?
                 SPV_ENV_VULKAN_1_3 :
                 SPV_ENV_VULKAN_1_2;
  }

  SpirvValidationReport validate_spirv(
      const uint32_t *words, size_t word_count, spv_target_env env) {
      SpirvValidationReport report;
      if (words == nullptr || word_count == 0u) {
          report.diagnostics = "SPIR-V module is empty.\n";
          return report;
      }
      spvtools::SpirvTools tools{env};
    tools.SetMessageConsumer(
        [&report](spv_message_level_t level, const char *source,
                  const spv_position_t &position, const char *message) {
            report.has_warning |= level <= SPV_MSG_WARNING;
            report.diagnostics.append(luisa::format(
                "{} [{}:{}:{}]: {}\n", static_cast<int>(level),
                source == nullptr ? "" : source, position.line,
                position.column, message == nullptr ? "" : message));
        });
    spvtools::ValidatorOptions options;
    report.valid = tools.Validate(words, word_count, options);
    return report;
}

  SpirvTransformCommitReport validate_and_commit_spirv_transform(
      std::vector<uint32_t> &artifact,
      std::vector<uint32_t> candidate,
      std::vector<uint32_t> *rejected_candidate,
      spv_target_env env) {
      SpirvTransformCommitReport report{
          .input_word_count = artifact.size(),
          .candidate_word_count = candidate.size(),
          .output_word_count = artifact.size()};
      auto validation = validate_spirv(
          candidate.data(), candidate.size(), env);
    report.output_validated = validation.valid;
    report.diagnostics = std::move(validation.diagnostics);
    if (!validation.valid) {
        // Hand the rejected bytes back instead of dropping them: the on-error
        // dump must describe exactly what the validator refused, and moving keeps
        // the success path allocation-free.
        if (rejected_candidate != nullptr) {
            *rejected_candidate = std::move(candidate);
        }
        return report;
    }
    report.succeeded = true;
    report.changed = candidate != artifact;
    if (report.changed) { artifact = std::move(candidate); }
    report.output_word_count = artifact.size();
    return report;
}

SpirvOptimizerOptions spirv_optimizer_options_from_environment() noexcept {
    SpirvOptimizerOptions options;
    if (auto env = luisa::get_environment_variable("LUISA_SPIRV_OPT_LEVEL")) {
        char *end = nullptr;
        errno = 0;
        auto value = std::strtol(env->c_str(), &end, 10);
        if (errno == 0 && end != env->c_str() && *end == '\0' &&
            value >= std::numeric_limits<int>::lowest() &&
            value <= std::numeric_limits<int>::max()) {
            options.level = static_cast<int>(value);
        }
    }
    if (auto env = luisa::get_environment_variable("LUISA_SPIRV_OPT_PASSES")) {
        options.preset = *env;
    }
    return options;
}

SpirvOptimizerReport optimize_spirv(
    std::vector<uint32_t> &words, SpirvOptimizerOptions options) {
    SpirvOptimizerReport report{
        .requested_level = options.level,
        .requested_preset = options.preset,
        .effective_preset = effective_preset(options),
        .input_word_count = words.size(),
        .output_word_count = words.size()};
    if (report.effective_preset == "none") { return report; }

    // Shared diagnostics sink for the iterated optimizer and the
    // post-convergence contraction optimizer.
    auto append_diagnostic =
        [&report](spv_message_level_t level, const char *source,
                  const spv_position_t &position, const char *message) {
            report.diagnostics.append(luisa::format(
                "{} [{}:{}:{}]: {}\n", static_cast<int>(level),
                source == nullptr ? "" : source, position.line,
                position.column, message == nullptr ? "" : message));
        };
    // On-error artifact dump: every failure below keeps the caller's input
    // byte-exact, so the rejected module is the only record of what the optimizer
    // did. `LUISA_DUMP_SOURCE` enables the dump through dump_spirv_artifact();
    // `LUISA_DUMP_ON_ERROR=0` only suppresses it. The written path is appended
    // to the report so a log line points at the file. Empty modules (an
    // unavailable candidate) are skipped.
    auto dumping_enabled = luisa::compute::detail::dump_enabled();
    auto dump_failing_module =
        [&report, &options, dumping_enabled](
            luisa::string_view stage,
            const std::vector<uint32_t> &module) noexcept {
            if (!dumping_enabled || module.empty()) { return; }
            auto path = dump_spirv_artifact(
                module, options.debug_name, options.debug_hash, stage);
            if (!path.empty()) {
                report.diagnostics.append(luisa::format(
                    "SPIR-V optimizer failure artifact '{}' dumped to '{}'.\n",
                    stage, path));
            }
        };
    // Preset selection: `lightweight` stays minimal; `compute` runs the
    // compute pipeline with conditional explicit-Unroll and bounded SROA
    // (`LUISA_SPIRV_OPT_SROA_LIMIT`, default 100); `full` runs the stock
    // performance pipeline minus wrap-op-kill/merge-return/inline-exhaustive
    // plus the safe value-level tail (without default `loop-unswitch` or
    // auto-unroll of `LoopControl None`, and with loop-unroll gated exactly as
    // in `compute`). Unknown names fall back to `compute`.
    auto post_fma_eligible = false;
    if (options.protect_quad_operations) {
        // All nonzero presets, including stock -O, use this subset. Keep
        // local cleanup and DCE, but no return merging, inlining, loop
        // motion, simplification, redundancy elimination or if-conversion.
        report.effective_preset = "raster-quad";
    } else if (report.effective_preset == "full" ||
               report.effective_preset == "compute") {
        post_fma_eligible = true;
    } else if (report.effective_preset != "lightweight") {
        report.diagnostics.append(luisa::format(
            "Unknown SPIR-V optimization preset '{}'; using compute.\n",
            report.effective_preset));
        report.effective_preset = "compute";
        post_fma_eligible = true;
    }
    report.loop_unroll_registered =
        post_fma_eligible &&
        has_unroll_loop_control(words.data(), words.size());
    report.capability_trim_registered =
        can_safely_trim_capabilities(words.data(), words.size());
    const auto sroa_limit = spirv_opt_sroa_limit_from_environment();
    luisa::string custom_pass_flags;
    if (auto env = luisa::get_environment_variable("LUISA_SPIRV_OPT_PASS_FLAGS")) {
        if (!env->empty() && options.protect_quad_operations) {
            report.diagnostics.append("Skipping custom SPIR-V passes to preserve fragment quad convergence.\n");
        } else {
            custom_pass_flags = *env;
        }
    }

    // PassManager::Run consumes and clears its pass instances. Rebuild the
    // complete pipeline for every fixed-point iteration instead of letting
    // iteration two run an empty optimizer and report a false convergence.
    // Only the first registration contributes to the public pass inventory.
    auto register_pipeline = [&](spvtools::Optimizer &optimizer,
                                 SpirvOptimizerReport &registration_report) {
        if (report.effective_preset == "raster-quad") {
            register_pass(optimizer, registration_report, "local-single-block-load-store-elim",
                          spvtools::CreateLocalSingleBlockLoadStoreElimPass());
            register_pass(optimizer, registration_report, "dead-branch-elim", spvtools::CreateDeadBranchElimPass());
            register_pass(optimizer, registration_report, "adce", spvtools::CreateAggressiveDCEPass());
            register_pass(optimizer, registration_report, "block-merge", spvtools::CreateBlockMergePass());
            register_pass(optimizer, registration_report, "compact-ids", spvtools::CreateCompactIdsPass());
        } else if (report.effective_preset == "lightweight") {
            register_pass(optimizer, registration_report, "adce",
                          spvtools::CreateAggressiveDCEPass());
            register_pass(optimizer, registration_report, "block-merge",
                          spvtools::CreateBlockMergePass());
            register_pass(optimizer, registration_report, "simplification",
                          spvtools::CreateSimplificationPass());
            register_pass(optimizer, registration_report, "dead-branch-elim",
                          spvtools::CreateDeadBranchElimPass());
        } else if (report.effective_preset == "full") {
            // The explicit convergence-safe sequence omits wrap-op-kill,
            // merge-return and exhaustive inlining, and gates loop-unroll on
            // the input carrying explicit `Unroll` control.
            register_full_convergence_safe_passes(
                optimizer, registration_report, report.loop_unroll_registered);
            register_full_safe_tail(
                optimizer, registration_report, options.enable_fast_math);
        } else {
            register_compute_passes(
                optimizer, registration_report, report.loop_unroll_registered,
                sroa_limit, options.enable_fast_math);
        }

        // DCE can remove the last use of an optional capability, but ordinary
        // optimization passes deliberately do not edit module capabilities.
        // Use the grammar-aware proof only inside its audited input domain.
        if (report.capability_trim_registered) {
            register_pass(optimizer, registration_report, "trim-capabilities",
                          spvtools::CreateTrimCapabilitiesPass());
        }

        // Optional -Oconfig-style custom pass list appended after the preset.
        return custom_pass_flags.empty() ||
               register_custom_pass_flags(
                   optimizer, registration_report, custom_pass_flags);
    };

    report.attempted = true;
    report.max_iterations = spirv_opt_max_iterations_from_environment();
    spvtools::OptimizerOptions optimizer_options;
    // The module is already validated before optimization (entry.cpp
    // "pre-optimization" stage) and the final candidate is re-validated by
    // validate_and_commit_spirv_transform below; per-iteration validation is
    // redundant and expensive (DXC c4adf384 sets set_run_validator(false) at
    // SpirvEmitter.cpp L20253-20256 for the same reason).
    optimizer_options.set_run_validator(false);
    if (auto env = luisa::get_environment_variable("LUISA_SPIRV_OPT_MAX_ID_BOUND")) {
        char *end = nullptr;
        errno = 0;
        auto value = std::strtol(env->c_str(), &end, 10);
        if (errno == 0 && end != env->c_str() && *end == '\0' &&
            value > 0 && value <= std::numeric_limits<int>::max()) {
            optimizer_options.set_max_id_bound(static_cast<uint32_t>(value));
        }
    }
    if (auto env = luisa::get_environment_variable("LUISA_SPIRV_OPT_PRESERVE_BINDINGS")) {
        luisa::string_view text{*env};
        if (text == "1" || text == "true" || text == "TRUE") {
            optimizer_options.set_preserve_bindings(true);
        } else if (text == "0" || text == "false" || text == "FALSE") {
            optimizer_options.set_preserve_bindings(false);
        }
    }

    // ---- Fixed-point iteration loop (DXC mirror) ----
    // Run the optimizer repeatedly until the binary content stabilizes or the
    // maximum number of iterations is reached. The final iteration's candidate
    // is kept in `optimized` so the transactional commit below validates the
    // exact bytes that would replace the artifact. Intermediate iterations are
    // not validated, matching DXC.
      auto original = words;
      // Vendored SPIRV-Tools commits 385a4fc2 and 3090d3f1 allowlist
      // SPV_KHR_expect_assume, SPV_KHR_fma, SPV_KHR_bfloat16,
      // SPV_NV_cooperative_matrix2, SPV_NV_tensor_addressing,
      // SPV_QCOM_cooperative_matrix_conversion and
      // SPV_EXT_cooperative_matrix_maintenance1 in the four core passes that
      // used to reject unknown SPIR-V extensions, so the demote/promote
      // workarounds are no longer required on the native XIR-to-SPIR-V path.
      // The helper implementations stay compiled for legacy callers (OD-4).
      //
      // `"SPV_EXT_replicated_composites"` is allowed by all four passes since
      // SPIRV-Tools 893d515f, but its optimization passes (InsertExtractElimPass,
      // folding rules, VectorDCE, ...) still do not optimize
      // `OpCompositeConstructReplicateEXT`. Demote/re-promote it around spirv-opt
      // purely as an optimization normalization so composite/vector passes can
      // fold and eliminate the ordinary composite form.
      const bool demoted_replicated_composites =
          luisa::compute::detail::demote_replicated_composites_for_spirv_opt(words);
    const auto profile =
        luisa::compute::detail::env_flag("LUISA_VULKAN_PROFILE_COMPILATION");
    luisa::Clock optimizer_clock;
    std::vector<uint32_t> optimized;
    for (report.iterations = 1u;
         report.iterations <= report.max_iterations; ++report.iterations) {
                  spvtools::Optimizer optimizer{options.target_env};
        optimizer.SetMessageConsumer(append_diagnostic);
        SpirvOptimizerReport subsequent_registration;
        auto &registration_report = report.iterations == 1u ?
                                        report : subsequent_registration;
        if (!register_pipeline(optimizer, registration_report)) {
            report.diagnostics.append(
                "LUISA_SPIRV_OPT_PASS_FLAGS contains an invalid pass flag; "
                "aborting optimization and retaining the input binary.\n");
            report.succeeded = false;
            report.iterations = 0u;
            words = std::move(original);
            report.output_word_count = words.size();
            return report;
        }
        optimizer_clock.tic();
        report.succeeded = optimizer.Run(
            words.data(), words.size(), &optimized, optimizer_options);
        if (profile) {
            LUISA_INFO(
                "Vulkan native SPIR-V optimizer iteration {}: {:.3f} ms",
                report.iterations, optimizer_clock.toc());
        }
        if (!report.succeeded) {
            // `words` is the input this iteration consumed (the last module the
            // pipeline accepted) and `optimized` may hold the partial output the
            // optimizer produced before giving up.
            dump_failing_module("optimizer-input", words);
            dump_failing_module("optimizer-candidate", optimized);
            words = std::move(original);
            return report;
        }
        report.converged = (optimized == words);
        if (profile) {
            LUISA_INFO(
                "Vulkan native SPIR-V optimizer iteration {} result: {} words{}",
                report.iterations, optimized.size(),
                report.converged ? " (converged)" : "");
        }
        if (report.converged) { break; }
        if (report.iterations == report.max_iterations) { break; }
        words.swap(optimized);
        optimized.clear();
    }
      if (profile) {
          LUISA_INFO(
              "Vulkan native SPIR-V optimizer fixed point: {} iteration(s), "
              "converged={}, {} words",
              report.iterations, report.converged, optimized.size());
      }

    // ---- Post-convergence FMA contraction (DXC parity) ----
    // DXC runs a second optimizer after the ordinary pipeline converged, with
    // exactly FMA contraction -> dead-constant elimination -> ID compaction.
    // Contraction is one explicit numeric decision rather than a convergence
    // step, so it stays outside the iterated sequence. It also runs after the
    // OpFmaKHR promotion above so the demote/promote workaround cannot rewrite
    // or re-demote the newly contracted instructions.
    //
    // LUISA_SPIRV_OPT_PASS_FLAGS stays additive here, unlike a DXC optConfig
    // list, which replaces the pipeline: the custom passes are appended to the
    // iterated preset, so this stage is still registered and still runs after
    // convergence even for a fast-math DXC-parity preset with custom flags.
    // There is deliberately no knob that turns this stage off; strict math
    // (enable_fast_math == false) is the only way to skip it.
    if (post_fma_eligible && options.enable_fast_math) {
        report.fma_contraction_attempted = true;
        // Pre-stage bytes, kept to decide whether the stage really changed
        // anything: a successful run that contracts nothing is a no-op and must
        // stay distinguishable from one that applies contraction.
        auto pre_contraction = optimized;
                  spvtools::Optimizer post_optimizer{options.target_env};
        post_optimizer.SetMessageConsumer(append_diagnostic);
        register_post_convergence_fma_passes(
            post_optimizer, options.use_khr_fma);
        std::vector<uint32_t> contracted;
        optimizer_clock.tic();
        auto contracted_ok =
            post_optimizer.Run(optimized.data(), optimized.size(),
                               &contracted, optimizer_options);
        if (profile) {
            LUISA_INFO(
                "Vulkan native SPIR-V post-convergence FMA contraction: {:.3f} ms",
                optimizer_clock.toc());
        }
        if (!contracted_ok) {
            // Same transactional contract as a failed iterated run: the
            // caller's input binary is restored byte-exactly.
            dump_failing_module("post-fma-input", optimized);
            dump_failing_module("post-fma-candidate", contracted);
            report.succeeded = false;
            report.output_validated = false;
            report.changed = false;
            report.fma_contraction_applied = false;
            report.diagnostics.append(
                "SPIR-V post-convergence FMA contraction failed; retaining the "
                "input binary.\n");
            words = std::move(original);
            report.output_word_count = words.size();
            return report;
        }
        report.fma_contraction_applied = contracted != pre_contraction;
        optimized = std::move(contracted);
        if (profile) {
            LUISA_INFO(
                "Vulkan native SPIR-V post-convergence FMA contraction result: "
                "{} words{}",
                optimized.size(),
                report.fma_contraction_applied ? " (changed)" : " (no-op)");
        }
    }

      if (demoted_replicated_composites) {
          static_cast<void>(
              luisa::compute::detail::promote_replicated_composites_after_spirv_opt(
                  optimized));
      }
      static_cast<void>(
          luisa::compute::detail::materialize_loop_phi_outer_backedges(
              optimized));

      optimizer_clock.tic();
    // The transaction consumes the candidate, so it hands the rejected bytes back
    // when an on-error dump is enabled: no copy on the success path, and the dump
    // still describes exactly the module the validator refused.
    std::vector<uint32_t> rejected_candidate;
      auto commit = validate_and_commit_spirv_transform(
          words, std::move(optimized),
          dumping_enabled ? &rejected_candidate : nullptr,
          options.target_env);
    if (profile) {
        LUISA_INFO(
            "Vulkan native SPIR-V optimizer commit validation: {:.3f} ms",
            optimizer_clock.toc());
    }
    if (!commit.succeeded) {
        dump_failing_module("commit-candidate", rejected_candidate);
        report.succeeded = false;
        report.output_validated = false;
        report.changed = false;
        // The whole optimization, including any applied contraction, is rolled
        // back, so no contraction is observable in the caller's binary.
        report.fma_contraction_applied = false;
        words = std::move(original);
        report.output_word_count = words.size();
        report.diagnostics.append(
            "SPIR-V optimizer output failed target-environment validation; "
            "retaining the input binary.\n");
        report.diagnostics.append(commit.diagnostics);
        return report;
    }
    report.succeeded = commit.succeeded;
    report.output_validated = commit.output_validated;
    report.changed = words != original;
    report.output_word_count = commit.output_word_count;
    if (!commit.diagnostics.empty()) {
        report.diagnostics.append(
            "SPIR-V optimizer output validation diagnostics:\n");
        report.diagnostics.append(commit.diagnostics);
    }
    return report;
}

bool spirv_target_feature_is_capability_owned(
    SpirvTargetFeatureMask feature) noexcept {
    return feature != 0u &&
           (feature & ~capability_owned_target_features) == 0u;
}

SpirvTargetFeatureMask reconcile_spirv_target_features(
    const uint32_t *words, size_t word_count,
    SpirvTargetFeatureMask emitted_requirements,
    SpirvRasterFeatureMask *raster_requirements) noexcept {
    constexpr auto header_word_count = 5u;
    LUISA_ASSERT(words != nullptr && word_count >= header_word_count,
                 "Validated SPIR-V module has no complete header.");
      SpirvTargetFeatureMask declared_capability_features{};
      // Types precede their uses in validated modules. Follow storage images
      // through descriptor arrays and pointers even when the store was elided.
      luisa::unordered_set<uint32_t> read_only, storage_images;
      luisa::unordered_map<uint32_t, luisa::unordered_set<uint32_t>> readonly_members;
      // OpTypeFloat id -> width for plain IEEE floats, and OpTypeVector id ->
      // element type id, so OpFmaKHR result types can be resolved per width.
      luisa::unordered_map<uint32_t, uint32_t> scalar_float_widths;
      luisa::unordered_set<uint32_t> encoded_float_types;
      luisa::unordered_map<uint32_t, uint32_t> vector_element_types;
      SpirvRasterFeatureMask stores{};
      if (raster_requirements) { *raster_requirements &= ~raster_feature::kCapabilityMask; }
      for (size_t offset = header_word_count; offset < word_count;) {
          auto instruction = words[offset];
          auto instruction_word_count =
              static_cast<size_t>(instruction >> 16u);
          auto opcode = static_cast<spv::Op>(instruction & 0xffffu);
          LUISA_ASSERT(
              instruction_word_count != 0u &&
                  instruction_word_count <= word_count - offset,
              "Validated SPIR-V module contains a malformed instruction at word {}.",
              offset);
          if (opcode == spv::Op::OpTypeFloat) {
              LUISA_ASSERT(instruction_word_count == 3u ||
                               instruction_word_count == 4u,
                           "Malformed OpTypeFloat at SPIR-V word {}.", offset);
              if (instruction_word_count == 3u) {
                  scalar_float_widths.emplace(words[offset + 1u], words[offset + 2u]);
              } else {
                  // BFloat16KHR (encoding 0) and the FP8 encodings are not plain
                  // IEEE binary16/32/64 values and may never be OpFmaKHR results.
                  encoded_float_types.emplace(words[offset + 1u]);
              }
          } else if (opcode == spv::Op::OpTypeVector) {
              LUISA_ASSERT(instruction_word_count == 4u,
                           "Malformed OpTypeVector at SPIR-V word {}.", offset);
              vector_element_types.emplace(words[offset + 1u], words[offset + 2u]);
          } else if (opcode == spv::Op::OpFmaKHR) {
              LUISA_ASSERT(instruction_word_count == 6u,
                           "Malformed OpFmaKHR at SPIR-V word {}.", offset);
              auto result_type = words[offset + 1u];
              auto scalar_type = result_type;
              if (auto iter = vector_element_types.find(result_type);
                  iter != vector_element_types.end()) {
                  scalar_type = iter->second;
              }
              LUISA_ASSERT(!encoded_float_types.contains(scalar_type),
                           "OpFmaKHR must not be used on BFloat16KHR or encoded "
                           "floating-point types (word {}).", offset);
              auto width = scalar_float_widths.find(scalar_type);
              LUISA_ASSERT(width != scalar_float_widths.end(),
                           "OpFmaKHR result type is not a plain floating-point "
                           "scalar or vector (word {}).", offset);
              if (width->second == 32u) {
                  declared_capability_features |= target_feature::shader_fma_float32;
              }
          }
          if (opcode == spv::Op::OpCapability) {
            LUISA_ASSERT(
                instruction_word_count == 2u,
                "Malformed OpCapability at SPIR-V word {}.", offset);
            auto capability = static_cast<spv::Capability>(words[offset + 1u]);
            declared_capability_features |= target_feature_from_capability(capability);
            if (raster_requirements) {
                switch (capability) {
                    case spv::Capability::DemoteToHelperInvocation:
                        *raster_requirements |= raster_feature::kShaderDemoteToHelperInvocation;
                        break;
                    case spv::Capability::SampleRateShading:
                        *raster_requirements |= raster_feature::kSampleRateShading;
                        break;
                    case spv::Capability::Geometry:
                        *raster_requirements |= raster_feature::kGeometryShader;
                        break;
                    case spv::Capability::FragmentBarycentricKHR:
                        *raster_requirements |= raster_feature::kFragmentShaderBarycentric;
                        break;
                    default: break;
                }
            }
        }
        if (raster_requirements) {
            auto w = words + offset;
            if (opcode == spv::Op::OpEntryPoint) {
                if (w[1] == static_cast<uint32_t>(spv::ExecutionModel::Vertex)) { stores |= raster_feature::kVertexPipelineStoresAndAtomics; }
                if (w[1] == static_cast<uint32_t>(spv::ExecutionModel::Fragment)) { stores |= raster_feature::kFragmentStoresAndAtomics; }
            } else if (opcode == spv::Op::OpDecorate && w[2] == static_cast<uint32_t>(spv::Decoration::NonWritable)) {
                read_only.emplace(w[1]);
            } else if (opcode == spv::Op::OpMemberDecorate && w[3] == static_cast<uint32_t>(spv::Decoration::NonWritable)) {
                readonly_members[w[1]].emplace(w[2]);
            } else if (opcode == spv::Op::OpTypeStruct) {
                if (auto it = readonly_members.find(w[1]); it != readonly_members.end() &&
                    it->second.size() == instruction_word_count - 2u) { read_only.emplace(w[1]); }
            } else if (opcode == spv::Op::OpTypeImage && w[7] == 2u) {
                storage_images.emplace(w[1]);
            } else if (opcode == spv::Op::OpTypeArray || opcode == spv::Op::OpTypeRuntimeArray || opcode == spv::Op::OpTypePointer) {
                auto element = opcode == spv::Op::OpTypePointer ? w[3] : w[2];
                if (storage_images.contains(element)) { storage_images.emplace(w[1]); }
                if (read_only.contains(element)) { read_only.emplace(w[1]); }
            } else if (opcode == spv::Op::OpVariable && !read_only.contains(w[2]) && !read_only.contains(w[1]) &&
                       (w[3] == static_cast<uint32_t>(spv::StorageClass::StorageBuffer) ||
                        (w[3] == static_cast<uint32_t>(spv::StorageClass::UniformConstant) && storage_images.contains(w[1])))) {
                *raster_requirements |= stores;
            }
        }
        offset += instruction_word_count;
    }
    if (module_has_subgroup_barrier(words, word_count)) {
        declared_capability_features |= target_feature::subgroup_basic;
    }
    return (emitted_requirements &
            ~capability_owned_target_features) |
           declared_capability_features;
}

SpirvTargetFeatureMask reconcile_spirv_target_features(
    luisa::span<const luisa::span<const uint32_t>> modules,
    SpirvTargetFeatureMask emitted_requirements,
    SpirvRasterFeatureMask *raster_requirements) noexcept {
    auto reconciled = emitted_requirements &
                      ~capability_owned_target_features;
    if (raster_requirements) { *raster_requirements &= ~raster_feature::kCapabilityMask; }
    for (auto module : modules) {
        SpirvRasterFeatureMask stage{};
        reconciled |= reconcile_spirv_target_features(
            module.data(), module.size(), 0u, raster_requirements ? &stage : nullptr);
        if (raster_requirements) { *raster_requirements |= stage; }
    }
    return reconciled;
}

SpirvTargetFeatureMask2 reconcile_spirv_target_features2(
    const uint32_t *words, size_t word_count,
    SpirvTargetFeatureMask2 emitted_requirements2) noexcept {
    constexpr auto header_word_count = 5u;
    LUISA_ASSERT(words != nullptr && word_count >= header_word_count,
                 "Validated SPIR-V module has no complete header.");
      SpirvTargetFeatureMask2 declared_features2{};
      luisa::unordered_map<uint32_t, uint32_t> scalar_float_widths;
      luisa::unordered_set<uint32_t> encoded_float_types;
      luisa::unordered_map<uint32_t, uint32_t> vector_element_types;
      for (size_t offset = header_word_count; offset < word_count;) {
          auto instruction = words[offset];
          auto instruction_word_count =
              static_cast<size_t>(instruction >> 16u);
          auto opcode = static_cast<spv::Op>(instruction & 0xffffu);
          LUISA_ASSERT(
              instruction_word_count != 0u &&
                  instruction_word_count <= word_count - offset,
              "Validated SPIR-V module contains a malformed instruction at word {}.",
              offset);
          if (opcode == spv::Op::OpTypeFloat) {
              LUISA_ASSERT(instruction_word_count == 3u ||
                               instruction_word_count == 4u,
                           "Malformed OpTypeFloat at SPIR-V word {}.", offset);
              if (instruction_word_count == 3u) {
                  scalar_float_widths.emplace(words[offset + 1u], words[offset + 2u]);
              } else {
                  encoded_float_types.emplace(words[offset + 1u]);
              }
          } else if (opcode == spv::Op::OpTypeVector) {
              LUISA_ASSERT(instruction_word_count == 4u,
                           "Malformed OpTypeVector at SPIR-V word {}.", offset);
              vector_element_types.emplace(words[offset + 1u], words[offset + 2u]);
          } else if (opcode == spv::Op::OpFmaKHR) {
              LUISA_ASSERT(instruction_word_count == 6u,
                           "Malformed OpFmaKHR at SPIR-V word {}.", offset);
              auto result_type = words[offset + 1u];
              auto scalar_type = result_type;
              if (auto iter = vector_element_types.find(result_type);
                  iter != vector_element_types.end()) {
                  scalar_type = iter->second;
              }
              LUISA_ASSERT(!encoded_float_types.contains(scalar_type),
                           "OpFmaKHR must not be used on BFloat16KHR or encoded "
                           "floating-point types (word {}).", offset);
              auto width = scalar_float_widths.find(scalar_type);
              LUISA_ASSERT(width != scalar_float_widths.end(),
                           "OpFmaKHR result type is not a plain floating-point "
                           "scalar or vector (word {}).", offset);
              if (width->second == 16u) {
                  declared_features2 |= target_feature_v2::shader_fma_float16;
              } else if (width->second == 64u) {
                  declared_features2 |= target_feature_v2::shader_fma_float64;
              }
          } else if (opcode == spv::Op::OpCapability) {
            LUISA_ASSERT(
                instruction_word_count == 2u,
                "Malformed OpCapability at SPIR-V word {}.", offset);
            declared_features2 |= target_feature2_from_capability(
                static_cast<spv::Capability>(words[offset + 1u]));
        } else if (opcode == spv::Op::OpExtension && instruction_word_count > 1u) {
            auto max_bytes = (instruction_word_count - 1u) * sizeof(uint32_t);
            auto raw = reinterpret_cast<const char *>(words + offset + 1u);
            auto len = strnlen(raw, max_bytes);
            luisa::string_view ext{raw, len};
            if (ext == "SPV_EXT_shader_subgroup_partitioned") {
                declared_features2 |= target_feature_v2::subgroup_partitioned_ext;
            }
        }
        offset += instruction_word_count;
    }
    return (emitted_requirements2 & ~capability_owned_target_features2) |
           declared_features2;
}

SpirvTargetFeatureMask2 reconcile_spirv_target_features2(
    luisa::span<const luisa::span<const uint32_t>> modules,
    SpirvTargetFeatureMask2 emitted_requirements2) noexcept {
    auto reconciled = emitted_requirements2 & ~capability_owned_target_features2;
    for (auto module : modules) {
        reconciled |= reconcile_spirv_target_features2(module.data(), module.size(), 0u);
    }
    return reconciled;
}

}// namespace lc::spirv
