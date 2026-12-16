#pragma once

#include <cstddef>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;
class ConditionalBranchInst;

using LoopUnswitchCandidateFilter = bool (*)(
    const ConditionalBranchInst *branch,
    const void *context) noexcept;

struct LoopUnswitchOptions {
    // The initial implementation deliberately bounds cloning and performs at
    // most one rewrite per function by default. The instruction count includes
    // Phis and terminators in the complete natural-loop region.
    size_t max_loop_instruction_count{64u};
    size_t max_unswitched_loop_count{1u};

    // Permit an unknown-trip canonical top-tested loop by cloning its pure
    // entry condition into a guard. The invariant selector is evaluated only
    // on the guard's entering edge, so the zero-trip path retains the source
    // behavior. This is opt-in because it adds one guard block and is intended
    // for targets that can amortize the extra control over repeated varying
    // branches.
    bool enable_guarded_dynamic_trip{false};

    // Optional target policy. The generic pass already requires an invariant
    // condition and a read-only, cohort-insensitive loop. A target may impose
    // a stricter uniformity or profitability rule here.
    LoopUnswitchCandidateFilter candidate_filter{nullptr};
    const void *candidate_filter_context{nullptr};

    // When true, only unswitch loops whose invariant internal branch condition
    // is subgroup-uniform according to UniformityAnalysis. Divergent branches
    // would clone/duplicate work for every subgroup lane, so the opt-in GPU
    // policy keeps them in place.
    bool require_uniform_condition{false};

    // Generalized loop unswitching (Plan 13 Part A).
    //
    // Trivial unswitching hoists a loop-invariant early-exit guard into the
    // preheader without duplicating any loop block. It is enabled by default
    // and never increases code size.
    bool allow_trivial_unswitch{true};
    // Permit non-trivial loop cloning for loops containing side effects
    // (stores, atomics, calls, barriers, ...). The default stays strict so
    // the original read-only contract is preserved for existing callers.
    bool allow_side_effects_in_loop{false};
    // Alias for allow_side_effects_in_loop; either flag enables writing loops.
    bool allow_writes_in_loop{false};
    // Permit non-trivial unswitching of loops whose trip count is symbolic.
    // Writing loops imply this automatically; enable_guarded_dynamic_trip
    // still takes precedence and emits the guarded dispatch shape.
    bool allow_symbolic_trip_count{false};
};

struct LoopUnswitchInfo {
    size_t unswitched_loop_count{0u};
    size_t trivial_unswitched_loop_count{0u};
    size_t guarded_dynamic_loop_count{0u};
    size_t cloned_block_count{0u};
    size_t cloned_instruction_count{0u};
    size_t created_preheader_count{0u};
    size_t merged_live_out_count{0u};
    size_t structured_cfg_error_count{0u};
    size_t coroutine_cfg_error_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return unswitched_loop_count != 0u ||
               trivial_unswitched_loop_count != 0u;
    }
    [[nodiscard]] bool succeeded() const noexcept {
        return structured_cfg_error_count == 0u &&
               coroutine_cfg_error_count == 0u;
    }
};

// Unswitches canonical plain-CFG natural loops around a loop-invariant
// conditional.
//
// Trivial unswitching (enabled by default) hoists a loop-invariant early-exit
// guard executed before any side effect into the preheader without cloning.
// Non-trivial unswitching clones the loop into a true and a false copy and
// folds the invariant branch in each. By default only read-only loops with a
// positive constant trip count are cloned; allow_side_effects_in_loop /
// allow_writes_in_loop and allow_symbolic_trip_count relax those gates.
// Loops containing workgroup barriers (SYNCHRONIZE_BLOCK / SPLIT_BARRIER_*) or
// subgroup-convergent operations (WARP_*, RASTER_QUAD_*, implicit-LOD texture
// samples) require a uniform invariant condition at the matching scope before
// they may be cloned, so divergent threads can never take different barrier
// copies. Live-out SSA values are merged in the unique exit block. Structured
// CFG and coroutine functions are rejected without mutation and must first be
// lowered by destructure_cfg.
[[nodiscard]] LUISA_XIR_API LoopUnswitchInfo
loop_unswitch_pass_run_on_function(
    Function *function, LoopUnswitchOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API LoopUnswitchInfo
loop_unswitch_pass_run_on_module(
    Module *module, LoopUnswitchOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
