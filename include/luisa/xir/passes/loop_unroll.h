#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class Function;
class PassReport;

// Bounded, GPU-aware loop unrolling on plain (destructured) CFG.
//
// Preconditions (fail closed / skip the loop, never partially mutate it):
// - structured control flow and coroutine control flow are rejected,
// - only innermost canonical loops (single dedicated preheader, single latch,
//   single dedicated exit) already in LCSSA form are considered,
// - loops containing calls, allocas, switches/indexed branches, autodiff or
//   ray-query constructs are never unrolled.
//
// Unroll modes:
// - full unroll of small exact constant trip counts (including zero-trip
//   loops and single-block header-tested loops),
// - partial unroll of exact constant trip counts by a factor of 2/4, peeling
//   a constant remainder before the main loop,
// - one-iteration loop peeling when the first iteration carries a constant or
//   post-first-iteration-invariant header PHI that simplifies in steady state,
// - opt-in runtime unrolling of a canonical symbolic counted loop
//   (`enable_runtime_unroll`), which emits a scalar prologue loop for the
//   remainder and an unrolled main loop.
//
// Convergence rule: full/partial unrolling of a constant exact trip count is
// safe even with barriers/warp ops because every lane executes the same
// iterations. Runtime unrolling and peeling of a symbolic loop that contains
// convergent operations additionally require the loop exit condition to be
// proven workgroup-uniform.
//
// The local 32-bit register-pressure estimate is computed inside the pass; the
// observational shader cost model is never consulted.
struct LoopUnrollOptions {
    uint32_t full_unroll_max_insts{128u};
    uint32_t full_unroll_max_trip_count{16u};
    uint32_t partial_unroll_factor{4u};
    uint32_t partial_unroll_max_body_insts{32u};
    uint32_t max_live_in_32b_regs{24u};
    // Default to partial unrolling only; full unrolling is opt-in.
    bool enable_full_unroll{false};
    bool enable_partial_unroll{true};
    bool enable_runtime_unroll{false};
    bool enable_peeling{true};
    bool honor_user_unroll_hints{true};
    // Opt-in Pareto-optimal GPU profitability gate. When true, full unroll is
    // restricted to zero/single-trip loops, loops with IV-indexed local-array
    // GEPs (unlocking SROA/mem2reg scalarization), and tiny pure straight-line
    // loops; partial unroll requires a large constant trip count with a tiny
    // pure low-pressure body. Default false so standalone callers and raw
    // mechanics tests keep the unrestricted behavior.
    bool enable_profitability_heuristic{false};
};

struct LoopUnrollInfo {
    size_t fully_unrolled_loop_count{0u};
    size_t partially_unrolled_loop_count{0u};
    size_t peeled_loop_count{0u};
    size_t runtime_unrolled_loop_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return fully_unrolled_loop_count != 0u ||
               partially_unrolled_loop_count != 0u ||
               peeled_loop_count != 0u ||
               runtime_unrolled_loop_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopUnrollInfo
loop_unroll_pass_run_on_function(Function *function,
                                 LoopUnrollOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API LoopUnrollInfo
loop_unroll_pass_run_on_module(Module *module,
                               LoopUnrollOptions options = {},
                               PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
