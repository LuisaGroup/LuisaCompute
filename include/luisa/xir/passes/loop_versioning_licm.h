#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

// Opt-in loop-versioning LICM pass (Plan 13 Part B).
//
// XIR resource buffer arguments may alias, so LICM cannot hoist a
// loop-invariant `BUFFER_READ(A, k)` when the loop writes `BUFFER_WRITE(A, i)`
// on the same buffer. This pass versions a canonical innermost counted loop
// `for (i = start; i < end; ++i)` when every memory-writing instruction in the
// loop is a same-buffer `BUFFER_WRITE(A, i)` (or an SCEV-addrec proven
// no-wrap equivalent of the induction variable) and at least one
// loop-invariant `BUFFER_READ(A, k)` of the same integer index type must
// execute on the first iteration. Reads behind a body branch are not hoisted.
//
// The runtime index-disjointness check
//   no_alias = (k < start) | (k >= end)
// is combined with `start < end` so a zero-trip loop never speculatively
// executes the hoisted read. The loop is cloned into a versioned copy whose
// preheader performs the hoisted reads and an original fallback copy for
// aliasing and zero-trip runs. Live-out values are merged in the unique exit
// block with PHIs. Loops containing workgroup/subgroup barriers or warp
// collectives require the version check inputs to be uniform at the matching
// scope before versioning.
//
// The pass operates on plain-CFG, coroutine-free functions only. Structured
// control flow and coroutine control flow are rejected without mutation.
struct LoopVersioningLICMOptions {
    uint32_t max_versioned_body_insts{32u};
    uint32_t min_hoistable_loads{1u};
};

struct LoopVersioningLICMInfo {
    size_t versioned_loop_count{0u};
    size_t hoisted_load_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return versioned_loop_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopVersioningLICMInfo
loop_versioning_licm_pass_run_on_function(
    Function *function, LoopVersioningLICMOptions options = {},
    PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API LoopVersioningLICMInfo
loop_versioning_licm_pass_run_on_module(
    Module *module, LoopVersioningLICMOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
