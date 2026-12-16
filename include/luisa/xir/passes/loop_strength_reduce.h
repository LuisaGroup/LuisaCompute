#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class Function;
class PassReport;

// Loop strength reduction (LSR) on plain (destructured) CFG.
//
// For every innermost canonical loop, integer index/offset operands of GEP,
// resource read/write, and atomic instructions whose SCEV is an affine
// additive recurrence are grouped by (type, canonical base start, stride).
// Groups that eliminate at least one loop-variant multiply (or two loop-variant
// add/subtract operations) are rewritten into a single additive induction PHI
// `p = phi(base, p + stride)` plus `p + const_offset` users, preserving the
// exact operand type (32-bit recurrences never widen to 64-bit).
//
// New loop-carried IV PHIs are strictly capped by both
// `max_new_iv_phis_per_loop` and `max_loop_iv_phis` (the total header PHI count
// including pre-existing PHIs). Structured control flow and coroutine control
// flow fail closed and leave the function unchanged.
struct LoopStrengthReduceOptions {
    uint32_t max_new_iv_phis_per_loop{2u};
    uint32_t max_loop_iv_phis{6u};
};

struct LoopStrengthReduceInfo {
    size_t reduced_user_count{0u};
    size_t created_iv_phi_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return reduced_user_count != 0u || created_iv_phi_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopStrengthReduceInfo
loop_strength_reduce_pass_run_on_function(
    Function *function,
    LoopStrengthReduceOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API LoopStrengthReduceInfo
loop_strength_reduce_pass_run_on_module(
    Module *module,
    LoopStrengthReduceOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
