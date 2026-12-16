#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

// GPU loop predication, IRCE, and guard widening (Plan 13 Part C).
//
// The pass operates on plain-CFG, coroutine-free functions only; structured
// control flow and coroutine control flow are rejected without mutation.
//
// 1. Break-guard folding: for a canonical counted loop
//    `for (i = start; i < N; ++i) { if (i >= M) break; ... }` whose guard is
//    the first side-effect-free instruction in the loop body and whose exit
//    edge targets the same exit block with compatible exit PHIs, the loop
//    bound is rewritten to `min(N, M)` and the internal guard is removed.
// 2. IRCE (Inductive Range-Check Elimination): for a canonical counted loop
//    `for (i = 0; i < N; ++i)` with an internal reconverging range check
//    `if (i < hi) { then } else { else }`, the iteration space is split into
//    two sequential loops: main_loop over `[0, main_bound)` with the guard
//    folded to true and post_loop over `[main_bound, N)` with the guard folded
//    to false, where `main_bound = min(N, hi)` for unsigned induction types
//    and `main_bound = max(0, min(N, hi))` for signed induction types.
// 3. Guard widening: adjacent pure guards `if (iv < M)` followed by
//    `if (iv + C < M)` (C > 0) targeting the same fail block with identical
//    fail PHI incoming values are combined by strengthening the first guard
//    and folding the second guard, when the addition is provably wrap-free.
struct LoopPredicationOptions {
    bool enable_guard_widening{true};
    bool enable_break_guard_folding{true};
    bool enable_irce{true};
    uint32_t max_irce_body_insts{48u};
};

struct LoopPredicationInfo {
    size_t widened_guard_count{0u};
    size_t folded_break_guard_count{0u};
    size_t irce_split_loop_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return widened_guard_count != 0u ||
               folded_break_guard_count != 0u ||
               irce_split_loop_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopPredicationInfo
loop_predication_pass_run_on_function(
    Function *function, LoopPredicationOptions options = {},
    PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API LoopPredicationInfo
loop_predication_pass_run_on_module(
    Module *module, LoopPredicationOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
