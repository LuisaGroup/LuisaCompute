#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/dll_export.h>
#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class Module;
class PassReport;

// Difference-constraint elimination pass (LLVM ConstraintElimination
// analogue) over plain-CFG scalar integer functions.
//
// The pass walks the dominator tree once in DFS preorder while maintaining two
// scoped difference-constraint systems:
//
//   * a signed system for scalar signed integer values (`int8/16/32/64`), and
//   * an unsigned system for scalar unsigned integer values
//     (`uint8/16/32/64`), where every registered variable carries the implicit
//     mathematical bounds `0 <= v <= type_max` (and signed variables carry
//     `type_min <= v <= type_max`).
//
// Every fact is represented as a difference constraint `x - y <= c` with a
// special zero node so `v <= c`, `v >= c`, `v < w`, `v == w`, and the facts
// implied by `MIN`/`MAX` are exact graph edges. Shortest paths with
// overflow-safe wide-integer weights answer queries exactly; contradictory
// scopes (negative cycles) disable folding conservatively. Active variables
// and explicit constraints are bounded by `max_variables` / `max_constraints`.
//
// Facts are ingested from exclusive branch edges (`ConditionalBranchInst` and
// `IfInst`), dominating `ASSUME` predicates (decomposing scalar boolean
// conjunction/disjunction/negation), and `MIN`/`MAX` instructions. Affine
// offsets such as `a + C` or `a - C` are only decomposed into a linear term
// after proving that wrap-around/underflow is impossible in the value's
// domain using the active constraint system, `KnownBits`, or `SCEV` no-wrap
// flags. Floating-point comparisons are never folded.
//
// Comparisons proven constant are replaced with boolean constants and folded
// `MIN`/`MAX` instructions are replaced with their implied operand. Erasure is
// deferred until the walk finishes so raw `Value *` keys remain valid.
//
// The pass fails closed on structured control flow, coroutine instructions,
// null, and bodyless functions.

struct ConstraintEliminationOptions {
    uint32_t max_constraints{64u};
    uint32_t max_variables{32u};
};

struct ConstraintEliminationInfo {
    size_t eliminated_comparison_count{0u};
    size_t folded_min_max_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return eliminated_comparison_count != 0u ||
               folded_min_max_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API ConstraintEliminationInfo
constraint_elimination_pass_run_on_function(
    FunctionDefinition *def,
    ConstraintEliminationOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API ConstraintEliminationInfo
constraint_elimination_pass_run_on_module(
    Module *module, ConstraintEliminationOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
