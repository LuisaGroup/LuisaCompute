#pragma once

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

// Correlated Value Propagation pass.
//
// The pass walks the dominator tree of every function definition and pushes
// facts along control-flow edges whose target block is *exclusively* entered
// from the dominating branch header, so nested guards accumulate facts along
// dominating paths. Three fact kinds are tracked:
//
//   * boolean truth facts: on the true edge of `cond`, `cond == true`; scalar
//     `and`/`or`/`not` chains are decomposed so `a & b` true also proves `a` and
//     `b` true, and `~a` flips polarity;
//   * integer interval facts for scalar `int8/16/32/64` and `uint8/16/32/64`
//     values (`<`, `<=`, `>`, `>=`, `==`, `!=` against a constant, in the value
//     type's own signed or unsigned domain), plus exact label facts on exclusive
//     `SwitchInst` / `IndexedBranchInst` case edges;
//   * relational facts (`lhs <op> rhs`) for scalar integer comparisons, which
//     prove a dominated re-test even when both operands are runtime arguments
//     (`if (p.x < w & p.y < h) { if (p.x < w) ... }`).
//
// Facts are applied only inside blocks dominated by the block that owns the
// exclusive edge: operand uses are replaced by constants when the interval is a
// single point, and comparisons proven constant are folded outright. A `Phi`
// incoming value is additionally required to be dominated by the fact's scope,
// because it is evaluated on the predecessor edge rather than in the Phi block.
//
// Floating-point values are never propagated: `+0.0` compares equal to `-0.0`,
// and replacing one with the other changes operations such as `rcp`/`copysign`.
//
// Every rewrite leaves the module verifier-clean, the pass is idempotent, and it
// is a no-op on null or bodyless functions.

struct CVPInfo {
    // Counts replaced operand uses and folded comparison instructions.
    size_t replaced_inst_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return replaced_inst_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API CVPInfo cvp_pass_run_on_function(FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API CVPInfo cvp_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
