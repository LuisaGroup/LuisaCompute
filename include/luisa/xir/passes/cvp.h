#pragma once

#include <luisa/core/stl/memory.h>
#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;
class BasicBlock;
class Instruction;
class Value;

// Correlated Value Propagation pass.
//
// The pass walks the dominator tree of every function definition and pushes
// facts along control-flow edges whose target block is *exclusively* entered
// from the dominating branch header, so nested guards accumulate facts along
// dominating paths. Four fact kinds are tracked:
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
//     (`if (p.x < w & p.y < h) { if (p.x < w) ... }`);
//   * dominating `AssumeInst` facts: every `AssumeInst(cond)` records the same
//     facts as testing `cond == true` for the remainder of its block and every
//     block it dominates.
//
// Forward range derivation propagates intervals through `MIN`/`MAX`/`CLAMP`/
// `ABS`, bit masks, shifts, `MOD`, `POPCOUNT`/`CLZ`/`CTZ`, integer casts and
// `SELECT`, refined by KnownBits. Range facts power strength reduction of
// signed division/modulo by powers of two when the dividend is proven
// non-negative (never for negative/unknown signed dividends), `ABS`/`MIN`/
// `MAX`/`CLAMP`/`SELECT` folding, and comparison folding.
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
    // Counts signed division/modulo by a power of two converted to a shift or
    // bit mask because the dividend is proven non-negative.
    size_t strength_reduced_inst_count{0u};
    // Counts `ABS`/`MIN`/`MAX`/`CLAMP`/`SELECT` instructions folded away.
    size_t simplified_inst_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return replaced_inst_count != 0u ||
               strength_reduced_inst_count != 0u ||
               simplified_inst_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API CVPInfo cvp_pass_run_on_function(FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API CVPInfo cvp_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

// Read-only correlated-value queries for other passes (LICM, speculative
// execution). Facts are derived from dominating edges and dominating
// `AssumeInst`s; block queries answer for the end of the block (after every
// non-terminator instruction, including assumes), while instruction queries
// answer for the point immediately before that instruction.
class LUISA_XIR_API CVPAnalysis {

private:
    struct Impl;
    luisa::unique_ptr<Impl> _impl;

public:
    CVPAnalysis() noexcept;
    ~CVPAnalysis() noexcept;
    CVPAnalysis(CVPAnalysis &&) noexcept;
    CVPAnalysis &operator=(CVPAnalysis &&) noexcept;
    CVPAnalysis(const CVPAnalysis &) = delete;
    CVPAnalysis &operator=(const CVPAnalysis &) = delete;

    void analyze(FunctionDefinition *def) noexcept;
    void clear() noexcept;

    [[nodiscard]] bool is_proven_nonzero(
        const Value *value, const BasicBlock *at) const noexcept;
    [[nodiscard]] bool is_proven_nonzero(
        const Value *value, const Instruction *at_instruction) const noexcept;

    // True when evaluating integer `lhs <op> rhs` (op is `BINARY_DIV` or
    // `BINARY_MOD`) at the given point cannot divide by zero and, for signed
    // integers, cannot hit `INT_MIN / -1`.
    [[nodiscard]] bool is_safe_integer_div_or_mod(
        const Value *lhs, const Value *rhs,
        const BasicBlock *at) const noexcept;
    [[nodiscard]] bool is_safe_integer_div_or_mod(
        const Value *lhs, const Value *rhs,
        const Instruction *at_instruction) const noexcept;
};

}// namespace luisa::compute::xir
