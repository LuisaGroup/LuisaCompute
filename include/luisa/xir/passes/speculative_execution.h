#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;
class Function;

// GPU speculative execution.
//
// Hoists cheap, total, non-trapping, side-effect-free instructions from the
// unique-predecessor arm(s) of a conditional branch into the dominating header
// block. This shrinks or empties divergent conditional arms so downstream
// simplify_cfg / if_conversion can fold the branch into SELECT.
//
// The pass is plain-CFG-only and fails closed on structured control flow,
// coroutine suspension boundaries, and unterminated blocks.
struct SpeculativeExecutionOptions {
    // Only speculate across subgroup-divergent branches. Subgroup-uniform
    // branches are predicted/skipped cheaply by GPUs as scalar branches, so
    // hoisting their arms wastes work on the untaken path.
    bool only_divergent_branches{true};
    // Stop scanning an arm after this many non-hoistable instructions.
    uint32_t max_not_hoisted{5u};
    // Total speculation cost budget per conditional arm.
    uint32_t max_hoist_cost{4u};
    // Maximum number of instructions hoisted per conditional arm.
    uint32_t max_hoist_count{4u};
    // Floating-point division is non-trapping on the supported XIR targets,
    // but kept opt-in because it is substantially more expensive than simple
    // ALU operations. Integer division/modulo remain ineligible.
    bool allow_float_div{false};
    // Only hoist when every instruction in the arm can be moved and the arm
    // becomes an empty unconditional branch (all-or-nothing speculation).
    bool require_empty_arm{false};
};

struct SpeculativeExecutionInfo {
    size_t hoisted_inst_count{0u};
    size_t simplified_branch_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return hoisted_inst_count != 0u || simplified_branch_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API SpeculativeExecutionInfo
speculative_execution_pass_run_on_function(
    Function *function, SpeculativeExecutionOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API SpeculativeExecutionInfo
speculative_execution_pass_run_on_module(
    Module *module, PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API SpeculativeExecutionInfo
speculative_execution_pass_run_on_module(
    Module *module, SpeculativeExecutionOptions options,
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
