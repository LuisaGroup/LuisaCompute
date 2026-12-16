#pragma once

#include <cstddef>
#include <luisa/core/dll_export.h>

namespace luisa::compute::xir {

class Function;
class Module;
class PassReport;

struct GVNHoistOptions {
    // Register-pressure guard: maximum number of instructions hoisted out of
    // the arms of a single branch block. Further candidates in the same
    // branch are left in place and counted as budget rejections.
    size_t max_hoisted_per_branch{8u};
};

struct GVNSinkOptions {
    // Merge blocks with more predecessors than this are not considered.
    size_t max_predecessor_count{4u};
    // A candidate is only sunk when at most this many operands differ across
    // predecessors (each differing operand introduces a new PHI node).
    size_t max_differing_operands{2u};
};

struct SinkInfo {
    size_t sunk_inst_count{0u};
    // Candidates rejected because the target successor sits in a deeper
    // natural loop than the defining block.
    size_t rejected_deeper_loop_count{0u};
    // Nonzero when the function contains structured control flow or
    // coroutine operations and was left unchanged.
    size_t skipped_function_count{0u};

    [[nodiscard]] bool changed() const noexcept { return sunk_inst_count != 0u; }
};

struct GVNHoistInfo {
    size_t hoisted_inst_count{0u};
    // Candidate groups skipped because the per-branch hoist budget was
    // already consumed.
    size_t budget_rejected_count{0u};
    size_t skipped_function_count{0u};

    [[nodiscard]] bool changed() const noexcept { return hoisted_inst_count != 0u; }
};

struct GVNSinkInfo {
    // Number of merged operation groups sunk into merge blocks.
    size_t sunk_inst_count{0u};
    size_t created_phi_count{0u};
    // Candidate groups rejected because too many operands differed across
    // the predecessor arms.
    size_t rejected_operand_diff_count{0u};
    size_t skipped_function_count{0u};

    [[nodiscard]] bool changed() const noexcept { return sunk_inst_count != 0u; }
};

/// Plain-CFG-only code sinking: moves pure, total, unannotated instructions
/// into a dominated single-successor block right after its PHIs when all uses
/// (including PHI incoming edges) are dominated by the target and the target
/// is not inside a deeper natural loop. Structured control flow and
/// coroutine functions are left unchanged.
[[nodiscard]] LUISA_XIR_API SinkInfo sink_pass_run_on_function(Function *function) noexcept;
[[nodiscard]] LUISA_XIR_API SinkInfo sink_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

/// Plain-CFG-only conservative code hoisting: identical pure instructions
/// (or MemorySSA-verified non-volatile reads with the same clobbering access
/// dominating the branch) present on all immediate outgoing arms of a
/// conditional/indexed branch are hoisted into the branch block, bounded by a
/// per-branch budget. Structured control flow and coroutine functions are
/// left unchanged.
[[nodiscard]] LUISA_XIR_API GVNHoistInfo gvn_hoist_pass_run_on_function(
    Function *function, GVNHoistOptions options = {}) noexcept;
[[nodiscard]] LUISA_XIR_API GVNHoistInfo gvn_hoist_pass_run_on_module(
    Module *module, PassReport *report = nullptr, GVNHoistOptions options = {}) noexcept;

/// Plain-CFG-only code sinking into merge blocks: when all predecessors of a
/// merge block end with structurally equivalent unannotated pure instructions,
/// one instruction is sunk after the merge block's PHIs with PHIs for the
/// differing operands (bounded by GVNSinkOptions::max_differing_operands).
/// Structured control flow and coroutine functions are left unchanged.
[[nodiscard]] LUISA_XIR_API GVNSinkInfo gvn_sink_pass_run_on_function(
    Function *function, GVNSinkOptions options = {}) noexcept;
[[nodiscard]] LUISA_XIR_API GVNSinkInfo gvn_sink_pass_run_on_module(
    Module *module, PassReport *report = nullptr, GVNSinkOptions options = {}) noexcept;

}// namespace luisa::compute::xir
