#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>
#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class Function;
class PassReport;

struct ADCEInfo {
    size_t removed_inst_count{0u};
    size_t simplified_branch_count{0u};
    size_t removed_block_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return removed_inst_count != 0u ||
               simplified_branch_count != 0u ||
               removed_block_count != 0u;
    }
};

// Post-dominance-based aggressive dead code elimination on plain CFG.
//
// Liveness is seeded from the entry block and from every instruction with
// observable side effects, convergent/subgroup operations, implicit-LOD
// texture samples, and non-branch terminators. Control dependences are
// propagated through post-dominance frontiers.
//
// Potentially infinite loops are preserved: the post-dominance tree accounts
// for infinite paths, so a cycle without a proven terminating exit has no
// finite live post-dominator and its controlling branches are kept live.
// Dead loops whose canonical induction pattern is proven terminating by SCEV
// and that contain no live instructions may be bypassed to their exit.
//
// Structured control flow and coroutine-bearing functions fail closed and are
// left unchanged.
[[nodiscard]] LUISA_XIR_API ADCEInfo adce_pass_run_on_function(Function *function) noexcept;
[[nodiscard]] LUISA_XIR_API ADCEInfo adce_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
