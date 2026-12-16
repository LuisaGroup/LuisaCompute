#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>
#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class Function;
class PassReport;

struct JumpThreadingOptions {
    // Maximum number of non-PHI, non-terminator instructions a threaded block
    // may contain.
    size_t max_duplication_insts{8u};
    // Maximum number of successful edge threads per function invocation.
    size_t max_threads_per_function{32u};
};

struct JumpThreadingInfo {
    size_t threaded_edge_count{0u};
    size_t cloned_inst_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return threaded_edge_count != 0u;
    }
};

// Uniformity-aware jump threading on plain CFG.
//
// A block B ending in a conditional or indexed branch is threaded across an
// incoming edge P -> B only when:
//   - the branch condition/selector of B is provably workgroup-uniform,
//   - P ends in an unconditional branch or a uniform conditional/indexed branch,
//   - threading preserves reducibility (no loop headers are split and no edge
//     from outside a natural loop enters its body),
//   - B contains no convergent, memory, call, atomic, alloca or coroutine
//     instructions and fits within the duplication budget.
//
// Values defined in B that are used outside B are repaired with iterated
// dominance-frontier PHIs; values that cannot be repaired (e.g. lvalue GEPs)
// cause the candidate to be rejected before any mutation.
//
// Structured control flow and coroutine-bearing functions fail closed and are
// left unchanged.
[[nodiscard]] LUISA_XIR_API JumpThreadingInfo
jump_threading_pass_run_on_function(Function *function, JumpThreadingOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API JumpThreadingInfo
jump_threading_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API JumpThreadingInfo
jump_threading_pass_run_on_module(Module *module, JumpThreadingOptions options, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
