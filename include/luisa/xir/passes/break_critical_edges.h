#pragma once

#include <cstddef>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class BasicBlock;
class Function;
class PassReport;

struct BreakCriticalEdgesOptions {
    // Unreachable-only sink blocks are terminal padding used by dead-branch
    // lowering; splitting their incoming edges only creates extra trampolines.
    bool skip_unreachable_targets{true};
};

struct BreakCriticalEdgesInfo {
    size_t split_edge_count{0u};
    [[nodiscard]] bool changed() const noexcept { return split_edge_count != 0u; }
};

// Splits one block-level critical edge `src -> dst` by inserting a single-entry,
// single-exit trampoline block owned by `src`'s function definition. Every
// terminator slot of `src` that targets `dst` is redirected to the same
// trampoline, and every PHI entry in `dst` for predecessor `src` is moved to the
// trampoline. Plain CFG only; structured or coroutine-bearing functions fail
// closed (`nullptr`).
[[nodiscard]] LUISA_XIR_API BasicBlock *split_critical_edge(
    BasicBlock *src, BasicBlock *dst,
    BreakCriticalEdgesOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API BreakCriticalEdgesInfo
break_critical_edges_pass_run_on_function(
    Function *function,
    BreakCriticalEdgesOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API BreakCriticalEdgesInfo
break_critical_edges_pass_run_on_module(
    Module *module, PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API BreakCriticalEdgesInfo
break_critical_edges_pass_run_on_module(
    Module *module, BreakCriticalEdgesOptions options,
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
