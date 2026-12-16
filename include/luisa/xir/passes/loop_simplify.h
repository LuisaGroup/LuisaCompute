#pragma once

#include <cstddef>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class Function;
class PassReport;

// Plain-CFG loop canonicalization (LoopSimplify):
// - gives every natural loop a single dedicated preheader,
// - merges multiple backedges into a single latch block,
// - splits non-dedicated exit blocks so every exit block only has
//   predecessors inside the loop.
//
// Structured control flow and coroutine control flow (CORO_SUSPEND /
// CORO_RESUME / CORO_TERMINATE) fail closed and leave the function unchanged.
// A loop whose header is the function entry block keeps no preheader because
// inserting one would require replacing the fixed entry block.
struct LoopSimplifyInfo {
    size_t preheader_inserted_count{0u};
    size_t latch_inserted_count{0u};
    size_t dedicated_exit_inserted_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return preheader_inserted_count != 0u ||
               latch_inserted_count != 0u ||
               dedicated_exit_inserted_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopSimplifyInfo
loop_simplify_pass_run_on_function(Function *function) noexcept;

[[nodiscard]] LUISA_XIR_API LoopSimplifyInfo
loop_simplify_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
