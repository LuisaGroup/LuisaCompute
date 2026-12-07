#pragma once

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

struct LoopDeletionInfo {
    size_t deleted_zero_trip_loop_count{0u};
    size_t simplified_one_trip_loop_count{0u};
    size_t deleted_dead_loop_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return deleted_zero_trip_loop_count != 0u ||
               simplified_one_trip_loop_count != 0u ||
               deleted_dead_loop_count != 0u;
    }
};

// Structured-loop deletion. Every rewrite is fail-closed on the exact trip
// count, on single-entry/single-latch containment, on annotated loops, and on
// values that escape the loop. Null/bodyless functions are unchanged no-ops.
[[nodiscard]] LUISA_XIR_API LoopDeletionInfo loop_deletion_pass_run_on_function(FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API LoopDeletionInfo loop_deletion_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
