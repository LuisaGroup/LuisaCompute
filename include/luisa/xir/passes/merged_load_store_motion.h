#pragma once

#include <cstddef>
#include <luisa/core/dll_export.h>

namespace luisa::compute::xir {

class Function;
class Module;
class PassReport;

struct MergedLoadStoreMotionInfo {
    size_t hoisted_load_count{0u};
    size_t sunk_store_count{0u};
    // Nonzero when the function contains structured control flow or
    // coroutine operations and was left unchanged.
    size_t skipped_function_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return hoisted_load_count != 0u || sunk_store_count != 0u;
    }
};

/// Plain-CFG-only diamond (H -> {T, F} -> M) load hoisting and store sinking.
/// Structured control flow and functions containing coroutine
/// suspension/resume operations are left unchanged. Only unannotated loads
/// and writes are merged; barriers, convergent operations, aliasing accesses
/// and early exits block movement.
[[nodiscard]] LUISA_XIR_API MergedLoadStoreMotionInfo merged_load_store_motion_pass_run_on_function(Function *function) noexcept;
[[nodiscard]] LUISA_XIR_API MergedLoadStoreMotionInfo merged_load_store_motion_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
