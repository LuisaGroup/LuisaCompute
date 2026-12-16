#pragma once

#include <cstddef>
#include <luisa/core/dll_export.h>

namespace luisa::compute::xir {

class Function;
class Module;
class PassReport;

struct MemCpyOptInfo {
    // Redundant local aggregate copies eliminated:
    //   tmp = load(src); store(dst, tmp); ... = load(dst)
    // rewrites dst reads to src and erases the dead copy pair.
    size_t eliminated_copy_count{0u};
    // Store-load-store slot forwarding collapsed:
    //   store(a, x); v = load(a); store(b, v) -> store(b, x)
    size_t forwarded_slot_count{0u};
    // Full-aggregate loads rebuilt directly from per-field stores.
    size_t collapsed_fill_count{0u};
    size_t eliminated_load_count{0u};
    size_t eliminated_store_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return eliminated_copy_count != 0u ||
               forwarded_slot_count != 0u ||
               collapsed_fill_count != 0u ||
               eliminated_load_count != 0u ||
               eliminated_store_count != 0u;
    }
};

/// Plain-CFG-only local-aggregate copy optimization. Structured control flow
/// and functions containing coroutine suspension/resume operations are left
/// unchanged. Annotated instructions are never replaced or erased in a way
/// that drops or duplicates metadata.
[[nodiscard]] LUISA_XIR_API MemCpyOptInfo memcpy_opt_pass_run_on_function(Function *function) noexcept;
[[nodiscard]] LUISA_XIR_API MemCpyOptInfo memcpy_opt_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
