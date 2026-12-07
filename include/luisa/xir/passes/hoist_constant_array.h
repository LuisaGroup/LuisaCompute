#pragma once

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

// Hoists a local array that is fully initialized with constants in the function
// entry block into an aggregate `Constant`, replacing element loads with
// `EXTRACT` on that constant.
//
// The transformation is a strict specialization of the local-allocation
// lifetime: every element of `alloca T[N]` must be written by a constant store
// in the entry block before the first load of the array, the pointer must not
// escape (no call, atomic, phi, cast or stored-as-value use), and every load
// must read the hoisted image. Anything else is rejected conservatively so the
// pass is a no-op rather than a miscompile.
struct HoistConstantArrayInfo {
    size_t hoisted_array_count{0u};
    size_t rewritten_load_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return hoisted_array_count != 0u || rewritten_load_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API HoistConstantArrayInfo hoist_constant_array_pass_run_on_function(FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API HoistConstantArrayInfo hoist_constant_array_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
