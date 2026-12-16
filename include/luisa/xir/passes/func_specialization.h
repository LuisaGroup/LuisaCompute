#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/dll_export.h>

namespace luisa::compute::xir {

class Module;
class PassReport;

// Code-size guarded function specialization for non-inlined CallableFunctions.
// Only direct-call, non-recursive, coroutine-free callables whose profitable
// scalar formal value argument (one that feeds control flow, SELECT, or a loop
// bound through a short pure scalar chain) receives at least two distinct
// constant argument patterns across their call sites are specialized. Each
// distinct pattern produces one cloned CallableFunction with the specialized
// formal arguments substituted by their constants; matching call sites are
// redirected to the clone. Kernel, raster-stage, and external functions are
// never specialized. Clones preserve the exact source signature (including
// specialized argument slots) so `dead_arg_elim` can drop unused arguments
// later without touching call-site arity.
struct FuncSpecializationOptions {
    uint32_t max_specializations_per_function{4u};
    uint32_t max_specialized_function_insts{256u};
    float max_total_module_growth_ratio{1.25f};
};

struct FuncSpecializationInfo {
    size_t specialized_function_count{0u};
    size_t redirected_call_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return specialized_function_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API FuncSpecializationInfo
func_specialization_pass_run_on_module(
    Module *module,
    FuncSpecializationOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
