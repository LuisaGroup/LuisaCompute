#pragma once

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

struct LICMInfo {
    // Total number of hoisted instruction moves (structured + plain-CFG).
    size_t hoisted_count{0u};
    size_t hoisted_structured_count{0u};
    size_t hoisted_plain_cfg_count{0u};
    // Number of loop-local scalar allocas promoted to SSA values (plain CFG).
    size_t promoted_scalar_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return hoisted_count > 0u || promoted_scalar_count > 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LICMInfo licm_pass_run_on_function(FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API LICMInfo licm_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
