#pragma once

#include <cstddef>

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

struct NaryReassociateOptions {
    bool enable_fast_math{false};
};

struct NaryReassociateInfo {
    size_t reassociated_inst_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return reassociated_inst_count != 0u;
    }
};

// Reassociates binary integer add/multiply expressions using dominating
// existing subexpressions, and distributes integer addition over constant
// multiplication when the products already dominate. Floating-point add/multiply
// is only touched when `enable_fast_math` is enabled. Annotated expression
// nodes are opaque leaves and coroutine suspension boundaries are never
// crossed.
[[nodiscard]] LUISA_XIR_API NaryReassociateInfo nary_reassociate_pass_run_on_function(
    Function *function, NaryReassociateOptions options = {}) noexcept;
[[nodiscard]] LUISA_XIR_API NaryReassociateInfo nary_reassociate_pass_run_on_module(
    Module *module, PassReport *report = nullptr) noexcept;
[[nodiscard]] LUISA_XIR_API NaryReassociateInfo nary_reassociate_pass_run_on_module(
    Module *module, NaryReassociateOptions options, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
