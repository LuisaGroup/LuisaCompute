#pragma once

#include <cstddef>

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

struct SLSROptions {
    bool allow_cross_block_same_loop{true};
    bool allow_shift_rewrite{true};
    bool require_single_use_term{false};
};

struct SLSRInfo {
    size_t reduced_inst_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return reduced_inst_count != 0u;
    }
};

// Straight-line strength reduction for scalar modular integer arithmetic:
// turns arithmetic progressions `(B + c) * S`, `Base + (B + c) * S`, and
// constant-scaled `k * S` into incremental add/sub/shift chains relative to a
// dominating basis in the same block or immediate dominator at equal loop
// depth. Structured control flow is rejected without mutation, and chaining
// never crosses coroutine suspension boundaries.
[[nodiscard]] LUISA_XIR_API SLSRInfo slsr_pass_run_on_function(
    Function *function, SLSROptions options = {}) noexcept;
[[nodiscard]] LUISA_XIR_API SLSRInfo slsr_pass_run_on_module(
    Module *module, PassReport *report = nullptr) noexcept;
[[nodiscard]] LUISA_XIR_API SLSRInfo slsr_pass_run_on_module(
    Module *module, SLSROptions options, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
