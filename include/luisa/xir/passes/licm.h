#pragma once

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

// Register-pressure budget for LICM. Hoisting a loop-invariant computation out
// of a GPU loop extends its live range across the entire loop; an unbounded
// hoist can destroy occupancy even when the computation is loop-invariant.
// The defaults cap cheap-hoisted live-in registers at 24 and expensive-hoisted
// live-in registers at 48, while always allowing hoists that do not increase
// (net_delta <= 0) loop live-in pressure.
struct LICMOptions {
    // Live-in 32-bit register cap for hoisting cheap pure ops that strictly
    // increase loop live-in register pressure (net_delta > 0).
    // Set to 0 to disable the register-pressure cap entirely.
    uint32_t max_cheap_hoist_live_in_32b{24u};
    // Live-in 32-bit register cap for hoisting expensive invariant ops
    // (invariant loads, SFU/transcendentals, div/mod, pure calls) with
    // net_delta > 0.
    uint32_t max_expensive_hoist_live_in_32b{48u};
    // Maximum net 32-bit live-in register growth per loop from hoisting cheap
    // ops (expensive ops allow 2x this budget).
    uint32_t max_net_reg_increase_per_loop_32b{12u};
    // Skip hoisting single trivial rematerializable offset/cast/GEP ops
    // (net_delta > 0) once loop live-in registers reach this threshold.
    uint32_t max_remat_offset_live_in_32b{16u};
};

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
[[nodiscard]] LUISA_XIR_API LICMInfo licm_pass_run_on_function(FunctionDefinition *def, LICMOptions options) noexcept;
[[nodiscard]] LUISA_XIR_API LICMInfo licm_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;
[[nodiscard]] LUISA_XIR_API LICMInfo licm_pass_run_on_module(Module *module, LICMOptions options, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
