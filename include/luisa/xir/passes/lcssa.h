#pragma once

#include <cstddef>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class Function;
class FunctionDefinition;
class PassReport;

// Plain-CFG Loop-Closed SSA formation.
//
// For every natural loop (processed inner-to-outer) and every instruction
// defined inside the loop that has a reachable use outside the loop, LCSSA
// places a dedicated PHI at each dominated exit block and rewrites all
// external uses (using dominance-frontier merge PHIs when an external use is
// only reachable from multiple exits). For a PHI use, the effective use block
// is the incoming edge's predecessor block, matching LLVM's LCSSA contract.
//
// Structured CFG fails closed and is left unchanged.
struct LCSSAInfo {
    size_t inserted_phi_count{0u};
    size_t rewritten_use_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return inserted_phi_count != 0u || rewritten_use_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LCSSAInfo
lcssa_pass_run_on_function(Function *function) noexcept;

[[nodiscard]] LUISA_XIR_API LCSSAInfo
lcssa_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

// Returns true iff no reachable instruction defined inside any natural loop
// has a reachable use whose effective use block is outside that loop.
// Returns false for null or structured-CFG functions (fail closed); a bodyless
// declaration callable is vacuously in LCSSA form.
[[nodiscard]] LUISA_XIR_API bool
is_function_in_lcssa_form(FunctionDefinition *def) noexcept;

}// namespace luisa::compute::xir
