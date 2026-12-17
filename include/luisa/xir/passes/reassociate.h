#pragma once

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

struct ReassociateOptions {
    bool enable_sub_to_add_neg{true};
    bool require_simplification_opportunity{false};
};

struct ReassociateInfo {
    size_t reassociated_inst_count{0u};
};

// Reassociates only exact modular integer add/multiply/subtract expressions.
// Annotated internal expression nodes are opaque leaves because reassociation
// does not provide a unique replacement instruction for their local metadata.
[[nodiscard]] LUISA_XIR_API ReassociateInfo reassociate_pass_run_on_function(FunctionDefinition *def, ReassociateOptions options) noexcept;
[[nodiscard]] LUISA_XIR_API ReassociateInfo reassociate_pass_run_on_module(Module *module, ReassociateOptions options, PassReport *report = nullptr) noexcept;
[[nodiscard]] LUISA_XIR_API ReassociateInfo reassociate_pass_run_on_function(FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API ReassociateInfo reassociate_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
