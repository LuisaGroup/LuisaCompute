#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>

namespace luisa::compute::xir {

class Module;
class PassReport;

// Interprocedural sparse conditional constant propagation over the plain-CFG
// functions of a module. Structured-CFG and coroutine functions are skipped
// without mutation and calls into or out of them are treated conservatively as
// overdefined. Kernel, raster-stage, external, uncalled, address-taken, and
// untrusted-caller functions keep their formal arguments overdefined so ABI
// roots are never specialized. Closed internal callables start their value
// arguments at Top and receive the meet of every reachable call-site actual;
// their return lattice feeds back into every reachable call site. Proven
// constant formal value arguments are replaced inside the callee body while the
// argument slot stays in the signature so `dead_arg_elim` can drop it safely.
// Annotated values and terminators are never replaced with shared constants;
// terminator metadata is transferred to the replacement branch.
struct IPSCCPInfo {
    size_t replaced_value_count{0u};
    size_t replaced_arg_count{0u};
    size_t replaced_call_result_count{0u};
    size_t folded_branch_count{0u};
    size_t removed_pure_call_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return replaced_value_count != 0u ||
               replaced_arg_count != 0u ||
               replaced_call_result_count != 0u ||
               folded_branch_count != 0u ||
               removed_pure_call_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API IPSCCPInfo
ipsccp_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
