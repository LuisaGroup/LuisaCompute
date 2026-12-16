#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>
#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

// Bit-Tracking Dead Code Elimination (BDCE).
//
// Uses DemandedBitsAnalysis to:
//   * replace zero-demanded integer instructions with zero and erase them;
//   * trivialize bitwise/arithmetic instructions whose demanded bits are
//     already determined by masks, known zeros/ones, or trailing zeros;
//   * replace individual dead operand uses with integer zero;
//   * remove integer instructions that become unused as a result.
//
// Soundness boundaries:
//   * Annotated instructions (non-empty metadata) are never replaced by a
//     shared operand or pooled constant; their metadata would be lost.
//   * Terminators and side-effecting instructions (atomic, resource write,
//     volatile access, call, print, assert, assume, synchronization, ...) are
//     never removed or rewritten.
//   * Multi-operand dead-use replacement follows LLVM's asymmetric BIT_AND /
//     BIT_OR operand-demand rule so at least one operand keeps a bit alive when
//     both operands share a known value.
//   * PHI incoming value uses are not replaced individually; a fully dead PHI
//     is handled at instruction granularity.
//   * Floating-point, matrix, resource, opaque, and custom types are not
//     rewritten.
//   * Works on both structured and plain CFG through `traverse_basic_blocks`.

struct BDCEInfo {
    size_t dead_inst_count{0u};
    size_t simplified_use_count{0u};
    size_t simplified_op_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return dead_inst_count != 0u ||
               simplified_use_count != 0u ||
               simplified_op_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API BDCEInfo
bdce_pass_run_on_function(Function *function) noexcept;

[[nodiscard]] LUISA_XIR_API BDCEInfo
bdce_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
