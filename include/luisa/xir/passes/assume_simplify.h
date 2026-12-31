#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>
#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

// Normalizes and cleans up `AssumeInst` hints:
//
//   * decomposes scalar boolean conjunctions (`assume(a & b)` ->
//     `assume(a); assume(b)`) up to a bounded depth and removes the dead
//     pure instructions that fed the original condition;
//   * removes trivial `assume(true)` hints and duplicate assumes already
//     assumed earlier in the same block or in a strictly dominating block;
//   * optionally folds `assume(false)` to an `UnreachableInst` terminator
//     (plain-CFG non-coroutine functions only) and removes the trailing
//     instructions plus stale successor PHI incoming edges;
//   * optionally strips all assumes and the newly dead pure ephemeral chains
//     that only fed them (non-coroutine functions only).
//
// Coroutine functions (any `CORO_SUSPEND`/`CORO_RESUME`/`CORO_TERMINATE`)
// never strip assumes and never fold `assume(false)`, so coroutine analyses
// and lowering observe the original assumptions.
  struct AssumeSimplifyOptions {
      bool decompose_conjunctions{true};
      bool remove_redundant{true};
      bool fold_assume_false_to_unreachable{false};
      bool strip_assumes{false};
      // When stripping assumes, retain runtime-dependent (non-constant)
      // AssumeInst hints so backends with a native assume instruction
      // (SPIR-V OpAssumeTrueKHR, LLVM llvm.assume) can lower them.
      bool retain_unconsumed_assumes{false};
  };

struct AssumeSimplifyInfo {
    size_t decomposed_assume_count{0u};
    size_t removed_trivial_assume_count{0u};
    size_t removed_redundant_assume_count{0u};
    size_t folded_unreachable_count{0u};
    size_t stripped_assume_count{0u};
    size_t removed_ephemeral_inst_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return decomposed_assume_count != 0u ||
               removed_trivial_assume_count != 0u ||
               removed_redundant_assume_count != 0u ||
               folded_unreachable_count != 0u ||
               stripped_assume_count != 0u ||
               removed_ephemeral_inst_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API AssumeSimplifyInfo assume_simplify_pass_run_on_function(
    FunctionDefinition *def, AssumeSimplifyOptions options = {}) noexcept;
[[nodiscard]] LUISA_XIR_API AssumeSimplifyInfo assume_simplify_pass_run_on_module(
    Module *module, AssumeSimplifyOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
