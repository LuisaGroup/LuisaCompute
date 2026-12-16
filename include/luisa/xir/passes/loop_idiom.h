#pragma once

#include <cstddef>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

// GPU shader loop-idiom recognition (Plan 13 Part B).
//
// The pass recognizes side-effect-free canonical plain-CFG loops with a
// single preheader, single latch, and single dedicated exit:
//
// 1. Kernighan popcount idiom:
//      while (x != 0) { x = x & (x - 1); count = count + 1; }
//    (header-tested or guarded rotated latch-tested) is replaced with
//    `count = init + POPCOUNT(x_init)`.
// 2. Trailing-zero bit-scan idiom (unsigned `uint32`/`uint64` only, because
//    the loop must use a logical shift right):
//      while ((x & 1) == 0 && x != 0) { x >>= 1; c += 1; }
//    is replaced with `c = init + SELECT(CTZ(x_init), 0, x_init == 0)`.
// 3. Affine constant-step sum reduction collapse:
//      for (i = 0; i < N; ++i) { sum += C; }
//    with loop-invariant `C` and integer `sum` (or `float32` only when
//    `enable_fast_math` is set) is replaced with `sum = init + tc * C`,
//    where `tc = N` for unsigned induction types and
//    `tc = SELECT(0, N, N > 0)` for signed induction types.
//
// The pass operates on plain-CFG, coroutine-free functions only. Structured
// control flow and coroutine control flow are rejected without mutation.
struct LoopIdiomOptions {
    // Permit the affine reduction collapse for float32 accumulators. Strict
    // math never reassociates the repeated additions into a multiply.
    bool enable_fast_math{false};
    // Recognize POPCOUNT and CTZ bit-scan loops.
    bool enable_bit_scan_idioms{true};
    // Recognize affine constant-step sum reduction loops.
    bool enable_affine_reduction_collapse{true};
};

struct LoopIdiomInfo {
    size_t popcount_idiom_count{0u};
    size_t ctz_idiom_count{0u};
    size_t collapsed_reduction_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return popcount_idiom_count != 0u ||
               ctz_idiom_count != 0u ||
               collapsed_reduction_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopIdiomInfo
loop_idiom_pass_run_on_function(
    Function *function, LoopIdiomOptions options = {},
    PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API LoopIdiomInfo
loop_idiom_pass_run_on_module(
    Module *module, LoopIdiomOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
