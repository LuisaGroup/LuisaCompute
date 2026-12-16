#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

// Tile-style loop-nest transforms (Plan 13 Part B).
//
// The pass operates on plain-CFG, coroutine-free functions only; structured
// control flow and coroutine control flow are rejected without mutation.
//
// 1. loop_flatten (enabled by default): a perfectly nested pair of canonical
//    constant-bound counted loops
//      for (i = 0; i < M; ++i) for (j = 0; j < N; ++j) body(i * N + j)
//    whose induction variables are only used through the linearized
//    expression `i * N + j` (or `j + i * N`) collapses into a single flat
//    loop `for (k = 0; k < M * N; ++k) body(k)`.
// 2. loop_interchange (opt-in): a perfectly nested 2-deep counted loop with
//    only affine buffer/shared/local array accesses `a * i + b * j + c` and
//    zero cross-iteration dependences is swapped when the innermost memory
//    stride drops from `> 1` to `1`.
// 3. loop_unroll_and_jam (opt-in): a perfectly nested 2-deep counted loop
//    with a constant outer trip count divisible by `unroll_and_jam_factor`,
//    no cross-outer-iteration memory dependences, and bounded live-in
//    register pressure duplicates the inner body `factor` times and steps the
//    outer induction by `factor`.
// 4. loop_distribute (opt-in): a single canonical counted loop whose body
//    partitions into two SSA-independent statement chains with provably
//    `NoAlias` memory streams is split into two sequential loops when the
//    loop live-in register count exceeds the configured threshold.
struct LoopNestOptsOptions {
    bool enable_flatten{true};
    bool enable_interchange{false};
    bool enable_unroll_and_jam{false};
    bool enable_distribute{false};
    uint32_t unroll_and_jam_factor{2u};
    uint32_t max_live_in_32b_regs{32u};
    uint32_t distribute_reg_pressure_threshold_32b{32u};
};

struct LoopNestOptsInfo {
    size_t flattened_loop_nest_count{0u};
    size_t interchanged_loop_nest_count{0u};
    size_t unroll_and_jammed_loop_count{0u};
    size_t distributed_loop_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return flattened_loop_nest_count != 0u ||
               interchanged_loop_nest_count != 0u ||
               unroll_and_jammed_loop_count != 0u ||
               distributed_loop_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopNestOptsInfo
loop_nest_opts_pass_run_on_function(
    Function *function, LoopNestOptsOptions options = {},
    PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API LoopNestOptsInfo
loop_nest_opts_pass_run_on_module(
    Module *module, LoopNestOptsOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
