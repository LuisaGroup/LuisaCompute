#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

// GPU-oriented loop sinking pass (Plan 13 Part B).
//
// licm greedily hoists loop-invariant values into a loop preheader, extending
// their live ranges across the entire loop and potentially reducing GPU warp
// occupancy. LoopSink moves cheap pure rematerializable preheader
// computations back into the loop in two modes:
//
// 1. Cold-path sinking (always enabled): an instruction whose uses all live in
//    a loop-internal block that does not dominate every latch is sunk to that
//    block, so the hot iteration path no longer computes it.
// 2. Pressure-triggered rematerialization sinking: when the number of 32-bit
//    live-in registers crossing the loop exceeds `reg_pressure_threshold_32b`
//    (and the threshold is non-zero), a one-cycle instruction whose
//    non-constant operands are already live-in is sunk into its use target,
//    strictly reducing loop live-in pressure by the instruction's register
//    width.
//
// The pass operates on plain-CFG, coroutine-free functions only. Structured
// control flow and coroutine control flow are rejected without mutation.
struct LoopSinkOptions {
    // Enable rematerialization sinking of 1-cycle ops whose operands are
    // already live across the loop when loop live-in pressure exceeds this
    // threshold (0 disables pressure-triggered rematerialization).
    uint32_t reg_pressure_threshold_32b{32u};
    bool enable_pressure_sinking{true};
    // Cold-path sinking moves a preheader value into a loop-internal block
    // that does not dominate every latch. Disable when dynamic measurements
    // show that the extra per-iteration re-execution costs more than the
    // register live-range reduction saves.
    bool enable_cold_path_sinking{true};
    // Restrict pressure-triggered sinking to single-use instructions, and for
    // ArithmeticInst require a constant operand (or unary op), so only cheap
    // immediate-offset / cast / GEP rematerializations are sunk and multi-use
    // computations are never duplicated.
    bool pressure_sink_single_use_only{false};
};

struct LoopSinkInfo {
    size_t sunk_cold_inst_count{0u};
    size_t sunk_pressure_inst_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return sunk_cold_inst_count != 0u || sunk_pressure_inst_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API LoopSinkInfo
loop_sink_pass_run_on_function(
    Function *function, LoopSinkOptions options = {},
    PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API LoopSinkInfo
loop_sink_pass_run_on_module(
    Module *module, LoopSinkOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
