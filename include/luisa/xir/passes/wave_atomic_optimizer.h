#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>
#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class Module;
class Function;
class PassReport;

// Wave-aggregated atomic optimizer.
//
// Rewrites eligible atomic read-modify-write instructions whose base address
// and indices are provably subgroup-uniform into a wave-aggregated form:
// all active lanes reduce/prefix-scan their contributions in registers with
// WARP_ACTIVE_* / WARP_PREFIX_* operations, only the first active lane issues
// the real atomic, and (when the return value is used) the single returned
// value is broadcast with WARP_READ_FIRST_ACTIVE_LANE and each lane
// reconstructs its exact per-lane old value from its exclusive lane offset.
//
// The pass is plain-CFG-only and fails closed on declarations, structured
// control flow, coroutine boundaries, and unterminated blocks. Atomics whose
// address is not provably subgroup-uniform are skipped and counted. Atomics
// already guarded by a dominating `if (WARP_IS_FIRST_ACTIVE_LANE())` branch
// are left untouched. EXCHANGE and COMPARE_EXCHANGE are never aggregated.
struct WaveAtomicOptimizerOptions {
    // Floating-point atomic add is non-associative, so it is only legal under
    // fast-math when the backend explicitly allows it.
    bool enable_fast_math{false};
    bool allow_float_atomic_add{false};
    // 64-bit integer wave operations require backend subgroup support for
    // extended (8/16/64-bit) subgroup arithmetic/broadcast.
    bool allow_int64_atomics{false};
    bool allow_shared_memory_atomics{true};
    bool allow_global_memory_atomics{true};
    // Reserved for a future runtime WARP_ACTIVE_ALL_EQUAL(addr) guard on
    // dynamically uniform addresses. Deliberately off by default; divergent
    // addresses are skipped.
    bool allow_dynamic_uniform_guard{false};
};

struct WaveAtomicOptimizerInfo {
    size_t optimized_atomic_count{0u};
    size_t optimized_const_inc_count{0u};
    size_t optimized_float_add_count{0u};
    size_t skipped_divergent_addr_count{0u};
    [[nodiscard]] bool changed() const noexcept { return optimized_atomic_count != 0u; }
};

[[nodiscard]] LUISA_XIR_API WaveAtomicOptimizerInfo
wave_atomic_optimizer_pass_run_on_function(
    Function *function,
    WaveAtomicOptimizerOptions options = {},
    PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API WaveAtomicOptimizerInfo
wave_atomic_optimizer_pass_run_on_module(
    Module *module,
    WaveAtomicOptimizerOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
