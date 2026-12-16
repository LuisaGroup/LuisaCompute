# XIR Optimization Plan 10: Upgraded Dual-Scope Uniformity Analysis & GPU Speculative Execution

## Overview

Plan 10 upgrades `UniformityAnalysis` into a sound dual-scope (`WORKGROUP` / `SUBGROUP`), control-dependence-aware, memory-aware, and interprocedural dataflow analysis, adds the GPU `speculative_execution` pass for hoisting cheap pure operations out of divergent conditional arms, and wires uniformity-aware policies into `if_conversion`, `loop_unswitch`, `licm`, `jump_threading`, and the SSA optimization pipeline.

## Files Added / Updated

- **Upgraded UniformityAnalysis (`include/luisa/xir/passes/uniformity_analysis.h`, `src/xir/passes/uniformity_analysis.cpp`)**:
  - Added `enum class UniformityScope : uint8_t { WORKGROUP, SUBGROUP }`, `analyze_module(const Module *)`, `is_uniform(const Value *, UniformityScope)`, and `is_divergent(...)`, while preserving `is_uniform(const Value *)` as an exact alias for `UniformityScope::WORKGROUP` so SPIR-V/DXIL `NonUniformEXT` callers stay 100% conservative.
  - Sound per-scope greatest-fixed-point engine inside an explicitly whitelisted safe op set (any non-whitelisted op or divergent seed monotonically propagates divergence):
    - **Seeds**: `Constant`, kernel `ValueArgument`/`ResourceArgument`, `BLOCK_ID`/`BLOCK_SIZE`/`DISPATCH_SIZE`/`KERNEL_ID`/`WARP_SIZE`, `AllocaInst(SHARED)` base, uniform-operand resource queries (`*_SIZE`, `BUFFER_DEVICE_ADDRESS`, `ACCEL_SIZE`, texture samples); `SUBGROUP`-only seeds for `WARP_ACTIVE_*`, `WARP_FIRST_ACTIVE_LANE`, `WARP_READ_FIRST_ACTIVE_LANE`, and `WARP_READ_LANE(v, uniform_lane)`. Always-divergent seeds for `THREAD_ID`, `DISPATCH_ID`, `WARP_LANE_ID`, raster special registers, `WARP_PREFIX_*`, `WARP_IS_FIRST_ACTIVE_LANE`, atomics, clocks, etc.
    - **Control-dependence & `PhiInst`s (plain CFG)**: uses `PostDomTree` (`account_for_infinite_paths = true, ignore_unreachable = false`) with transitive post-dominance-frontier control divergence so uniform-bound loop IVs converge to uniform while divergent-bound loop IVs and sync-divergent merge PHIs (even with constant incoming values) stay divergent.
    - **Uniform memory loads**: uses `MemorySSA` for non-escaping `AllocaInst(LOCAL)` loads (uniform iff all reaching aliasing stores write uniform values at uniform indices under uniform control), and recognizes read-only direct `ResourceReadInst`s at uniform indices under uniform control when no aliasing/bindless/device-address writes exist.
    - **Interprocedural `analyze_module(const Module *)`**: computes call-graph summaries over reachable non-address-taken callables, propagating argument uniformity (when all call sites pass uniform values under uniform control) and return uniformity back to `CallInst` results.
    - **Structured CFG fallback**: handles structured functions cleanly without crashing and stays conservatively sound.
- **GPU Speculative Execution (`include/luisa/xir/passes/speculative_execution.h`, `src/xir/passes/speculative_execution.cpp`)**:
  - Plain-CFG and coroutine-free fail-closed; defaults to `only_divergent_branches = true` (skips `SUBGROUP`-uniform branches), `max_not_hoisted = 5`, `max_hoist_cost = 4`, `max_hoist_count = 4`, `allow_float_div = false`.
  - Hoists cheap, pure, total, operand-dominating `ArithmeticInst` (`is_arithmetic_op_safe_to_speculate`), total `CastInst` (excluding float-to-int `STATIC_CAST`), and `GEPInst` from unique-predecessor conditional arms into the header before the terminator, preserving metadata and enabling downstream `simplify_cfg` / `if_conversion` to collapse divergent arms to `SELECT`.
  - Never speculates integer div/mod, loads/resource reads, writes, barriers, `WARP_*`, `CLOCK`, or costly transcendentals (cost 5 > default budget 4).
- **Uniformity-Driven Optimizations & Pipeline**:
  - `include/luisa/xir/passes/if_conversion.h`, `src/xir/passes/if_conversion.cpp` — added opt-in `enable_uniformity_filter{false}` and `max_uniform_total_instruction_count{2u}` so divergent diamonds keep the full 16/32 budget while `SUBGROUP`-uniform diamonds only convert tiny (<= 2) cheap pure ALU diamonds without memory/SFU ops.
  - `include/luisa/xir/passes/loop_unswitch.h`, `src/xir/passes/loop_unswitch.cpp` — added opt-in `require_uniform_condition{false}` gating loop unswitching to `SUBGROUP`-uniform conditions.
  - `src/xir/passes/licm.cpp` — plain-CFG LICM prioritizes ready `SUBGROUP`-uniform candidates ahead of divergent ones in topological order.
  - `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — added `enable_speculative_execution{true}`, enabled `enable_jump_threading{true}` now that upgraded uniformity analysis landed, wired `speculative-execution` right before uniformity-filtered `if-conversion` in `ssa-finalize`.
  - `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`.
- **Tests**:
  - New `src/tests/unit/xir/test_uniformity_analysis.cpp` (32 tests / 544 asserts), new `src/tests/unit/xir/test_speculative_execution.cpp` (9 tests / 197 asserts), updated `src/tests/unit/xir/test_xir_pass_pipeline.cpp` (20 tests / 201 asserts), updated `src/tests/unit/xir/test_loop_unroll.cpp` (`non_uniform_bound` fixture now uses a genuinely lane-varying index).

## Verification & Observational Cost-Model Summary

- Host unit tests: `test_uniformity_analysis` (32/544), `test_speculative_execution` (9/197), `test_xir_pass_core_analyses` (15/105), `test_jump_threading` (16/153), `test_adce` (10/107), `test_loop_unroll` (18/137), `test_xir_passes` (452/3071), `test_xir_pass_pipeline` (20/201), `test_xir_pass_restructure_cfg` (98/1892), `test_xir_pass_mutation_safety` (28/185), `test_xir2ast_translators` (31/238), `test_spirv_control_flow_plan` (48/577), `test_spirv_target_feature_codegen` (38/714), `test_dxil_xir_codegen_cfg` (34/179), `test_coro_restructure_validation` (10/68), `test_codegen_cost_model` (7/124), and `scripts/check_cpp_no_throw.py` all passed.
- GPU integration tests (`test_bindless`, `test_warp`, `test_dsl`, `test_buffer`, `test_byte_buffer`, `test_shared_memory`, `test_matrix`, `test_dsl_autodiff` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 25/25 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan10_cost/summary.json` vs `plan09_cost`): exact zero regressions and zero `peak_live_regs_32b` increases across all 33 backend × case pairs (defects unchanged at 29).
