# XIR Optimization Plan 13: Advanced Loop Transforms (`loop_unswitch`, `loop_sink`, `loop_predication`/IRCE, `loop_idiom`, `loop_versioning_licm`, `loop_nest_opts`)

## Overview

Plan 13 adds six plain-CFG advanced loop transformations tailored to GPU shaders (preserving CFG reducibility for SPIR-V `restructure_cfg`, enforcing workgroup/subgroup convergence safety, and bounding code size and live-in register pressure):
1. **Generalized `loop_unswitch`**: trivial preheader exit hoisting (zero cloning), opt-in non-trivial cloning with writes/symbolic trips, and mandatory workgroup/subgroup uniformity guards for barriers/warp ops.
2. **`loop_sink`**: GPU register-pressure relief via cold-path sinking and occupancy-triggered 1-cycle rematerialization sinking.
3. **`loop_predication`**: break-guard folding (`if (i >= M) break;` -> `min(N, M)`), Inductive Range-Check Elimination (IRCE), and consecutive guard widening.
4. **`loop_idiom`**: Kernighan `POPCOUNT`, unsigned `CTZ`, and closed-form affine constant-step sum reduction collapse (`init + tc * C`).
5. **`loop_versioning_licm`**: opt-in same-buffer index-disjointness versioning (`(k < start) | (k >= end)` gated on `start < end`).
6. **`loop_nest_opts`**: `loop_flatten` (default-on) plus opt-in `loop_interchange`, `loop_unroll_and_jam`, and `loop_distribute`.

## Files Added / Updated

- **Part A — Unswitch Generalization, LoopSink, and LoopPredication/IRCE**:
  - Updated `include/luisa/xir/passes/loop_unswitch.h`, `src/xir/passes/loop_unswitch.cpp`: added `allow_trivial_unswitch{true}`, `allow_side_effects_in_loop{false}`, `allow_writes_in_loop{false}`, `allow_symbolic_trip_count{false}`, `trivial_unswitched_loop_count`, and mandatory barrier/warp uniformity enforcement (`WORKGROUP` for block barriers, `SUBGROUP` for warp/quad/implicit-LOD ops) plus coroutine fail-closed rejection.
  - New `include/luisa/xir/passes/loop_sink.h`, `src/xir/passes/loop_sink.cpp`: cold-path sinking for cheap pure preheader ops whose uses reside in a non-latch-dominating loop block (never sinking into deeper nested loops or moving `LOAD`/`DIV`/`SFU`/`CALL`), plus pressure-triggered rematerialization sinking when loop live-in 32-bit registers exceed `reg_pressure_threshold_32b` (32) and all operands are already live-in. Safely skips non-sized custom/resource/cooperative-ref types.
  - New `include/luisa/xir/passes/loop_predication.h`, `src/xir/passes/loop_predication.cpp`: break-guard folding to `min(N, M)` via `SELECT(M, N, N < M)`, IRCE `[0, N)` split into guard-free `main_loop` + `post_loop` (with signed `max(0, min(N, hi))`, accumulator/exit-PHI threading, and barrier uniformity guard), and consecutive pure guard widening.
- **Part B — LoopIdiom, LoopVersioningLICM, LoopNestOpts, and Pipeline Wiring**:
  - New `include/luisa/xir/passes/loop_idiom.h`, `src/xir/passes/loop_idiom.cpp`: recognizes pure-body Kernighan `POPCOUNT` loops (32/64-bit), unsigned `CTZ` bit-scan loops (`SELECT(ctz, 0, x == 0)`), and affine constant-step sum reductions (`init + tc * C`, float32 strictly gated on `enable_fast_math`).
  - New `include/luisa/xir/passes/loop_versioning_licm.h`, `src/xir/passes/loop_versioning_licm.cpp`: opt-in same-buffer index-disjointness versioning (`BUFFER_READ(A, k)` vs `BUFFER_WRITE(A, i)`) emitting `(start < end) & ((k < start) | (k >= end))` so zero-trip loops never speculatively load, with fallback preservation and barrier uniformity guard.
  - New `include/luisa/xir/passes/loop_nest_opts.h`, `src/xir/passes/loop_nest_opts.cpp`: `loop_flatten` (2D constant-bound `i * N + j` -> flat `[0, M * N)` loop), opt-in `loop_interchange` (inner stride `> 1` -> `1`), opt-in `loop_unroll_and_jam` (outer unroll by factor with live-in register cap), and opt-in `loop_distribute` (fission of SSA-independent `NoAlias` streams above pressure threshold).
  - Updated `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp`, `src/xir/CMakeLists.txt`: added rollout flags (`enable_loop_unswitch`, `enable_loop_sink`, `enable_loop_predication`, `enable_loop_idiom`, `enable_loop_flatten` default `true`; `enable_loop_versioning_licm`, `enable_loop_interchange`, `enable_loop_unroll_and_jam`, `enable_loop_distribute` default `false`) and wired them in `ssa-finalize` on the plain-CFG GPU path (`!target_has_downstream_llvm_opt`).
- **Tests**:
  - New `src/tests/unit/xir/test_advanced_loops.cpp` (27 tests / 459 asserts) registered in `src/tests/CMakeLists.txt` and `src/tests/xmake.lua`.
  - Updated `src/tests/unit/xir/test_xir_pass_pipeline.cpp` (23 tests / 262 asserts).

## Verification & Observational Cost-Model Summary

- Host unit tests: `test_advanced_loops` (27/459), `test_xir_pass_pipeline` (23/262), `test_xir_passes` (452/3071), `test_uniformity_analysis` (32/544), `test_speculative_execution` (9/197), `test_loop_unroll` (18/137), `test_loop_canonicalization` (13/170), `test_xir_pass_loop_deletion` (25/111), `test_xir_pass_indvar_simplify` (36/175), `test_xir_pass_restructure_cfg` (98/1892), `test_xir_pass_mutation_safety` (28/185), `test_xir2ast_translators` (31/238), `test_bdce` (17/322), `test_codegen_cost_model` (7/124), `test_dxil_xir_codegen_cfg` (34/179), `test_dxil_xir_codegen_core` (22/255), `test_spirv_control_flow_plan` (48/577), `test_spirv_target_feature_codegen` (38/714), and `scripts/check_cpp_no_throw.py` all passed.
- GPU runtime tests (`test_dsl`, `test_shared_memory`, `test_warp`, `test_dsl_autodiff`, `test_matrix`, `test_buffer` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 19/19 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan13_cost/summary.json` vs `plan12_cost`): exact zero deltas across all 33 backend × case pairs (defects unchanged at 29).
