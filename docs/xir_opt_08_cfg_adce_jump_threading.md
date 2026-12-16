# XIR Optimization Plan 08: BreakCriticalEdges, SimplifyCFG Enhancements, ADCE, and Uniformity-Aware JumpThreading

## Overview

Plan 08 adds foundational plain-CFG canonicalization and aggressive dead-control-flow / correlated-branch passes with strict GPU convergence and SPIR-V reducibility guarantees:
1. `break_critical_edges` (on-demand helper and whole-function pass)
2. Enhanced `simplify_cfg` (common-successor folding, same-condition threading, bounded diamond head hoisting / tail sinking, and trivial switch / empty diamond-triangle to `SELECT` folding)
3. Post-dominance-based `adce` (Aggressive Dead Code Elimination)
4. Uniformity-aware `jump_threading` (opt-in via `OptimizationPipelineOptions::enable_jump_threading` until Plan 10 uniformity upgrades land)

## Files Added / Updated

- **BreakCriticalEdges (`include/luisa/xir/passes/break_critical_edges.h`, `src/xir/passes/break_critical_edges.cpp`)**:
  - Plain-CFG and coroutine-free fail-closed; provides both `split_critical_edge(src, dst, options)` and `break_critical_edges_pass_run_on_function/module`.
  - Splits edges `A -> B` where `A` has `> 1` distinct successor and `B` has `> 1` distinct predecessor (skipping `UnreachableInst`-only sinks by default and entry targets).
  - Redirects all terminator slots of `A` targeting `B` (including multi-case `IndexedBranchInst` edges) to one shared trampoline block `S` so `B`'s `PhiInst`s keep a single `(S, val)` entry; preserves CFG reducibility for `restructure_cfg`.
- **Enhanced SimplifyCFG (`include/luisa/xir/passes/simplify_cfg.h`, `src/xir/passes/simplify_cfg.cpp`)**:
  - Preserves all existing structured-CFG / coroutine behavior and 7-key stable report schema; gates the 4 new plain-CFG enhancements behind `!contains_structured_control_flow && !contains_coro_control_flow` with bounded fixed-point iteration:
    1. **Common-successor folding**: folds `ConditionalBranchInst(c, B, B)` and all-same-target `IndexedBranchInst` to `BranchInst(B)`, and prunes redundant `IndexedBranchInst` cases targeting `default_block`.
    2. **Same-condition threading**: threads through trivial `ConditionalBranchInst(c / !c, T, F)` blocks while enforcing loop-header / natural-loop reducibility and PHI dominance checks.
    3. **Bounded diamond head hoisting & tail sinking**: hoists up to 8 identical speculatable pure instructions per diamond and sinks identical tail pure instructions / non-volatile stores (at most 1 differing PHI-legal operand; rejects constant-index `GEP` / `SHUFFLE` / `EXTRACT` / `INSERT` index diffs and never moves convergent/wave/barrier/quad/implicit-LOD/atomic/call/alloca/coro ops).
    4. **Trivial switch & empty diamond/triangle to `SELECT`**: converts 1-case `IndexedBranchInst` to `BINARY_EQUAL + ConditionalBranchInst`, 2-case empty-arm `IndexedBranchInst` to a 2-`SELECT` chain, and empty diamonds/triangles (up to 4 `SELECT`-legal PHIs) to `SELECT(false_val, true_val, cond) + BranchInst(merge)`.
  - Updated `src/backends/metal4/metal_xir_pipeline.cpp` to use `SimplifyCFGInfo::changed()`.
- **ADCE (`include/luisa/xir/passes/adce.h`, `src/xir/passes/adce.cpp`)**:
  - Plain-CFG and coroutine-free fail-closed; uses `compute_post_dom_tree` with `PostDomTreeOptions{.account_for_infinite_paths = true, .ignore_unreachable = false}` and post-dominance frontiers for reverse control dependence.
  - Seeds liveness from entry, non-branch terminators, `!get_memory_info(I).is_removable_if_unused()`, all `THREAD_GROUP` ops (`SYNCHRONIZE_BLOCK`, `SPLIT_BARRIER_*`, `WARP_*`, `RASTER_QUAD_*`, `SHADER_EXECUTION_REORDER`), implicit-LOD texture samples, `PRINT`/`ASSERT`/`ASSUME`/`CLOCK`/`RASTER_DISCARD`/`RAY_QUERY_*`/`AUTODIFF_*`/`OUTLINE`.
  - Preserves potentially infinite loops; conservatively neutralizes dead loops proven terminating by `SCEVAnalysis` with no escaping values or live exit PHIs.
  - Rewrites dead conditional/indexed branches to their nearest live strict post-dominator under natural-loop reducibility and live-PHI agreement checks (forcing unrewritable branches live to fixpoint before mutating), deletes dead instructions, and cleans up via `simplify_cfg` + `phi_cleanup`.
- **Uniformity-Aware JumpThreading (`include/luisa/xir/passes/jump_threading.h`, `src/xir/passes/jump_threading.cpp`)**:
  - Plain-CFG and coroutine-free fail-closed; enforces mandatory workgroup uniformity on both candidate block branch condition/selector and predecessor branch (with transitive post-dominance control-dependence closure), natural-loop reducibility (never splits loop headers or enters loop bodies from outside), pure-only instruction whitelist, and duplication budget (`max_duplication_insts = 8`, `max_threads_per_function = 32`).
  - Handles PHI-of-constants (conditional and indexed branches), local pure constant folding, and correlated integer/bool comparisons (including interval implication).
  - Supports single-pred terminator folding, instruction-empty direct redirect (preserving remaining incoming PHI edges), and block cloning with pruned IDF SSA repair.
- **Pipeline, Build & Tests**:
  - `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — wired `adce` right before `simplify-cfg` in `ssa-finalize`, and added opt-in `enable_jump_threading{false}` before `merged-load-store-motion`/`gvn`.
  - `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`.
  - New tests: `src/tests/unit/xir/test_break_critical_edges.cpp` (8 tests / 109 asserts), `src/tests/unit/xir/test_adce.cpp` (10 tests / 107 asserts), `src/tests/unit/xir/test_jump_threading.cpp` (16 tests / 153 asserts); extended `src/tests/unit/xir/test_xir_pass_simplify_cfg.cpp` (44 tests / 415 asserts), `src/tests/unit/xir/test_xir_pass_pipeline.cpp` (20 tests / 189 asserts), and updated `src/tests/unit/xir/test_xir_pass_restructure_cfg.cpp` (98 tests / 1892 asserts).

## Verification & Observational Cost-Model Summary

- Host unit tests: `test_break_critical_edges` (8/109), `test_adce` (10/107), `test_jump_threading` (16/153), `test_xir_passes` (452/3071), `test_xir_pass_pipeline` (20/189), `test_xir_pass_restructure_cfg` (98/1892), `test_xir_pass_mutation_safety` (28/185), `test_xir2ast_translators` (31/238), `test_spirv_control_flow_plan` (48/577), `test_dxil_xir_codegen_cfg` (34/179), `test_coro_restructure_validation` (10/68), and `scripts/check_cpp_no_throw.py` all passed.
- GPU integration tests (`test_dsl`, `test_warp`, `test_shared_memory`, `test_buffer`, `test_byte_buffer`, `test_dsl_autodiff` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 19/19 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan08_cost/summary.json` vs `plan07_cost`): exact zero regressions and zero `peak_live_regs_32b` increases across all 33 backend × case pairs (defects unchanged at 29).
