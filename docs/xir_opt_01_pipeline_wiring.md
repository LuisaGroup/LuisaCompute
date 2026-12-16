# XIR Optimization Plan 01: Pipeline Wiring, DXIL SSA Enablement, and Plain-CFG LICM

## Overview

Plan 01 aligns LuisaCompute's XIR optimization pipelines across backends and closes three structural gaps:

1. **Plain-CFG LICM (`include/luisa/xir/passes/licm.h`, `src/xir/passes/licm.cpp`)**:
   - Retains structured `LoopInst` hoisting, adds safe `SimpleLoopInst` hoisting, and implements plain-CFG natural-loop LICM via `compute_dom_tree` + `discover_natural_loops`.
   - Requires a unique outside preheader ending in an unconditional `BranchInst` to the loop header (skipping cleanly when multiple outside predecessors exist, deferring preheader synthesis to Plan 06 `loop_simplify`).
   - Processes loops inner-to-outer and enforces strict soundness: only pure, non-convergent instructions (`get_memory_info(I).is_pure()`, excluding `THREAD_GROUP`, `CLOCK`, stateful `RAY_TRACING_QUERY_*`, and `CORO_*` boundaries) are hoisted; non-speculatable instructions (e.g., integer division) additionally require guaranteed execution with no preceding early-exit/trap instructions (`CALL`, `ASSERT`, `RASTER_DISCARD`, `UNREACHABLE`, `RETURN`).
   - Extends `LICMInfo` with `hoisted_structured_count`, `hoisted_plain_cfg_count`, `changed()`, and corresponding `PassReport` counters (`hoisted`, `hoisted_structured`, `hoisted_plain_cfg`).

2. **Standardized Shared Pipelines (`include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp`)**:
   - Extends `OptimizationPipelineOptions` with backward-compatible defaults (`enable_loop_rotation`, `enable_if_conversion`, `enable_vector_fusion`, `preserve_convergence`, `target_has_downstream_llvm_opt`).
   - Enriches `create_basic_optimization_pipeline` (structured-safe only), `create_post_inline_cleanup_pipeline` (`defer-local-aggregate-load` placed before `sroa`), and `create_ssa_optimization_pipeline` (bounded fixed-point simplification core + canonical one-shot finalize sequence to prevent pass oscillation).

3. **Backend Pipeline Integration**:
   - **DXIL** (`src/backends/common/dxil/dxil_codegen/normalize.cpp`): Wires post-inline cleanup → secondary `mem2reg` → `create_ssa_optimization_pipeline` (with `PassPipeline::Observer` when stats are collected) → verification → `dead_arg_elim` / `unused_callable_removal` / `simplify_cfg`, while preserving `O0` and `LUISA_XIR_DISABLE_OPTIMIZATION=1` bypasses.
   - **SPIR-V** (`src/backends/common/spirv/spirv_codegen/utils.cpp`): Replaces ad-hoc pass lists with shared `create_post_inline_cleanup_pipeline` + `create_ssa_optimization_pipeline` (`preserve_convergence = true`), keeping SPIR-V legalization and `restructure_cfg` boundaries intact.
   - **Metal4** (`src/backends/metal4/metal_xir_pipeline.cpp`): Sets `target_has_downstream_llvm_opt = true` on the shared SSA pipeline to skip redundant XIR loop rotation/indvar passes while gaining plain-CFG LICM, EarlyCSE, CVP, and select factoring.
   - **CUDA** (`src/backends/cuda/cuda_device.cpp`): Adds lightweight `fuse-consecutive-buffer-reads` + `early-cse` + `select-factor` after CFG normalization (shader cache revision bumped `33 -> 34`).

## Profiling & Cost-Model Findings (`codegen_cost_harness`)

Comparing `bin/release/harness/xir/runs/plan01_cost/summary.json` against baseline `5d83b4b30`:
- **DX `xir_post_opt`**: `loop_known` dynamic cost `128.125 -> 113.125` (`loop_invariant_pure_ops: 1 -> 0`), `loop_unknown` `64.125 -> 57.125` (`loop_invariant_pure_ops: 1 -> 0`), `sfu_fast`/`sfu_strict` `same_block_cse_duplicates: 1 -> 0`, `local_array_pressure` dynamic `70.125 -> 36.625`.
- **VK `xir_post_opt` & final SPIR-V**: `loop_known` / `loop_unknown` `loop_invariant_pure_ops: 1 -> 0`; final SPIR-V `loop_unknown` dynamic `48 -> 42.75`.
- **DX final DXIL**: `loop_unknown` dynamic improved `25.9375 -> 23.6875`.
- **Known interaction to monitor**: On DX `loop_known`, final `dxil_post_opt` regressed (`dynamic 5 -> 46`) because hoisting `x * 0.5` out of the 16-trip loop prevented vendored LLVM 3.7 from collapsing the unrolled fast-math recurrence; this will be re-evaluated once XIR-level FMA/InstCombine (Plan 02) and bounded unrolling (Plan 06) land.
