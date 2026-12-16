# XIR Optimization Plan 07: TargetTransformPolicy, VectorCombine, and Upgraded SLP/Loop Vectorization

## Overview

Plan 07 introduces a lightweight, deterministic target-capability transform policy strictly decoupled from the observational shader cost model, adds `vector_combine` for local vector extract/insert/shuffle/bitcast/dot cleanup, and upgrades both `slp_vectorization` and `loop_vectorization` with target-aware profitability and GPU register-pressure guards.

## Files Added / Updated

- **Target Transform Policy & Internal Heuristic**:
  - `include/luisa/xir/passes/target_transform_info.h` — plain POD `TargetTransformPolicy` with `gpu_default()` (`prefer_packed_fp16_alu = true`, `prefer_vector_fp32_alu = false`, `prefer_vector_memory_ops = true`, `max_live_reg_increase_32b = 4`) and `cpu_simd()` presets.
  - `src/xir/passes/transform_cost.h`, `src/xir/passes/transform_cost.cpp` — internal `TransformCostEstimator` strictly decoupled from `include/luisa/xir/passes/cost_model.h` (`analyze_xir_module_cost` is never included or invoked by any pass).
- **VectorCombine (`include/luisa/xir/passes/vector_combine.h`, `src/xir/passes/vector_combine.cpp`)**:
  - Safe on both structured and plain CFG, bounded fixed-point loop (max 8 iterations), strictly idempotent, metadata-preserving.
  - Rewrites: dead-lane scalarization (`EXTRACT(op(a, b), k)` including scalar/vector `SELECT` condition handling), `AGGREGATE` / full `INSERT`-chain recombination (`op(a, b)`), `SHUFFLE`/`EXTRACT`/`INSERT`/`AGGREGATE` simplifications (composition, identity elimination, `op(shuffle(a, m), shuffle(b, m)) -> shuffle(op(a, b), m)`, widening `SHUFFLE(CAST) -> CAST(SHUFFLE)`), `EXTRACT(BITWISE_CAST)` narrowing, single-lane local vector load narrowing (`GEP` + scalar `LOAD`), and fast-math-gated `DOT` / opt-in `DOT2ADD` recognition.
- **Upgraded SLP Vectorization (`include/luisa/xir/passes/slp_vectorization.h`, `src/xir/passes/slp_vectorization.cpp`)**:
  - Adds `SLPVectorizationOptions` (keeping backward-compatible no-options overloads) with `TransformCostEstimator` profitability (`new_cost < old_cost`) and `max_live_reg_increase_32b` occupancy caps.
  - Adds `BYTE_BUFFER_WRITE` / `DEVICE_ADDRESS_WRITE` store-chain vectorization (gated by `AlignmentAnalysis::is_aligned_and_nowrap_span`, `get_memory_info()`, `alias_analysis_query()`, inserted at the last write for SSA dominance), bottom-up `AGGREGATE` / `INSERT` trees (including mixed `ADD`/`SUB` via `SELECT` mask and zero-cost sequential extract reuse), horizontal reduction trees (`REDUCE_SUM`/`REDUCE_PRODUCT`/`REDUCE_MIN`/`REDUCE_MAX` and fast-math `DOT`), and packed `half2`/`half4` ALU seeds (while rejecting standalone `float` ALU pairs under `gpu_default()`).
- **Hardened Loop Vectorization (`include/luisa/xir/passes/loop_vectorization.h`, `src/xir/passes/loop_vectorization.cpp`)**:
  - Adds `LoopVectorizationOptions` (`packed_fp16_only` GPU mode vs `cpu_simd` mode, `enable_symbolic_trip_count`, `enable_fast_math`, `max_vector_factor`), preserving legacy no-options overloads.
  - Adds symbolic trip-count vectorization via `SCEVAnalysis::get_trip_count` with scalar remainder epilogue and horizontal `REDUCE_*` accumulator threading, loop-carried affine dependence rejection (`0 < |d1 - d2| < VF`), `alias_analysis_query` / `MemorySSA` gating, and forbidden-op guards (barriers, atomics, calls, ray queries, coroutines, volatile ops, allocas, switches).
- **Pipeline, Build & Tests**:
  - `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — added `target_policy` and opt-in `enable_loop_vectorization{false}` to `OptimizationPipelineOptions`; wired `vector-combine` after `inst-combine` and after `load-store-vectorizer -> fuse-consecutive-buffer-reads -> slp-vectorization -> vector-combine` in both `post_inline_cleanup` and `ssa_optimization`.
  - `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`.
  - `src/tests/unit/xir/test_vector_combine.cpp` (39 tests / 416 asserts), expanded `src/tests/unit/xir/test_xir_pass_slp_vectorization.cpp` (17 tests / 193 asserts), and expanded `src/tests/unit/xir/test_xir_pass_loop_vectorization.cpp` (38 tests / 202 asserts).

## Verification & Observational Cost-Model Summary

- Unit tests & static checks: `test_vector_combine` (39/416), `test_xir_pass_slp_vectorization` (17/193), `test_xir_pass_loop_vectorization` (38/202), `test_load_store_vectorizer` (22/268), `test_loop_unroll` (18/137), `test_loop_strength_reduce` (8/85), `test_loop_canonicalization` (13/170), `test_xir_passes` (452/3071), `test_xir_pass_pipeline` (20/183), `test_xir_pass_mutation_safety` (28/185), `test_xir2ast_translators` (31/238), `test_dxil_xir_codegen_math` (9/235), and `scripts/check_cpp_no_throw.py` (2977 files) all passed.
- GPU backend tests (`test_dsl`, `test_device_math`, `test_fp4_quantization`, `test_matrix`, `test_shared_memory`, `test_byte_buffer` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 19/19 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan07_cost/summary.json` vs `plan06_cost`): zero regressions and zero `peak_live_regs_32b` increases across all 33 backend × case pairs.
