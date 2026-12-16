# XIR Optimization Plan 06: Loop Canonicalization, Upgraded SCEV, Bounded Unrolling & LSR

## Overview

Plan 06 builds a complete, verifier-clean plain-CFG loop optimization infrastructure for LuisaCompute XIR:
1. Canonical plain-CFG loop formation (`loop_simplify`) and Loop-Closed SSA (`lcssa`).
2. Upgraded `ScalarEvolution` (`SCEVAnalysis`) supporting plain-CFG natural loops, cast/min-max/udiv expressions, no-wrap (`NUW`/`NSW`) proofs, and exact constant/symbolic trip counts with strict wrap-around rejection.
3. Safe, GPU register-pressure-bounded `loop_unroll` (full unroll, partial unroll with constant remainder peeling, guarded 1-iteration peeling, and opt-in runtime unroll).
4. GPU register-capped `loop_strength_reduce` (LSR) that collapses affine multi-use address recurrences into shared additive induction PHIs without widening 32-bit indices to 64-bit.

## Files Added / Updated

- **Loop Canonicalization & LCSSA**:
  - `include/luisa/xir/passes/loop_simplify.h`, `src/xir/passes/loop_simplify.cpp` — fail-closed on structured CFG and coroutines; inserts dedicated preheaders (skipping entry-header loops), merges multi-latch backedges into a single latch, splits non-dedicated exits (preserving reducibility for SPIR-V `restructure_cfg`), handles `BranchInst`/`ConditionalBranchInst`/`IndexedBranchInst`/`SwitchInst`, and is strictly idempotent.
  - `include/luisa/xir/passes/lcssa.h`, `src/xir/passes/lcssa.cpp` — inserts exit PHIs (reusing existing all-same LCSSA PHIs) and restricted iterated-dominance-frontier merge PHIs for multi-exit loops, treats `PhiInst` incoming predecessor blocks as the effective use site, propagates inner-to-outer across nested loops, and exposes `is_function_in_lcssa_form(def)`.
- **Upgraded ScalarEvolution**:
  - `include/luisa/xir/passes/scalar_evolution.h`, `src/xir/passes/scalar_evolution.cpp` — preserves structured `LoopInst` compatibility while adding plain-CFG natural-loop `SCEVAddRec` keyed by `loop_header()`, new expression nodes (`ZERO_EXTEND`, `SIGN_EXTEND`, `TRUNCATE`, `UMIN`, `UMAX`, `SMIN`, `SMAX`, `UDIV`), `BINARY_SUB` normalization, `SCEVNoWrapFlags` (`NUW`/`NSW`), and `get_backedge_taken_count(header)` / `get_trip_count(header)` for both header-tested and rotated latch-tested loops (strictly rejecting unsigned/signed wraparound and infinite loops).
- **Bounded GPU Loop Unrolling & Loop Strength Reduction**:
  - `include/luisa/xir/passes/loop_unroll.h`, `src/xir/passes/loop_unroll.cpp` — fail-closed on structured CFG, coroutines, non-canonical/non-LCSSA/non-innermost loops, and loops containing `CALL`, `SWITCH`/`INDEXED_BRANCH`, `ALLOCA`, autodiff, outline, or ray-query ops; enforces local live-in + header-PHI 32-bit register cap (`max_live_in_32b_regs = 24`, decoupled from `cost_model.h`) and code-size cap (`full_unroll_max_insts = 128`, `full_unroll_max_trip_count = 16`); enforces workgroup convergence/barrier rules via `UniformityAnalysis`; substitutes exact per-iteration induction constants so unrolled array accesses fold immediately.
  - `include/luisa/xir/passes/loop_strength_reduce.h`, `src/xir/passes/loop_strength_reduce.cpp` — groups innermost-loop affine `SCEVAddRec` index/offset users by `(type, canonical_base, stride)` (e.g. `base + i * stride + {0, 4, 8, 12}` → one additive PHI `p = phi(base, p + stride)` + `p + {0, 4, 8, 12}`), capped at `max_new_iv_phis_per_loop = 2` and `max_loop_iv_phis = 6`, preserving 32-bit types without `u64` widening.
- **Pipeline, Build & Tests**:
  - `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — added `enable_loop_unroll{true}` and `enable_loop_strength_reduce{true}` to `OptimizationPipelineOptions`; wired `loop-simplify` before `ssa-simplify` and `loop-simplify -> lcssa -> indvar-simplify -> loop-deletion -> loop-rotation -> licm -> const-fold -> loop-unroll + sroa/mem2reg/const-fold/inst-combine/sccp/dce -> loop-strength-reduce` in `ssa-finalize` (when `!target_has_downstream_llvm_opt`).
  - `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`.
  - Unit tests: `src/tests/unit/xir/test_loop_canonicalization.cpp` (13 tests / 170 asserts), expanded `src/tests/unit/xir/test_xir_pass_scalar_evolution.cpp` (12 tests / 576 asserts), `src/tests/unit/xir/test_loop_unroll.cpp` (18 tests / 137 asserts), `src/tests/unit/xir/test_loop_strength_reduce.cpp` (8 tests / 85 asserts, including LSR + `load_store_vectorizer` coalescing verification).

## Verification & Observational Cost-Model Summary

- Unit tests & static checks: `test_loop_canonicalization` (13/170), `test_xir_pass_scalar_evolution` (12/576), `test_loop_unroll` (18/137), `test_loop_strength_reduce` (8/85), `test_xir_passes` (452/3071), `test_xir_pass_pipeline` (20/183), `test_xir_pass_mutation_safety` (28/185), `test_xir2ast_translators` (31/238), `test_load_store_vectorizer` (22/268), `test_memory_ssa` (36/303), `test_memory_opts` (32/319), `test_spirv_control_flow_plan` (48/577), `test_dxil_xir_codegen_cfg` (34/179), and `scripts/check_cpp_no_throw.py` (2966 files) all passed.
- GPU runtime tests (`test_dsl`, `test_matrix`, `test_dsl_autodiff`, `test_shared_memory`, `test_buffer`, `test_byte_buffer`, `test_fp4_quantization` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`, plus `LUISA_XIR_DISABLE_OPTIMIZATION=1` oracle checks): 22/22 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan06_cost/summary.json` vs `plan05_cost`):
  - Ranked Defects / Oracle Findings reduced from **32 → 29**.
  - `dx loop_known`: final `dxil_post_opt` dynamic ALU cycles dropped **`68.97 → 50.0` (`-27.5%`)**, `xir_post_opt` dynamic **`96.125 → 64.125`** (`-33.3%`), `peak_live_regs_32b` `6 → 5`; all three backends (`dx=50`, `vk=48.125`, `cuda=47`) now achieve tight parity on `loop_known`.
  - `vk local_array_pressure`: final `spirv_post_opt` dynamic ALU cycles dropped **`64.5 → 36.125` (`-44.0%`)**, `xir_post_opt` dynamic **`68.625 → 38.125` (`-44.4%`)**, `peak_live_regs_32b` `22 → 21`.
  - `dx local_array_pressure`: `dxil_pre_opt` dynamic ALU cycles dropped **`50.06 → 25.625` (`-48.8%`)**, `xir_post_opt` `peak_live_regs_32b` `22 → 21`.
  - Note on `vk loop_known` (`39.56 → 48.125`): full unrolling replaced the rolled 16-iteration loop (which the SPIR-V cost model previously underestimated using its default 8-iteration heuristic) with exact straight-line 16-FMA code matching baseline (`48.125`) while lowering `xir_post_opt` `peak_live_regs_32b` from `7 → 5`.
