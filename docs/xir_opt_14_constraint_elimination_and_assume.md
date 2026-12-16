# XIR Optimization Plan 14: Constraint Elimination, Extended CVP, and ASSUME Propagation

## Overview

Plan 14 completes the middle-end value-range and assumption-propagation stack in LuisaCompute's XIR optimizer by adding two new passes (`assume_simplify` and `constraint_elimination`), extending `cvp` with forward range transfer functions and read-only `CVPAnalysis`, adding ephemeral-value hygiene across combining/cost-counting passes, and wiring `AssumeInst` facts into `sccp`, `scalar_evolution`, and `integer_alignment`.

## Key Components

### 1. `assume_simplify` & Ephemeral Value Hygiene
- **Files**: `include/luisa/xir/passes/assume_simplify.h`, `src/xir/passes/assume_simplify.cpp`, `src/xir/passes/helpers.h`, `src/xir/passes/helpers.cpp`
- Decomposes scalar boolean conjunctions (`assume(a & b)` -> `assume(a); assume(b)` up to depth 16), erases trivial `assume(true)` hints, and removes duplicate assumes already dominated by an identical earlier assume.
- Opt-in `fold_assume_false_to_unreachable` (default `false`) and `strip_assumes` (default `false`) are guarded against coroutine control flow (`CORO_SUSPEND`/`CORO_RESUME`/`CORO_TERMINATE`) so coroutine analyses and lowering retain their assumptions.
- `is_ephemeral_value` and `count_non_assume_uses` prevent `AssumeInst` uses from blocking single-use FMA/aggregate/reassociation folds or inflating `loop_unroll` / `if_conversion` body costs. `if_conversion` drops arm-local assumes and dead ephemeral chains in reverse order rather than unsafely hoisting them unconditionally into the branch header.

### 2. Extended `cvp` & `CVPAnalysis`
- **Files**: `include/luisa/xir/passes/cvp.h`, `src/xir/passes/cvp.cpp`, `src/xir/passes/licm.cpp`, `src/xir/passes/speculative_execution.cpp`
- Forward range derivation propagates integer intervals through `MIN`, `MAX`, `CLAMP`, `ABS` (preserving full range when `INT_MIN` is possible), `BINARY_BIT_AND`, `BINARY_SHIFT_RIGHT`, `POPCOUNT`/`CLZ`/`CTZ`, `BINARY_MOD`, `STATIC_CAST`, and `SELECT(false_val, true_val, cond)`, refined by `KnownBits` and interior-hole flags (`excludes_zero`, `excludes_neg_one`).
- Ingests dominating `AssumeInst` facts in instruction order (applying strictly after the assume in its block and in dominated blocks, with zero sibling leakage).
- Powers signed non-negative (`s_lo >= 0`) strength reduction (`x / pow2 -> x >> k`, `x % pow2 -> x & (pow2 - 1)`, `abs(x) -> x`; never applied when `x` may be negative), `MIN`/`MAX`/`CLAMP`/`SELECT` folding, and derived-range comparison folding while preserving `+0.0/-0.0` floating-point safety and instruction metadata.
- Exposes pimpl `CVPAnalysis` (`is_proven_nonzero`, `is_safe_integer_div_or_mod`) wired into `licm` and `speculative_execution` to allow safe integer division/modulo hoisting and speculation when the divisor is proven non-zero and `INT_MIN / -1` is ruled out.

### 3. `constraint_elimination`
- **Files**: `include/luisa/xir/passes/constraint_elimination.h`, `src/xir/passes/constraint_elimination.cpp`
- Plain-CFG DomTree DFS solver maintaining scoped signed and unsigned difference-constraint graphs (`x - y <= c` with a zero node and implicit integer-domain bounds `type_min <= v <= type_max`), bounded by `max_variables = 32` and `max_constraints = 64` per scope.
- Uses overflow-safe 128-bit two's-complement arithmetic (`WideInt`) and lazy Bellman-Ford shortest paths (disabling folding conservatively on contradictory scopes with negative cycles).
- Ingests exclusive branch edges, dominating `AssumeInst` facts, and `MIN`/`MAX` inequalities (`m <= a, m <= b` / `m >= a, m >= b`).
- Strictly enforces wrap-around soundness: `a + C` / `a - C` only decompose to affine terms when the active constraint system, `KnownBits`, or a loop-backedge `SCEVAddRec` `NUW`/`NSW` proves wrap/underflow impossible.

### 4. `ASSUME` Integration in `sccp`, `scalar_evolution`, and `integer_alignment`
- `src/xir/passes/sccp.cpp`: Propagates dominated non-FP constant facts (`x == C`, `!(x != C)`, scalar bool `cond == true`, conjunctions/negations) strictly after executable assumes and in dominated blocks (including predecessor-dominated PHI edges), re-solving up to 8 rounds.
- `src/xir/passes/scalar_evolution.cpp`: Collects dominating plain-CFG `AssumeInst` comparison facts to simplify guarded signed symbolic trip counts (`SMax(0, N) -> N` when `start <= bound` is proven).
- `src/xir/passes/integer_alignment.cpp`: Recursively descends scalar boolean `BINARY_BIT_AND` conjunctions in `AssumeInst` before extracting `(x & mask) == 0` / `(x % K) == 0` alignment proofs.

### 5. Pipeline Placement
- `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp`:
  - Added `enable_assume_simplify{true}` and `enable_constraint_elimination{true}` to `OptimizationPipelineOptions`.
  - `create_ssa_optimization_pipeline`: runs `assume-simplify` before `ssa-simplify`, `constraint-elimination` inside `ssa-simplify` right after `cvp`, and `assume-simplify-strip` (`strip_assumes = true`) in `ssa-finalize` right before final `dce` when `!target_has_downstream_llvm_opt` (DXIL/SPIR-V), keeping `AssumeInst` intact for LLVM-backed targets (CUDA/HIP/Metal4) and coroutine functions.

### 6. Bug Fix Found During Verification
- Fixed a duplicate-worklist-entry use-after-free in `cleanup_dead_arithmetic` (`src/xir/passes/separate_const_offset_from_gep.cpp`, surfaced by `test_coro_persistent_opt dx`) and guarded `EphemeralCleanup` (`src/xir/passes/assume_simplify.cpp`) with the same erased-pointer tracking set.

## Verification Summary
- **Host unit tests (27/27 passed)**: `test_assume_simplify` (8/85), `test_cvp` (14/173), `test_constraint_elimination` (12/125), `test_xir_pass_pipeline` (24/292), `test_xir_passes` (452/3073), `test_xir_pass_core_analyses`, `test_xir_pass_indvar_simplify`, `test_xir_pass_loop_deletion`, `test_xir_pass_restructure_cfg`, `test_xir_pass_mutation_safety`, `test_xir_pass_scalar_evolution`, `test_xir_integer_alignment`, `test_xir_pass_licm`, `test_speculative_execution`, `test_loop_unroll`, `test_inst_combine`, `test_load_store_vectorizer`, `test_advanced_loops`, `test_ipo_passes`, `test_bdce`, `test_xir2ast_translators`, `test_codegen_cost_model`, `test_spirv_xir_dialect`, `test_spirv_control_flow_plan`, `test_spirv_target_feature_codegen`, `test_dxil_xir_codegen_core`, `test_dxil_xir_codegen_cfg`, plus `test_coro_graph` and `test_minimal_coro`.
- **GPU runtime tests**: `test_dsl`, `test_device_math`, `test_coro_radix_sort`, `test_dsl_autodiff`, `test_atomic`, `test_warp` across `cuda`, `dx`, `vk`; `test_dsl_xir_optimize_vk` on `vk`; `test_coro_state_machine` and `test_coro_packed_word` across `dx`, `vk`, `cuda`; `test_coro_persistent_opt` on `dx` and `cuda` (note: two `T33_no_GME` subtests on `vk` hit a pre-existing `nvgpucomp64.dll` crash that also reproduces with Plan 14 disabled, tracked for Plan 99 investigation).
- **Observational cost model**: `bin/release/harness/xir/runs/plan14_cost/summary.json` — 29 defects, exact zero metric deltas across all 33 backend x case pairs compared to `plan13_cost/summary.json`.
- **No-exceptions check**: `python scripts/check_cpp_no_throw.py` passed.
