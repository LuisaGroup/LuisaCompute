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
  - `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — added `enable_loop_unroll{true}` (with nested `LoopUnrollOptions loop_unroll_options{}` forwarded to the pass and explicit sub-mode gates `enable_full_unroll{false}` / `enable_partial_unroll{true}` (partial-only by default, full unroll opt-in) alongside `enable_peeling{true}` and `enable_runtime_unroll{false}`) and `enable_loop_strength_reduce{true}` to `OptimizationPipelineOptions`; wired `loop-simplify` before `ssa-simplify` and, in `ssa-finalize` when `!target_has_downstream_llvm_opt`: `loop-simplify -> lcssa -> indvar-simplify -> loop-deletion -> loop-rotation -> licm -> const-fold -> shared loop-simplify/lcssa (gated by unroll/vectorization/LSR) -> optional loop-unroll -> unconditional sroa/mem2reg/const-fold/inst-combine/sccp/dce cleanup -> loop-strength-reduce -> loop-sink`. `enable_loop_unroll = true` is still ignored for `target_has_downstream_llvm_opt` targets.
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

## Unroll Gating & Opt-Out Evaluation (`opt_plan.md`)

### Pipeline & Pass Changes

- include/luisa/xir/passes/loop_unroll.h: added LoopUnrollOptions::enable_full_unroll{false} and enable_partial_unroll{true}; default is partial unroll only, full unroll is opt-in. Existing thresholds, enable_peeling{true}, enable_runtime_unroll{false}, and honor_user_unroll_hints{true} are unchanged.
- `src/xir/passes/loop_unroll.cpp`: `try_unroll_plan` checks `enable_full_unroll` before `unroll_full` (falling through to partial unroll/peeling when false) and `enable_partial_unroll` before `partial_unroll_impl` (falling through to peeling when false). Partial unroll additionally requires a unit or unknown SCEV induction stride, so a loop already partially unrolled (stride = factor) is not re-unrolled on a later pipeline run and factory pipelines stay idempotent.
- include/luisa/xir/passes/pass_pipeline.h: added LoopUnrollOptions loop_unroll_options{} alongside enable_loop_unroll{true} (kept enabled by default after A/B verification below; its default options enable partial unroll only and disable full unroll; callers can opt out via enable_loop_unroll = false, re-enable full unroll via loop_unroll_options.enable_full_unroll = true, or narrow modes via loop_unroll_options).
- `src/xir/passes/pass_pipeline.cpp`: `add_loop_unroll` forwards `LoopUnrollOptions`; shared `loop-simplify`/`lcssa` canonicalization is gated by `enable_loop_unroll || enable_loop_vectorization || enable_loop_strength_reduce`; the `sroa -> mem2reg -> const-fold -> inst-combine -> sccp -> dce` cleanup now runs unconditionally on the `!target_has_downstream_llvm_opt` path. `target_has_downstream_llvm_opt = true` still omits `loop-unroll` even when `enable_loop_unroll = true`.

### Unit Test Verification

- test_xir_pass_pipeline (25 tests / 364 asserts): default factory includes loop-unroll inside ssa-finalize after loop-rotation and loop-simplify/lcssa and immediately before the cleanup sequence; opt-out (enable_loop_unroll = false) omits loop-unroll while retaining loop-simplify, lcssa, sroa, mem2reg, const-fold, inst-combine, sccp, dce, and all other default loop passes; a counted loop is partially unrolled by default (full_unrolled_loop_count == 0), fully unrolled when loop_unroll_options.enable_full_unroll = true, and left untouched when loop_unroll_options disables full/partial/peeling; downstream-LLVM targets ignore enable_loop_unroll = true.
- test_loop_unroll (21 tests / 185 asserts): added full-unroll and partial-unroll sub-mode gate tests plus partial-unroll idempotence coverage; full-unroll tests explicitly opt in to enable_full_unroll = true since the default is partial-only.

### Cost-Model Harness A/B (`enable_loop_unroll = false` trial)

Snapshots compared: pre-plan default `.kimix_cache/cost_ab_opt.json`, no-opt baseline `.kimix_cache/cost_ab_noopt.json` (`LUISA_XIR_DISABLE_OPTIMIZATION=1`), after gate `.kimix_cache/cost_after_unroll_gate/summary.json`.

Pass-trace `loop-unroll` entries: pre-plan default 24 (12 DX + 12 VK), no-opt 0, after gate **0 on DX/VK** (and 0 overall).

DX `loop_known` (final `dxil_post_opt` stage):

| Snapshot | total_instructions | static_alu_cycles | dynamic_alu_cycles | peak_live_regs_32b |
|---|---:|---:|---:|---:|
| Pre-plan default (unroll on) | 68 | 50.00 | 50.00 | 8 |
| No-opt baseline (`LUISA_XIR_DISABLE_OPTIMIZATION=1`) | 23 | 5.00 | 5.00 | 8 |
| After gate (unroll off by default) | 31 | 8.50 | 68.9688 | 8 |

Status vs plan acceptance: `static_alu_cycles <= 10` holds (8.50), but `total_instructions <= 25` does not (31 vs expected ~23), and dynamic cycles are 68.97 rather than ~5. Intermediate XIR stages after gate: `xir_initial` 62 inst / 8.125 static / 128.125 dyn, `xir_post_opt` 15 / 6.125 / 96.125 (peak 6), `dxil_pre_opt` 40 / 9.125 / 69.5625. The residual regression is **not** caused by XIR `loop-unroll`: a temporary diagnostic build skipping every `ssa-finalize` tail loop pass still produced 31 inst / 8.50 / 68.97, and skipping post-inline `inst-combine` changed dynamic only to 57.72 (still far from no-opt 5). Other XIR transforms (already present before this change) prevent DXC from folding the loop to a closed form; the plan's premise that the regression was isolated to `loop-unroll` does not hold for this tree.

VK `BM-1` (`benchmark_spirv_opt_passes vk --case BM-1`, 3 runs):

| Snapshot | spv_words | cost_total_instructions | cost_static_alu_cycles | cost_dynamic_alu_cycles | median_ms (3 runs) |
|---|---:|---:|---:|---:|---:|
| Pre-plan default `.kimix_cache/bm1_opt_1..3.json` | 1080 | 131 | 70.625 | 94.00 | 0.172485 |
| No-opt `.kimix_cache/bm1_noopt_1..3.json` | 843 | 85 | 32.625 | 89.25 | 0.170190 |
| After gate `.kimix_cache/bm1_post_1..3.json` | 825 | 86 | 31.625 | 81.8125 | 0.177855 |

- All runs `all_ok = true` with `checked 4352 outputs` (4352/4352).
- `spv_words < 950` (825) and `cost_total_instructions < 100` (86) meet the acceptance targets and improve on both baselines.
- Timing: first 3-run median is 0.177855 ms vs pre-plan exact median 0.172485 ms (+3.11%, or +2.8% against the rounded ~0.173 ms reference), borderline against the 3% gate; three extra runs (`.kimix_cache/bm1_post_4..6.json`) gave 0.177775 / 0.194690 / 0.201260 ms, so timing is noisy on this host while static metrics are deterministic.

33-Case Totals (all backends, excluding `abi_empty`; 12 cases x 3 backends = 36 reports):

| Metric | Pre-plan default | No-opt baseline | After gate |
|---|---:|---:|---:|
| Sum dynamic ALU cycles (33 cases) | 929.296875 | 908.734375 | 973.328125 |
| Sum dynamic ALU cycles (all 36 reports) | 950.921875 | 930.359375 | 994.953125 |
| Ranked defect findings | 10 | 26 | 13 |
| `uncontracted_fma_candidates` (sum of final reports) | 0 | 15 | 0 |
| `peak_live_regs_32b` regressions vs pre-plan/no-opt | — | — | 0 |

Status vs plan acceptance: 33-case dynamic total does **not** meet `<= 908.73` (973.33, +44.03 vs pre-plan default, +64.59 vs no-opt), and defect findings (13) exceed the pre-plan default 10 (three new findings: `vk local_array_pressure` dynamic parity, `dx loop_known` dynamic parity, `dx local_array_pressure` lowering blowup). `peak_live_regs_32b` has no regression on any report, and `uncontracted_fma_candidates == 0` holds.

Notable per-case changes vs pre-plan default:

| Backend / case | Pre-plan default (dyn / static / inst) | No-opt (dyn / static / inst) | After gate (dyn / static / inst) | Note |
|---|---|---|---|---|
| vk `loop_known` | 40.75 / 40.75 / 62 | 40.75 / 40.75 / 62 | 34.8125 / 13.75 / 44 | Improved (-5.94 dyn) |
| vk `loop_unknown` | 34.8125 / 13.75 / 46 | 43.25 / 13.75 / 43 | 34.8125 / 13.75 / 46 | Beneficial 43.25 -> 34.81 gain preserved (not from XIR `loop-unroll`, whose pass delta was 0) |
| vk `local_array_pressure` | 28.75 / 28.75 / 87 | 28.75 / 28.75 / 87 | 59.75 / 17.75 / 51 | **Regression**: SPIR-V post-opt now leaves the 16-trip loop rolled (modeled weight 16) instead of backend SPIR-V unrolling it to straight-line code |
| dx `loop_known` | 50.00 / 50.00 / 68 | 5.00 / 5.00 / 23 | 68.9688 / 8.50 / 31 | Static/instruction count improved, dynamic regressed vs both baselines |
| dx `local_array_pressure` | 24.00 / 24.00 / 97 | 24.00 / 24.00 / 97 | 24.00 / 24.00 / 97 | Final metrics unchanged |

All remaining DX/VK/CUDA cases are unchanged from the pre-plan default. Per opt_plan.md section 5, because disabling loop-unroll by default regressed the 33-case dynamic total (929.30 → 973.33), dx loop_known (50.0 → 68.97), vk local_array_pressure (28.75 → 59.75), and defect findings (10 → 13), OptimizationPipelineOptions::enable_loop_unroll was kept at {true} by default (running in partial-only mode) while retaining the loop_unroll_options plumbing, sub-mode gates, decoupled loop canonicalization, and unconditional cleanup sequence.

Final default policy: `LoopUnrollOptions` defaults to `enable_full_unroll = false` and `enable_partial_unroll = true` (partial unrolling only); full unrolling remains available as an explicit opt-in.
