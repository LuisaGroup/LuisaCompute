# XIR Optimization Plan 02: InstCombine, Aggressive Narrowing, and GPU Peepholes

## Overview

Plan 02 introduces a bounded, worklist-driven instruction combiner (`inst-combine`) to LuisaCompute XIR, covering canonicalization, compare/select simplification, fast-math FMA contraction, constant division/modulo strength reduction, cast-chain elimination, `TruncInstCombine`-style integer narrowing, bitfield/shift/rotate recognition, and vector/aggregate/matrix/GEP folding.

## Files Added / Updated

- **Public pass API**: `include/luisa/xir/passes/inst_combine.h` (`InstCombineOptions`, `InstCombineInfo`, `inst_combine_pass_run_on_function`, `inst_combine_pass_run_on_module`).
- **Implementation**:
  - `src/xir/passes/inst_combine_internal.h` — shared worklist `Context`, deterministic RPO value-ordering table, metadata-preserving replacement helpers, and category hooks.
  - `src/xir/passes/inst_combine.cpp` — bounded FIFO worklist driver (`max_worklist_steps`), dead-operand cleanup, constant encode/decode, reciprocal helpers, and `PassReport` publishing.
  - `src/xir/passes/inst_combine_arith.cpp` — commutative/associative canonicalization, compare/select/min/max/clamp/saturate folds, strict-math-safe same-block FMA contraction, and constant div/mod reduction.
  - `src/xir/passes/inst_combine_bits.cpp` — shift/mask/rotate recognition (`BINARY_ROTATE_LEFT`/`RIGHT`), `popcount`/`reverse`/`~` identities, cast/bitcast chain folding, and `aggressive_narrowing` (`i64 -> i32` default; 8/16-bit target opt-in).
  - `src/xir/passes/inst_combine_agg.cpp` — `EXTRACT`/`INSERT`/`AGGREGATE`/`SHUFFLE` folds, same-block single-use vector elementwise scalarization, matrix identities, and GEP flattening/zero-index cleanup.
- **Pipeline wiring**: `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — wired `inst-combine` into `create_basic_optimization_pipeline`, `create_post_inline_cleanup_pipeline`, `create_ssa_optimization_pipeline` (both inside `ssa-simplify` after `licm` and as one-shot `inst-combine-narrow` with `aggressive_narrowing = true` in `ssa-finalize`), and `create_post_restructure_cleanup_pipeline`; added `OptimizationPipelineOptions::contract_fma{true}` (effective only when `enable_fast_math` is also enabled).
- **Build & tests**: `src/xir/CMakeLists.txt`, `src/tests/xmake.lua`, `src/tests/CMakeLists.txt`, `src/tests/unit/xir/test_inst_combine.cpp` (31 tests / 273 assertions).

## Key Soundness & GPU Contracts

- **Strict vs. fast-math separation**: FMA contraction (`a*b+c`, `a*b-c`, `c-a*b`, `fma(a,b,c1)+c2`), FP compare inversions (`!(a < b) -> a >= b`), FP `select -> min/max/clamp/saturate`, FP associative re-folding, identity matrix multiply, and general FP reciprocal multiply are strictly gated on `enable_fast_math` (and `contract_fma` for FMA). Exact power-of-two FP division folds under strict math only when both divisor and reciprocal are normal representable powers of two.
- **LICM preservation**: FMA contraction and vector-extract scalarization are restricted to same-block producers, and `licm` runs before `inst-combine` in `ssa-simplify`, preventing premature fusion or sinking of loop-invariant expressions back into loops.
- **No unwanted integer width synthesis**: Integer div/mod reduction handles exact power-of-two shifts/masks (with non-negative proof for signed integers) without synthesizing `i64` arithmetic; `aggressive_narrowing` narrows `i64 -> i32` by default and never synthesizes `i8`/`i16` arithmetic without explicit `allow_narrow_8bit_int` / `allow_narrow_16bit_int` opt-in.
- **Deterministic canonicalization & metadata safety**: Commutative operand ordering uses deterministic RPO/argument ordinals (no pointer-address dependence). Annotated instructions never collapse into shared/pooled values; 1-to-1 replacements clone metadata.

## Verification & Observational Cost-Model Summary

- Unit & backend host suites: `test_inst_combine` (31 tests / 273 asserts), `test_xir_passes` (452 tests), `test_xir_pass_pipeline` (20 tests), `test_codegen_cost_model` (7 tests), `test_dxil_xir_codegen_core` (22 tests), `scripts/check_cpp_no_throw.py` (2940 files) all passed.
- `harness/xir` (`xir,xir-ext` across `cuda,dx,vk`): 5/5 builds passed, 83 passed, 14 self-skipped, only the 2 pre-existing unrelated failures (`test_dxil_xir_dialect`, `test_dxil_xir_codegen_resources`).
- GPU device math/DSL suites (`test_device_math`, `test_dsl`, `test_fp4_quantization` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 10/10 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `plan02_cost_v3` vs `plan01_cost` / baseline `5d83b4b30`):
  - **Defect counters (`xir_post_opt`)**: `uncontracted_fma_candidates` and `fp_div_by_constant` dropped to **0** across every DX and VK benchmark case (`meta_pert` now matches `meta_base` at `2.125` ALU cycles).
  - **DX final (`dxil_post_opt`)**: `fma_vec4` dynamic `-19.6%` (`20.375 -> 16.375`), `divergent_branch` `-21.1%` (`9.5 -> 7.5`), `uniform_branch` `-23.2%` (`8.625 -> 6.625`), `loop_unknown` `-23.1%` vs baseline (`25.9375 -> 19.9375`), `meta_base`/`meta_pert` `-16.7%` (`6 -> 5`), `warp_packed_decode` `-9.0%` (`11.125 -> 10.125`), `sfu_fast` `-4.5%` (`22 -> 21`). Note: DX `loop_known` stays unrolled less aggressively by vendored LLVM 3.7 when `dx.op.fma` is emitted (`dynamic 46 -> 68.97`), which will be addressed by XIR bounded loop unrolling in Plan 06.
  - **VK final (`spirv_post_opt`)**: Zero ALU regressions across all 11 cases (`loop_known` `48.125`, `loop_unknown` `42.75`), with `peak_live` reduced by 1 register on 8 of 11 cases (`divergent_branch`, `loop_known`, `loop_unknown`, `meta_base`, `meta_pert`, `uniform_branch`, `warp_packed_decode`, plus `fma_vec4` pre-opt).
