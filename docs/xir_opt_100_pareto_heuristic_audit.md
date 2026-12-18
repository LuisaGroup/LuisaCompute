# XIR Optimization Plan 100: Pareto-Optimal Heuristic Redesign & GPU Benchmark Sign-Off

## Overview

Plan 100 audits all XIR optimization passes (Plans 01–14) empirically on DirectX 12 (`dx`) and Vulkan (`vk`) using both the observational static cost model (`codegen_cost_harness`, 274 Gallery shaders, per-pass `pass_trace`) and real GPU execution timings (`benchmark_spirv_opt_passes`, `benchmark_kernel_profile`, high-warmup `benchmark_vk_hlsl`, and serial Gallery targets on NVIDIA GeForce RTX 4060).

Double-edged passes that previously traded register pressure, local-array scalarization, or ALU count for net regressions were redesigned with Pareto-conservative GPU heuristics in `create_ssa_optimization_pipeline` (preserving standalone pass APIs and defaults for unit tests), alongside fixing a critical Vulkan LBVH miscompilation and two `O(N^2)` compile-time bottlenecks.

Commits:
- Wave 1 (`db04d76c9`): `loop-unroll`, `licm`, `loop-sink`, `speculative-execution` anti-LICM guard, and SPIR-V `OpLoopMerge Unroll` external-use guard.
- Wave 2 (`f8d011bf1`): `indvar-simplify`, `loop-strength-reduce`, `reassociate`, `speculative-execution`, `if-conversion`, `slsr`, `dead-store-elimination` base-object bucketing, and dense-bitset `cost_model.cpp` liveness.

## Root Causes Diagnosed & Fixed

### 1. Critical Vulkan LBVH Miscompilation (`example_software_lbvh_bench` / `example_software_lbvh_sort_bench`)
- **Symptom**: `example_software_lbvh_bench vk` hit `ERROR_DEVICE_LOST` (`sliver-soup`: 16,379 descent failures, 613 vs 62,223 hits) and `example_software_lbvh_sort_bench vk` failed with 119M errors (`dx` and `vk` with `LUISA_XIR_DISABLE_OPTIMIZATION=1` passed).
- **Root Cause 1 (Anti-LICM)**: `speculative_execution.cpp` hoisted pure ALU ops from a unique-predecessor, PHI-free loop-exit block *into* the loop header.
- **Root Cause 2 (SPIR-V Unroll Escape)**: `control_flow_optimization.cpp` emitted `OpLoopMerge ... Unroll` when the loop header defined non-PHI values used outside the loop; `SPIRV-Tools`'s `LoopUnroller` only remaps header PHIs to the final iteration, leaving external uses of non-PHI header values pointing to iteration 0.
- **Fix**: Blocked hoisting from outside a natural loop into a block inside it (`hoists_into_loop` in `src/xir/passes/speculative_execution.cpp`) and added `header_has_non_phi_external_use` guard in `src/backends/common/spirv/spirv_codegen/control_flow_optimization.cpp` (both `LoopInst` and `SimpleLoopInst` overloads).
- **Verified**: `example_software_lbvh_sort_bench vk` PASS, `example_software_lbvh_test vk` 86/86 PASS, `example_software_lbvh_bench vk` 7/7 scenes `descent_failures=0` and trace **-7.4% faster** than NOOPT (`401.2 -> 371.4 ms`).

### 2. Wave 1 — Loop & Register-Pressure Heuristics (`db04d76c9`)
- **`loop-unroll`**: Replaced blind size-based unrolling with a targeted profitability heuristic (full unroll for `T <= 1`, IV-indexed local allocas to enable scalarization, or tiny pure loops; pure-ALU-only partial unroll). Across 274 Gallery shaders, flipped `loop-unroll` from **+143,191 dDyn -> -18,246 dDyn** and cut compile time **-60.8%** (`164.9 -> 64.6 ms`); fixed `vk/local_array_pressure` HIGH defect (`50.75 -> 28.75 dyn`), `vk/loop_known` (`59.00 -> 34.81 dyn`, `-14.6%`), `vk/infer_gemm_f32` (`156 -> 72` regs), and `vk/dx gemm_tile` (`55 -> 27` / `44 -> 15` regs).
- **`licm`**: Added tree-level net-delta register-pressure budgeting across both structured and plain CFG so hoisting stops before inflating live ranges past GPU occupancy cliffs.
- **`loop-sink`**: Disabled cold-path sinking (which moved work into hot loops: **+78,961 dDyn -> 0 dDyn**); retained single-use register-pressure sinking above threshold 48.

### 3. Wave 2 — Scalar / Address / Speculation Heuristics & Compile-Time Fixes (`f8d011bf1`)
- **`indvar-simplify`**: Added `IndVarSimplifyOptions{.enable_iv_strength_reduction = false}` in the GPU pipeline. Turning `iv * C` / `base + iv * C` into extra loop-carried header PHIs previously broke local-array scalarization and caused a **4.0x real slowdown** on `vk/infer_mha_flash` (`2.13 -> 8.41 ms`) and `+120,852 dDyn` across 274 shaders (0 wins). Disabling IV strength reduction while keeping exit normalization, dead-IV removal, cast width unification, and IV widening flipped `indvar-simplify` to **-64 dDyn**, restored `vk/infer_mha_flash` to **2.114 ms (-0.4% vs NOOPT)**, and fixed `dx/BM-3a` (`0.739 -> 0.530 ms`, regs `48 -> 34`).
- **`loop-strength-reduce`**: Skips `GEPInst` rooted at a local `AllocaInst` so LSR never destroys local-array scalarization.
- **`reassociate`**: Added dead flattened-node cleanup and GPU pipeline options (`enable_sub_to_add_neg = false`, `require_simplification_opportunity = true`), cutting `reassociate` overhead **-77.3%** (`+70,473 -> +16,013 dDyn`).
- **`slsr`**: Added `SLSROptions{.allow_shift_rewrite = false, .require_single_use_term = true}`, flipping `slsr` from **+19,685 dDyn -> -38 dDyn**.
- **`speculative-execution` & `if-conversion`**: Added dry-run `require_empty_arm = true` with tight GPU cost budget (`max_hoist_cost = 2`, `max_hoist_count = 2`) and tightened `if-conversion` (`max_arm = 4`, `max_total = 6`, `max_uniform_total = 0`). Reduced `speculative-execution` overhead **-99.7%** (`+11,473 -> +32 dDyn`) and eliminated `vk/divergent` static regression (`35.6 -> 30.3 dyn`).
- **`dead-store-elimination`**: Bucketed Phase 1 overwrite scans by `(partition, base_object)` and fast-pathed Phase 2 when a non-escaping local alloca has no reads/atomics in functions with an exit block (`is_terminated()`-guarded). Cut DSE compile time **-89.1%** total (`1,505.3 -> 163.7 ms`) and **-97.0%** worst-case (`404.2 -> 12.3 ms`).
- **Observational Cost Model (`cost_model.cpp`)**: Replaced `O(I * |live|)` hash-set liveness scans with dense `uint64_t` bitsets and incremental slot tracking (bit-exact output). Cut `example_gdeflate` wall time from **15.2s -> 1.9s (`dx`)** and **25.1s -> 2.4s (`vk`)**, eliminating P8 idle-clock decay on un-warmed dispatches.

## Empirical A/B Results

### 1. Full Gallery Static Cost Model (274 Matched Shaders: `NOOPT` -> `BASE_OPT` -> `FINAL_OPT`)

| Backend | Shaders | Total Dynamic ALU (`NOOPT` -> `BASE` -> `FINAL`) | `FINAL / NOOPT` | `FINAL / BASE` | Geomean (`FINAL / NOOPT`) | `>5%` Regressions (`BASE` -> `FINAL`) | HW ISA Spills |
|---|---:|---|---:|---:|---:|---:|---:|
| `dx` | 109 | `1,317,718 -> 1,259,980 -> 1,252,904` | **-4.9%** | **-0.6%** | **-4.51%** | `2 -> 2` | — |
| `vk` | 165 | `2,039,156 -> 2,068,268 -> 1,889,562` | **-7.3%** | **-8.6%** | **-3.43%** | `15 -> 9` | **0 / 165** |

### 2. Per-Pass Attribution Delta (274 Gallery Shaders: `BASE_OPT` -> `FINAL_OPT`)

| Pass | `dDyn` (`BASE` -> `FINAL`) | Compile Time (`BASE` -> `FINAL`) | Max Shader Time (`BASE` -> `FINAL`) |
|---|---:|---:|---:|
| `loop-unroll` | `+143,191 -> -18,246` | `164.9 -> 64.6 ms` | `55.6 -> 25.3 ms` |
| `indvar-simplify` | `+120,852 -> -64` | `66.5 -> 46.4 ms` | `5.5 -> 4.2 ms` |
| `loop-sink` | `+78,961 -> 0` | `10.0 -> 5.7 ms` | `1.7 -> 1.3 ms` |
| `reassociate` | `+70,473 -> +16,013` | `13.8 -> 10.0 ms` | `0.9 -> 0.8 ms` |
| `slsr` | `+19,685 -> -38` | `13.4 -> 7.5 ms` | `1.2 -> 0.7 ms` |
| `speculative-execution` | `+11,473 -> +32` | `46.1 -> 24.7 ms` | `4.1 -> 3.3 ms` |
| `dead-store-elimination` | `0 -> 0` | `1,505.3 -> 163.7 ms` | `404.2 -> 12.3 ms` |

### 3. High-Warmup `benchmark_vk_hlsl` GPU Timings (`vk`, `--warmup 30 --iters 30`, RTX 4060)

| Benchmark | `NOOPT` (ms) | `FINAL_OPT` (ms) | Delta |
|---|---:|---:|---:|
| `compute_ngram_hash` | 23.0563 | 17.1104 | **-25.8%** |
| `rt_voxel_dda` | 2.2275 | 1.8118 | **-18.7%** |
| `compute_radix_sort` | 2.5276 | 2.3648 | **-6.4%** |
| `compute_lbvh_build` | 3.6132 | 3.4400 | **-4.8%** |
| `physics_nbody` | 1.0847 | 1.0440 | **-3.8%** |
| `infer_mha_flash` | 2.1221 | 2.1141 | **-0.4%** *(was 8.41 ms in Wave 1)* |
| `infer_norm_mlp` | 11.1486 | 11.1462 | -0.0% |
| `rt_cornell_path_tracing` | 7.0060 | 7.0165 | +0.1% |
| `physics_wave_eq` | 0.6278 | 0.6299 | +0.3% |
| `rt_nested_callable_pt` | 7.0488 | 7.0762 | +0.4% |
| `rt_sdf_raymarch` | 65.3486 | 65.6946 | +0.5% |
| `compute_image_pipeline` | 3.0633 | 3.0859 | +0.7% |
| `infer_gemm_f32` | 0.3785 | 0.3821 | +1.0% *(regs 156 -> 72)* |
| `physics_mpm3d` | 4.9451 | 4.9921 | +1.0% |
| `infer_mla_attention` | 2.7375 | 3.0735 | +12.3% *(236 -> 250 VGPR on VK; on DX: **-9.6%**, 3.394 -> 3.069 ms)* |
| **Geomean (15 cases)** | **1.0000x** | **0.9668x** | **-3.32%** |

### 4. Serial Heavy Gallery Targets & Microbenchmarks (`dx` & `vk`)
- `example_gdeflate [dx]`: compress `0.146 -> 0.100 ms` (**-31.3%**), decompress `0.261 -> 0.258 ms` (**-1.1%**, was `1.73 ms` in BASE), wall `15.2s -> 1.9s`.
- `example_gdeflate [vk]`: compress `0.729 -> 0.272 ms`, decompress `2.870 -> 0.494 ms`, wall `25.1s -> 2.4s`.
- `example_multi_head_attention`: `dx` `26.36 -> 25.02 ms` (**-5.1%** vs BASE), `vk` `30.63 -> 26.76 ms` (**-12.6%** vs BASE).
- `example_eulerian_grid [vk]`: 3D ray march `4.6 -> 4.1 ms` (**-10.9%**), 48 frames `71.6 -> 71.4 ms`.
- `example_software_lbvh_bench`: `dx` trace `229.6 -> 227.7 ms` (**-0.8%**), `vk` trace `401.2 -> 371.4 ms` (**-7.4%** vs NOOPT, 0 descent failures).
- `benchmark_spirv_opt_passes`: `vk/BM-3a` **-31.9%**, `dx/BM-3a` fixed (`0.663 -> 0.530 ms`, +0.0% vs NOOPT), `vk/BM-4b` **-49.0%**, `vk/BM-5a` **-51.4%**, `vk/BM-5b` **-46.1%**, `vk/BM-6` **-64.4%**, `vk/BM-7a` **-26.7%**, `dx/BM-2b` **-18.6%**.

### 5. Known Explained Non-Regression Notes
- `dx/loop_known` (`codegen_cost_harness` HIGH parity finding): `inst-combine` legitimately fuses the loop body into two `dx.op.tertiary.f32(FMA)` intrinsics (yielding wins on `fma_vec4 -19.6%`, `dx/loop_unknown -23.1%`, `vk/loop_known -14.6%`); DXIL LLVM 3.7 prices the `dx.op.fma` intrinsic as a call and skips closed-form folding of this synthetic linear recurrence. FMA fusion is intentionally preserved.

## Final Verification Gate

| Gate | Scope | Result |
|---|---|---|
| `harness/xir` `runtime,dsl,xir` (`dx,vk`) | 266 executed test runs | **259 PASS, 0 OPT regressions** (7 pre-existing non-opt failures confirmed identical under `LUISA_XIR_DISABLE_OPTIMIZATION=1`: `test_decoupled_look_back dx`, `test_accel_blas_lifetime vk`, `test_cpu_callable dx/vk`, `test_ray_query_world_ray dx/vk`, `test_xir2ast_roundtrip`) |
| `harness/xir` Full Gallery (`dx,vk`) | 98 targets (87 executed, 11 skipped) | **85 PASS, 0 OPT regressions** (only 2 pre-existing `example_native_shader dx/vk` fails; down from 5 in baseline) |
| `harness/xir` Serial Heavy Gallery (`dx,vk`) | 6 heavy targets (`--jobs 1`) | **11/11 PASS** (0 failures) |
| Cost-model & XIR unit tests | `test_codegen_cost_model`, `test_shader_cost_model dx/vk`, `test_xir_passes`, `test_xir_pass_pipeline`, `test_memory_opts`, `test_loop_unroll`, `test_xir_pass_licm`, `test_advanced_loops`, `test_speculative_execution`, `test_spirv_control_flow_plan`, `test_xir_pass_indvar_simplify`, `test_loop_strength_reduce`, `test_address_strength_reduction` | **100% PASS** |
| Static hygiene | `scripts/check_cpp_no_throw.py` | **PASS (3,036 files)** |
