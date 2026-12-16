# XIR Optimization Plan 99: Full Verification, Bug Fixes & Cost-Model Sign-Off

## Overview

Plan 99 executes the full multi-backend compiling-stability, runtime-correctness, CMake/Metal4 compatibility, strict native-route, and observational cost-model gate across all 14 optimization plans (`6c995c645`..`5baddc031`) relative to the immutable baseline (`5d83b4b30`).

Every discovered optimization regression was isolated via the `LUISA_XIR_DISABLE_OPTIMIZATION=1` differential oracle, fixed at its root cause with a focused regression unit test, and re-verified across xmake (MSVC) and CMake (Clang/Ninja).

## Bugs Diagnosed & Fixed

### 1. Vulkan `nvgpucomp64.dll` Crash in `test_coro_persistent_opt` (`T33_no_GME_*`)
- **Symptom**: `0xC0000005` inside `nvgpucomp64.dll` during `vkCreateComputePipelines` on `T33_no_GME_preserves_frame_fields_across_oversubscribed_dispatch` and `T33_no_GME_soa_passes_without_prior_aos_scheduler`. Validated cleanly with `spirv-val`, passed on `dx`/`cuda`, and passed on `vk` with `LUISA_XIR_DISABLE_OPTIMIZATION=1`.
- **Root Cause**: Differential SPIR-V reduction pinned a driver compiler bug triggered when a live `OpGroupNonUniformBallot`-derived value (emitted by `wave_atomic_optimizer`'s const-1 fast path via `WARP_ACTIVE_COUNT_BITS(true)` / `WARP_PREFIX_COUNT_BITS(true)`) feeds a runtime `OpUDiv -> OpIMul -> OpISub` remainder sequence.
- **Fix**: `src/backends/common/spirv/spirv_codegen/instruction.cpp` lowers constant-`true` `WARP_ACTIVE_COUNT_BITS` / `WARP_PREFIX_COUNT_BITS` to semantically identical `OpGroupNonUniformIAdd` (`Reduce` / `ExclusiveScan` of `1u`) when `subgroup_arithmetic` is enabled, keeping the ballot fallback when `subgroup_arithmetic` is unavailable.
- **Regression Test**: `spirv_constant_true_warp_count_bits_avoid_ballot` in `src/tests/unit/ext/test_spirv_target_feature_codegen.cpp`.

### 2. `example_gdeflate [vk]` SPIR-V Validation Failure (`Back-edges can only be formed between a block and a loop header`)
- **Symptom**: SPIR-V validator rejected `example_gdeflate` on `vk` with back-edges targeting a non-loop-header block; passed with `LUISA_XIR_DISABLE_OPTIMIZATION=1`.
- **Root Cause**: `loop_rotation` + `simplify_cfg` validly merged a `BYTE_BUFFER_WRITE` into a natural loop header (`Loop.prepare`). Word-masked `BYTE_BUFFER_WRITE` lowering in SPIR-V expands into multiple physical blocks (atomic CAS loop), advancing `_block_tail` so `OpLoopMerge` was emitted in the tail block while the loop back-edge still targeted the physical entry block holding `OpPhi`s.
- **Fix**: `src/backends/common/spirv/spirv_codegen/{entry.h,emit.cpp,condition_inst.cpp}` detect `Loop.prepare` blocks containing instructions that may split physical blocks (`ATOMIC`, `RESOURCE_QUERY`, `RESOURCE_WRITE`, `RAY_QUERY_OBJECT_READ/WRITE`, `PRINT`, float `BINARY_MOD`), emit `OpLoopMerge` in the physical entry block after pre-declared `OpPhi`s, and branch to a fresh continuation block for the prepare payload.
- **Regression Test**: `src/tests/unit/xir/test_xir_pass_loop_prepare_splitting.cpp` (registered in `src/tests/CMakeLists.txt` and `src/tests/xmake.lua`).

### 3. `benchmark_vk_hlsl [vk]` (`infer_mla_attention`) UAF Crash in `loop_strength_reduce`
- **Symptom**: `0xC0000005` inside `loop_strength_reduce_pass_run_on_module -> SCEVAnalysis::analyze -> value_belongs_to_function -> Value::derived_value_tag()` on a freed `Value *`; passed 15/15 benchmarks with `LUISA_XIR_DISABLE_OPTIMIZATION=1`.
- **Root Cause**: `SCEVAnalysis::Impl::make_constant_of_bits()` synthesizes constants absent from the module as analysis-owned `detached_constants`. `loop_strength_reduce.cpp::materialize_in_preheader()` (and the analogous `loop_unroll.cpp::materialize_trip_scev()`) returned `SCEVConstant::constant()` directly into IR operands; when the local `SCEVAnalysis` was destroyed after the first loop, those operands became dangling pointers dereferenced on the next loop's `SCEVAnalysis::analyze`.
- **Fix**: Re-intern `SCEV::Kind::CONSTANT` values through `make_integer_constant(ctx.module, ctx.type, bits)` in both `src/xir/passes/loop_strength_reduce.cpp` and `src/xir/passes/loop_unroll.cpp`. Audited all remaining `SCEVConstant` uses in `src/xir/passes/` (`constraint_elimination.cpp`, `loop_versioning_licm.cpp` — read-only bit decoding only).
- **Regression Test**: `lsr_materializes_module_owned_constants_across_loops` in `src/tests/unit/xir/test_loop_strength_reduce.cpp`.

### 4. `test_dxil_xir_codegen_advanced` (`dxil_m4b_autodiff_pass_shape_and_validation`)
- **Symptom**: Line 1758 asserted `count_tag(module, is_phi) != 0u` for both `optimize = false` and `optimize = true`; passed with `LUISA_XIR_DISABLE_OPTIMIZATION=1`.
- **Root Cause**: Not an optimizer bug — autodiff unrolls the fixed 4-iteration loop in both modes, and `optimize = true` legitimately if-converts the pure `$if`/`$else` diamond into `ArithmeticOp::SELECT` (`phis=0, selects=2`), while all 6 DXIL compilations (SM 6.5/6.6/6.9 × optimize true/false) validate cleanly.
- **Fix**: Updated `src/tests/unit/ext/test_dxil_xir_codegen_advanced.cpp` to require `is_phi != 0` when `optimize == false`, and `is_phi != 0 || count_select != 0` when `optimize == true`.

### 5. CMake Build Fix & Metal4 Tile Pipeline Parity
- **CMake (Clang/Ninja)**: Added missing `#include <luisa/core/stl/format.h>` in `src/xir/passes/func_specialization.cpp` (masked in MSVC unity builds).
- **Metal4 AIR Audit**: Aligned `src/backends/metal4/tile/metal_tile.cpp` with `metal_xir_pipeline.cpp` by passing `.target_has_downstream_llvm_opt = true` to `create_ssa_optimization_pipeline`, preserving `AssumeInst` for `llvm.assume` and avoiding redundant XIR loop transforms before LLVM AIR optimization.

## Verification Matrix

| Gate | Scope | Result |
|---|---|---|
| `harness/xir/selftest.py` | Harness self-test | **6/6 PASS** |
| `harness/xir` `runtime,dsl,xir,xir-ext` (`cuda,dx,vk`) | 421 test runs (`plan99_tests`) | **359 PASS, 46 SKIP, 0 remaining `OPT_REGRESSION`** (15 pre-existing non-opt confirmed via differential oracle; 1 `OPT_REGRESSION` fixed & re-verified: `test_dxil_xir_codegen_advanced` 63/63 PASS) |
| `harness/xir` `integration-runtime` (`cuda,dx,vk`) | 131 test runs (`plan99_integration`) | **67 PASS, 14 SKIP, 0 `OPT_REGRESSION`** (all non-build failures verified `PRE_EXISTING_NON_OPT` via differential oracle) |
| `harness/xir` Gallery 7 groups (`cuda,dx,vk`) | 147 example runs (`plan99_gallery`) | **126 PASS, 16 SKIP, 0 remaining `OPT_REGRESSION`** (2 `OPT_REGRESSION`s fixed & re-verified: `example_gdeflate` 3/3 PASS on `cuda,dx,vk`; `benchmark_vk_hlsl` 15/15 PASS on `vk` & `dx`; 3 failures are pre-existing Gallery `dstorage_ext.hpp` build skew) |
| Coroutine GPU regression check | `test_coro_persistent_opt` (`vk,dx,cuda`) | **24/24 PASS on all 3 backends** (125 asserts each) |
| Strict native-route guards | `LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1` (`vk`), `LUISA_DX_REQUIRE_NATIVE_XIR_DXIL=1` (`dx`) | **vk 4/4 PASS**, **dx 5/5 PASS** |
| CMake registration & Clang/Ninja build | 129/129 passes in `src/xir/CMakeLists.txt`, 94/94 tests in `src/tests/CMakeLists.txt`, `ctest -L unit_xir` | **111/112 PASS** (only known pre-existing `test_xir2ast_roundtrip`); `test_spirv_target_feature_codegen` & `test_dxil_xir_codegen_advanced` **2/2 PASS** |
| Metal4 AIR compatibility | Static audit of `src/backends/metal4/` | Preflight & `RasterStageFunction` ABI roots verified compatible with all Plans 01–14 XIR shapes (macOS compile/run deferred to macOS host) |
| Static hygiene | `scripts/check_cpp_no_throw.py` & `cost_model.h` separation | **PASS** (0 exceptions/throws; 0 `cost_model.h` includes or `analyze_xir_module_cost` calls in `src/xir/passes/` outside `cost_model.cpp`) |

## Observational Cost-Model Summary (`plan99_cost` vs Immutable Baseline `5d83b4b30`)

Measured via `codegen_cost_harness --backends dx,vk,cuda` (33 backend × case reports) and `benchmark_spirv_opt_passes vk --case BM-1`:

- **Total Defects**: `40 -> 29` (**-11 defects**: `dx` `10 -> 2`, `vk` `19 -> 16`, `cuda` `11 -> 11`; `uncontracted_fma_candidates` `9 -> 0`).
- **Plan 99 vs Plan 14 Delta**: **Exact zero diff** across all 33 reports (defects, scores, `peak_live_regs_32b`, `op_dynamic`, `inst_count`).
- **GPU Register Pressure (`peak_live_regs_32b`)**: **0 regressions** across all 33 cases (`vk` improved by `-1` reg on 7 cases; `peak_loop_live_regs_32b` improved on `dx/loop_unknown` `8->7`, `vk/local_array_pressure` `10->0`, `vk/loop_unknown` `11->10`).
- **SPIR-V BM-1 (`vk`)**: `physical_vgprs=19`, `spill_bytes=0`, `spv_words=1140`, median `0.1875 ms` (`178.92 Glane/s`), 4352/4352 outputs verified (`all_ok=true`).
