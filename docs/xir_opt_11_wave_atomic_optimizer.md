# XIR Optimization Plan 11: Wave-Aggregated Atomic Optimizer (`wave_atomic_optimizer`)

## Overview

Plan 11 adds the GPU `wave_atomic_optimizer` pass (`AMDGPUAtomicOptimizer` analogue) to reduce intra-warp atomic contention on subgroup-uniform memory addresses by up to 32×–64×. Active lanes reduce and prefix-scan their contributions in registers with `WARP_ACTIVE_*` / `WARP_PREFIX_*` collectives, only the first active lane (`WARP_IS_FIRST_ACTIVE_LANE`) issues a single memory atomic, and (when the atomic's return value is used) `WARP_READ_FIRST_ACTIVE_LANE` broadcasts the returned old value so each lane reconstructs its exact per-lane old slot (`wave_old ± lane_off`).

## Files Added / Updated

- **Wave-Aggregated Atomic Optimizer (`include/luisa/xir/passes/wave_atomic_optimizer.h`, `src/xir/passes/wave_atomic_optimizer.cpp`)**:
  - Plain-CFG-only pass; fails closed on declarations, structured control flow (`contains_structured_control_flow`), coroutine boundaries (`CORO_SUSPEND`/`CORO_RESUME`/`CORO_TERMINATE`), and unterminated blocks.
  - Uses dual-scope `UniformityAnalysis` (`UniformityScope::SUBGROUP` via `analyze_module` / `analyze`) and `DomTree` over reachable blocks.
  - **Eligibility & safety guards**:
    - Never aggregates `AtomicOp::EXCHANGE` or `AtomicOp::COMPARE_EXCHANGE`.
    - Walks `GEPInst` base chains to classify scope: rejects `AllocaOp::LOCAL` (private per-thread memory), gates `AllocaOp::SHARED` on `allow_shared_memory_atomics`, and gates global resources/pointers on `allow_global_memory_atomics`.
    - Requires `base()`, all atomic indices, and all intermediate `GEPInst` indices to be `UniformityScope::SUBGROUP`-uniform (divergent addresses are skipped and counted in `skipped_divergent_addr_count`).
    - Skips atomics already dominated by a single-lane `WARP_IS_FIRST_ACTIVE_LANE` (direct or `UNARY_BIT_NOT`) guard so hand-written warp-aggregated code is never double-aggregated.
  - **Supported operations**:
    - 32-bit `int32`/`uint32` (and 64-bit `int64`/`uint64` gated on `allow_int64_atomics`):
      - `FETCH_ADD` / `FETCH_SUB` (used or unused return): constant-1 fast path using `WARP_ACTIVE_COUNT_BITS(true)` / `WARP_PREFIX_COUNT_BITS(true)` with exact type cast (`BITWISE_CAST` for `int32`, `STATIC_CAST` for `int64`/`uint64`), general path using `WARP_ACTIVE_SUM` / `WARP_PREFIX_SUM`, and per-lane old-value reconstruction via `WARP_READ_FIRST_ACTIVE_LANE(phi)` (`0` on the pre-split incoming edge, never `Undef`) `± lane_off`.
      - `FETCH_MIN` / `FETCH_MAX` / `FETCH_AND` / `FETCH_OR` / `FETCH_XOR` when return value is unused (`WARP_ACTIVE_{MIN,MAX,BIT_AND,BIT_OR,BIT_XOR}`).
    - `float32` `FETCH_ADD`: strictly gated on `enable_fast_math && allow_float_atomic_add` and unused return value (`WARP_ACTIVE_SUM`).
  - **CFG construction**: splits the containing block dynamically at each candidate (supporting multiple eligible atomics in the same block), updates all successor `PhiInst`s from the pre-split block to the post-split continuation block, and creates a reducible single-lane `if (is_first) { atomic(total) }` selection compatible with SPIR-V `reg2mem` + `restructure_cfg`.
  - Reports `optimized_atomic`, `optimized_const_inc`, `optimized_float_add`, and `skipped_divergent_addr` to `PassReport`.
- **Pipeline & Backend Capability Wiring**:
  - `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — added opt-in `enable_wave_atomic_optimizer{false}` and `wave_atomic_options{}` to `OptimizationPipelineOptions`, running `wave-atomic-optimizer` inside `ssa-finalize` right before the final `dce`.
  - **SPIR-V (`src/backends/common/spirv/spirv_codegen/utils.h`, `utils.cpp`, `entry.cpp`)** — threaded optional `const SpirvTargetFeatures *target_features` into `luisa_spirv_backend_translate_ast_to_xir`; enables `wave_atomic_optimizer` iff `subgroup_basic && subgroup_arithmetic && subgroup_ballot` (`allow_int64_atomics = subgroup_extended_types`, `allow_float_atomic_add = enable_fast_math`).
  - **DXIL (`src/backends/common/dxil/dxil_codegen/normalize.cpp`)** — enables `wave_atomic_optimizer` when `target.enable_wave_ops` (`allow_float_atomic_add = enable_fast_math`, `allow_int64_atomics = enable_int64_atomics || enable_int64_group_shared_atomics`).
  - **Metal4 (`src/backends/metal4/metal_xir_pipeline.cpp`)** — enabled for compute (`allow_int64_atomics = false`, `allow_float_atomic_add = enable_fast_math`), disabled for raster stages where AIR preflight rejects compute `WARP_*` ops.
  - **CUDA (`src/backends/cuda/cuda_device.cpp`)** — runs `wave-atomic-optimizer` inside `LUISA_XIR_NORMALIZE_CFG` after `select-factor` when `LUISA_XIR_DISABLE_OPTIMIZATION != 1` (`allow_float_atomic_add = enable_fast_math`, `allow_int64_atomics = true`).
  - `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`.
- **Tests**:
  - New `src/tests/unit/xir/test_wave_atomic_optimizer.cpp` (13 tests / 257 asserts).
  - Updated `src/tests/unit/xir/test_xir_pass_pipeline.cpp` (21 tests / 205 asserts).
  - Updated `src/tests/unit/runtime/test_atomic.cpp` with `partial_warp_wave_aggregated_atomics` verifying disjoint slot allocation, `fetch_add`/`fetch_sub`/`fetch_max`/`fetch_or`, and fast-math float `fetch_add` under partial-warp active masks (`tid % 3 != 0`, lane 0 inactive).

## Verification & Observational Cost-Model Summary

- Host unit tests: `test_wave_atomic_optimizer` (13/257), `test_xir_pass_pipeline` (21/205), `test_xir_passes` (452/3071), `test_xir_pass_restructure_cfg` (98/1892), `test_xir_pass_mutation_safety` (28/185), `test_spirv_target_feature_codegen` (38/714), `test_dxil_xir_codegen_advanced` (63/722), `test_dxil_xir_codegen_cfg` (34/179), `test_dxil_xir_codegen_core` (22/255), `test_xir_feedback_regressions` (8/39), and `scripts/check_cpp_no_throw.py` all passed.
- GPU runtime tests: `test_atomic` (41,595 asserts / 6 tests incl. partial-warp wave-aggregated atomics), `test_atomic_queue`, `test_warp`, `test_dsl_autodiff`, `test_coro_radix_sort` all passed across `cuda`, `dx`, and `vk`; `test_xir_feedback_gpu` passed on `dx` and `vk` (pre-existing CUDA indirect-dispatch failure unrelated); `test_dsl_xir_optimize_vk` passed on `vk`.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan11_cost/summary.json` vs `plan10_cost`): exact zero deltas across all 33 backend × case pairs (defects unchanged at 29).
