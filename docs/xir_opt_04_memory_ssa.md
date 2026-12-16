# XIR Optimization Plan 04: Scoped MemorySSA & Memory-Aware Optimization Suite

## Overview

Plan 04 introduces a three-partition Scoped `MemorySSA` analysis tailored for GPU storage classes (`LOCAL`, `SHARED`, `GLOBAL`), strengthens stateless `alias_analysis_query`, upgrades `early_cse`, `gvn`, `licm`, and `dead_store_elimination` to be MemorySSA-aware, and adds `memcpy_opt`, `merged_load_store_motion`, and `gvn_hoist`/`gvn_sink`/`sink`.

## Files Added / Updated

- **Scoped MemorySSA & Alias Analysis**:
  - `include/luisa/xir/passes/memory_ssa.h`, `src/xir/passes/memory_ssa.cpp`, `src/xir/passes/memory_ssa_internal.h` — three independent partitions (`MemoryPartition::LOCAL`, `SHARED`, `GLOBAL`) with Cytron dominance-frontier `MemoryPhi` placement, DFS dominator renaming, cached bounded-step clobber walking (`max_steps = 64`), and centralized access/coverage/in-bounds helpers.
  - `src/xir/passes/alias_analysis.cpp` — scope/alloca disjointness, flattened nested-GEP constant path comparison, direct resource-kind disjointness (`Texture` vs `Buffer` vs `Accel` vs `IndirectDispatch`), non-overlapping byte-interval proofs for `BYTE_BUFFER_*`/`DEVICE_ADDRESS_*`/`BINDLESS_BYTE_BUFFER_*`, exact `MustAlias` for indexed/byte/device-address read/write pairs, texture-sample vs write `NoAlias` per `op.h`, and `THREAD_GROUP` barrier conservatism across `SHARED`+`GLOBAL` (never aliasing `LOCAL`).
- **MemorySSA-Upgraded Passes**:
  - `src/xir/passes/early_cse.cpp` — same-block redundant `LOAD`/`RESOURCE_READ` CSE keyed on clobbering `MemoryAccess` id, plus dominating `STORE`/`RESOURCE_WRITE` -> `MustAlias` read forwarding.
  - `src/xir/passes/gvn.cpp` — MemorySSA-backed load/resource-read value numbering plus conservative Load PRE for static in-bounds `LOCAL`/`SHARED` alloca loads (rebuilding `MemorySSA` after GVN mutations when needed; never speculating global buffer reads).
  - `src/xir/passes/licm.cpp`, `include/luisa/xir/passes/licm.h` — MemorySSA invariant `LOAD`/`RESOURCE_READ` hoisting (with strict `inst_guaranteed_to_execute` 0-trip guard for `GLOBAL` reads and static-in-bounds check for `LOCAL`/`SHARED`) and bounded `LOCAL` alloca scalar promotion (<= 8 32-bit scalar slots per loop, non-escaping, dedicated preheader + single dedicated exit).
  - `src/xir/passes/dead_store_elimination.cpp` — `PostDomTree` + MemorySSA cross-block overwritten-store elimination across `LOCAL`/`SHARED`/`GLOBAL` (requiring `MustAlias`, full type/byte coverage, and no intervening aliasing read, atomic, clobber-all/barrier, or early exit) plus cross-block dead end-of-function non-escaping `LOCAL` stores.
- **New Memory & Code-Motion Passes**:
  - `include/luisa/xir/passes/memcpy_opt.h`, `src/xir/passes/memcpy_opt.cpp` — redundant local aggregate copy elimination, store-load-store slot forwarding, and local aggregate field-fill collapsing.
  - `include/luisa/xir/passes/merged_load_store_motion.h`, `src/xir/passes/merged_load_store_motion.cpp` — plain-CFG diamond (`H -> {T, F} -> M`) identical load/resource-read hoisting and `MustAlias` full-cover store/resource-write sinking into `PhiInst` (enabling downstream `if_conversion`).
  - `include/luisa/xir/passes/gvn_hoist_sink.h`, `src/xir/passes/gvn_hoist_sink.cpp` — pure instruction `sink` (with PHI incoming dominance and no-deeper-loop guards), `gvn_sink` (merge-block tail sinking with `<= 2` differing operands), and opt-in budget-capped `gvn_hoist`.
- **Pipeline, Build & Tests**:
  - `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp` — added `enable_gvn_hoist{false}` (opt-in) and wired `merged-load-store-motion`, `memcpy-opt`, `dead-store-elimination`, `gvn-sink`, and `sink` into `create_ssa_optimization_pipeline` (`ssa-finalize`).
  - `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`.
  - `src/tests/unit/xir/test_memory_ssa.cpp` (36 tests / 303 asserts), `src/tests/unit/xir/test_memory_opts.cpp` (32 tests / 319 asserts), and updated `src/tests/unit/xir/test_xir2ast_translators.cpp` (`xir_to_ast_ast_xir_control_flow_roundtrip` now writes distinct indices in `$if`/`$else` since MLSM + `if_conversion` legitimately eliminates identical-address diamond writes).

## Key Soundness & GPU Contracts

- **GPU aliasing rules**: Two `Buffer`/`ByteBuffer` `ResourceArgument`s and bindless slots conservatively remain `MayAlias` (overlapping `BufferView`s). `THREAD_GROUP` barriers clobber `SHARED` + `GLOBAL` (never thread-private `LOCAL`). `ReferenceArgument` unknown-scope writes clobber `LOCAL` + `SHARED`. `CALL` clobbers all 3 partitions.
- **Excluded stateful/convergent operations**: `CLOCK`, `RAY_QUERY_OBJECT_READ`, stateful `RAY_TRACING_QUERY_*`, implicit-LOD `TEXTURE*_SAMPLE*`, volatile accesses, atomics, and `CORO_*` functions are never deduplicated, hoisted, or sunk across CFG boundaries.
- **Fail-closed on structured CFG**: `MemorySSA`, `memcpy_opt`, `merged_load_store_motion`, `gvn_hoist`, `gvn_sink`, and `sink` fail closed when `contains_structured_control_flow(def)` is true; upgraded passes preserve their structured-safe paths.

## Verification & Observational Cost-Model Summary

- Unit tests & static checks: `test_memory_ssa` (36 tests / 303 asserts), `test_memory_opts` (32 tests / 319 asserts), `test_xir_pass_alias_analysis` (16 tests), `test_xir_pass_early_cse` (10 tests), `test_xir_pass_licm` (28 tests), `test_xir_passes` (452 tests), `test_xir_pass_pipeline` (20 tests), `test_bdce` (17 tests), `test_xir_pass_mutation_safety` (28 tests), `test_xir2ast_translators` (31 tests / 238 asserts), and `scripts/check_cpp_no_throw.py` all passed.
- `harness/xir` (`xir,xir-ext` across `cuda,dx,vk`): 5/5 builds passed, 86 passed (including `test_xir2ast_translators` after update), 14 self-skipped, only the 2 pre-existing unrelated failures (`test_dxil_xir_dialect`, `test_dxil_xir_codegen_resources`).
- GPU concurrency/memory stress tests (`test_shared_memory`, `test_atomic`, `test_warp`, `test_dsl`, `test_device_math`, `test_fp4_quantization` across `cuda,dx,vk`, `test_dsl_xir_optimize_vk` on `vk`, `test_mbarrier_fence` self-skipped): 19/19 passed, 0 failures.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan04_cost/summary.json` vs `plan03_cost`):
  - Zero regressions across all 33 backend × case pairs, zero `peak_live_regs_32b` increases.
  - `vk loop_known`: `xir_post_opt` dynamic `97.125 -> 49.125` (`-49.4%`); final `spirv_post_opt` static `48.125 -> 21.125` (`-56.1%`), dynamic `48.125 -> 39.5625` (`-17.8%`), instructions `85 -> 67` (`-21.2%`).
  - `vk loop_unknown`: final `spirv_post_opt` dynamic `42.75 -> 39.5625` (`-7.5%`, `-17.6%` vs baseline `48.0`).
  - `dx loop_known` & `loop_unknown`: `xir_post_opt` & `dxil_pre_opt` `-1` instruction each.
