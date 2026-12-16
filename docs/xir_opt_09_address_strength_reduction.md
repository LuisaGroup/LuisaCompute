# XIR Optimization Plan 09: Address Arithmetic Strength Reduction (`SeparateConstOffsetFromGEP`, `SLSR`, `NaryReassociate`)

## Overview

Plan 09 adds LLVM's NVPTX/AMDGPU-style straight-line scalar address-arithmetic optimization trio—`separate_const_offset_from_gep`, `slsr` (Straight-Line Strength Reduction), and `nary_reassociate`—adapted directly to LuisaCompute XIR's dual addressing model (`GEPInst` + `ResourceReadInst` / `ResourceWriteInst` / `AtomicInst` integer indices and byte offsets).

## Files Added / Updated

- **NaryReassociate (`include/luisa/xir/passes/nary_reassociate.h`, `src/xir/passes/nary_reassociate.cpp`)**:
  - Dominator-tree preorder scoped `SeenExprs` over integer scalar/vector `BINARY_ADD` and `BINARY_MUL` (exact modulo $2^W$), with floating-point reassociation gated behind `NaryReassociateOptions::enable_fast_math`.
  - Rewrites `(A op B) op C` to `D op B` / `D op A` when `D = A op C` (or `B op C`) already dominates, using a deterministic rank potential (arguments/constants before dominator-preorder instructions) for guaranteed convergence and idempotency.
  - Supports 2-level integer add-of-mul distribution: `(A + B) * C -> D1 + D2` when both products dominate, and `(A ± 1) * C -> D1 ± C` for single-use scalar inner adds.
  - Treats annotated nodes as opaque leaves and bumps epochs on `CORO_SUSPEND`/`CORO_RESUME`/`CORO_TERMINATE` so expressions never cross coroutine suspension boundaries.
- **SeparateConstOffsetFromGEP (`include/luisa/xir/passes/separate_const_offset_from_gep.h`, `src/xir/passes/separate_const_offset_from_gep.cpp`)**:
  - Recursively peels additive constant offsets (bounded depth 8, exact modulo $2^W$) through scalar integer `ADD`, `SUB`, constant-scaled `MUL`, constant `SHIFT_LEFT`, and provably disjoint `BIT_OR` (via `compute_known_bits`), rewriting indices into canonical `base + const_offset` form.
  - Stops at `CastInst` (never distributes across `STATIC_CAST` ZEXT/SEXT without wrap proofs), skips annotated intermediate expressions, and fails closed on coroutine functions.
  - Targets both `ResourceReadInst`/`ResourceWriteInst`/`AtomicInst` index/byte-offset operands (`BUFFER_*`, `BYTE_BUFFER_*`, `BINDLESS_BUFFER_*`, `BINDLESS_BYTE_BUFFER_*`, `DEVICE_ADDRESS_*`, buffer/shared atomics) and `GEPInst` sequential (`ARRAY`/`VECTOR`/`MATRIX`/`COOPERATIVE_VECTOR`) indices while leaving `STRUCTURE` field indices and annotated `GEPInst`s untouched.
  - Strictly idempotent canonical-form check.
- **Straight-Line Strength Reduction (`include/luisa/xir/passes/slsr.h`, `src/xir/passes/slsr.cpp`)**:
  - Plain-CFG-only dominator-tree preorder scoped candidate table keyed by `(type, base, index_base, stride)` with implicit bases (`1 * S -> S`, `Base + 0 * S -> Base`).
  - Matches pure multiply `(B + c) * S`, additive-scaled `Base + (B + c) * S`, constant-scaled `k * S`, `Base ± S`, and shift-derived forms across exact two's-complement modular arithmetic (never crossing `CastInst`).
  - Rewrites matching progressions via `D ± S`, `D ± (S << m)` (for power-of-two bumps on multiply candidates), or folded constant bumps for constant strides, chaining newly rewritten instructions so `y*S, (y+1)*S, (y+2)*S, (y+3)*S` collapses from 4 multiplies to 1 multiply + 3 adds.
  - GPU register-pressure & coroutine guard: restricts basis reuse to the same block or immediate dominator at equal natural-loop depth (`allow_cross_block_same_loop`) and never chains across `CORO_SUSPEND`.
- **Pipeline, Build & Tests**:
  - `src/xir/passes/pass_pipeline.cpp` — wired `separate-const-offset-from-gep -> early-cse -> slsr -> nary-reassociate` into `ssa-finalize` right after loop passes and before `gvn-hoist` / `merged-load-store-motion` / `gvn` / `load-store-vectorizer`.
  - `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`.
  - New test `src/tests/unit/xir/test_address_strength_reduction.cpp` (23 tests / 263 asserts) and updated `src/tests/unit/xir/test_xir_pass_pipeline.cpp` (20 tests / 195 asserts).

## Verification & Observational Cost-Model Summary

- Host unit tests: `test_address_strength_reduction` (23/263), `test_xir_passes` (452/3071), `test_xir_pass_pipeline` (20/195), `test_xir_pass_mutation_safety` (28/185), `test_xir2ast_translators` (31/238), `test_load_store_vectorizer` (22/268), `test_coro_restructure_validation` (10/68), and `scripts/check_cpp_no_throw.py` all passed.
- GPU integration tests (`test_buffer`, `test_byte_buffer`, `test_dsl`, `test_matrix`, `test_shared_memory` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 16/16 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan09_cost/summary.json` vs `plan08_cost`): exact zero regressions and zero `peak_live_regs_32b` increases across all 33 backend × case pairs (defects unchanged at 29).
