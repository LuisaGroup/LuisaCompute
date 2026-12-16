# XIR Optimization Plan 05: Alignment Inference & Generalized GPU Load-Store Vectorizer

## Overview

Plan 05 upgrades XIR integer alignment inference (`AlignmentAnalysis`) and introduces a generalized GPU Load-Store Vectorizer (`load_store_vectorizer`), together with tighter SPIR-V and DXIL raw-buffer alignment lowering.

## Files Added / Updated

- **Alignment Inference (`include/luisa/xir/passes/integer_alignment.h`, `src/xir/passes/integer_alignment.cpp`)**:
  - Preserves the backward-compatible stateless `integer_value_guaranteed_alignment(value, maximum_alignment)` contract (including `KnownBits` trailing-zero strengthening and conservative handling of ungrounded cyclic PHIs).
  - Adds function-scoped `AlignmentAnalysis`:
    - Extracts dominating `AssumeInst` facts of the form `(v & mask) == c` (where `mask` has contiguous low 1-bits and matching low bits of `c` are zero) and `(v % A) == 0` for power-of-two `A`, applying only assumptions that strictly dominate the query context (earlier in the same block or in a strictly dominating block via `DomTree`).
    - Computes a grounded greatest-fixed-point recurrence alignment for loop induction `PhiInst`s (`phi(start, phi + stride)` → `gcd(align(start), align(stride))`; degenerate ungrounded self-cycles remain at `1`).
    - Provides `is_aligned_and_nowrap_span(...)`, proving simultaneously that `[base + c0, base + c0 + span)` meets required vector alignment and cannot wrap modulo `2^W` when `first_offset` is divisible by `max(required_align, bit_ceil(span))`.
- **Generalized Load-Store Vectorizer (`include/luisa/xir/passes/load_store_vectorizer.h`, `src/xir/passes/load_store_vectorizer.cpp`)**:
  - Coalesces contiguous 2- and 4-lane scalar accesses (strictly excluding padded 3-lane vector types such as `float3`) across:
    - `BYTE_BUFFER_READ` / `BYTE_BUFFER_WRITE`,
    - `BINDLESS_BYTE_BUFFER_READ` / `BINDLESS_BYTE_BUFFER_WRITE`,
    - `DEVICE_ADDRESS_READ` / `DEVICE_ADDRESS_WRITE`.
  - Supports both absolute constant offsets and dynamic affine `base + const_offset` forms (normalizing `ADD`, `SUB`, constant `MUL`/`SHL`, disjoint-bit `BIT_OR` from `InstCombine`, and same-width integer casts), gated by the alignment + non-wrap proof.
  - Supports opt-in heterogeneous 4-byte byte-buffer coalescing (`float`/`int32`/`uint32` → `uint2`/`uint4` + `EXTRACT`/`AGGREGATE` + `BITWISE_CAST`).
  - Strictly enforces intra-block memory hazards (`get_memory_info` + `alias_analysis_query`), barriers (`ATOMIC`, `THREAD_GROUP`, `CALL`, `ASSUME`, volatile ops, coroutines), SSA dominance (including safe block re-scanning if a load chain uses a fallback anchor), metadata cloning onto lane extracts, and preservation of annotated writes and typed `BUFFER_READ`/`BUFFER_WRITE`.
  - On plain-CFG non-coroutine functions, promotes non-escaping `AllocaInst(SHARED)` and `AllocaInst(LOCAL)` flat `Array<T, N>` allocations to `Array<Vector<T, K>, N / K>` (`K ∈ {4, 2}`) when every access participates in a valid, hazard-free, `K`-aligned chunk, refreshing block snapshots and alignment facts after each promoted alloca.
- **Backend & Pipeline Coordination**:
  - `src/xir/passes/pass_pipeline.cpp` & `src/backends/cuda/cuda_device.cpp` — wired `load-store-vectorizer` ahead of `fuse-consecutive-buffer-reads` under `enable_vector_fusion` in `create_post_inline_cleanup_pipeline`, `create_ssa_optimization_pipeline`, and CUDA post-CFG cleanup (retaining `fuse_consecutive_buffer_reads` API and contracts).
  - `src/backends/common/spirv/spirv_codegen/instruction.cpp` — raised byte-buffer alignment query cap from `4u` to `spirv_max_aligned_access` (`16u`), enabling `Aligned 8` / `Aligned 16` annotations on proven word-ABI SSBO accesses.
  - `src/backends/common/dxil/dxil_codegen/buffer.cpp` — uses `integer_value_guaranteed_alignment(index_operand, 16u)` for byte-addressed / 1-byte buffers and passes `type->alignment()` into `proven_alignment` for vector `rawBufferLoad`/`rawBufferStore`.
- **Build & Unit Tests**:
  - Registered `src/xir/passes/load_store_vectorizer.cpp` in `src/xir/CMakeLists.txt` and added `test_load_store_vectorizer` (plus xmake target for `test_xir_integer_alignment`) in `src/tests/CMakeLists.txt` and `src/tests/xmake.lua`.
  - Expanded `src/tests/unit/xir/test_xir_integer_alignment.cpp` (10 tests / 56 asserts) and added `src/tests/unit/xir/test_load_store_vectorizer.cpp` (22 tests / 268 asserts).

## Verification & Observational Cost-Model Summary

- Unit tests & static checks: `test_xir_integer_alignment` (10 tests / 56 asserts), `test_load_store_vectorizer` (22 tests / 268 asserts, including `analyze_xir_module_cost` verification that `aligned_16_mem_ops` increases and `global_loads`/`global_stores` drop 4→1 with identical `global_load_bytes`), `test_xir_pass_fuse_consecutive_buffer_reads` (22/130), `test_xir_passes` (452/3071), `test_xir_pass_pipeline` (20/183), `test_xir_pass_mutation_safety` (28/185), `test_xir2ast_translators` (31/238), `test_spirv_buffer_layout` (3/73), `test_dxil_xir_layout_and_memory` (9/274), and `scripts/check_cpp_no_throw.py` (2963 files) all passed.
- GPU backend integration tests (`test_buffer`, `test_byte_buffer`, `test_bindless`, `test_shared_memory`, `test_fp4_quantization`, `test_dsl` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 19/19 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan05_cost/summary.json` vs `plan04_cost`): zero regressions across all 33 backend × case pairs.
