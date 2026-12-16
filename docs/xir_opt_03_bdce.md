# XIR Optimization Plan 03: KnownBits, DemandedBits Analysis, and BDCE

## Overview

Plan 03 adds bit-level value tracking (`KnownBits`), backward bit-liveness analysis (`DemandedBitsAnalysis`), and Bit-Tracking Dead Code Elimination (`bdce`) to LuisaCompute XIR, and connects `KnownBits` into `inst-combine` (signed power-of-two div/mod non-negativity proofs) and `integer_value_guaranteed_alignment`.

## Files Added / Updated

- **Public headers**:
  - `include/luisa/xir/passes/demanded_bits.h` — `KnownBits`, `compute_known_bits(const Value *, uint32_t max_depth = 6u)`, and `DemandedBitsAnalysis` (`analyze`, `get_known_bits`, `get_demanded_bits`, `is_instruction_dead`, `is_use_dead`, `is_always_live`).
  - `include/luisa/xir/passes/bdce.h` — `BDCEInfo`, `bdce_pass_run_on_function`, `bdce_pass_run_on_module`.
- **Implementations**:
  - `src/xir/passes/demanded_bits.cpp` — forward bounded-depth `KnownBits` over scalar (`bool`, `i8/u8`, `i16/u16`, `i32/u32`, `i64/u64`) and integer vector (conservative lane intersection) values, covering constants, bitwise ops, carry-chain `ADD`/`SUB` (`computeForAddSub`), `MUL` trailing zeros, constant-amount shifts/rotates with shift-width UB guards, `MIN`/`MAX`, `CLZ`/`CTZ`/`POPCOUNT` upper-zero bounds, `REVERSE`, `ABS`, `SELECT` (`(false, true, cond)`), `STATIC_CAST`/`BITWISE_CAST`, cycle-guarded `PHI`, and `WARP_LANE_ID < 128`. Backward worklist `DemandedBitsAnalysis` with LLVM-matching asymmetric `BIT_AND`/`BIT_OR` demand transfer, carry-aware `ADD`/`SUB` demand, `MUL`/`MIN`/`MAX`/`CLZ`/`CTZ`/signed-shift/cast demand, and structured + plain CFG traversal.
  - `src/xir/passes/bdce.cpp` — four-phase sound BDCE:
    - **Phase 0**: all-bits-exact `KnownBits` trivialization (only replaces an instruction when all `width` bits are identical, eliminating redundant masks such as `(uint(u8_val) & 0xFFu)` and `((x >> 24u) & 0xFFu)` without invalidating `KnownBits`).
    - **Phase 1**: backward `DemandedBitsAnalysis` + demanded-bit-sound rewrites (dead instructions -> `0`, demanded trivialization using immutable constants/shifts, asymmetric dead operand uses -> `0`).
    - **Phase 2**: post-BDCE exact constant-zero identity cleanup (e.g., folding `x + 0 -> x` once dead high-bit shifts trivialize to `0`).
    - **Phase 3**: dead integer instruction cleanup.
- **Pipeline & analysis integration**:
  - `src/xir/passes/pass_pipeline.cpp` — added `add_bdce`, wired into `create_ssa_optimization_pipeline` (`ssa-simplify` core after `sccp` + `cvp` and before `dce`), `create_basic_optimization_pipeline`, and `create_post_inline_cleanup_pipeline`.
  - `src/xir/passes/inst_combine_arith.cpp` — upgraded `is_proven_nonnegative` to query `compute_known_bits(value, 8u)`.
  - `src/xir/passes/integer_alignment.cpp` — combined modular alignment analysis with `KnownBits::count_min_trailing_zeros()` for scalar integer values.
- **Build & tests**: `src/xir/CMakeLists.txt`, `src/tests/CMakeLists.txt`, `src/tests/xmake.lua`, `src/tests/unit/xir/test_bdce.cpp` (17 tests / 322 assertions).

## Key Soundness Contracts

- **Simultaneous rewrite soundness**: Separating all-bits-exact `KnownBits` folding (Phase 0) from demanded-bits BDCE (Phase 1, which only consults `demanded` and immutable `Constant` operands/shift amounts) prevents mutually-invalidating mask eliminations such as collapsing both masks in `(x & 0xFF) & 0xFF` or `(x | 0xFF) | 0xFF`.
- **Asymmetric `BIT_AND` / `BIT_OR` operand demand**: Matches LLVM `DemandedBits` so when both operands share a known-1 (`OR`) or known-0 (`AND`) bit, at most one operand use is marked dead at that bit.
- **Metadata, side-effect, and type boundaries**: Annotated instructions are never replaced or erased; terminators and non-removable/side-effecting instructions (`Atomic`, `ResourceWrite`, `Store`, `Call`, `Clock`, volatile/sync ops) are always-live roots; non-integer types (`float`, matrix, resource, opaque, custom) are untouched.

## Verification & Observational Cost-Model Summary

- Unit tests & static checks: `test_bdce` (17 tests / 322 asserts), `test_inst_combine` (31 tests / 273 asserts), `test_xir_passes` (452 tests / 3071 asserts), `test_xir_pass_pipeline` (20 tests / 183 asserts), and `scripts/check_cpp_no_throw.py` (2947 files) all passed.
- `harness/xir` (`xir,xir-ext` across `cuda,dx,vk`): 5/5 builds passed, 84 passed, 14 self-skipped, only the 2 pre-existing unrelated failures (`test_dxil_xir_dialect`, `test_dxil_xir_codegen_resources`).
- GPU bit-packing/quantization/DSL suites (`test_fp4_quantization`, `test_dsl`, `test_normal_encoding`, `test_device_math` across `cuda,dx,vk`, plus `test_dsl_xir_optimize_vk` on `vk`): 13/13 passed.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan03_cost/summary.json` vs `plan02_cost_v3`):
  - Zero regressions across all 33 backend × case pairs.
  - `warp_packed_decode` improved directly:
    - `xir_post_opt` (`dx` & `vk`): `static/dynamic` `8.625 -> 7.625` (`-11.6%`), `total_instructions` `15 -> 14`.
    - `dx` `dxil_pre_opt`: `11.75 -> 10.75`, `42 -> 41` instructions (`dxil_post_opt` remains `10.125`).
    - `vk` `spirv_pre_opt`: `26.875 -> 25.875` (`79 -> 78` insts); **final `spirv_post_opt`**: `25.125 -> 24.125` (`-4.0%`), `68 -> 67` instructions.
