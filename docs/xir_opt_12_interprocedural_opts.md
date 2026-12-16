# XIR Optimization Plan 12: Interprocedural Call-Effect Inference (`FunctionAttrs`), IPSCCP, Function Specialization, and Argument Promotion

## Overview

Plan 12 adds a complete suite of sound interprocedural analyses and optimizations for non-inlined and pre-inline XIR callables:
1. **`FunctionAttrsAnalysis` (`function_attrs.h/.cpp`)**: bottom-up SCC fixed-point call-effect inference feeding `get_memory_info`, `dce`, `gvn`, `early_cse`, `memory_ssa`, `licm`, `dead_store_elimination`, and `load_store_vectorizer`.
2. **`ipsccp` (`ipsccp.h/.cpp`)**: whole-module sparse conditional constant propagation across plain-CFG callables with strict ABI-root preservation.
3. **`func_specialization` (`func_specialization.h/.cpp`)**: code-size-bounded constant specialization for non-inlined callables whose scalar parameters control branches/`SELECT`/loops.
4. **`arg_promotion` (`arg_promotion.h/.cpp`)**: read-only small-aggregate `ReferenceArgument` field promotion into by-value arguments, complementing `promote_ref_arg`.

## Files Added / Updated

- **Part A — Interprocedural Call-Effect Analysis & Consumer Wiring**:
  - New `include/luisa/xir/passes/function_attrs.h`, `src/xir/passes/function_attrs.cpp`:
    - Promoted `MemoryScope` and `MemoryEffects` (with `operator|`, `has_read`, `has_write`) to public `function_attrs.h`.
    - Computes `FunctionEffects` (`memory_scope`, `memory_effects`, `is_volatile_or_sync`, `is_convergent`, `may_not_return`, `reads_only_args`, `uses_special_register`, `arg_effects`, `is_pure()`, `is_readonly()`) over Tarjan call-graph SCCs (callees before callers, monotonic fixed-point on recursive cycles).
    - Fails closed on external/bodyless functions and unknown callees; excludes non-escaping internal `AllocaInst(LOCAL)` accesses; marks recursion, loops/CFG backedges, `UnreachableInst`, `RASTER_DISCARD`, and `CORO_SUSPEND`/`CORO_TERMINATE` as `may_not_return`; tracks `WARP_*`, barriers, quad ops, SER, and implicit-LOD texture samples as `is_convergent`; remaps callee `arg_effects` back onto caller allocas/formals (including `ReferenceArgument` and `ResourceArgument` atomics).
  - Updated `src/xir/passes/helpers.h/.cpp`: added `get_memory_info(Instruction *, const FunctionAttrsAnalysis *)` with argmemonly scope narrowing.
  - Updated `include/luisa/xir/passes/memory_ssa.h`, `src/xir/passes/memory_ssa.cpp`, `src/xir/passes/memory_ssa_internal.h`: added optional `const FunctionAttrsAnalysis *` to `MemorySSA::build(...)` (auto-analyzing module when calls are present and storing owned per-call summaries). Pure calls emit no accesses; readonly calls emit `USE` only; argmemonly calls emit partition-specific `DEF`/`USE` with concrete written-arg alias disambiguation.
  - Updated `src/xir/passes/dce.cpp`, `src/xir/passes/gvn.cpp`, `src/xir/passes/early_cse.cpp`, `src/xir/passes/licm.cpp`, `src/xir/passes/dead_store_elimination.cpp`, `src/xir/passes/load_store_vectorizer.cpp`: wired `FunctionAttrsAnalysis` so pure/readonly dead calls are removed, pure non-special-register calls are CSE'd/value-numbered/hoisted, and disjoint-arg/pure calls no longer block DSE or vectorization.
  - Updated `src/tests/unit/xir/test_memory_ssa.cpp`: switched 4 empty-callable clobber stubs to `ExternalFunction` (since empty `CallableFunction`s are now accurately proven pure).
- **Part B — Interprocedural Optimizations & Pipeline Wiring**:
  - New `include/luisa/xir/passes/ipsccp.h`, `src/xir/passes/ipsccp.cpp`: plain-CFG whole-module SCCP; keeps `KernelFunction`, `RasterStageFunction` (vertex/fragment), `ExternalFunction`, uncalled standalone callables, address-taken callables, and `SignatureConstraintMD` callables overdefined; meets reachable call-site actuals into closed callable value arguments and return values back into call sites; folds `SELECT(false_val, true_val, cond)` (checking constant condition first even when the unselected arm is overdefined), scalar arithmetic/casts, and constant branches; removes pure/readonly zero-use constant calls while preserving impure calls.
  - New `include/luisa/xir/passes/func_specialization.h`, `src/xir/passes/func_specialization.cpp`: specializes non-recursive, coroutine-free `CallableFunction`s called with ≥2 distinct constant patterns on profitable scalar arguments (feeding branches/`IfInst`/`SwitchInst`/`IndexedBranchInst`/`SELECT`/loops), bounded by `max_specializations_per_function = 4`, `max_specialized_function_insts = 256`, `max_total_module_growth_ratio = 1.25`, with value-byte hashing in `PatternHash`, two-pass instruction/PHI cloning, and local cleanup on clones.
  - New `include/luisa/xir/passes/arg_promotion.h`, `src/xir/passes/arg_promotion.cpp`: promotes read-only constant-GEP scalar/vector field loads through small aggregate `ReferenceArgument`s (`<= 32` bytes, `<= 4` fields) into by-value arguments loaded at call sites, preserving snapshot alias safety and never touching ABI roots or custom/resource types.
  - Updated `include/luisa/xir/passes/pass_pipeline.h`, `src/xir/passes/pass_pipeline.cpp`, `src/xir/CMakeLists.txt`: added `enable_ipsccp{true}` and `enable_func_specialization{true}`; wired `arg-promotion` right after `promote-ref-arg` in `create_basic_optimization_pipeline`, and `ipsccp -> func-specialization` ahead of `ssa-simplify` in `create_ssa_optimization_pipeline`.
- **Tests**:
  - New `src/tests/unit/xir/test_ipo_passes.cpp` (32 tests / 361 asserts) registered in `src/tests/CMakeLists.txt` and `src/tests/xmake.lua`.
  - Updated `src/tests/unit/xir/test_xir_pass_pipeline.cpp` (22 tests / 224 asserts).

## Verification & Observational Cost-Model Summary

- Host unit tests: `test_ipo_passes` (32/361), `test_xir_pass_pipeline` (22/224), `test_xir_passes` (452/3071), `test_memory_ssa` (36/303), `test_xir_pass_core_analyses` (15/105), `test_xir_pass_restructure_cfg` (98/1892), `test_xir_pass_mutation_safety` (28/185), `test_bdce` (17/322), `test_xir2ast_translators` (31/238), `test_load_store_vectorizer` (22/268), `test_uniformity_analysis` (32/544), `test_dxil_xir_codegen_core` (22/255), `test_dxil_xir_codegen_cfg` (34/179), `test_spirv_target_feature_codegen` (38/714), `test_spirv_control_flow_plan` (48/577), `test_spirv_pointer_legalization` (28/402), and `scripts/check_cpp_no_throw.py` all passed.
- GPU runtime tests: `test_callable`, `test_dsl`, `test_warp`, `test_atomic`, `test_dsl_autodiff` all passed across `cuda`, `dx`, and `vk`; `test_fp4_quantization` and `test_dsl_xir_optimize_vk` passed on `vk`.
- Observational cost model (`codegen_cost_harness --backends dx,vk,cuda`, snapshot `bin/release/harness/xir/runs/plan12_cost/summary.json` vs `plan11_cost`): exact zero deltas across all 33 backend × case pairs (defects unchanged at 29).
