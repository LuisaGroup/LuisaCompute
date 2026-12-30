---
name: xir-passes
description: Implement, compose, test, measure, and debug LuisaCompute XIR transformation and analysis passes. Use when modifying files under src/xir/passes or include/luisa/xir/passes, changing CFG or SSA invariants, authoring a PassPipeline, profiling passes with the read-only shader cost model (analyze_xir_module_cost, PassPipeline::Observer, ShaderOption::stats_file_path), or diagnosing pass-order, reachability, PHI, dominance, aliasing, or memory-effect bugs.
---

# XIR Pass Development

## Read the exact contract first

Open the pass's public header, implementation, nearest related pass, and tests
before editing. Treat the header as authoritative: pass entry points are not
uniform. Depending on the pass, an API may be module-only, accept `Function *`
or `FunctionDefinition *`, omit `PassReport`, or return a specialized result.
There is no pass base class and no analysis manager: each pass is a free
function named `<name>_pass_run_on_module` / `<name>_pass_run_on_function`
declared in its own header and returning a specialized `*Info` counter struct,
while `PassReport` and `PassPipeline` in
`include/luisa/xir/passes/pass_pipeline.h` carry the shared report and
composition surface.

Use the common layout without assuming a fixed line number or alphabetical
registration:

- public header: `include/luisa/xir/passes/<pass>.h`
- implementation: `src/xir/passes/<pass>.cpp`
- library registration: `src/xir/CMakeLists.txt` (CMake lists each pass source
  explicitly; xmake globs `src/xir/passes/*.cpp` from `src/runtime/xmake.lua`,
  so only the CMake list needs a manual entry)
- focused tests: `src/tests/unit/xir/`
- test registration: `src/tests/CMakeLists.txt` and `src/tests/xmake.lua` (both
  enumerate every test target)

Copy the closest correct pass pattern. Aggregate per-function counters rather
than overwriting the result on each function.

## Use core APIs safely

Resolve a definition before traversing blocks:

~~~cpp
if (auto *definition = function->definition()) {
    definition->traverse_basic_blocks([](xir::BasicBlock *block) noexcept {
        // inspect reachable blocks
    });
}
~~~

Use these exact APIs:

| Need | API |
|---|---|
| all module functions | `module->function_list()` |
| all blocks owned by a function | `function->basic_blocks()` |
| reachable blocks from the body | `definition->traverse_basic_blocks(...)` |
| function entry | `definition->body_block()` |
| return operand | `return_inst->return_value()` |
| conditional targets | `true_block()`, `false_block()` |
| retarget a conditional | `set_true_target(...)`, `set_false_target(...)` |
| branch target | `target_block()`, `set_target_block(...)` |
| detach a node | `remove_self()` |

Guard `BasicBlock::terminator()` and `traverse_successors()` with
`is_terminated()`. `terminator()` asserts on an unterminated block; it does not
return null as a malformed-IR probe.

Do not use LLVM casting helpers such as `cast_or_null`. Check `isa<T>()` and
then use `static_cast<T *>`.

## Distinguish structured and plain CFG

Structured terminators own or reference regions and merge blocks. Plain CFG
uses `BranchInst`, `ConditionalBranchInst`, and the raw multi-way
`IndexedBranchInst` edges. `SwitchInst` also carries merge information and
`contains_structured_control_flow` classifies it as structured; destructuring
converts it to `IndexedBranchInst`. Inspect `DerivedInstructionTag` for the
complete current instruction inventory rather than copying an exhaustive list
into a pass.

Apply the relevant lowering order:

1. Run `lower_ray_query_to_loop` to convert ray-query loops into ordinary
   structured loop/if constructs, and check its rejection result. The
   `lower_ray_query_loop_to_loop_*` entry points are a deprecated
   compatibility alias for these names.
2. Run `destructure_cfg` to lower `IfInst`, `SwitchInst`, `LoopInst`,
   `SimpleLoopInst`, `BreakInst`, and `ContinueInst`; a structured
   `SwitchInst` becomes the raw-CFG `IndexedBranchInst`. It also spills
   early returns.

Do not claim that `destructure_cfg` lowers `RayQueryLoopInst` or removes every
specialized terminator: `RAY_QUERY_LOOP` terminators are counted as errors, and
unterminated owned blocks are reported through `leaked_block_count` while the
function is rejected unchanged before any mutation.

Use `contains_structured_control_flow` from `src/xir/passes/helpers.h` before a
plain-CFG-only mutation.

## Keep inlining after destructuring when it is multi-block

Follow the inliner's actual contract:

- Inline a single-block callee into a structured caller without splitting CFG.
- Reject a multi-block call while either caller or callee has inline barriers —
  structured control flow, coroutine ops (`AWAIT`, `ASYNC`, `SPAWN`, `JOIN`,
  `CORO_SUSPEND`, `CORO_RESUME`, `CORO_TERMINATE`), or `AUTODIFF_SCOPE` (unless
  `allow_autodiff_scope_in_caller` is set, caller-side only).
- Destructure caller and callee, then run `inline_all` immediately. Do not
  insert cleanup, SSA, or another CFG pass between those two steps. This
  enables eligible multi-block call sites.
- Opt in to `InlineOptions::preserve_invocation_convergence` when the consumer
  rebuilds structured control flow from the destructured CFG. The SPIR-V
  XIR-to-SPIR-V legalization `inline` step
  (`src/backends/common/spirv/spirv_codegen/utils.cpp`) is the only
  pipeline that sets it; every other call keeps the `false` default. With the
  option set, a multi-block callee that can exit early (more than one
  `ReturnInst`, a `RASTER_DISCARD` terminator, or a single non-`body_block()`
  return block with more than one predecessor after `spill_early_returns`) is
  not inlined into a caller that directly or transitively executes a subgroup
  collective (`WARP_*`), workgroup/subgroup/split barrier (`SYNCHRONIZE_BLOCK`,
  `SYNCHRONIZE_SUBGROUP`, `SPLIT_BARRIER_ARRIVE`, `SPLIT_BARRIER_WAIT`,
  `SET_MAX_NREG`), quad op/derivative (`QUAD_READ_LANE_AT`, `QUAD_SWAP_*`,
  `QUAD_ALL`/`ANY`, `RASTER_QUAD_DDX`/`DDY`), implicit-LOD texture sample in a
  fragment-stage call chain, or `SHADER_EXECUTION_REORDER`. Cloning
  it would make every statement after the call site per-invocation conditional,
  and `restructure_cfg` can express such a continuation only as a guarded
  region, where convergent operations run with a partially active scope and
  SPIR-V leaves the result undefined. The call is preserved (in both
  `inline_all` and `inline_call_sites_pass_run_on_module`), which is itself a
  reconvergence point, and counted in
  `InlineInfo::skipped_convergence_call_count` (pass-report key
  `skipped_convergence_call`). Single-block callees and callers without
  convergence-sensitive operations are still inlined. `test_xir_passes` pins
  the contract with focused cases (subgroup collective, block/split barriers,
  SER, quad derivative, transitive helper callee, call-site pass,
  still-inlines-without-collective, opt-in default, single-block unaffected)
  and `test_fp4_quantization vk` covers it end-to-end.
- Treat a nonzero `rejected_malformed_call_count` as a hard error in backend
  normalization; a zero inlined-call count by itself is not a failure.
- In ordinary lowering, run `mem2reg` right after `inline_all` to remove
  inliner-created argument and return spill slots before SSA optimization; the
  Metal4 lowering pipeline inserts `hoist-allocas-after-inline` between them,
  and the CUDA and fallback backends run `mem2reg` in a separate pre-CFG
  pipeline. In pre-autodiff normalization, allow autodiff scopes in the caller,
  then use cleanup and `reg2mem` before restructuring instead.
- Remember that `destructure_cfg` deliberately preserves ray-query constructs
  and other specialized structured operations; reference-argument and other
  unsupported uses may also leave allocas after `mem2reg`.
- Preserve opaque custom references. `create_value_argument` rejects custom
  types and `promote_ref_arg` intentionally excludes them; a backend-owned
  handle may have a concrete ABI only after backend lowering.
- Expect recursive callables and preserved structured cases to remain.

When changing this schedule, add a shape test that checks the call disappears,
the inliner does not report a structured skip, eligible generated temporaries
are promoted, every reachable block remains terminated, and successor PHI
incoming blocks still match real predecessors after block splitting.

After basic optimization, the Metal4 AIR consumer conditionally normalizes
autodiff scopes with:

~~~text
optional outline-ray-query-pipelines (when option.enable_ray_query_pipeline && ray_query_policy.enabled)
lower_ray_query_to_loop (checked)
-> destructure_cfg (checked)
-> inline_all (immediately adjacent; allow_autodiff_scope_in_caller)
-> deduplicate-ray-query-handlers
-> post-inline cleanup (one fixed-point iteration)
-> simplify_cfg
-> reg2mem
-> restructure_cfg (checked)
-> verify(no PHIs, unique merge blocks)
-> autodiff
-> reg2mem
-> verify(no PHIs, unique merge blocks)
~~~

It then lowers every module with:

~~~text
optional outline-ray-query-pipelines (when option.enable_ray_query_pipeline && ray_query_policy.enabled)
lower_ray_query_to_loop (checked)
-> destructure_cfg (checked)
-> inline_all (immediately adjacent)
-> deduplicate-ray-query-handlers
-> hoist-allocas-after-inline
-> mem2reg
-> SSA optimization
-> unused_callable_removal
-> simplify_cfg
-> verify(require_reachable_blocks = true)
~~~

The AIR entry point repeats the reachable-block verification before XIR-to-LLVM
translation. Treat `destructure_cfg -> inline_all` as the common adjacency and
`inline_all -> deduplicate-ray-query-handlers -> mem2reg` (possibly with an
intervening alloca hoist) as the ordinary-phase adjacency. Read `src/backends/metal4/metal_xir_pipeline.cpp`
before changing either schedule;
read `src/xir/passes/pass_pipeline.cpp` for the current contents of factory
pipelines rather than copying their expansion here.

## Mutate lists deliberately

Prefer collect-then-rewrite when a transform removes or replaces nodes during
traversal. Mutate in place only when iterator advancement and node lifetime are
explicitly controlled by an established local pattern.

For a replacement:

1. Capture every operand, parent, and target needed after removal.
2. Detach the old instruction.
3. Set the builder insertion point.
4. Create or append the replacement.
5. Repair use-def edges, PHIs, and metadata.

Do not remove blocks with a naive reachable-set recipe on structured CFG.
Merge blocks and owned regions require structurally aware traversal. On plain
CFG, clean incoming PHI entries and detach contained instructions before
deleting a block (`src/xir/passes/simplify_cfg.cpp`). Never remove
`body_block()`.

## Preserve SSA and dominance invariants

- Create all destination blocks before cloning branch targets.
- Create PHIs before resolving cyclic incoming values; attach incoming pairs
  after all blocks and values are mapped.
- Recompute dominance and loop analyses after CFG mutation
  (`compute_dom_tree`, `discover_natural_loops`; the latter requires a plain
  CFG).
- Ensure each PHI incoming block remains a real predecessor; the verifier
  reports "PHI incoming blocks do not match CFG predecessors."
- Run `mem2reg` only after CFG and alloca placement are valid.
- Use `reg2mem` before a transform that cannot preserve live PHIs, when that
  transform's documented precondition requires it.

Remember that `traverse_basic_blocks` visits blocks reachable from
`body_block()`, while `basic_blocks()` includes disconnected owned blocks.
Choose intentionally.

## Model memory effects conservatively

Use `get_memory_info()` from `src/xir/passes/helpers.h`; do not maintain a
second hard-coded purity whitelist in a new pass.

Check all of the following independently:

- memory scope and read/write effects;
- volatility and synchronization;
- aliasing with intervening accesses (`alias_analysis_query`);
- dominance and availability;
- speculation safety for the exact opcode.

Purity alone does not make an instruction safe to hoist or speculate. Integer
division, remainder, and shifts are examples that require additional checks.
Treat `CLOCK` as a non-deterministic read, not a pure instruction.

Treat these `ResourceQueryOp` values as stateful ray-query constructors, not
ordinary pure queries:

- `RAY_TRACING_QUERY_ALL`
- `RAY_TRACING_QUERY_ANY`
- `RAY_TRACING_QUERY_ALL_MOTION_BLUR`
- `RAY_TRACING_QUERY_ANY_MOTION_BLUR`

Each creates fresh mutable traversal state. `get_memory_info()` classifies it
as `GLOBAL/READ`, non-volatile: it remains removable when unused, but is not
safe to value-number, common with Early CSE/GVN, speculate, or hoist with LICM.
Keep the classification centralized in `helpers.cpp`, and make optimizers
consult it instead of whitelisting all `ResourceQueryInst` values.

## Build pipelines with accurate change reporting

Use `PassPipeline::add` adapters that return whether the module changed:

~~~cpp
xir::PassPipeline pipeline;
pipeline.add("inline-all", [](xir::Module *module,
                              xir::PassReport &report) {
    auto info = xir::inline_all_pass_run_on_module(module, &report);
    return info.inlined_call_count != 0u;
});
auto stats = pipeline.run(module);
~~~

Use `add_fixed_point` only when every child is safe to repeat and every change
predicate is correct. A false negative terminates the group early; a false
positive wastes iterations or masks non-convergence. For a named one-shot
group, use `add_sequence` instead: unlike a fixed point capped at one
iteration, child changes there do not consume a convergence budget.

Do not infer implementation maturity from registration. Read the header and
source. Region outlining is unimplemented: `outline_pass_run_on_module` leaves
the IR unchanged, returns `OutlineInfo` (`outlined_func_count == 0`,
`unsupported_outline_count`, `succeeded() == false` when `OutlineInst` nodes
are present), and logs `"Outline pass encountered {} OutlineInst node(s), but region outlining is not implemented. IR was left unchanged."`
(`include/luisa/xir/passes/outline.h`, `src/xir/passes/outline.cpp`).
The loop transforms that do rewrite (`loop_fusion`, `loop_rotation`,
`loop_vectorization`) are unstructured-CFG-only: structured functions are
rejected without mutation. Only `loop_fusion` is excluded from the factory
pipelines in `src/xir/passes/pass_pipeline.cpp`: `loop_rotation` runs in
`create_ssa_optimization_pipeline` on the `!target_has_downstream_llvm_opt` path
(enabled by default via `OptimizationPipelineOptions::enable_loop_rotation`),
and `loop_vectorization` is opt-in there via `enable_loop_vectorization`.

## Respect backend preflight normal forms

A pass can preserve valid XIR while making a backend reject it. For the Metal4
AIR path, inspect `luisa_compute_metal_codegen_llvm_supported` alongside any
change that affects types, special registers, calls, atomics, or resource-use
shape. Every emitter entry calls it before LLVM construction and fails closed on
unsupported XIR: JIT compute including autodiff kernels
(`src/backends/metal4/metal_device.cpp`), compute and per-stage raster codegen
(`codegen_entry`, `codegen_raster_entry` in
`src/backends/metal4/metal_air_pipeline.cpp`, which also serve the compile-only
raster archive path in `src/backends/metal4/metal_raster_ext.cpp`), the shared
`MetalCodegenLLVMImpl::generate`, and the tile path
(`src/backends/metal4/tile/metal_tile.cpp`). Metal4 has no MSL or legacy-IR
shader fallback. Compute and raster AOT loading consume validated archives and
bypass XIR preflight.

This preflight and its pass schedule live in the independent `metal4` backend;
the original `metal` backend remains the source-MSL compatibility path.

Keep producer and preflight assumptions paired. In particular, texture uses
must reach preflight as direct resource operations after normalization. A
compute AIR module requires exactly one kernel and rejects raster special
registers. A raster AIR module instead requires exactly one
`RasterStageFunction` whose `stage()` matches the configured vertex or fragment
program; object ID is valid in both roles, while barycentrics, front-facing, and
discard require the fragment role and base-instance requires the vertex role.
External declarations may remain only when `native_include` supplies
ABI-compatible LLVM IR/bitcode definitions at link time. Ensure every operand
and result type is checked; constants can otherwise carry an unsupported type
past an instruction-only scan.

Treat raster stage functions as ABI roots:

- `dead_arg_elim` must not remove their arguments, even when a stage body does
  not read a slot.
- `unused_callable_removal` must seed reachability from both kernels and raster
  stages.
- Keep `destructure_cfg -> inline_all` immediately adjacent for each separately
  translated vertex and fragment module, then run the same SSA cleanup and
  reachable-block verification used by compute AIR.
- Preserve `RasterStageFunction::stage()` through interchange text/bitcode and
  debug text; use `raster_vertex` and `raster_fragment` interchange kinds.

When a pass change affects this boundary, add both:

1. a XIR shape test for the required normal form; and
2. a Metal4 runtime test for JIT compute, or the dedicated raster test. The
   AIR-only backend fails closed, and the dedicated raster test exercises AIR
   end to end.

## Measure pass impact with the read-only cost model

Use the multi-tier shader cost model to inspect XIR pass deltas, lowering
blowups, register pressure, and backend parity across `dx`, `vk`, and `cuda`.

Keep the cost model strictly observational:

- Never feed cost-model metrics back into optimization decisions, pass
  schedules, loop-unroll cutoffs, or lowering heuristics.
- Keep `ShaderOption::stats_file_path` empty and `PassPipeline::run`
  `observer = nullptr` by default so normal builds incur zero overhead and
  emitted binaries stay byte-for-byte identical.
- Preserve the acyclic layer boundary: `include/luisa/xir/passes/cost_model.h`
  and `src/xir/passes/cost_model.cpp` emit pure POD `XirModuleCostMetrics` and
  must never depend on `lc-shader-cost` (`src/backends/common/shader_cost/`).

### Direct XIR analysis and per-pass observation

`xir::analyze_xir_module_cost` works on both structured and plain CFG:

~~~cpp
#include <luisa/xir/passes/cost_model.h>
#include <luisa/xir/passes/pass_pipeline.h>

auto before = xir::analyze_xir_module_cost(
    module, xir::XirCostOptions{.enable_fast_math = true});

// Optional: attach lc::cost::make_xir_pass_observer from
// src/backends/common/shader_cost/xir_cost_bridge.h when linking lc-shader-cost.
luisa::vector<lc::cost::PassDeltaEntry> pass_trace;
auto observer = lc::cost::make_xir_pass_observer(
    pass_trace, lc::cost::TargetArchProfile::GenericGPU, true);
auto stats = pipeline.run(module, &observer);
~~~

- `XirModuleCostMetrics` reports per-`XirOpClass` lane-normalized
  `op_static`/`op_dynamic`/`op_uniform`/`op_divergent` counts, memory/control
  counts, 32-bit liveness pressure (`peak_live_regs_32b`,
  `peak_loop_live_regs_32b`, `max_loop_carried_phis_32b`), defect signals
  (`dead_pure_instructions`, `constant_foldable_ops`, `loop_invariant_pure_ops`,
  `uncontracted_fma_candidates`, `unpromoted_scalar_allocas`, etc.),
  `critical_path_static_ops`, and `hot_loops`.
- `PassPipeline::Observer` fires `before_pass` / `after_pass` around leaf pass
  invocations (including each fixed-point iteration); `make_xir_pass_observer`
  skips re-analysis when `changed == false` and records `delta_static_alu_cycles`,
  `delta_dynamic_alu_cycles`, `delta_peak_live_regs_32b`, and
  `delta_local_alloca_ops`.
- Use `lc::cost::make_xir_stage_report` and
  `lc::cost::write_kernel_stats_report_to_file` (zero-dependency
  `vstd::StringBuilder` JSON writer in `lc-shader-cost`) when serializing
  standalone XIR or multi-stage reports.

### End-to-end backend capture and diagnostic harness

From DSL or runtime code, pass `ShaderOption::stats_file_path` to emit a full
`KernelStatsReport` JSON (`xir_initial`, `xir_post_opt`, backend pre/post-opt
IR or PTX stages, `pass_trace`, and Tier-1.5/Tier-2 `hw_isa` where supported):

~~~cpp
auto shader = device.compile(
    kernel,
    ShaderOption{.enable_fast_math = true,
                 .stats_file_path = "out/my_kernel_stats.json"});
~~~

`stats_file_path` is excluded from `luisa::hash<ShaderOption>` and forces
backends (`dx`, `vk`, `cuda`) to bypass shader-cache reads so warm caches still
emit fresh reports without altering cached binaries. When using
`compile_only = true` on `dx` or `vk`, also set a non-empty `option.name`.

Run the cost-model tests, 5-oracle cross-backend harness, benchmark capture,
and calibration script via xmake:

~~~sh
xmake run test_codegen_cost_model
xmake run test_shader_cost_model vk
xmake run test_shader_cost_model dx
xmake run test_shader_cost_model cuda
xmake run codegen_cost_harness --backends dx,vk,cuda --out-dir .kimix_cache/cost_out --json .kimix_cache/cost_summary.json
xmake run benchmark_spirv_opt_passes vk --case BM-1 --stats-dir .kimix_cache/bm_stats --json .kimix_cache/bm_stats/vk.json
python scripts/calibrate_cost_model.py --stats-dir bin/release/.kimix_cache/bm_stats
~~~

## Test behavior and shape

Use Boost.UT for XIR unit tests. Wire every test block to `body_block()` when it
must be reached by traversal. Test both the information counters and the IR
invariants that matter:

- expected instruction count or absence;
- all reachable blocks terminated;
- branch targets and PHI predecessors valid;
- no stale uses after removal;
- idempotence when promised;
- rejection leaves the module unchanged;
- pass reports match returned counters.

Build and run focused tests with xmake; the unit XIR pass tests need no device
argument:

~~~sh
xmake build test_xir_passes
xmake run test_xir_passes
~~~
There is a second, older test location: `src/xir/tests/test_<name>.cpp`
(`dce`, `mem2reg`, `debug_printer`, `ray_query`, `aggregate_field_bitmasks`) is built
as `xir_test_<name>` by `luisa_compute_xir_add_test()` only when
`-DLUISA_COMPUTE_ENABLE_XIR_TESTS` is passed (`src/xir/CMakeLists.txt:220-233`). That
variable is never declared with `option()`, so it does not appear in the generated help,
and those targets are plain `add_executable` — not CTest-registered. Prefer
`src/tests/unit/xir/` for new pass tests.

Use CMake/Ninja when the Metal4 integration tests are in scope (they are
registered only in `src/tests/CMakeLists.txt`):

~~~sh
cmake --build cmake-build-metal4-air --target test_xir_passes -j 8
ctest --test-dir cmake-build-metal4-air -R '^test_xir_passes$' --output-on-failure
ctest --test-dir cmake-build-metal4-air -L unit_xir --output-on-failure
~~~

Use the Metal4 backend for an end-to-end AIR test. The dedicated
`test_metal_xir_air` CTest passes `metal4` as its own backend argument, so no
selection environment is needed. Use `test_metal_xir_air_raster` for
vertex/fragment stage identity, raster-only operations, and render readback;
launch other binaries with backend `metal4`.
