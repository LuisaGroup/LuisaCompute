---
name: dxil_codegen
description: Native DXIL builder (src/ext/dxil_builder) and XIR-to-DXIL compiler (src/backends/common/dxil/dxil_codegen) architecture, usage, legalization, bindings, target contracts, and validation.
---

# Native DXIL Builder and XIR-to-DXIL Codegen

LuisaCompute's native DXIL stack has two decoupled layers:

1. **`src/ext/dxil_builder/` (`luisa::dxil::Builder`)**: cross-platform C++20
   DXIL IR builder, optimizer (`O0`–`O3`), handle legalizer, DXBC container
   assembler, validator, retail hasher, and disassembler over a pruned,
   vendored DXC / LLVM 3.7 subset (DXC commit
   `77269088d416f92c0cd51d180020a9e2f62159c6`), with no Clang, HLSL parser, or
   external `dxcompiler`/`dxil` runtime dependency.
2. **`src/backends/common/dxil/dxil_codegen/` (`lc::dxil::compile_dxil*`)**:
   backend-neutral native XIR-to-DXIL compiler consuming only the public
   `<dxil_builder/dxil_builder.h>` facade. No `common/hlsl/*`, `vendor/*`,
   LLVM, Win32, D3D12, or DXC SDK header is visible to its translation units.

## Build configuration

- **CMake**: `LUISA_COMPUTE_ENABLE_DXIL_BUILDER` (default `ON` on `WIN32` when
  DX is enabled, `OFF` otherwise; `WIN32` with `LUISA_COMPUTE_ENABLE_DX` fails
  configure if `OFF`) enables `src/ext/dxil_builder` and
  `src/backends/common/dxil`.
- **XMake**: `lc_enable_dxil_builder` (auto-enabled by `lc_dx_backend` in
  `scripts/xmake_func.lua`) builds `lc-dxil-builder-core` and
  `lc-dxil-builder`. `src/backends/common/xmake.lua` builds `lc-dxil-codegen`
  when both `lc_enable_dxil_builder` and `lc_enable_xir` are enabled.
- **DirectX backend (`src/backends/dx/`)**: in the native profile
  (`LUISA_XIR_TO_DXIL=1`, `LC_NO_HLSL_BUILTIN=1`, `LC_DX_ARTIFACT_EXPORTS=1`),
  `DXApi/LCDeviceXIR.cpp`, `Shader/NativeShaderArtifact.cpp`, and
  `Shader/BuiltinKernel.cpp` replace HLSL codegen; `Shader/RasterShader.cpp`
  and `DXApi/native_shader_ext.cpp` are excluded, and `dxcompiler.dll` /
  `dxil.dll` are neither linked nor shipped. Audit strict builds with
  `scripts/verify_xir_no_hlsl_no_dxc.py`.

---

## Part 1: `src/ext/dxil_builder/`

### Target isolation and directory layout

Split into two targets so vendored LLVM 3.7 symbols never collide with
LuisaCompute's LLVM 22 in the same process:

| Layer | CMake / XMake Target | Properties |
|---|---|---|
| Core | `luisa-compute-ext-dxil-builder-core` / `lc-dxil-builder-core` | Static, C++17 / C11, hidden visibility, `-fno-rtti`, exceptions ON, unity build OFF, `DXC_DISABLE_ALLOCATOR_OVERRIDES=1`, zero `lc-core` dep |
| Facade | `luisa-compute-ext-dxil-builder` (`luisa::dxil-builder`) / `lc-dxil-builder` | Shared, C++20, links `lc-core` PUBLIC and core PRIVATE; `noexcept` boundary; Linux uses `exports.map` (`luisa::dxil::*`) + `--exclude-libs,ALL` + `-Bsymbolic`; Windows links `ole32` |

| Path | Role |
|---|---|
| `include/dxil_builder/` | Pure C++20 public API (`dxil_config.h`, `dxil_types.h`, `dxil_opcodes.h`, `dxil_resources.h`, `dxil_options.h`, `dxil_cost.h`, `dxil_builder.h`); zero LLVM/DXC/Win32 headers; builds with `-fno-exceptions -fno-rtti` |
| `src/` | `dxil_builder.cpp` (facade), `dxil_pipeline.cpp` (passes + runtime init), `dxil_container_bridge.cpp` (bitcode, DXBC, validation, retail hash), `dxil_disassembler_bridge.cpp`, `dxil_internal.h` |
| `config/`, `generated/` | Portable LLVM/DXC headers (`Intrinsics.gen`) and pre-generated tables (`DxilValidation*.inc`, `DxcDisassembler.inc`) |
| `vendor/`, `scripts/` | Pruned DXC/LLVM 3.7 subset; `sync_from_dxc.py` regenerates `sources.cmake` and `sources.lua`; `gen_disassembler_bridge.py` regenerates disassembler tables |

### Usage, lifecycle, and pipeline internals (`luisa::dxil::Builder`)

`Builder` is a noncopyable, single-module, `noexcept` stateful builder modeled
after `spv::Builder`. All IR entities use dense, hashable opaque handles
(`TypeId`, `ValueId`, `FunctionId`, `BlockId`, `ResourceId`), and errors are
recorded in `Diagnostics` rather than thrown.

1. **Construct & configure**: `Builder{ShaderModel::cs(6, 5), name}` installs
   triple `"dxil-ms-dx"` and `default_data_layout()`. Configure
   `set_validator_version`, `set_use_min_precision`, `set_denorm_mode`,
   `set_disable_math_refactoring` (or `set_default_fast_math_flags`),
   `set_resources_may_alias`, `set_all_resources_bound`.
2. **Functions & stage properties**: create types (`make_*_type`), functions
   (`make_function`), and blocks (`make_block`); call `set_entry_function` and
   `set_compute_props` (or graphics/mesh/library props + `add_subobject` for
   `lib_6_3+`).
3. **Resources & handles**: declare `add_cbuffer`, `add_srv`, `add_uav`,
   `add_sampler`; materialize handles with `create_resource_handle` (emits
   `createHandleForLib`, lowered by `DxilLowerCreateHandleForLib` to
   `CreateHandle` on SM 6.0–6.5 or `CreateHandleFromBinding` on SM 6.6+; call
   `annotate_handle` explicitly on SM 6.6+ — the pass only updates pre-existing
   annotations on coherent/counter UAVs), or SM 6.6+
   `create_handle_from_heap` + `annotate_handle`. Graphics/mesh stages declare
   I/O elements and call `pack_signatures()` before `build()`; optionally embed
   a root signature (`set_root_signature`).
4. **Emit SSA IR**: LLVM-style SSA (`create_alloca`, `create_load/store`,
   `create_gep`, `create_bin_op`, `create_unary_op`, `create_cmp`,
   `create_cast`, `create_select`, `create_phi`/`add_phi_incoming`,
   `create_atomic_rmw/cmp_xchg`), structured RAII `Builder::If` and
   `Builder::Loop` (with `LoopUnrollHint`), `mark_precise`, generic
   `create_dxil_op`, and typed `dx.op.*` wrappers (`create_thread_id`,
   `create_raw_buffer_load/store`, `create_buffer_load/store`,
   `create_texture_*`, `create_atomic_*`, `create_barrier`, `create_wave_op`).
5. **Build, validate, disassemble**:
   - `build(BuildOptions{})` may be called **once** per `Builder`. It emits
     `llvm.used` (pinning resource/TGSM globals), runs
     `run_dxil_low_level_pipeline`, serializes bitcode, runs
     `SerializeDxilContainerForModule`, validates with `hlsl::ValidateDxilContainer`,
     and signs the retail/preview header hash (unless `skip_validation`).
   - **Low-level pipeline (`dxil_pipeline.cpp`)**: optional pre-canon
     `DynamicIndexingVectorToArray` + `LoopRotate` + `DxilConditionalMem2Reg`
     (`run_mem2reg_before_canon`), all-opt-level `legalize_ssa_aggregates`
     before Phase A and again before Phase C at O1+ (folds
     `insertvalue`/`extractvalue`, which DXIL forbids in final bitcode),
     Phase A canonicalization (`DxilPrecisePropagatePass`, `Scalarizer`,
     `DxilEliminateVector`, `DxilLoopUnroll`), Phase B-0 (`O0`, including
     handle/resource passes) or Phase B-Opt (`O1`–`O3`, including
     `DxilSimpleGVNHoist` at `O2`–`O3` when `!ResMayAlias` and
     `DxilAggressiveOptimizePass` at `O3`), Phase C handle/resource
     legalization (`O1`–`O3`), and Phase D (`DxilFinalizeModule`,
     `ComputeViewIdState`, `DxilEmitMetadata`).
   - **Runtime guards**: `ScopedThreadMalloc` lazily runs `DxcInitThreadMalloc()`
     once per process; on Windows `ensure_thread_file_system()` installs a
     per-thread `MSFileSystem` so malformed-buffer diagnostics never hit a
     `DXASSERT` crash.
   - **Static utilities**: `Builder::validate(bytes, update_hash_in_place)`
     (DXBC container only; writes updated bytes to
     `ValidationResult::updated_container_bytes`), `Builder::sign_retail_hash(bytes)`,
     `Builder::disassemble(bytes)` (accepts DXBC containers, `DxilProgramHeader`
     blobs, or raw LLVM 3.7 bitcode), and `Builder::analyze_cost(bytes, options)`.

---

## Part 2: `src/backends/common/dxil/dxil_codegen/`

### Source map

| Files | Responsibility |
|---|---|
| `entry.h/.cpp` | `compile_dxil` / `compile_dxil_xir`, input-policy checks, stage orchestration, `DxilResult` assembly |
| `target.h/.cpp` | `DxilTarget` value snapshot, `DxilTargetFeatureMask`, cache policy hash, `LUISA_*` env knobs |
| `normalize.h/.cpp` | AST->XIR lowering, ray-query loop lowering, autodiff schedule, destructuring, callable specialization |
| `dialect.h/.cpp` | Fail-closed XIR operation support matrix, `validate_dxil_xir_kernel_abi`, `validate_dxil_xir_dialect` |
| `ray_query_lifetime.h/.cpp` | `validate_dxil_ray_query_lifetimes` opaque ray-query alloca/use rules |
| `type.h/.cpp` | `DxilTypePlan`: register, physical, and memory type views; BF16/emulated-i8 modes; bit-exact constants |
| `layout.h/.cpp` | `_Global` argument-block placement over `lc::ArgumentBlockLayout` and trailing validation words |
| `aggregate_index.h/.cpp` | `plan_aggregate_index` checked GEP/extract/insert byte-offset and alignment planning |
| `resource_plan.h/.cpp` | Frozen descriptor plan (`DxilResourcePlan`), exact DX `Property` list, printer/OOB scan, `select_required_shader_model` |
| `emit.h/.cpp` | `DxilCodegenContext`, RPO block/PHI emission, entry prologue, OOB guards, strict/fast-math & BF16 helpers |
| `function.cpp` | Module frame (`main`, `dsp_c`), outlined callables, local/TGSM allocations (32 KiB limit), uniform unpacking |
| `instruction.cpp` | Core instructions, branches/switches, casts, aggregate ops, special registers |
| `buffer.cpp` | Unified `DxilAddress` byte/word load-store engine with alignment proofs and chunking |
| `atomic.cpp` | Buffer UAV (32/64-bit int, f32/f64 CAS) and 32-bit TGSM atomics (64-bit TGSM rejected; masked sub-word code currently unreachable past XIR verification) |
| `math.cpp` | Scalarized math, transcendentals, exact software `fmod` (`BINARY_MOD`), dot2add/dot4add |
| `matrix.cpp` | Column-major matrix arithmetic, multiply, transpose, cofactor determinant/inverse, outer product |
| `texture.cpp` | Direct 2D/3D texture SRV/UAV ops, size queries, explicit-level sampling (`SampleLevel` lod=0) |
| `bindless.cpp` | `BindlessArray` slot-table decode, global heap `CreateHandleFromHeap`, sampling, size queries |
| `wave.cpp` | Scalarized wave collectives, ballot-based `WARP_FIRST_ACTIVE_LANE`, quad ops, barriers, clock |
| `indirect.cpp` | `IndirectDispatchBuffer` count/record writes with overflow-safe group count math |
| `ray_query.cpp` | DXR 1.1 inline ray query (`intersect`, `intersect_any`, stateful `RayQuery`), `_MeshInst` (64B) accessors |
| `print_debug.cpp` | `_printCounter`/`_printBuffer` 1 MiB ring/drop printer ABI, debug `ASSERT`, and OOB guards |
| `builtins.h/.cpp` | Native `Builder`-built internal kernels (`bindless_upload`, `accel_process`, `cluster_build_info`, `accel_archive_checksum`) |
| `src/backends/dx/Shader/NativeShaderArtifact.cpp` | Device-free v9 `XIR_DXIL` artifact codec and DXBC structural verifier |
| `src/backends/dx/DXApi/LCDeviceXIR.cpp` | Live/AOT `LCDevice::create_shader` / `load_shader` integration and cache MD5 |
| `src/backends/dx/Shader/BuiltinKernel.cpp` | Native internal builtin loader (`build_native_builtin_*` -> `compile_native_dxil`) |

### Compilation contract and pipeline

Two public entries in `lc::dxil`:

```cpp
DxilResult compile_dxil(Function kernel, const ShaderOption &option, const DxilTarget &target) noexcept;
DxilResult compile_dxil_xir(Function kernel, const xir::Module *module,
                            const ShaderOption &option, const DxilTarget &target) noexcept;
```

- `compile_dxil` translates AST -> `normalize_ast_to_dxil_xir` -> `compile_dxil_xir_impl`.
- `compile_dxil_xir` runs `compile_dxil_xir_impl` directly with **no hidden
  normalization**, making exact-XIR tests sensitive to the real raw-CFG handoff.
  The AST `Function` still provides the external binding/type/usage ABI.
- **Compile sequence (`entry.cpp`)**:
  1. `check_input_policy`: compute `Function::Tag::KERNEL` only, empty
     `option.native_include`, `target.validate()`, and reject
     `use_fallback_rtx` on ray-tracing kernels.
  2. `validate_dxil_xir_kernel_abi` + `validate_dxil_xir_dialect(..., !option.enable_debug_info)`.
  3. Freeze plans: `count_resource_trailer_words` (when `enable_debug_info`,
     direct size query, or indirect dispatch write) -> `plan_argument_block`
     -> `plan_resources` -> `select_required_shader_model`.
  4. `DxilCodegenContext::emit()` -> `Builder::build` -> `Builder::validate`.
  5. Assemble `DxilResult` (recording `required_target_features`, effective
     `wave_size`, `printers`, `properties`, `argument_usages`, `type_md5`,
     optional `disassembly`, and `DxilCompileTimings` when profiling). On any
     failure before result assembly (or build/validation failure), `dxil_container`
     stays empty; check `succeeded()` (no Error diagnostics and non-empty
     container), since a post-build disassembly error appends an Error diagnostic
     after a container was produced.

### Normalization and dialect boundary

`normalize_ast_to_dxil_xir` produces a verified, raw-CFG module:

1. **AST -> XIR & ray-query loop lowering**: `ast_to_xir_translate` -> reject
   unlowered constructs -> `reconstruct_ray_query_loop` + `lower_ray_query_to_loop`
   (runs before Phi-bearing passes so handlers stay Phi-free).
2. **Optional structured opt & native autodiff**: `create_basic_optimization_pipeline`
   (unless `O0` or `LUISA_XIR_DISABLE_OPTIMIZATION=1`), then `lower_autodiff_in_xir`
   if autodiff ops exist (rejects recursion -> `destructure_cfg` ->
   `inline_all` -> post-inline cleanup **without** `simplify_cfg` before
   `restructure_cfg` so fixed-trip `LoopInst`s don't collapse to `SimpleLoopInst`
   -> `reg2mem` -> `restructure_cfg` -> `reg2mem` -> `fix_self_referential` ->
   `autodiff` -> `scalarizer`/`sroa`/`reg2mem`).
3. **Destructure & callable specialization**: `promote_ref_arg` ->
   `destructure_cfg` -> up to 64 fixed-point rounds of `collect_required_inline_sites`
   + `inline_call_sites_pass_run_on_module` (with `override_noinline = true`) ->
   `mem2reg` -> `unused_callable_removal` -> `audit_reg2mem_spills_on_module`.
   - Outlined `CallableFunction`s become internal DXIL functions only when all
     args/returns are non-aggregate SSA values or whole-object `addrspace(0)`
     pointers; calls are inlined for resource args, shared-memory pointers,
     sub-object GEP refs, aggregate params/returns (`DeclFnFlattenParam`),
     special-register reads, `PRINT`/`ASSERT`, `RAY_QUERY_OBJECT_*`, or any
     callable under `enable_debug_info`. Recursion and external declarations fail.

`dialect.cpp` switches explicitly on every XIR opcode enum and returns `UNKNOWN`
for out-of-range values (fail-closed). `validate_dxil_xir_dialect` checks
whole-module `xir_verify_module` first, then validates only kernel-reachable
definitions/blocks for the native DXIL subset.

### Control flow, emission, and math invariants

- **Single-pass RPO emission (`emit.cpp`, `function.cpp`, `instruction.cpp`)**:
  reachable callables are collected in callee-before-caller order and predeclared.
  For each function, all reachable XIR blocks and PHI nodes are precreated in RPO,
  the entry prologue materializes `dsp_c`, bounds guard (returning early on OOB),
  local allocas, and `_Global` loads, and PHI incoming edges are patched last so
  back-edges can name later-emitted values. `IndexedBranchInst` lowers to LLVM
  `switch`; debug `ASSERT` and OOB traps print and branch to `_exit_block`.
- **Constants & math (`type.cpp`, `math.cpp`, `matrix.cpp`)**:
  - `DxilTypePlan::emit_constant` emits scalar constants from raw bits
    (`make_float16_bits_constant`, etc.), preserving `-0.0`, infinities, and
    NaN payloads.
  - Strict math installs `set_disable_math_refactoring(true)` and propagates
    `mark_precise()`; fast math installs `FastMathFlags::fast()`.
  - `BINARY_MOD` on float always lowers to exact software `fmod`
    (`emit_float_remainder`), never `FRem`.
  - `math.cpp` and `wave.cpp` scalarize every vector/matrix operand before
    `dx.op.*` calls (noting `dx.op.unary` `Exp`=$2^x$, `Log`=$\log_2 x$ for
    f16/f32 only; `dx.op.fma` f64-only vs `fmad` f16/f32/f64).

### Target, types, memory, atomics, and ABI

- **Minimum shader model (`select_required_shader_model`)**: starts at
  `target.min_shader_model` (default `cs_6_5`), raises to `cs_6_6` for
  `Int64Atomics` or `WaveSizeControl`, and to `cs_6_9` for `emulate_8bit == false`
  or stride-1 structured buffers; fails closed if above `target.max_shader_model`.
- **Type views (`DxilTypePlan`)**:
  - *Register*: `bool` -> `i1`; `bfloat16` -> `i16` (software-widened to `f32`
    with RNE + quiet-NaN preservation; rejected as texture elements or matrices);
    `int8`/`uint8` -> canonical sign/zero-extended `i32` when `emulate_8bit` is
    true (`DxilTarget::validate_reason()` rejects `emulate_8bit == false`
    because vendored DXC aborts on `i8`); matrices -> `[N x <N x T>]`. FP8/FP4
    (and `int4`) scalars and `COOPERATIVE_*_REF` metadata types are rejected;
    SM 6.9 LinAlg cooperative-vector ops are rejected, while `COOPERATIVE_VECTOR`
    value types and a subset of load/splat/cast/mul/accumulate/store ops are
    supported via software array/CAS lowering.
  - *Physical* (buffers/`_Global`): `bool` = 1 byte, `vec3` = 4-lane padded.
  - *Memory* (local/TGSM): `bool`/`boolN` occupy 4-byte `i32` slots; TGSM is
    bounded to 32 KiB (8192 dwords).
- **Unified memory & atomics (`buffer.cpp`, `atomic.cpp`, `aggregate_index.cpp`)**:
  - `plan_aggregate_index` validates full GEP/extract/insert walks before emission.
  - `DxilAddress` drives Private, GroupShared, Structured, Raw, and `_Global`
    loads/stores with `proven_alignment` (never rounded up, max 16) and
    `rawBufferLoad`/`rawBufferStore` chunking (4 lanes for 16/32-bit, 2 for 64-bit, 1 for bool).
  - Atomics: accepted inputs are buffer UAV 32/64-bit integer native
    (`IMin`/`IMax`/`UMin`/`UMax`, `Add(0-v)`) and f32/f64 (`EXCHANGE`/`COMPARE_EXCHANGE`
    via bit proxy, `FETCH_*` via raw-CFG CAS loops; 64-bit leaves require SM 6.6 +
    `enable_int64_atomics`), plus 32-bit TGSM int and TGSM f32 CAS. 64-bit TGSM
    atomics are rejected by the dialect (`"has no DXIL pointer form"`), and
    masked 16-bit/`bool` CAS lowering in `atomic.cpp` is currently unreachable
    because generic XIR verification rejects sub-word atomic leaves.
  - `SYNCHRONIZE_BLOCK` emits `TGSMFence | SyncThreadGroup` (plus
    `UAVFenceThreadGroup` when `has_uav_resources()`, not `UAVFenceGlobal`).
- **Root/descriptor `Property` order (`resource_plan.cpp`)**:
  1. `dsp_c`: `ConstantValue` (4 dwords at `b0, space 0`).
  2. `SamplerHeap`: `properties[1]`, always reserved as a 16-entry sampler
     descriptor table (`s0, space 1`, 1 root DWORD) bound from `device->sampler_heap`;
     index = `clamp(address,0,3) * 4 + clamp(filter,0,3)`.
  3. `_Global` (when `total_size_bytes > 0`): `StructuredBuffer` at `t0, space 0`
     using `lc::ArgumentBlockLayout` plus trailing `uint32` validation/size
     words (same single `validation_count != 0` host switch) for debug OOB,
     `BUFFER_SIZE`/`BYTE_BUFFER_SIZE`/`ACCEL_SIZE`, or indirect-dispatch capacity.
  4. Global bindless heaps (when used): unbounded SRV tables at `t0`,
     `space 1..3` in buffer / 2D / 3D order (`BINDLESS_*_WRITE` is rejected).
  5. Per-argument resources in AST order: buffers (`SRV`/`UAV`, raw for `void`
     or 1-byte pre-SM-6.9, stride-1 structured on 6.9+; volatile ops set
     `globally_coherent`), textures (READ_WRITE binds SRV followed by UAV, with raster texel loads via UAV and sampling via SRV. Compute
     `SAMPLE` lowers to `SampleLevel` lod=0), bindless slot table (`StructuredBuffer<uint>`),
     accel (read-only = `AccelTLAS` + `AccelInstanceSRV` 64B `_MeshInst`; writable =
     `AccelInstanceUAV` only; ray queries use shifted `origin + dir * t_min`),
     `IndirectDispatchBuffer` (`RWStructuredBuffer<uint>`).
  6. Optional `_printCounter` / `_printBuffer` UAVs (`space 0`, 1 MiB cap; debug
     OOB occupies printer slot 0 in non-`NDEBUG` builds with `enable_debug_info`).
  - `resources_may_alias` defaults to `false` for non-volatile UAVs regardless of
    count (enabling O2+ GVN hoisting); it is set `true` by any volatile buffer
    access, reserved printer UAVs (`needs_printers`), or `LUISA_DXIL_RES_MAY_ALIAS`.

### Persisted artifacts, caching, and environment knobs

- **v9 `XIR_DXIL` artifact (`NativeShaderArtifact.cpp`)**: `SerializeNativeRaw` /
  `ParseNativeArtifact` write/verify `NativeShaderHeader` (`kNativeHeaderVersion` = 9,
  `ShaderArtifactDialect::XIR_DXIL`, `codegenAbiVersion`), `requiredShaderModel`
  (`0x65..0x6b`, SM 6.5–6.11, $\le$ device max), packed v9 `requiredWaveSize`
  metadata (reconciled against device SM/wave capabilities and `[min_lanes, max_lanes]`),
  D3D12 `blockSize` bounds (`1..1024 x 1..1024 x 1..64`,
  product $\le 1024$), `requiredTargetFeatures` subset check, `luisa::hash64`
  `payloadChecksum`, `checkMD5`/`typeMD5`, bounded `ArtifactCursor` reads, and
  DXBC + `DXIL` part framing (`validate_dxbc_container`).
- **Cache identity (`LCDeviceXIR.cpp`, `target.cpp`, `BuiltinKernel.cpp`)**:
  `compute_dx_xir_cache_md5` combines `kDxilCodegenAbiVersion`, `kernel.hash()`,
  `block_size`, `allowed_warp_size`, and `DxilTarget::compute_cache_policy_hash`
  (canonical little-endian FNV-1a over target policy, resolved `OptLevel`,
  `ShaderOption`, and `is_debug_oob_check_enabled`; never HLSL text or DXC
  version). Internal builtins (`build_native_builtin_*`) use the same native path.
- **Native-only env knobs**:
  - `LUISA_DXIL_OPT_LEVEL=0..3` (`enable_driver_optimization=false` forces `O0`, default `O3`).
  - `LUISA_XIR_DISABLE_OPTIMIZATION=1` (skips optional XIR passes; verification/legalization/DXIL validation still run).
  - `LUISA_DUMP_SOURCE=1` / `LUISA_DUMP_DXIL=1` (fills `DxilResult::disassembly`, forces fresh codegen).
  - `LUISA_DUMP_SOURCE` is the enable switch for the on-error dump too; `LUISA_DUMP_ON_ERROR=0` can only suppress it. When enabled, a failed build/validation writes `dxil_error_<name>.<hash16>.<stage>.ll` (or the raw `.dxil` when disassembly fails) and `dxil_error_<name>.<hash16>.<stage>.pre-opt.ll` from `dump_pre_opt_ir()`, and names the path in a diagnostic (`dump_dxil.cpp`). Directory: the `LUISA_DUMP_SOURCE` path, or the CWD when it is `1`/`true`/`on`; unset/falsey writes nothing.
  - `LUISA_DX_REQUIRE_NATIVE_XIR_DXIL=1` / `LUISA_DX_PROFILE_COMPILATION=1`.

---

## Native XIR raster

`DXApi/XIRRasterExt.cpp` builds a shared `raster::Plan` and calls
`lc::dxil::compile_dxil_raster` in `raster_layout.cpp`. Normalize and validate
each entry with its own stage identity, then freeze the combined root layout
before building and validating both DXIL containers. A named shader goes to
BinaryIO bytecode even with caching disabled. A stats request recompiles and
writes separate vertex and fragment reports in one JSON object.

The native raster archive starts with the `LCXRDX01` magic in
`RasterHeaderDXIL` (after the checksum). `NativeShaderArtifact.cpp` checks
the revision, DXIL ABI, types, interface including color classes, root
signature, ordered properties and saved arguments, printers and both DXBC
containers. Bump `kRasterCodegenRevision` for raster ABI changes and
`kDxilCodegenAbiVersion` for shared codegen or compute ABI changes.
Raster SRVs transition every mip from the bound level through the end of the
view. Compute retains its single-level barrier. Each raster command records
its own attachments, bindings and draws.

## Testing and change checklist

Host-only unit tests in `src/tests/unit/ext/` require no D3D12 device or
external `dxil.dll` to pass in default strict-XIR builds (the 9 `test_dxil_xir_*`
tests use `dxil_test_utils.h`; `test_dxil_builder` does not, and in non-XIR
Windows builds probes `dxil.dll` if present; `test_dxil_shader_artifact`
requires the DX backend target; `test_raster_abi_plan` is a target-neutral
`shader_abi` test):

- `test_dxil_builder` — `luisa::dxil::Builder` stages, types, IR, passes, validation, disassembly
- `test_dxil_xir_dialect` — ABI & fail-closed dialect matrix
- `test_dxil_xir_codegen_core` — layout/resource plan, core SSA, callables, `compile_dxil_xir`, O0–O3, SM 6.6/6.9 handles
- `test_dxil_xir_layout_and_memory` — `_Global`, trailers, alignment, aggregate indexing, `bfloat16`/8-bit
- `test_dxil_xir_codegen_cfg` — destructuring, PHIs, switches, loops, early return, `select`, `unreachable`, outlined callables & rejections
- `test_dxil_xir_codegen_math` — scalar/vector math, strict/fast math, exact `fmod`, matrices, dot products
- `test_dxil_xir_codegen_resources` — buffers, textures, bindless, uniformity, native builtins, bindless alignment/CSE
- `test_dxil_xir_codegen_advanced` — atomics, wave ops, indirect dispatch, inline ray query & lifetime rejections, accel, autodiff, printers, OOB/assert, emulated 8-bit
- `test_dxil_shader_artifact` — v9 `XIR_DXIL` serialization, raster artifact layout/rehash, corruption rejection, `NativeShaderArtifact`
- `test_dxil_xir_raster` — stage lowering, signatures, helper lanes, depth, uniform alignment, bounded print, bindless
- `test_raster_abi_plan` — mesh semantics, stage interfaces, attachments and draw ranges

Before handing off a DXIL change:

1. Keep `dxil_builder` public headers free of LLVM/DXC/Win32 headers and `noexcept`.
2. Keep `dxil_codegen` isolated from `common/hlsl/*`, `vendor/*`, and external DXC headers.
3. Update `dialect.cpp` explicitly for any new XIR op or type; keep rejection fail-closed.
4. Keep `DxilUniformPlan` and `DxilResourcePlan` exact with `LCCmdBuffer` / `RootSigLayout` / `NativeShaderArtifact`.
5. Validate emitted containers with `Builder::validate` and add both `compile_dxil_xir` accepted and rejection tests.
6. Run `scripts/verify_xir_no_hlsl_no_dxc.py` when changing build wiring or backend dependencies.
