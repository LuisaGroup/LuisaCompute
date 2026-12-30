---
name: host-profiling
description: Host (CPU) profiling of the LuisaCompute runtime working loop with Tracy — build option wiring (lc_enable_tracy / LUISA_COMPUTE_ENABLE_TRACY), the shared luisa-tracy library and dynamic C-API loading, store() Chrome-trace JSON reports, hook vocabulary and timeline anatomy for command-list record, stream submit/synchronize/throttle, event signal/wait, shader compile/cache/pipeline creation on CUDA/DX/VK, and bubble/stall/defect diagnosis. Use when asked for host overhead, CPU bubbles, submit/sync/compile hitches, runtime loop tracing, or interpreting a host profile report.
---

# Host Profiling (LuisaCompute)

Host profiling instruments the **CPU runtime working loop** of LuisaCompute with
Tracy. It answers "where is the host spending time / stalling between GPU
submissions": command-list recording, stream submit, synchronize/wait/throttle,
event signal/wait, shader compilation/cache/pipeline creation, and backend
dispatch/queue submission.

- **Not GPU kernel profiling.** For per-kernel counters, SASS/SPIR-V/DXIL,
  occupancy/stalls, cost model, ncu/nsys/RenderDoc/PIX/RGP see
  `.agents/skills/gpu-profiling/SKILL.md`. Host bubbles and GPU kernel
  bottlenecks are complementary: pair a host trace with
  `scripts/profiling/` scripts (`capture_nsys.py`, `capture_ncu.py`) driving
  the `benchmark_kernel_profile` harness executable (built from
  `src/tests/benchmark/benchmark_kernel_profile.cpp`, e.g.
  `build/bin/benchmark_kernel_profile`).
- **Default builds contain zero host profiling.** Public stubs are inline
  functions guarded by `if constexpr (luisa::host_profiler::enabled)`. With the
  option OFF no Tracy target/binary/header/include path/link dependency exists,
  no runtime initialization happens, and optimized code from hook sites is
  unchanged. Only an option-ON build instruments.

## 1. Build and load contract

| Build system | Option (default OFF) | Shared-library target | Output |
|---|---|---|---|
| XMake | `lc_enable_tracy` | `luisa-tracy` | `luisa-tracy.dll` (Win), `libluisa-tracy.so` (Linux), `libluisa-tracy.dylib` (macOS) |
| CMake | `LUISA_COMPUTE_ENABLE_TRACY` | `luisa-compute-ext-tracy` (`OUTPUT_NAME luisa-tracy`) | same, in `bin/` next to `luisa-core` |

```bash
# XMake (Windows; on Linux omit lc-backend-dx, which is Windows-only)
xmake f -m release --lc_enable_tracy=y -y
xmake build luisa-tracy lc-core lc-runtime lc-backend-vk lc-backend-dx lc-backend-cuda
# default remains n: xmake f -m release --lc_enable_tracy=n -y

# CMake
cmake -S . -B build-tracy -DLUISA_COMPUTE_ENABLE_TRACY=ON
cmake --build build-tracy --parallel --target luisa-compute-ext-tracy luisa-compute-core
```

- Upstream Tracy is the `src/ext/tracy` git submodule pinned to
  `v0.15.1-7-gde70b370` (commit `de70b3704b33e69b409754593b28ff1f61ab0c45`,
  7 commits past tag `v0.15.1`; version header `0.15.1` and protocol `83` still
  match `v0.15.1`). Glue lives in
  `src/ext/tracy.cmake` / `src/ext/tracy.xmake.lua`; the submodule itself stays
  pristine. If the option is ON and `src/ext/tracy/public/TracyClient.cpp` is
  missing, configure fails with the `git submodule update --init
  src/ext/tracy` hint.
- Built from `public/TracyClient.cpp` with private `TRACY_ENABLE=1`,
  `TRACY_EXPORTS=1`. The target is **not** linked by `luisa-core` or any
  backend. Core includes `tracy/TracyC.h` only for ABI types/signature
  `decltype`, and resolves every `___tracy_*` symbol by name at runtime through
  `luisa::DynamicModule` (never `TRACY_IMPORTS`; no import library dependency).
- `luisa-core` loads the library lazily on the first enabled host-profiler call
  (not on `store()`) in this order:
  1. `LUISA_TRACY_LIBRARY` (exact path; useful for tests/custom layouts),
  2. `luisa-tracy` next to the executable (`current_executable_path()`),
  3. normal `DynamicModule::load("luisa-tracy")` search paths/working directory,
  4. optional fallback `DynamicModule::load("tracy")` with the same ABI/config.
- Missing library/symbols never abort or throw: one warning,
  `tracy_available: false` in the report; the in-process JSON recorder still
  works. The loaded module is kept alive for process lifetime (no unload during
  static teardown).
- Public compile definition when ON: `LUISA_ENABLE_TRACY=1` (exported through
  `luisa-compute-include` in CMake and `lc-core` public defines in XMake).
  Headers only use it to set `host_profiler::enabled`; there are no
  preprocessor-selected stub definitions.
- **Version matching:** `tracy-profiler` / `tracy-capture` must match the pinned
  submodule protocol tag. Build them as standalone CMake projects (e.g.
  `cmake -S src/ext/tracy/capture -B build-tracy-capture -DCMAKE_BUILD_TYPE=Release`
  → target `tracy-capture`, and analogously `src/ext/tracy/profiler` → target
  `tracy-profiler`) or use a matching `v0.15.1` release; do not mix arbitrary
  Tracy GUI versions.
- **Platform load caveat:** Windows expects `luisa-tracy.dll` next to the
  executable; Linux expects `libluisa-tracy.so` in the executable directory,
  `$ORIGIN`, `LD_LIBRARY_PATH`, or `LUISA_TRACY_LIBRARY`.

## 2. Outputs and capture workflows

Two outputs are fed by the same hooks:

### 2.1 Live capture / `.tracy` via the Tracy server

```bash
# Build standalone tools from src/ext/tracy/capture and src/ext/tracy/profiler, then:
tracy-capture -o trace.tracy -a 127.0.0.1        # headless server/CLI
# or start the tracy-profiler GUI and connect to the running application
```

- The **Tracy client library cannot write a `.tracy` file**; the `.tracy`
  capture is written by the Tracy server (`tracy-profiler` GUI or
  `tracy-capture` CLI).
- Start the server before (or while) the profiled loop runs; short one-shot
  loops may finish before connection unless repeated/looped.
- The Tracy client library is loaded (and the Tracy client started/emitted to)
  on the first enabled host-profiler call — a `zone` (any name), `frame_mark`,
  `plot`, `message`, or `set_thread_name` — not by `store()`.

### 2.2 In-process JSON report via `store(path)`

```cpp
#include <luisa/core/host_profiler.h>

// ... profiled loop ...
bool ok = luisa::host_profiler::store("profile/host_report.json");
// disabled build: returns false without touching the filesystem.
```

- `store()` stops recording (one-shot snapshot), snapshots per-thread event
  buffers, and writes a Chrome Trace Event Format JSON file with UTF-8 text.
  It succeeds even with no previous hooks (empty `traceEvents`, empty
  `summary`, `tracy_available: false` unless initialized). It never throws;
  invalid path/open/write errors return `false` and log a warning.
- Report schema (`schema: "luisa-host-profiler-report"`, `schema_version: 1`):
  `tracy_available`, `dropped_events`, `event_count`, `pid`, `epoch_ns`,
  `threads[]` (`tid`, `name`), `summary` (`zone_events`, per-zone `zones:
  {name: {count, total_ns, max_ns}}`), `traceEvents[]`.
- `traceEvents` are standard Chrome trace entries: complete zones (`ph:"X"`,
  `ts`/`dur` in microseconds relative to `epoch_ns`), instant marks/messages
  (`ph:"i"`), counter plots (`ph:"C"`), and `thread_name`/`process_name`
  metadata (`ph:"M"`). Threads get stable `tid`s and names
  (`luisa-thread-<n>` unless `set_thread_name` was called).
- Default cap: 2,000,000 events process-wide; override with
  `LUISA_TRACY_MAX_EVENTS`. Excess events increment `dropped_events` and stop
  appending (bounded memory for long-running loops).
- `store()` snapshot semantics: finish/quiesce the loop before calling; zones
  still open at the call are omitted; after `store()` recording stays stopped
  (calling `store()` again rewrites the same snapshot). Finish loop work before
  storing.
- Inspect the JSON:
  ```bash
  python -m json.tool profile/host_report.json | less
  # or open in chrome://tracing / Perfetto UI; headless summary:
  python -c "import json; d=json.load(open('profile/host_report.json')); print(d['summary']['zones']); print('dropped', d['dropped_events'], 'tracy', d['tracy_available'])"
  ```
- `store()` is not a substitute for `.tracy`: use Tracy server capture for the
  full Tracy timeline/statistics view; JSON is self-contained/headless/CI
  friendly.

### 2.3 Optional user annotations

```cpp
#include <luisa/core/host_profiler.h>
using namespace luisa::host_profiler;

set_thread_name("main-loop");
for (;;) {
    frame_mark("frame");                 // working-loop iteration marker
    auto _hp = zone("user.render_pass"); // RAII zone (static-storage name)
    plot("user.frame_ms", frame_ms);     // double counter
    plot_int("user.draws", draw_count);  // integer counter
    message("warmup finished");          // annotation/message
}
store("profile/host_report.json");
```

- Name arguments must be string literals or stable pointers (valid while
  recorded). At hook sites arguments are cheap literals/values only; do not pass
  temporaries/formatting expressions (argument expressions are evaluated even
  when disabled, before the inline `if constexpr` branch).
- Do not add automatic frame marks in runtime hooks; applications/benchmarks
  own the working-loop boundary.

## 3. Hook vocabulary and timeline anatomy

Every hook is one named `luisa.*` zone (or plot) with stable literal names.
Frontend and backend layers intentionally nest, so a trace shows both the
caller-visible cost and where the backend spends it.

**Frontend (runtime API):**

| Hook | Where / meaning |
|---|---|
| `luisa.device.create_stream` | stream creation (cold path) |
| `luisa.device.compile` | `Device::compile` frontend shader compile call |
| `luisa.device.load_shader` | AOT/cached shader load |
| `luisa.cmdlist.append` | per-command record append |
| `luisa.cmdlist.add_range` | bulk merge of command lists |
| `luisa.cmdlist.commit` | commit/finalize command list |
| `luisa.stream.delegate_commit` | lambda `stream << ...` delegate flush |
| `luisa.stream.submit` | frontend submit path (primary submit bubble marker) |
| `luisa.stream.synchronize` | host-wide stream synchronize |
| `luisa.stream.signal_event` / `luisa.stream.wait_event` | event signal/wait enqueue |
| `luisa.event.synchronize` | `Event::synchronize` / `TimelineEvent::synchronize` |
| plots: `luisa.cmdlist.commands`, `luisa.stream.batch_commands` | command counts per commit/submit |

**CUDA backend:**

| Hook | Where / meaning |
|---|---|
| `luisa.cuda.device.dispatch` | `CUDADevice::dispatch` entry |
| `luisa.cuda.stream.dispatch` | whole `CUDAStream::dispatch` |
| `luisa.cuda.stream.record` | nested: command encode/visit loop |
| `luisa.cuda.stream.commit` | nested: encoder commit/callback staging |
| `luisa.cuda.stream.dispatch_dstorage` | DirectStorage dispatch path |
| `luisa.cuda.stream.synchronize` | whole stream synchronize |
| `luisa.cuda.stream.driver_sync` | nested: `cuStreamSynchronize` driver wait |
| `luisa.cuda.stream.callback` | host callback submission |
| `luisa.cuda.stream.event_signal` / `luisa.cuda.stream.event_wait` | CUDA events |
| `luisa.cuda.create_shader` | whole `create_shader` JIT compile entry |
| `luisa.cuda.shader_cache_lookup` | disk-cache probe |
| `luisa.cuda.shader_codegen` | LLVM/XIR code generation path |
| `luisa.cuda.shader_compile` | NVRTC/compiler compile call |
| `luisa.cuda.shader_module_load` | CUDA shader module/function construction |
| `luisa.cuda.nvrtc_compile` | nested NVRTC compile (`CUDACompiler::compile`) |
| plot: `luisa.cuda.batch_commands` | commands per stream dispatch |

**DirectX 12 backend:**

| Hook | Where / meaning |
|---|---|
| `luisa.dx.device.dispatch` | `LCDevice::dispatch` (commands/signals + queue execute) |
| `luisa.dx.stream.execute` | `LCCmdBuffer::Execute` top-level chunk splitting |
| `luisa.dx.stream.execute_chunk` | per-chunk record/execute |
| `luisa.dx.stream.sync` | `LCCmdBuffer::Sync` (queue complete + download cleanup) |
| `luisa.dx.queue.execute` | native queue submission |
| `luisa.dx.queue.complete` | host fence wait/retirement |
| `luisa.dx.queue.force_sync` | blocking force-sync fallback |
| `luisa.dx.record.dispatch` | per-dispatch command recording |
| `luisa.dx.record.dispatch_indirect` | indirect dispatch recording |
| `luisa.dx.create_shader` | strict-XIR `LCDevice::create_shader` entry |
| `luisa.dx.load_shader` | strict-XIR AOT/cached shader load |
| `luisa.dx.dxil_compile` | `lc::dxil::compile_dxil` call |
| `luisa.dx.shader_native_dxil` | `ComputeShader::compile_native_dxil` call |
| `luisa.dx.pipeline_create` | D3D12 root signature/PSO creation |
| `luisa.dx.shader_cache` | cache artifact read/write/PSO save |

**Vulkan backend:**

| Hook | Where / meaning |
|---|---|
| `luisa.vk.device.dispatch` | `Device::dispatch` entry |
| `luisa.vk.device.synchronize_stream` | device-level stream sync entry |
| `luisa.vk.stream.dispatch` | lock acquisition + host-transfer split + chunk submits |
| `luisa.vk.stream.dispatch_chunk` | per-chunk planning/record/submit |
| `luisa.vk.stream.throttle` | in-flight frame throttle (host block candidate) |
| `luisa.vk.stream.wait_host_fence` | host wait on retired timeline fence |
| `luisa.vk.stream.finish_record` | finalize command-buffer record batch |
| `luisa.vk.stream.submit_recorded` | `Stream::submit_recorded` (Vulkan replay-extension recorded-batch submission only; calls `_evt._signal` → `detail::queue_submit`) |
| `luisa.vk.stream.sync` | full stream synchronize (wait idle + callbacks) |
| `luisa.vk.stream.event_signal` / `luisa.vk.stream.event_wait` | timeline events |
| `luisa.vk.stream.present` | swapchain present path |
| `luisa.vk.stream.execute_immediate` | synchronous one-off submit/upload path |
| `luisa.vk.stream.external_command_buffer` | external custom command buffer path |
| `luisa.vk.create_shader` | whole `Device::create_shader` |
| `luisa.vk.spirv_codegen` | native SPIR-V dispatch-variant codegen |
| `luisa.vk.shader_cache` | cache artifact read/write |
| `luisa.vk.compute_shader_compile` | `ComputeShader::compile` entry |
| `luisa.vk.pipeline_create` | `ComputeShader::_create_pipeline` (module/pipeline) |
| `luisa.vk.shader_compile_pool` | threaded/fiber batch compile executor |

**Nesting example:** frontend `luisa.stream.submit` → backend
`luisa.cuda.stream.dispatch` → nested `...record` / `...commit`, or
`luisa.vk.stream.dispatch` → `...dispatch_chunk` (containing `...finish_record`
followed by uninstrumented `detail::queue_submit`/`Event::_signal`), or `luisa.device.compile` → backend `create_shader` →
`shader_cache_lookup` / `shader_codegen` / `shader_compile` /
`nvrtc_compile` / `dxil_compile` / `spirv_codegen` / `pipeline_create`.
Nested zones are intentional; do not flatten them.

## 4. Reading the trace: bubble / defect diagnosis workflow

1. **Establish the working-loop boundary.** Find user `frame_mark` or repeated
   `luisa.stream.submit` / `luisa.stream.synchronize` rhythm; select one
   steady-state iteration (ignore startup and first-frame shader
   creation/compile).
2. **Check host-to-GPU pipeline coverage.** Look for visible host gaps
   (bubbles) between backend submit zones (`...commit` /
   `...dispatch_chunk` / `...queue.execute`) and the next submit while the GPU
   would be idle. Look for long host-only zones (`luisa.cmdlist.*`,
   `luisa.stream.submit` outside backend encode, compile subtrees) or blocking
   waits.
3. **Classify host cost by layer:**
   - **Command recording:** cumulative `luisa.cmdlist.append` /
     `luisa.cmdlist.commit` and backend `...record` / `...execute_chunk` /
     `...dispatch_chunk` / `luisa.vk.stream.finish_record` /
     `luisa.dx.record.dispatch*`. High per-command overhead or thousands of tiny
     commands → batch via `CommandList`, reduce per-frame commands, CUDA graph
     etc.
   - **Submission/queue:** `...stream.commit` / `...dispatch_chunk` /
     `...queue.execute` / `...stream.execute_chunk` (`...submit_recorded` is
     replay-extension only). Long submit means driver
     overhead, huge batch, or queue full.
   - **Synchronization/throttle stalls:** `luisa.stream.synchronize` and nested
     `luisa.cuda.stream.driver_sync` / `luisa.cuda.stream.synchronize` /
     `luisa.dx.stream.sync` / `luisa.dx.queue.complete` /
     `luisa.vk.stream.sync` / `luisa.vk.stream.throttle` /
     `luisa.vk.stream.wait_host_fence`. Long waits mean GPU-bound loop or
     too-deep in-flight limit; consider lc_optimize §8.8 async callbacks /
     avoiding synchronize.
   - **Event ordering:** `luisa.stream.signal_event` / `luisa.stream.wait_event`
     and backend `...event_signal` / `...event_wait`; frequent signal/wait can
     serialize submissions.
   - **Compile/cache hitches:** `luisa.device.compile` →
     `luisa.cuda.create_shader` → `shader_cache_lookup` vs
     `shader_codegen` / `shader_compile` / `nvrtc_compile` /
     `shader_module_load`; DX `create_shader` → `dxil_compile` /
     `shader_native_dxil` / `pipeline_create` / `shader_cache`; VK
     `create_shader` → `spirv_codegen` / `shader_cache` /
     `compute_shader_compile` / `pipeline_create` (`shader_compile_pool` is the
     root zone of `VulkanShaderCompileExt::compile_shaders` batch compiles).
     Cold-start compile in the loop appears as huge host stalls; warm builds
     should show cache-lookup/short cache zones only.
4. **Thread attribution:** inspect `threads` metadata in the JSON or Tracy
   thread rows. Backend worker/callback/retirement threads (DX
   `CommandQueue::_execute_thread`, VK retirement/submit threads, CUDA callback
   thread) can hide stalls; use `set_thread_name` in application workers.
5. **Cross-check with GPU profiling:** if the host trace shows sync/throttle
   waits, pair with `scripts/profiling/` scripts (`capture_nsys.py`,
   `capture_ncu.py`) driving the `benchmark_kernel_profile` harness executable
   (built from `src/tests/benchmark/benchmark_kernel_profile.cpp`, e.g.
   `build/bin/benchmark_kernel_profile`) to confirm whether GPU kernels or host
   queueing are responsible. Cite `.agents/skills/lc_optimize/SKILL.md` §8.8
   (async callbacks / avoiding synchronize) and §20.1 (launch overhead), and
   `.agents/skills/gpu-profiling/SKILL.md`.

**Symptom → look at → typical cause / next action:**

| Symptom | First zones to inspect | Typical cause / next action |
|---|---|---|
| Host gap between GPU work; low GPU utilization | gaps between `luisa.stream.submit`; `luisa.cmdlist.append`; backend `...record` / `...execute_chunk` / `...dispatch_chunk` | per-command host overhead or too many small submissions; batch via `CommandList`, reduce per-frame sync |
| Loop stalls every N frames | `luisa.vk.stream.throttle`, `luisa.vk.stream.wait_host_fence`, `luisa.dx.queue.complete`, `...stream.sync`, `luisa.stream.synchronize` | in-flight throttle / host waiting on GPU; pipeline deeper or remove sync; inspect GPU kernel time |
| First iterations slow, then fast | `luisa.device.compile` subtree (`create_shader` → codegen/compile/pipeline/cache) | JIT shader compile/pipeline creation; precompile/warm cache/`compile_to` |
| Submit call itself slow | `...stream.commit`, `...dispatch_chunk`, `...queue.execute` | driver submit/serialization, large batch, lock contention (`_dispatch_mtx` gaps) |
| Periodic spike at synchronization | `luisa.stream.synchronize`, backend sync (`driver_sync`/`stream.sync`/`queue.complete`), `luisa.event.synchronize` | blocking sync in loop; use callbacks/events instead of `synchronize()` |
| Warm run still shows cache serialization/hitches | `luisa.dx.shader_cache`, `luisa.vk.shader_cache`, `shader_cache_lookup` | cache read/write/deserialize cost; check cache layout/BinaryIO |

## 5. Verification and cautions

- Verify the build option and shared library location before capturing. If
  `tracy_available: false` or a warning appears, check `luisa-tracy` placement
  and `LUISA_TRACY_LIBRARY`; JSON recording still works without the library.
- Profiling builds add overhead (Tracy emit + clock read + per-thread JSON
  event recording). Use option-ON builds for **timeline/bubble attribution**,
  not absolute microbenchmark numbers; compare with the default OFF build /
  gpu-profiling harness. Use `--lc_enable_tracy=n` /
  `-DLUISA_COMPUTE_ENABLE_TRACY=OFF` for performance measurements.
- `store()` JSON and Tracy live capture are independent views of the same
  hooks: JSON records only completed Luisa hooks (no Tracy-internal connection
  events), while the Tracy GUI also shows client threads/connection state.
- In a disabled build `host_profiler::store()` returns `false` and never
  creates the target file; `luisa::host_profiler::enabled` is `false`.
- The submodule version is pinned for ABI compatibility between `TracyC.h`
  types and `luisa-tracy`; keep the submodule clean (no build scripts inside
  it) and match Tracy server tools to the pinned tag.
