# Testing, Workflow, and Rollout Plan

## 0. Phase-06 status (read this first)

This document is the workflow plan *and* the record of where the work stands. The executed
facts, the exact commands and every remaining unverified item live in
[06_rollout_evidence.md](06_rollout_evidence.md); this section only keeps the plan from being
read as a claim beyond that evidence.

* **Implemented and executed**: the download benchmark workloads and the extended CSV
  (`src/tests/benchmark/benchmark_dstorage.cpp`), the fail-closed child-process matrix plus
  the new fatal cases (`test_dstorage_download.cpp`), the CUDA bounded positional-reader /
  pinned-H2D upload ring and the validation fixes the download suite needed, the new
  assertions in `test_dstorage.cpp`, `tutorials/12_dstorage`, and the documentation/skill
  updates below. The full incremental release `xmake build` passed after the last source
  change.
* **Executed results** (commands and counts in [06_rollout_evidence.md](06_rollout_evidence.md),
  section 8): `test_dstorage_download` 588/365/241 asserts in the normal run (dx/vk/cuda) and
  588/365/240 with `--validation`; the fail-closed child matrix reports dx 19 verified / 0 not
  applicable, vk 18/1 and cuda 18/1 in both modes; `test_dstorage` 305/310/259 normal and
  305/310/250 validated; the tutorial passes on all three backends (sparse executed on DX,
  capability-skipped on vk and cuda); the benchmark `--direction both` run is 28 verified
  cases per backend, HostStaged upload is 20 verified cases on vk/cuda, forced HostStaged
  download is 8 verified cases per backend, and `--download-file-io native` exits 1.
* **Upload equivalence (met)**: the multi-round pre/post recordings exist
  (`baselines/pre06_*_upload_5rounds.csv` and `baselines/post06_*_upload_5rounds.csv`, captured
  by temporarily compiling the pre-change harness from
  `git show HEAD:src/tests/benchmark/benchmark_dstorage.cpp` and restoring the current harness
  in a `finally` block). What they support is *identical workloads and identical verified
  bytes, with timing changes inside the observed run-order and microbenchmark noise* - not
  "all measurement ranges overlap" and not a universal performance guarantee. The original
  `baselines/pre06_*_upload.csv` files remain one-round **smoke baselines** without labels;
  machine/driver/NTFS/route metadata for the multi-round and current runs is recorded in
  [baselines/README.md](baselines/README.md) and in the extended CSV labels.
* **Committed phase-06 cutoff**: this is the final phase-06 working-tree evidence, now
  recorded in commit 9a6d4e24e; later results and phase-07 limitations are in
  07_performance_evidence.md. No native cuFile route and no sanitizer coverage is
  claimed: cuFile stays fail-closed (this SDK has no `cufile.h`), and ASan/TSan,
  compute-sanitizer, the D3D12 debug layer/DRED/device removal, cross-vendor sparse, long
  stress, native cuFile/GDS, nvCOMP decompression and multithreaded destroy+dispatch stress
  were not run. `test_copy cuda` fails in pre-existing BC copy coverage
  (`cuArray3DCreate`, before any DStorage call) and is recorded as a residual, not as a
  phase-06 pass.


## 1. Implementation sequence

Every stage preserves existing upload tests and fail-closed direction behavior. Correctness, final completion, and bounded lifetime land with the data path, not as later cleanup. Benchmark additions precede optimization; detailed workloads and performance gates are in [07_performance_optimization.md](07_performance_optimization.md).

### Stage 0: API skeleton, baselines, and direction contract

- Append stream type/I/O options without disturbing aggregate initialization. Add only `Upload` and `Download`; reject unknown enum values. Add capability/status fields, file access/growth state, host-memory usage, and write UUIDs.
- Add write source/destination/batch types and `DStorageDeviceView` construction/size/layout validation. Add fixed-versus-growing destination distinctions and append receipt types without enabling incomplete backend behavior.
- Update validation supported-custom sets, access/usage tracking, shared file control-block identity, and forwarding. Upload-only backends reject `Download`; upload streams accept exactly the old command set.
- Before editing the harness, run the **current** `test_dstorage` and `benchmark_dstorage` binaries on DX/Vulkan/CUDA and archive CSV plus machine/driver/filesystem/route metadata. Done, but in two steps: the `baselines/pre06_*_upload.csv` files are one-round smoke records without labels, and the noise-controlled recording was made afterwards by temporarily compiling the pre-change harness (`git show HEAD:src/tests/benchmark/benchmark_dstorage.cpp`), capturing `baselines/pre06_*_upload_5rounds.csv`, then restoring the current harness in a `finally` block and capturing the matching `post06_*_upload_5rounds.csv`. Both sets use 5 rounds / 1 warmup / 16 MiB / 16 fragments / 4 small files / 4 strict, and the 20 case names, sources, requests and sizes are identical between the pre and post file of each backend. The recorded conclusion is identical workloads and verified bytes with timing inside run-order/microbenchmark noise - see [baselines/README.md](baselines/README.md) and section 0.
- Then extend `src/tests/benchmark/benchmark_dstorage.cpp` with the download harness, guard-byte verification, CSV fields, and stage counters before changing backend pipeline code.

### Stage 1: portable fixed-size downloads

- CUDA: pinned/raw host downloads and staged file output on a dedicated DStorage readback ring.
- Vulkan: owned/imported/raw host downloads, readback ring, texture readback, and asynchronous host writer.
- DX: download-only queue, owned/raw host downloads, placed-footprint texture readback, and overlapped writer.
- Implement operation tokens, final-destination events, deferred lifetimes, bounded credits, queue accounting, and errors. Verify independent writes pipeline without a global host gate.

### Stage 2: growing and append output

- Implement shared committed/reserved file state, fixed read-view snapshots, positioned growth with `frontier_after` sequences that include zero-filled gaps, and physical growth-quantum handling.
- Add staged metadata workers, append reservation/receipts, contiguous commit, failure poisoning, and flush of size metadata on every backend.
- Add native CUDA growth scheduling after fixed native writes are correct. An intermediate native implementation rejects growing native requests rather than silently staging them.
- Add concurrency/error tests before enabling native growth in `Auto`.

### Stage 3: sparse-tile downloads

- Add the sparse source variant, resource-layout-defined packed tile layout, shape/range arithmetic, and validation.
- DX: native reverse `CopyTiles`, a new per-resource mapped-tile bitmap cross-checked with pending mapping transactions, format-specific texel-tile-shape metadata, edge zeroing, and alignment/dimension-safe tile-box batching.
- Vulkan: shared nonfatal tile-grid planning, resident-only image-to-buffer copies with actual resource strides, `minImageTransferGranularity` and queue-family ownership checks, edge/padding zeroing, and batched submissions.
- CUDA: explicit `Unsupported` capability/error; do not emulate missing sparse resources.

### Stage 4: native CUDA download and registration

- Add optional cuFile loading/negotiation, native stream writes, stable parameter/result pools, texture linearization, and explicit RAII device registration.
- Add native unordered write batches with correct worker readiness and final completion. Add native growing/append writes through the growth scheduler.
- Verify per-file `Auto`/`Native`/`HostStaged` reporting and strict direct-I/O failure behavior.

### Stage 5: CUDA native upload conversion

- Keep `Legacy` mmap/pinning/positional/nvCOMP as the default and rollback route. Add native `cuFileReadAsync` for buffers, texture/mip linear staging, and existing nvCOMP consumers.
- Add eligible native unordered read batches and explicit registration reuse. Native host destinations and sparse commands fail rather than silently taking mmap.
- Replace the new staged positional-read path's synchronous pool-exhaustion fallback with a bounded reader/H2D ring. Retrofit `Legacy` streaming only after A/B sign-off; never weaken the WSL registration guard.
- Compare native versus legacy upload on every supported filesystem/configuration before considering a default `Auto` policy change.

### Stage 6: measured backend optimization

- Land common descriptor/copy coalescing, direction-specific rings, asynchronous OS I/O, small-request thresholds, and event/publication batching in measured increments.
- Tune Vulkan direct/copy engines, host markers, imports and indirect copies; DX command lists/fences/IOCP and `CopyTiles`; CUDA copy batches, cuFile stream/batch crossover, registration and staging pools.
- Optimize growth metadata lookahead and sparse tile batching without serializing unrelated files or changing resource-layout-defined bytes.
- After each increment, rerun correctness plus interleaved A/B benchmarks. Revert any change that only moves the bubble to another stage or regresses legacy upload.

### Stage 7: documentation and sign-off

- Add a runnable `tutorials/12_dstorage/` tutorial and register it in `tutorials/xmake.lua` and `tutorials/CMakeLists.txt` (done; executed on `dx`, `vk` and `cuda`, sparse executed on DX and capability-skipped on vk/cuda). The current root build explicitly moved examples to LuisaComputeGallery and includes tutorials instead; do not recreate the unregistered `examples/extension/dstorage.cpp` path. It covers separate upload/download streams, growing/append output, host destinations, and supported sparse downloads (gated on `supports_sparse_download` **and** `supports_sparse_texture`).
- Update the DStorage section of `.agents/skills/lc_api/SKILL.md` (done), repointing its stale example reference to `src/tests/integration/runtime/test_dstorage.cpp` and the tutorial. Update the `xmake`/`debug`/`test` skill examples where new workflows differ and integration-test header coverage lists (done; test-only env switches are kept out of the backend control table).
- Document support matrix, fixed read views versus growth, append failures, sparse residency, layouts/padding, strict-native errors, upload migration modes, and performance controls (done, including the CUDA forced-`HostStaged` compressed-read rejection and the lazy-ring reporting semantics).
- Land only with correctness evidence and benchmark records for every backend and advertised fast path. **Met in the working tree**: normal and validated device runs, the fail-closed child matrix, the tutorial, the multi-round pre/post upload recordings and the extended-CSV downloads/HostStaged recordings all exist - see section 0 and [06_rollout_evidence.md](06_rollout_evidence.md). What is *not* claimed (sanitizers, debug layer/DRED, cross-vendor sparse, long stress, native cuFile/nvCOMP, multithreaded destroy+dispatch stress) is listed there as residual.

## 2. Common file-change checklist

Public/runtime:

- `include/luisa/backends/ext/registry.h`
- `include/luisa/backends/ext/dstorage_ext_interface.h`
- `include/luisa/backends/ext/dstorage_cmd.h`
- `include/luisa/backends/ext/dstorage_ext.hpp`
- `src/backends/validation/dstorage_ext_impl.{h,cpp}`
- `src/backends/validation/stream.cpp` and related resource/range/sparse tracking
- `src/backends/metal/metal_dstorage.{h,cpp}` and `src/backends/metal4/metal_dstorage.{h,cpp}` only for explicit direction diagnostics if the generic guard is insufficient

Backend files are listed in the corresponding backend plans. Tests/tutorials:

- `src/tests/integration/runtime/test_dstorage.cpp` for API/direction/host/file/growth/sparse/event coverage.
- A new `integration/runtime/test_dstorage_download.cpp` if the existing test becomes unwieldy; register it in **both** `src/tests/xmake.lua` and `src/tests/CMakeLists.txt` with the existing test helpers.
- Host-only tests under an appropriate `src/tests/unit/` subdirectory for layout, tile, range, reservation, and batch planners; use Boost.UT and CTest labels where device-free.
- `src/tests/benchmark/benchmark_dstorage.cpp`, retaining its existing target and upload cases. Its existing XMake/CMake registrations remain; update both comments/usage descriptions.
- New `tutorials/12_dstorage/` sources and registrations in both tutorial build files, plus API documentation.

Do not change ordinary `BufferDownloadCommand`/`TextureDownloadCommand` semantics to implement the extension. Share low-level helpers only when ownership/completion remain distinct.

## 3. XMake build and test workflow

Use the repository's **`xmake` skill** as the build reference and the **`test` skill** for Boost.UT layout/device helpers. The workflow below is what the phase-06 work used. The final gate was a **full incremental** `xmake build` in the existing release configuration, after the last source change; it passed. A separate clean `-c` reconfigure was not repeated at the end, so the configuration itself is the one established earlier in the phase.

### Configure and compile

On the Windows development machine, use the prescribed clean configuration:

```powershell
xmake f -p windows -a x64 -m debug -c
xmake build
```

- `-c` clears cached configuration/detection, so restore required backend/SDK options through `scripts/options.lua` or explicit `--lc_*=` arguments. Keep `lc_enable_tests=true`; otherwise test, benchmark, and tutorial targets disappear.
- A target-only build such as `xmake build test_dstorage` or `xmake build benchmark_dstorage` is useful for compile diagnostics but does **not** satisfy the runtime-test gate. Run the full `xmake build` after it and after any source change.
- Backend targets are `lc-backend-dx`, `lc-backend-vk`, and `lc-backend-cuda`; the validation plugin is `lc-validation-layer`. Test targets depend on the backend hub, but a full build remains the documented gate.
- Regenerate clangd data after configuration when using the C++ syntax checker:

```powershell
xmake project -k compile_commands --lsp=clangd .vscode
python scripts/check_cpp_syntax.py src/backends/cuda/extensions/cuda_dstorage.cpp -v
```

- Register any new test in both build systems even when daily development uses XMake. LuisaCompute's standalone `test_*`/`benchmark_*` binaries use `xmake run`; they are not `add_tests`-based `xmake test` cases.

### Run device tests

After the full build:

```powershell
xmake run test_dstorage dx
xmake run test_dstorage vk
xmake run test_dstorage cuda
```

The phase-06 evidence in [06_rollout_evidence.md](06_rollout_evidence.md) was produced in the
**release** configuration (the same tree whose full `xmake build` passed), not in a debug tree;
debug/releasedbg remain the interactive-diagnosis configurations. The commands and the
per-backend coverage are identical.

If a separate download target is added, run it for all three backend names (`dx`, `vk`, `cuda`, never `vulkan`). Boost.UT name filters are exact positional names after the backend; list names first rather than using `*`:

```powershell
xmake run test_dstorage_download cuda --list-test-names-only
xmake run test_dstorage_download cuda append_commit_order
```

Use `create_device_from_ut(argc, argv, nullptr, enable_validation)` and the standard explicit-main test pattern, with `enable_validation` defaulting to false unless `--validation` is present. Device tests are manually run per backend; building or a backend-less CTest registration is not proof of execution. Host-only planner tests may be CTest-registered under the appropriate unit labels.

### Validation, safe mode, and sanitizers

Run the applicable suite once with LuisaCompute validation and once without it to prove backend checks are independent. Both modes pass on all three backends now: `test_dstorage_download` reports 588/365/241 asserts in the normal run and 588/365/240 validated, `test_dstorage` 305/310/259 normal and 305/310/250 validated, and the child-process matrix reports dx 19/0, vk 18/1, cuda 18/1 in both modes. The earlier validated aborts were **real defects in the validation layer** (stale stream history, stream-handle recycling, and a frame-wide usage rule that diagnosed the legal early DX sparse wrapper destruction), not flaky tests; they are fixed in `src/backends/validation/` - see [06_rollout_evidence.md](06_rollout_evidence.md), section 9.

```powershell
xmake run test_dstorage_download vk --validation
xmake run test_dstorage_download vk
```

The integration test must copy the existing `test_dstorage.cpp` pattern: parse `--validation` and pass `enable_validation` to `create_device_from_ut(argc, argv, nullptr, enable_validation)`. Do **not** rely on `LUISA_ENABLE_VALIDATION` for this helper—the explicit `create_device_from_ut` overload selects the three-argument `Context::create_device`, which does not read that environment variable. The variable remains valid for `benchmark_dstorage`, whose `test::create_device` uses the environment-reading overload. `LUISA_VULKAN_VALIDATION=1` may additionally be set for Vulkan instance layers.

Use `lc_safe_mode` in an additional configuration for invalid-handle diagnostics. For suspected host UAF/races in rings, receipts, or native parameter blocks, use a separate XMake configuration with `--policies=build.sanitizer.address` (and thread sanitizer where supported), then repeat the full build/test gate. Debug mode alone is not ASan. For CUDA device-side ring/registration errors, additionally use `compute-sanitizer --tool memcheck`, `racecheck`, or `synccheck` against the built test executable. For DX, enable the D3D12 debug layer and collect DRED after device removal; use PIX or Nsight Systems to corroborate queue/overlap traces rather than inferring overlap from wall time alone. **None of these runs exists for phase 06**: no ASan/TSan, `compute-sanitizer`, debug-layer/DRED or PIX/Nsight evidence is claimed anywhere in this directory.

### Performance configuration

Use optimized binaries for measurements; use `releasedbg` when symbols are needed. Give each configuration its own XMake build tree and binary root because `-o/--builddir` is independent of `lc_bin_dir` and `xmake run` reloads configuration:

```powershell
xmake f -p windows -a x64 -m releasedbg -c -o build/dstorage-releasedbg --lc_bin_dir=bin/dstorage-releasedbg
xmake build
xmake run benchmark_dstorage cuda --direction both --rounds 10 --csv dstorage_releasedbg.csv
```

Use analogous `build/dstorage-debug`/`bin/dstorage-debug` and `build/dstorage-release`/`bin/dstorage-release` roots instead of repeatedly overwriting one configuration. Record a release run for final numbers and rebuild fully after any change. Never benchmark debug kernels, validation, sanitizers, or temporary `add_debug_checks` instrumentation.

## 4. Debugging workflow

Use the repository's **`debug` skill** for stack traces, host/device logging, buffer inspection, environment diagnostics, and helper scripts.

### Crash or native API error

1. Capture the complete console log and read the innermost frame, then the first LuisaCompute/backend call site. Windows release traces may lack frames; reproduce in debug or `releasedbg`.
2. For a second-chance Windows crash, use:

```powershell
python scripts/debugger.py bin\debug\test_dstorage_download.exe -- cuda
```

3. Record one hypothesis, the smallest verification, fix strategy, and rollback marker before editing. For cuFile failures log direction, selected route, native result, file/device offsets, size, fixed/alignment flags, registration/coherence state, and actual byte count.
4. Use the test's `--validation` flag (or `LUISA_ENABLE_VALIDATION=1` for binaries using the environment-reading `test::create_device`) for API/resource misuse. Use `LUISA_DISABLE_COMMAND_REORDER=1` as an A/B when event/submission ordering is suspect. Do not repeat a failed hypothesis without new evidence.

### Hang or stalled pipeline

- High CPU suggests corrupted lifetime/spin state; zero CPU suggests a fence, credit, or mutex wait. Inspect slot GPU/host retirement, growth sequence, publication watermark, event records, and native batch status separately.
- Add rate-limited `LUISA_VERBOSE` logs at reserve → metadata ready → GPU ready → host I/O complete → growth commit → event publish. Include operation/file/slot identifiers and never log per-row texture work in performance runs.
- Check for a submitter waiting on a slot while holding a lock needed by its consumer, a later independent copy incorrectly waiting on the host-publication fence, or a worker waiting for CUDA/OS readiness on the wrong context.
- Isolate one exact Boost.UT case and A/B against the pre-change path. If memory grows continuously, use `scripts/mem_monitor.py --kill-gb 6 -- <exe> <backend>` and inspect ring/backlog plateau behavior; host private memory does not reveal GPU-allocator growth.

### Wrong bytes or sparse/layout errors

- Use deterministic source patterns and sentinel-filled destinations, then compare whole files/host ranges including gaps and zero padding. Log the first mismatch with operation, tile/mip, file offset, and stage.
- Inspect a small result through a normal runtime `Buffer` readback to distinguish producer-kernel errors from DStorage readback errors. Use targeted `device_log` in the producer and synchronize before assuming logs arrived.
- If producer OOB/NaN is suspected, temporarily use `add_debug_checks` with debug info as described by the debug skill. Remove every instrumentation call before performance measurement and rerun the normal kernel.
- For Vulkan run validation layers; for DX inspect tiling/footprint/state transitions; for CUDA distinguish `CUarray` linearization from cuFile byte-count errors. Compare resource-layout-defined sparse tile indices and native tile shapes, not only total byte counts.

## 5. Command and validation tests

### Construction and layout

- Buffer views: whole/subview, zero length, huge sizes, short fixed destination rejection, larger tail preservation, and offset+size overflow.
- Texture 2D/3D regions, nonzero mips, `Tight`/256-byte/`Custom`, illegal pitches, BC/ASTC block rows, and mip-chain totals.
- Sparse 2D/3D boxes: full/partial/edge tiles, nonzero tile offsets and mips, invalid grids, tile-shape/stride mismatch, x-fastest packed order, and overflow.
- Write batches: reserve/reuse/clear, tags, ordered overlaps, unordered disjoint ranges, unordered overlap rejection, mixed fixed/grow/append/host destinations, and empty batches.
- Verify write UUID strings, validation registration, and unknown stream enum rejection.

### Direction and access negative tests

Use child processes for fatal `LUISA_ERROR` / frontend-assert paths. Which of them are
actually asserted (and which are deliberately left out) matters more than the list itself:

- read command on `Download`, write command on `Upload`, behind validation and without it
  - **implemented** (`read-on-download`, `write-on-upload`; the child installs no error
  callback, so what it observes is the fail-loud contract - on DX the same misuse is
  *recoverable* with a `DStorageErrorCallback`);
- forced `Native` download/upload and forced hardware-direct mode where the backend cannot
  honour it - **implemented** (`download-native-io`, `download-hardware-direct`,
  `upload-native-io`, `upload-hardware-direct`; skipped, not failed, when the capability is
  advertised);
- write through const-pinned memory and upload from Download-only memory - **implemented**
  (frontend asserts);
- a fixed view past the committed size, growth of a pinned range, and reading an append
  receipt before its valid state - **implemented** (`write-fixed-view-too-large`,
  `grow-pinned-range`, `append-receipt-offset-early`, `append-receipt-committed-early`);
  these are frontend `LUISA_ASSERT`s, which are *not* compiled out in release builds, so the
  expectation is portable;
- **deliberately not asserted**: read from a `WriteOnly` handle (no access check exists on
  the read side), and grow/append after a growth failure (that state can only be reached
  through a real I/O failure, i.e. it is not portable and must not be turned into an
  expected abort);
- misaligned strict requests, unsupported sparse shape/residency/compression, and CUDA
  sparse commands - to be covered by the backend-specific rows (not by the portable matrix).
- The whole portable matrix is capability-parametric: a case is skipped and logged when the
  backend cannot build its fixture, so a backend that gains a route moves the corresponding
  case from "must be rejected" to "not applicable" instead of failing.

### Resource tracking

- Buffer/texture/sparse sources become `Usage::READ`; file/pinned destinations become `Usage::WRITE` with fixed or resolved ranges.
- Existing upload-only validation is unchanged. Download ordered overlaps work; unordered resolved overlaps fail even with distinct views.
- Validation performs pre-reservation checks; the backend mandatorily rechecks resolved ranges/access/unordered disjointness after reservation and before I/O. Read views created before growth remain fixed; views created after the completion event use new committed bounds.
- `writeA << event.signal(1) << writeB << event.signal(2)` publishes values in order even if B finishes first.
- Closing frontend resources/receipts after dispatch remains safe through shared/deferred lifetime.

## 6. Backend-independent integration coverage

Run applicable tests on `dx`, `vk`, and `cuda`, with and without validation. Both modes are recorded in [06_rollout_evidence.md](06_rollout_evidence.md) section 8; the coverage below is what those runs execute.

### Device to host

1. Produce a buffer on a compute stream, signal an event, make DStorage wait, download to owned Download memory, and compare every byte.
2. Repeat into mutable pin and raw pageable memory; verify const rejection and that raw completion includes memcpy.
3. Cover subviews, destination offsets, zero bytes, requests larger than a slot, sustained multi-slot streams, and many small requests.
4. Use Bidirectional memory for host → device → host and compare with the original pattern.
5. Destroy frontend host/file handles after dispatch; caller-owned raw bytes obey their explicit lifetime.
6. Wait only the ordered event, without stream `synchronize()`, before reading host memory.

### Positioned, growing, and append files

1. Start from empty and pre-sized files; write at zero/middle/beyond EOF and compare complete contents, including zero gaps and preserved prefix/suffix.
2. Verify `size_bytes()` exposes committed rather than reserved size, old read views remain fixed, and new post-event views see growth.
3. Submit same-stream and cross-stream appends; validate atomic nonoverlap, receipt offsets/states, descriptor-order reservations, and contiguous commit under injected completion reordering. Explicitly test append → positioned grow beyond EOF and reverse-positioned grows: zero fill may cover only `[old_reserved, frontier_after) - data_range`, earlier bytes remain intact, ordered data/fill hazards serialize, and unordered data/fill overlap rejects before zeroing.
4. Compare pre-sized, positioned-grow, append, growth-quantum, unordered batch, and requests larger than the ring.
5. Inject metadata delay/failure, short writes, permission errors, cancellation before/after reservation, and flush errors. Confirm no later EOF/receipt/event falsely commits and subsequent growth fails closed.
6. Close wrappers after dispatch, wait final completion, reopen read-only/`ReadWrite`, upload through a separate stream after an event, and compare device bytes.

### Texture, mip, and sparse content

- Compare complete external bytes including zero texture padding through recycled slots and every layout.
- Round-trip compressed textures without decoding; cover mip chains with distinct content/extents.
- For DX/Vulkan sparse resources, map and fill tiles, order binding/producer events (including queue-family ownership on Vulkan), download to host/file, and compare resource-layout-defined tiles including edge zeroes and the actual stride. Preserve and validate `DStorageSparseTileLayout`; cover Vulkan strides above 64 KiB rather than assuming DX's value.
- Unmap or begin a conflicting residency change and verify rejection/ordering rather than arbitrary data. Test multiple tile boxes in one batch, boxes larger than one slot, DX pending map/unmap transactions and dimension/alignment splits, and Vulkan queue transfer granularity.
- Run download→upload round trips only where the existing sparse-upload 64 KiB/layout contract matches; test other supported output against an independent resource-layout oracle and do not claim cross-backend portability.
- Confirm CUDA reports sparse unsupported and no output/event claims success.

### Separate-stream ordering

- Compute produces → event → download stream → event → compute or upload stream consumes; no hidden synchronize is required.
- Read back a newly grown file through a separate upload stream only after the final download event. Verify the event represents committed size and file bytes.
- Delay one file/raw write and record that unrelated later D2H/I/O continues while actual overlapping destinations remain ordered.

## 7. Backend-specific feature tests

### CUDA

- cuFile absent/open failure/stream unsupported/compatibility/direct mode for both upload and download; forced Legacy/staged/native A/B and truthful per-file routes.
- Exact SDK-header read/write function types, stable offset/size/result block lifetime (including ignored fixed hints), `FIXED_FILE_SIZE` request-size semantics during growth, and byte-count errors under thousands of operations.
- Native buffer/texture/mip upload, compressed staging into unchanged nvCOMP, raw-host native rejection, explicit registration reuse, and legacy mmap/WSL safeguards.
- Native writes, texture linearization, native unordered read/write batches, stream/batch limits, cancellation, and selective `cuStreamWaitValue64` dependencies.
- Native/staged growth scheduler, append reservations, source readiness, device-mapped `cuStreamWaitValue64` support/fallback, and no unrelated-stream blocking.
- Separately opened legacy mmap plus native direct writer on the same OS identity: strict/direct rejection or coherent buffered `Auto`, mapping creation refusal/downgrade during direct writes, and close/reopen size visibility.
- Public events retain existing ICD requirements; internal native batch dependencies work without one.

### Vulkan

- Direct/internal COPY engine, host marker on/off, host import enabled/disabled/refused, and no download state allocated on upload streams.
- Host-image-copy modes, worker producer waits, texel-unit pitches, coherent/non-coherent invalidation.
- Sparse native tile shapes, 2D/3D/edge/mip cases, residency registry/binding order, resource-layout-defined packing, and validation-layer-clean submissions.
- Slow file/metadata writes proving two-phase retirement and continued independent D2H.
- Overlapped/`io_uring` and worker fallback, vectored writes, alignment, growth preallocation, and optional indirect copy batching.

### DX

- Download-only operation without DirectStorage DLLs; upload native behavior and process-global settings unchanged.
- Owned readback versus external/raw staging, placed footprints, source-state restoration, command-list retirement.
- Reverse `CopyTiles`, `NO_HAZARD` eligibility, edge zeroes, residency failures, and large tile batching.
- Delayed metadata/overlapped writes proving host `ID3D12Fence::Signal`, growth commit, and `Complete()` occur only at final completion without overtaking.
- No-buffering alignment, short writes, flush, handle teardown, and separate upload/download event bridge.

## 8. Final review gates

1. **Compatibility:** default options and every old read call site behave identically; only two stream types exist; old read views/clamping are unchanged.
2. **Direction/access safety:** wrong-direction and unknown commands fail with and without validation (the child-process matrix proves the unvalidated and the validated diagnostic separately, and the whole-suite `--validation` run now passes, see section 3); unsupported native/sparse routes fail honestly.
3. **Growth correctness:** offsets/receipts, zero gaps, immutable old views, contiguous commit, and failure poisoning hold under reorder/error injection.
4. **Sparse correctness:** resource-layout-defined bytes, edge zeroes, residency/order, and native tile shapes pass on DX/Vulkan; CUDA fails closed.
5. **Completion/memory safety:** no event/callback/receipt/slot reuse before final work; no borrowed pointer, parameter block, registration, mapping, or file handle outlives its contract.
6. **Pipeline behavior:** delayed unrelated host I/O does not stall GPU readback; queues/rings remain bounded and deadlock-free.
7. **CUDA migration safety:** legacy mmap/nvCOMP/WSL behavior remains available and non-regressed; cuFile is optional and native download does not alter upload route lifetime.
8. **Truthful performance:** active-path/capability queries match actual routes; benchmark evidence satisfies [07_performance_optimization.md](07_performance_optimization.md).
9. **Workflow evidence:** full XMake build completed before tests; exact backend runs and validation results are recorded. Compilation alone, a skipped device test, or an unverified benchmark is not a pass.
10. **Documentation:** examples, growth/sparse/native limitations, debugging guidance, test registration in both build systems, and benchmark metadata are complete.
