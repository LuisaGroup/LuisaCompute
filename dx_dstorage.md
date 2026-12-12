# DX software DirectStorage migration plan

**Status:** plan only. No implementation or build/test execution is included in this document.

## 1. Objective and scope

Replace the DX backend's Microsoft DirectStorage upload path with a backend-owned software implementation modeled on `src\backends\vk\dstorage.cpp` / `.h`, while preserving the existing LuisaCompute direct-storage API and the already-software DX download path.

The completed change must satisfy all of the following:

- No Microsoft DirectStorage SDK header, COM interface, factory, queue, codec, or error constant is used by the DX backend.
- Neither `dstorage.dll` nor `dstoragecore.dll` is loaded, copied, installed, packaged, or required at runtime.
- The default native-XIR XMake configuration and every CMake DX build perform **no `dx_sdk` download**. In those configurations DXC is already unnecessary, so DirectStorage is the only remaining reason for that archive.
- File and memory uploads, CPU GDeflate compression/decompression, downloads, stream events, callbacks, cancellation, error reporting, and source lifetime rules remain correct.
- Build and test registration remains symmetric between CMake and XMake.

### Non-goals

- Do not remove the public LuisaCompute `DStorage*` API or rename the generic direct-storage feature merely because Microsoft DirectStorage is no longer its DX implementation.
- Do not rewrite `DxDownloadEngine` or `DxFileIoService`; they are already D3D12 readback plus Win32/IOCP software engines and should be retained.
- Do not change CUDA, Metal, or Metal4 direct-storage routes. Vulkan is the reference and a regression control, not a porting source for Vulkan API calls.
- Do not reintroduce DXC/HLSL into the native-XIR DX profile.
- Do not delete the shared `src\backends\common\dstorage_gdeflate_cpu.*`; it becomes a DX dependency as well as a Vulkan dependency.

### SDK policy decision

The current tree has two different XMake profiles. Native XIR has no DXC consumer, but the opt-in non-XIR DX profile still links `lc-hlsl-codegen` and therefore still needs DXC. Preserve that legacy DXC route rather than silently breaking it as a side effect of this DirectStorage task.

Accordingly:

| Configuration | Required SDK behavior after the change |
| --- | --- |
| CMake DX | No `dx_sdk` lookup or download; no support DLL copying/install rules. |
| XMake `lc_enable_xir=true` | No `dx_sdk` entry in `lc_backend_sdk`; an empty SDK list must cause no network access. |
| XMake legacy `lc_enable_xir=false` with DX HLSL | A DXC-only `dx_sdk` may remain an explicit legacy dependency; it must never carry or deploy DirectStorage DLLs. |
| Vulkan legacy Linux DXC compatibility | Existing `vk_sdk` policy is independent and unchanged. |

If the project later removes the legacy non-XIR DX compiler route, the remaining `dx_sdk` metadata and packaging helpers can be deleted in that separate change. They must not be deleted here while a supported configuration still consumes them.

## 2. Current-state findings that drive the plan

| File | Current responsibility | Migration consequence |
| --- | --- | --- |
| `src\backends\dx\dstorage\dstorage.h`, `dstorageerr.h` | Vendored Microsoft SDK declarations and error constants. | Delete after the last consumer is removed. |
| `src\backends\dx\DXRuntime\DStorageCommandQueue.h`, `.cpp` | Microsoft `IDStorageQueue2/3` upload queues and requests; also `DStorageFileImpl`, growth bookkeeping, texture splitting, callbacks, and the download-stream facade. | Remove only the Microsoft upload machinery. Retain/refactor the shared file, growth, callback, and download code; do not delete the whole implementation indiscriminately. |
| `src\backends\dx\DXApi\ext.h`, `.cpp` | Lazy DLL loading, factory/configuration, native read-only file opening, COM GDeflate codec pool, pinned/owned memory, stream/file forwarding, and capabilities. | Remove modules/factory/COM codecs; make all file opening and compression software-only; report the real host-staged route. |
| `src\backends\dx\DXApi\dx_accel_archive_ext.cpp` | A second, private DirectStorage loader/queue/fence and file-to-VRAM archive fast path. | Remove this independent dependency as well; use the existing base-class software file import. |
| `src\backends\dx\DXRuntime\DxDownloadEngine.*` | D3D12 COPY-queue readback ring, deferred host publication, sparse downloads, and event publication. | Keep unchanged except for necessary facade/include adjustments and stale comments. |
| `src\backends\dx\DXRuntime\DxFileIoService.*` | Shared IOCP workers and ordered asynchronous file writes/metadata. | Keep; it is not Microsoft DirectStorage. |
| `src\backends\common\dstorage_gdeflate_cpu.*` | Shared Microsoft-wire-compatible CPU GDeflate encoder/decoder. | Reuse for DX uploads and both DX compression entry points. |
| `src\backends\dx\CMakeLists.txt` | Locates or fetches `dx_sdk_20261119`, validates two DirectStorage DLLs, and copies/installs them. | Delete the entire SDK/download/deployment block. |
| `src\backends\xmake.lua`, `scripts\find_sdk.lua` | XMake SDK aggregation and package metadata. | Remove the native-XIR DX package request and DirectStorage allowlist; retain only explicitly legacy DXC behavior. |
| `scripts\assemble_py_project.py` | Requires an `SDKs` directory and unconditionally copies four SDK DLLs, including both DirectStorage DLLs. | Make normal assembly SDK-free; do not leave a hidden packaging failure after backend cleanup. |
| `src\tests\integration\runtime\test_dstorage.cpp` | Assumes native queue capacity, BypassIO, GPU decompression, missing-DLL upload failure, and rejection of forced upload `HostStaged`. | Update expectations and extend the same strong functional matrix to the software path. |
| `src\tests\integration\runtime\test_dstorage_download.cpp` | Already proves download-only operation without loaded DirectStorage modules, but treats upload as runtime-dependent. | Generalize the no-DLL proof to both directions and remove obsolete conditional skips. |

Two important conclusions follow:

1. This is an **upload replacement plus dependency cleanup**, not a wholesale rewrite of DX direct storage.
2. Deleting only `DStorageCommandQueue` and the CMake copy rules would be insufficient: compression and acceleration-archive import would still contain live Microsoft DirectStorage references.

## 3. Target design

### 3.1 Ownership and direction split

Keep `DStorageCommandQueue` as the backend handle/facade so `LCDevice`, `LCEvent`, validation, and public handles do not need an ABI-changing redesign:

```text
LCDevice / DxDStorageState
        |
        v
DStorageCommandQueue (CmdQueueTag::DStorage)
        |
        +-- Upload   -> new DxUploadEngine
        |               positional/mapped file or pinned host source
        |               optional CPU GDeflate decode
        |               bounded UPLOAD-ring / host-only destination
        |               D3D12 COPY submission + fence retirement
        |
        +-- Download -> existing DxDownloadEngine
                        D3D12 READBACK ring
                        IOCP file writer / ordered host publication
```

Add `src\backends\dx\DXRuntime\DxUploadEngine.h` and `.cpp`, using the same pimpl/facade style as `DxDownloadEngine`. Keep implementation details out of `DStorageCommandQueue.h`.

Do not move working download/file code merely for cosmetic symmetry with Vulkan. A small extraction is acceptable only where it breaks an include cycle or allows the upload engine to reuse file/ring primitives without duplicating them.

### 3.2 DX primitives to reuse

Build the uploader from existing DX facilities rather than creating a second resource-state system:

- `Resource\UploadBuffer` for CPU-visible UPLOAD ring slots.
- `DXRuntime\CommandQueue`, `CommandAllocator`, and `CommandBufferBuilder` for copy-list allocation, submission, callback retirement, and frame tokens.
- `EnhancedBarrierTracker` with the same `CopyDest`/`CopySource` and restore-state rules used by `LCCmdBuffer`.
- `Resource\SparseTexture` mapping tokens/residency protection for the sparse upload path.
- `DStorageFileImpl::read_at`, intrusive file/host-allocation references, and the existing IOCP service for writable/read-write handles.
- `dstorage_gdeflate_cpu` and the checked layout helpers in `luisa\runtime\rhi\dstorage_command.h`.

If the existing `LCCmdBuffer` upload encoding cannot be reused cleanly, factor the common buffer/texture copy-and-barrier sequence into a small shared helper. Do not approximate destination states with a standalone `ResourceBarrier` that leaves `TextureBase::initState` or enhanced-barrier tracking inconsistent with ordinary streams.

### 3.3 Upload pipeline

1. **Validate and flatten commands.** Normalize single reads and read-batch descriptors into one internal descriptor view. Reject write commands on upload streams and reads on download streams independently of the frontend/validation layer.
2. **Resolve the source.** A file resolves to `DStorageFileImpl` plus a checked offset; a memory source resolves to the registered pointer/range and usage. Preserve source and backend-owned allocation references until GPU retirement.
3. **Decode if requested.** Read the complete compressed source, inspect and decode GDeflate on the CPU, validate the decoded byte count against the destination/layout, then continue through the same uncompressed lowering. Flush any staged use of reusable decode scratch before overwriting it with the next payload.
4. **Lower by destination.** Raw host destinations use checked host read/decode plus `memcpy`; buffers use the staging ring and `CopyBufferRegion`; textures/mip chains use placed-footprint upload copies; sparse tiles use `CopyTiles`.
5. **Pipeline slots.** Fill one bounded UPLOAD slot while earlier slots execute. Coalesce adjacent copies only when ordering permits. Acquire a slot only after the fence covering its previous GPU reads has retired.
6. **Publish completion.** A frame completes only after all of its copy submissions, texture/sparse work, source retirement, event/callback work, and error publication have reached their specified order.

Use checked addition/multiplication for file offsets, destination offsets, row/slice pitches, mip chains, ring geometry, and tile counts. A hostile size must fail closed, never wrap into a small allocation or an unbounded ring.

### 3.4 Ring and submission invariants

Port the Vulkan **design**, not its tuning constants blindly:

- Resolve the configured staging budget into a bounded slot size/count using DX-specific measurements and checked arithmetic. The 1 MiB test configuration must still force multi-slot/multi-copy behavior.
- At least two slots are required for overlap unless an explicitly supported degenerate geometry is deliberately handled. Invalid or contradictory explicit geometry is rejected, not silently rounded into a different request.
- One D3D12 upload COPY queue replaces the two native file/memory DirectStorage queues. `AnySource` therefore needs no file/memory cross-queue bridge, but descriptor order and WAW/RAW ordering must still be preserved on the single queue.
- Reorder or coalesce unordered batches only under `UnorderedDestinations`. Ordered overlapping destination ranges either retain recording order with the required transfer barriers or are split into ordered submissions.
- Retain files, owned host allocations, repacked data, and other GPU-read sources until the exact submission fence retires. Caller-pinned bytes retain their existing caller-lifetime contract.
- Reap completed references eagerly on status/synchronize paths, and drain everything before stream/device teardown releases slots, command allocators, fences, or native resources.
- Do not execute user callbacks or error handlers while holding the stream, slot, event, or error mutex. Preserve re-entrant safety and wakeups under the checked-then-wait protocol.

### 3.5 Destination-specific lowering

#### Buffers

- Split uncompressed requests across ring slots, merge only contiguous source/destination runs, and emit the correct absolute destination offset for every chunk.
- Preserve bytes outside each destination view; existing sentinel/guard tests must pass.
- Maintain destination `CopyDest` barriers and post-copy restore state exactly as normal DX buffer uploads do.

#### Raw host memory

- No GPU submission is needed. Satisfy pending event waits on the host before overwriting memory.
- For compressed input, validate/decode the full payload before publication; on failure do not expose a partial successful completion.

#### Textures and mip chains

- Support `RowPitchAligned256`, `Tight`, and `Custom` source layouts. Use the existing effective row/slice-pitch helpers and block-row counts for BC/ASTC.
- Avoid repacking when the source already matches the D3D12 placed footprint; otherwise repack into reusable scratch/a staging allocation with zeroed padding.
- Split large regions by whole block rows and slices while respecting `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` and placement alignment.
- Lower multi-subresource requests as an ordered sequence of per-level uploads with the correct packed source offset, mip dimensions, subresource index, and destination region.
- Keep `preferred_texture_row_pitch = 256`: all layouts are accepted, but an already-D3D12-aligned source avoids CPU repacking.

#### Sparse tiles

Preserve the current DX sparse-upload capability rather than silently flipping it off. Stage tightly packed 64 KiB tiles and issue `D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE` copies with:

- checked tile-grid bounds and source size;
- ordering behind every live `UpdateTileMappings` token;
- a residency proof that prevents unmap/remap from racing the in-flight write;
- correct copy-destination state and source/slot lifetime through fence retirement.

Generalize the existing download proof naming/state only if necessary so it covers both transfer directions. If any resource layout cannot be represented safely, reject that request and do not claim success. Do not merge with `supports_sparse_texture=true` until an actual upload test verifies the route.

### 3.6 Events, callbacks, errors, cancellation, and status

- Upload events remain **GPU publications**: apply pending fence waits on the upload COPY queue, signal the public event fence and completion mirror on the same ordered queue path, then retain/publish `LCEvent` through the existing facade.
- `SignalAfterWait` must preserve the predecessor/mirror protocol. An idle signal must still honor recorded waits; a signal must never be placed only on a queue that did not carry the work.
- Download events keep their existing host-publication/mirror behavior in `DxDownloadEngine`.
- `Complete(frame)` waits the frame's real GPU work and ordered callback/event publication, reclaims references, and handles the D3D12 device-removal sentinel as failure rather than completion.
- Replace `DSTORAGE_ERROR_RECORD`/HRESULT classification with Win32/D3D12 error classification. Preserve cancellation tags and aggregate repeated failures in `DStorageErrorRecord`.
- With an error handler, recoverable read/decode failures are reported and the bad request is skipped; without one, retain fail-loud `LUISA_ERROR_WITH_LOCATION` behavior. Never publish a successful event/callback for a failed request.
- Implement cancellation as checked filters over pending descriptors/chunks, with documented best-effort behavior for work already submitted to the GPU. Clear filters at the same synchronization boundary as Vulkan and always release backlog accounting.
- Track real pending requests/bytes. With no native request queue, report `max_queue_capacity = 0` and the host-staged `available_slots = 0xffffffffu` convention; ring backpressure remains an internal bounded-resource mechanism.

## 4. File, configuration, capability, and compression changes

### 4.1 `DStorageFileImpl` and `DxDStorageState`

In `DStorageCommandQueue.*` and `DXApi\ext.*`:

- Remove `ComPtr<IDStorageFile>`, `ensure_dstorage_file()`, `dstorage_file_attempted`, the DirectStorage-only constructor, and lazy factory access.
- Open every file through UTF-8-to-UTF-16 conversion plus `CreateFileW`, and query size with `GetFileSizeEx`. Preserve non-ASCII path behavior and rejection of empty legacy read-only files.
- Read-only files may use a bounded read-only mapping when `allow_full_mmap` permits it; large/streaming/`bypass_os_cache` requests use positional reads. Mapping failure falls back to positional reads rather than failing an otherwise valid file.
- Writable/read-write files remain positional and are never whole-file mapped. Preserve their overlapped-handle/IOCP ownership rule, ordered jobs, growth reservations, gap zero-fill, contiguous commit watermark, append receipts, flush behavior, and reference-counted close.
- A read-write upload uses `read_at` directly; it no longer lazily opens an `IDStorageFile`.
- Define the informational `native_handle` consistently now that `IDStorageFile*` cannot be returned. Prefer the owned Win32 `HANDLE` and update the public DX handle documentation accordingly.
- Remove `_runtime_dir`, `_dstorage_module`, `_dstorage_core_module`, `_factory`, module/factory initialization, DirectStorage global staging application, and all associated warnings from `DxDStorageState` and `LCDevice::dstorage_state()` construction.

### 4.2 Configuration semantics

Match Vulkan's host-staged model rather than emulating DirectStorage's process-global restrictions:

- `configure_dstorage()` records staging and worker settings for subsequently created software engines; it does not load a module or create a factory.
- Repeated configuration is not rejected merely because a software stream/file already exists. Existing streams keep their resolved geometry; reports describe the values they actually use.
- Device-wide lazily created worker pools keep their real worker count. A later request that cannot resize an existing pool must be reported honestly instead of claiming a new effective count.
- `supports_hdd` is a sequential/buffered-I/O hint, not BypassIO proof.
- `disable_gpu_decompression` is a verbose no-op because all decompression is already on the CPU.

### 4.3 Capability and route reports

Set conservative, testable DX values:

- `supported_compressions`: `None | GDeflate`.
- `effective_staging_buffer_size`: resolved configured upload budget.
- `max_compressed_request_bytes`: the shared codec/container bound, as on Vulkan, or zero only if the implementation truly has no format bound.
- `max_queue_capacity = 0`; `hardware_direct_io = false`; `gpu_decompression = false`.
- `supports_native_file_upload = false`; `supports_native_file_download = false`.
- `upload_hardware_direct_io = false`; `download_hardware_direct_io = false`.
- `supports_upload_host_staged_io = true`; forced `HostStaged` is valid, while forced `Native` and `require_hardware_direct_io` remain fail-closed.
- `supports_upload = true`; preserve `supports_download = true` and all truthful download flags from the existing engine.
- `supports_sparse_texture = true` only after the sparse upload implementation/test is complete; `supports_multi_subresource = true` and `supports_host_allocation = true` remain backed by real routes.
- Upload `DStorageStreamInfo`: `type=Upload`, both native-registration flags false, actual allocated staging bytes, no download-ring geometry, and no fabricated counters/timestamps. Report fence evidence only if the implementation actually observes it; GPU timestamp valid bits stay zero.
- `DStorageFileInfo::selected_upload_mode = HostStaged`; `hardware_direct_upload = false`. Preserve committed/reserved sizes, growth state, preallocation proof, and byte-granular alignments.

Update stale DX-specific comments in `include\luisa\runtime\rhi\dstorage.h` and `dstorage_command.h`: no process-global DirectStorage staging queue, no `DSTORAGE_MAX_QUEUE_CAPACITY`, no `DSTORAGE_REQUEST::CancellationTag`, and no claim that DX lacks a host-staged upload path. These are documentation-only edits; do not change public enum values or struct layout.

### 4.4 CPU GDeflate for both encode and decode

In `DXApi\ext.h` / `.cpp`:

- Keep the plain-copy compressor.
- Replace `DxDStorageCompressor`'s `IDStorageCompressionCodec` with a small stateless wrapper around `gdeflate_compress_bound` / `gdeflate_compress`.
- Implement `DxDStorageState::compress()` and `create_compressor()` using the shared CPU codec, mirroring Vulkan's direct-to-caller-buffer behavior and zero-allocation repeated compression contract.
- Delete `create_codec`, `_codec_pool`, quality conversion to `DSTORAGE_COMPRESSION`, module checks, and codec-pool teardown.
- Add `dstorage_gdeflate_cpu.cpp` / `.h` to the DX target in both build systems, exactly as Vulkan already does.

## 5. Remove the independent archive-import dependency

In `src\backends\dx\DXApi\dx_accel_archive_ext.cpp`:

- Delete `<dstorage\dstorage.h>`, `kDxDStorageChunkBytes`, `dstorage_*_module`, `ds_factory`, `ds_queue`, `ds_fence`, `ds_attempted` / `ds_available`, `ensure_dstorage()`, and related destructor cleanup.
- Remove the private `IDStorageFile` request loop and `imported_dstorage_*` result path.
- Route `import_mesh_archive_file()` through `AccelArchiveExt::import_mesh_archive_file()` for both verified and unverified imports. This retains the existing software file reader, pinned staging, checksum validation, corrupt-payload rejection, and on-stream DX import implementation without inventing a second uploader.
- Keep the native XIR-to-DXIL checksum kernel and the DX-specific memory/pool import paths; they are unrelated to Microsoft DirectStorage.
- Update `test_accel_archive.cpp` and `bench_accel_archive.cpp` comments/route labels from “DirectStorage” to the actual software file route. Do not weaken verified/unverified trace parity or corrupt-payload checks.

## 6. Build, download, installation, and packaging cleanup

### 6.1 CMake

`src\backends\dx\CMakeLists.txt`:

1. Remove `downloaded_sdks.cmake` inclusion, `sdks.cmake` inclusion, `LUISA_COMPUTE_DSTORAGE_DIR`, local SDK probing, `FetchContent_Declare(luisa_compute_dstorage_runtime)`, and required-DLL validation.
2. Remove `_dstorage_runtime_files`, the `luisa-compute-backend-dx-copy-support` target, and both DirectStorage `install(FILES ...)` entries.
3. Add `..\common\dstorage_gdeflate_cpu.cpp` to the DX backend source list. Keep the existing native DXIL, D3D12/DXGI/DirectML, fallback-RTX, interop, and compile-definition settings intact.
4. Ensure no `SUPPORT_DIR` or replacement aggregate SDK-copy rule is introduced.

After all CMake consumers are gone, delete the now-dead `scripts\download_sdks.cmake` and `scripts\sdks.cmake`, and remove their update/write steps from SDK maintenance scripts. Do not leave a standalone downloader whose only component is the obsolete DX runtime archive.

### 6.2 XMake

- `src\backends\dx\xmake.lua`: add the common CPU codec source/header to `lc-backend-dx`; keep `LUISA_DX_SDK` because it currently gates public D3D12 types in `dx_config_ext.h` / `dx_custom_cmd.h`, not because a downloadable SDK is required. Renaming that macro is separate cleanup.
- `src\backends\xmake.lua`: move the Windows `dx_sdk` insertion behind the legacy non-XIR condition and delete `file_allowlists.dx_sdk = {'dstorage.dll', 'dstoragecore.dll'}`. In native XIR, no Windows entry is appended to `libnames` and `lc_install_sdk` is not invoked for DX.
- `scripts\find_sdk.lua`: retain generic SDK machinery and the legacy DXC/Vulkan entries that still have consumers; remove all DirectStorage-specific comments/allowlist behavior. A missing SDK directory must not be created by a native-XIR DX-only build.

### 6.3 SDK maintenance and Python assembly

- `scripts\pack_dxsdk.py`: stop carrying `dstorage.dll` / `dstoragecore.dll` from an old archive. Any retained legacy Windows archive contains only `dxcompiler.dll` and `dxil.dll`; remove obsolete CMake metadata updates and release notes that advertise DirectStorage.
- `scripts\update_sha256.py`: either retarget it to the retained legacy `find_sdk.lua` metadata only or delete it if no supported workflow uses it. It must not recreate `sdks.cmake` or require DirectStorage files.
- `scripts\assemble_py_project.py`: remove `dstorage.dll` / `dstoragecore.dll` from `SDK_DLLS`; normal assembly must not require `SDKs` or call `newest_dx_sdk()`. If legacy DXC assembly remains necessary, expose it as an explicit opt-in DXC-only SDK argument rather than an unconditional runtime dependency.
- `scripts\verify_xir_no_hlsl_no_dxc.py`: extend the native-profile audit to reject `LUISA_COMPUTE_DSTORAGE_DIR`, `luisa_compute_dstorage_runtime`, DirectStorage build/copy tokens, `dstorage.dll`, `dstoragecore.dll`, and corresponding binary loads/imports. Keep the existing DXC checks.
- Do not commit or rely on local `SDKs\dx_sdk_*`, `bin`, or old build-tree DLLs. Use a clean output/install tree for acceptance so stale artifacts cannot make the result look correct.

## 7. Test review and required updates

### 7.1 Preserve tests that need no behavioral change

The following are backend-neutral contract tests and should continue to run unchanged except for stale comments:

- `test_dstorage_stream_option.cpp`
- `test_dstorage_public_api.cpp`
- `test_dstorage_write_plan.cpp`
- `test_dstorage_stream_delegate.cpp`
- Validation-layer direct-storage forwarding/direction checks
- `tutorials\12_dstorage` and the public runtime wrappers

The download matrix remains essential and must not be reduced while the upload implementation changes.

### 7.2 `test_dstorage.cpp`

Update and extend the existing upload/API suite:

- Describe DX as host-staged software, not “real DirectStorage”; both DX and Vulkan still advertise GDeflate through the shared CPU codec.
- Replace DX expectations for 8192 queue capacity, BypassIO, and GPU decompression with the values in section 4.3.
- Replace the legacy conflicting-reconfiguration assertion with checks of the new per-engine semantics and truthful pre-existing/new stream geometry.
- Make upload stream creation mandatory; remove “runtime may be missing” as an acceptable skip.
- Add positive `Auto` and forced `HostStaged` stream cases, verify selected file route `HostStaged`, and retain forced `Native` / hardware-direct rejection in the negative suite.
- Expect host-staged queue status (`0xffffffffu` available slots) while retaining pending request/byte and cancellation checks.
- Run corrupt-GDeflate recovery on DX too: callback and `poll_last_error()` report `DecompressionError`, no success is published for the bad request, and a following read is byte exact. Remove the old hardware-decoder exclusion.
- Keep the full large-file, texture, mip, BC, custom-pitch, AnySource WAW, batching, lifetime, event, cancellation, and repeatability matrix. Add a real sparse upload case before advertising sparse support.
- On Windows/DX, assert `GetModuleHandleW(L"dstorage.dll")` and `GetModuleHandleW(L"dstoragecore.dll")` remain null before and after file open, upload, compression, event, and teardown coverage. This proves no dynamic load even on a developer machine where stale DLLs exist.

### 7.3 `test_dstorage_download.cpp`

- Change the DX capability assertion to `supports_upload_host_staged_io=true` and remove obsolete statements that DX has no upload ring.
- Turn `upload-host-staged` from an expected negative case into positive coverage in `test_dstorage.cpp`; keep native/hardware-direct negatives.
- Update the raw-backend wrong-direction diagnostic if the software uploader uses the common “Download stream” wording.
- Remove upload-unavailable branches whose sole reason was a missing DirectStorage runtime. Retain genuine backend-capability guards.
- Replace/retarget `LUISA_DX_DSTORAGE_DOWNLOAD_ONLY_NO_DLL`: either remove the special mode in favor of unconditional module-not-loaded assertions in both suites, or rename it to a general DX no-DLL mode that runs both upload and download. Do not leave a test name claiming only downloads are DLL-free.
- Preserve all IOCP, delayed-I/O, serial/pipelined, growth, sparse download, event-order, and diagnostic-counter tests.

### 7.4 GDeflate compatibility tests

`test_dstorage_decompression.cpp` remains the byte-exact buffer/texture and DX↔VK interoperability suite, but sharing one implementation makes that round trip insufficient as an independent Microsoft-codec oracle.

Before deleting access to the current Microsoft runtime, capture a small set of Microsoft-produced GDeflate fixtures with expected raw bytes (including a multi-tile buffer and a pitch-aligned texture, ideally BC as well). Check the compact vectors/fixtures into the test suite and make DX/Vulkan decode them without any DLL. Record the source SDK version and payload hashes. Retain the ordinary encoder/decoder and cross-backend round trips for current-code regression coverage.

If a new host-only codec test is added for malformed headers, truncation, tile boundaries, output capacity, and golden vectors, register it in both `src\tests\CMakeLists.txt` and `src\tests\xmake.lua` and compile/link the common codec source explicitly. Existing integration target registrations otherwise need no new target.

### 7.5 Archive and benchmark coverage

- Run `test_accel_archive dx` in verified and unverified modes, including corrupt-payload file imports and trace parity. Add no-DLL module assertions around direct file import so the removed private fast path cannot return unnoticed.
- Update `benchmark_dstorage.cpp` / `dstorage_bench_support.h` comments that assume process-global native queues or distinguish native DirectStorage file/memory queues. Keep CSV route fields sourced from `query_file_info()` / `query_stream_info()`, not hard-coded backend labels.
- Exercise `benchmark_dstorage dx --upload-mode host-staged`; keep `--upload-mode native` rejected. Existing benchmark and comparison-tool self-tests remain required; an unverified CSV is not a correctness result.

## 8. Implementation sequence

Use small, buildable steps so failures are attributable:

1. **Baseline before removal:** archive the current Microsoft-produced golden GDeflate vectors and record reference `test_dstorage`, decompression, download, archive, and benchmark results on the same machine.
2. **Facade preparation:** introduce `DxUploadEngine` and route upload calls to it while leaving the old implementation temporarily available only as a private reference. Keep download behavior unchanged.
3. **Software files and transfer engine:** remove file/factory dependence, implement source reads, staging, destinations, events, errors, cancellation, and lifetime rules. Enable the full functional matrix before proceeding.
4. **Software codec:** switch compression/decompression to the common CPU codec and run golden/cross-backend/malformed-input tests on DX and Vulkan.
5. **Archive import:** remove its independent DirectStorage fast path and verify software file import.
6. **Delete native code:** remove every Microsoft queue/request/error member and helper, then delete `src\backends\dx\dstorage\dstorage.h` and `dstorageerr.h`.
7. **Build/package cleanup:** apply CMake, XMake, SDK-maintenance, Python-assembly, and audit-script changes. Clean affected build caches so removed copy targets and cached SDK variables cannot survive.
8. **Final test and performance pass:** run the complete matrix from clean SDK-free build/install trees and compare performance without treating an unverified timing run as a correctness gate.

## 9. Verification and acceptance criteria

### 9.1 Static dependency closure

Search source and generated build rules, excluding intentional negative audit/test strings:

```text
IDStorage
DSTORAGE_
DStorageGetFactory / DStorageSetConfiguration / DStorageCreateCompressionCodec
E_DSTORAGE_
dstorage.dll / dstoragecore.dll
LUISA_COMPUTE_DSTORAGE_DIR / luisa_compute_dstorage_runtime
```

There must be no live occurrence in DX implementation code or active CMake/XMake dependency/deployment rules. `dstorage_gdeflate_cpu` and generic Luisa `DStorage*` API names are expected to remain.

### 9.2 Clean SDK-free build and package proof

Perform both builds from clean build/output directories with no `SDKs\dx_sdk_*` directory available and network access disabled or otherwise audited:

- XMake native profile: configure with `xmake f -p windows -a x64 -m debug -c --lc_sdk_dir=`; run a full `xmake` build before tests. The log must contain no DX SDK download/install activity.
- CMake: configure a fresh Windows native build, run `cmake --build <build-dir> --parallel`, then install to a fresh staging prefix. Configuration must not fetch `luisa_compute_dstorage_runtime` and the cache must not contain `LUISA_COMPUTE_DSTORAGE_DIR`.
- Inspect runtime and install outputs: no `dstorage.dll`, `dstoragecore.dll`, `dxcompiler.dll`, or `dxil.dll`; no DX support-copy target or stale installed DLL.
- Run the extended `verify_xir_no_hlsl_no_dxc.py` audit against both CMake and XMake build/output trees.
- Assemble the Python project without an SDK directory and verify the resulting manifest contains no DirectStorage/DXC runtime entry.

### 9.3 Functional matrix

After each full build, run manually with an explicit backend (the integration executables are not made meaningful merely by invoking CTest without a backend argument):

```text
test_dstorage dx --validation
test_dstorage_decompression dx
test_dstorage_download dx --validation
test_accel_archive dx

test_dstorage vk --validation
test_dstorage_decompression vk
test_dstorage_download vk --validation
```

Run the corresponding XMake targets with `xmake run ...` and the CMake binaries from the selected build output. Also run the host-only direct-storage tests and the comparison-tool self-test:

```text
python scripts\benchmark\dstorage_compare.py --self-test
```

Pass criteria include byte-exact payload and guard regions, truthful capabilities/routes, no loaded DirectStorage modules, no fatal/hung stream after recoverable errors, correct event ordering, drained backlog/references, and identical archive trace parity.

### 9.4 Performance comparison

Use `benchmark_dstorage` before and after migration on the same machine, filesystem, cache mode, payload sizes, staging budget, and driver. Record explicit route labels (`dx-ms-dstorage` baseline versus `dx-software-host-staged`), include upload and `--direction both`, and compare with `dstorage_compare.py` only after byte verification passes.

Performance is a diagnostic/reporting gate, not a reason to retain the DLL dependency. Investigate pathological regressions, host-copy serialization, ring underflow/overflow, or excessive synchronization; do not claim hardware-direct throughput or GPU decompression in reports.

## 10. Definition of done

- All Microsoft DirectStorage source and runtime dependencies, including archive import and compression, are gone.
- DX upload and download pass their existing functional/negative/lifetime/event matrices without a DirectStorage DLL; golden GDeflate and archive tests pass.
- Capabilities and file/stream reports describe only the real software routes.
- Native-XIR XMake and CMake configure/build/install with no `dx_sdk` access and no DirectStorage artifacts; Python assembly and the native-profile audit are also SDK-free.
- Legacy non-XIR DXC behavior, if retained, is explicitly isolated and contains no DirectStorage payload or deployment rule.
- No unrelated backend/public ABI behavior is changed, and all existing user modifications in the working tree are preserved.
