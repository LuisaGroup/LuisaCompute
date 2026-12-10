# CUDA Backend Implementation Plan

## 1. Integration points and direction-specific streams

Touch the existing CUDA DStorage implementation rather than normal buffer-download commands:

- `src/backends/cuda/extensions/cuda_dstorage.{h,cpp}`: stream direction/modes, shared writable-file state, host allocation, capabilities, and legacy upload preservation.
- New focused `cuda_cufile.{h,cpp}` (or equivalent narrowly scoped files): dynamic library/symbol loading, driver/session lifetime, handle/stream registration, fixed parameter/result pools, and route diagnostics. Keep cuFile details out of the legacy mmap implementation.
- `src/backends/cuda/cuda_command_encoder.{h,cpp}`: write visitors, native/staged selection, D2H/3D encoding, native upload reads, growth scheduling, batching, and retirement.
- `src/backends/cuda/cuda_stream.{h,cpp}`: dedicated DStorage download ring, improved staged upload ring, host-I/O readiness, operation tokens, and selective host-progress dependencies.
- `src/backends/cuda/cuda_event.{h,cpp}`: native host-signal/publication integration required by the shared completion contract.

`CUDADStorageStream` is created as exactly `Upload` or `Download` and rejects the other direction's UUID before encoding. Each stream has one logical direction and only its required state:

- Upload retains the existing H2D/copy/decompression machinery. Native upload registration is created only for `Auto`/`Native` file mode, never as a side effect of download support.
- Download owns D2H, native-write, readback-ring, and writer state. It performs no upload-source overlap scans and has no mixed-direction host gate.
- A stream may use a `CUstream` for native FIFO within one operation chain, but independent operations need not drain one another. Cross-stream producer dependencies still require `Event::wait`.

Allocate the download ring from `download_staging_buffer_size`, select its chunk target/slot count from `download_chunk_size`/`download_ring_slots`, and bound operations with `download_queue_capacity`. Effective values must remain within the configured memory/worker budgets. Do **not** reuse ordinary `CUDAStream::_download_pool`: that fixed 32 MiB arena serves unrelated commands and cannot represent DStorage sizing/retirement. Pool algorithms and event helpers may be shared.

## 2. File objects without mmap destabilization

Minimize changes to `CUDAMappedFile` by placing it behind a shared `CUDADStorageFile` control block:

- **Shared base:** OS handle and stable OS file identity (Windows volume/file ID, POSIX device/inode), access, committed/reserved logical sizes, growth coordinator, destination/source references, native/staged route status, and optional native cuFile state.
- **Legacy upload state:** existing read handle/mapping, `cuMemHostRegister` device address, streaming fallback, reference lifetime, WSL detection, and nvCOMP behavior. A read-only legacy file keeps exactly this path by default.
- **Native upload state:** separate read-oriented `CUfileHandle_t`, stream-registration associations, and route statistics. It never owns or invalidates the legacy mapping.
- **Download state:** write-oriented native handle/descriptor, staged-writer references, growth metadata, and direct-I/O/alignment properties.

Do not mmap a newly created output by default. `create_file` opens write/create flags and establishes the initial size. A `ReadWrite` file uses positional/native reads for upload and positional/native writes for download; it does not retain a stale whole-file read mapping. `allow_full_mmap=true` with `ReadWrite` is rejected or downgraded loudly.

Opening or using a file for native download must not call `cuMemHostUnregister`, remap an upload source, change `LUISA_CUDA_DSTORAGE_FILE_REGISTER`, or synchronize a legacy upload stream. Native upload and download capabilities are queried independently.

Add a device-scoped live-mapping/direct-writer registry keyed by that OS file identity, covering aliases and hard links rather than comparing path strings:

- A shared `ReadWrite` control block never builds a legacy mapping. Separately opened read-only handles may have one, so event ordering alone is not enough: mmap/page-cache views and unbuffered native writes are not assumed coherent.
- While a legacy full mapping is alive, a native **direct** writer fails negotiation. `Auto` selects buffered host-staged output; `Native` may continue only through an explicitly proven buffered/coherent cuFile compatibility route and reports no hardware-direct I/O. Strict direct mode always fails in this state.
- While a native direct writer is alive, `allow_full_mmap` cannot create a new mapping for that identity. Legacy open either fails clearly or downgrades to the existing positional streaming path with one prominent warning; it must not silently pin a stale snapshot.
- Registry entries retain mapping/writer state until all their in-flight operations retire. Independently opened handles do not share committed-size/read-view snapshots; after ordered growth through another handle, close/reopen before reading the new EOF.

This guard changes behavior only for the unsafe mapping/direct-writer combination. Ordinary legacy mmap upload, native read/read sharing, buffered output, and separate files keep their existing independence.

Every submission retains the shared file control block until its final bytes, native result, optional flush, and growth commit finish. `close_file_handle` drops only the frontend reference.

## 3. Device-to-host downloads

### Pinned or backend-owned destination

For `MemoryDestination` resolving to `CUDAPinnedMemory`:

- Buffer source: `cuMemcpyDtoHAsync` directly into `host_pointer + offset`, or the correct `cuMemcpyAsync` address forms when a registered device alias is available. Do not insert D2D staging.
- Texture source: one `CUDA_MEMCPY3D` with `srcMemoryType=CU_MEMORYTYPE_ARRAY`, `srcArray=texture->level(level)`, the requested source box, and `dstMemoryType=CU_MEMORYTYPE_HOST`. Set destination pitch/height from the external layout; issue one copy per mip.
- `DStorageHostMemoryUsage::Download` allocates cached pinned memory, never write-combined memory. `Bidirectional` retains device mapping and supports both copy directions.
- Completion is the CUDA operation token; no CPU memcpy or host-I/O bridge is required unless padding work is necessary.

Mutable caller-pinned memory uses the same path. Const-originated memory is rejected. Raw pageable pointers never claim this route.

### Raw pageable destination

Use the dedicated bounded DStorage readback ring:

1. Acquire a slot/credit without unbounded allocation.
2. Encode D2H/3D into the slot and record a CUDA readiness event/token.
3. Enqueue a deferred consume action containing the raw destination and layout.
4. After readiness, memcpy/re-pitch to the caller, zero required padding, and only then publish completion and release the slot.

For requests larger than one slot, split into tuned chunks and pipeline D2H of chunk N with memcpy of chunk N-1. Independent later copies do not wait for an earlier file/raw memcpy. Ordered overlapping raw ranges retain a consumer chain. Slot waits never hold completion locks and never degrade to synchronous pageable D2H.

The ordinary host-download overlap tracker still protects normal runtime commands, but DStorage download-only encoding does not pay upload-source scans.

## 4. Shared cuFile negotiation and registration

Add optional cuFile loading; LuisaCompute must run without the library/driver:

- Dynamically load the platform library and required read/write/stream/batch symbols, or use an optional build-time dependency with equivalent runtime symbol checks. cuFile is never a mandatory CUDA-backend dependency.
- Add `DStorageNativeIOConfig` (`max_direct_io_size_kb`, `max_pinned_memory_size_kb`, `poll_mode`, `poll_threshold_size_kb`) and `DStorageConfig::native_io`. `DStorageNativePollMode::{Default, Disabled, Enabled}` leaves driver defaults untouched when unset. Apply explicit configuration before `cuFileDriverOpen`/first use.
- Track `CU_FILE_STREAMS_SUPPORTED`, filesystem support, compatibility mode, and actual direct-I/O capability separately for reads and writes. Cache symbol lookup and capability negotiation, not per-request results that can vary by file.
- Register handles with the platform handle type and suitable OS access. `bypass_os_cache=true` requests `O_DIRECT`/equivalent. Compatibility mode may serve unaligned/buffered files but cannot set hardware-direct capability.
- `Auto` chooses a route per file/direction and reports one fallback diagnostic. `Native` fails when the requested direction/route is unavailable. Strict direct mode fails unless conservative proof succeeds.
- Capabilities reflect driver potential; `query_stream_info` reports stream registration/ring state and `query_file_info` reports actual upload/download routes independently.

Register a native-capable upload or download `CUstream` with `cuFileStreamRegister` at stream creation while empty. Do not register a legacy upload stream and do not pay stream-synchronizing registration lazily in the hot path. Deregister after drain during stream teardown.

Every native stream parameter uses stable backend-owned blocks:

- Request `CU_FILE_STREAM_FIXED_BUF_OFFSET | CU_FILE_STREAM_FIXED_FILE_OFFSET | CU_FILE_STREAM_FIXED_FILE_SIZE` for stream I/O. These flags mean the **I/O request parameters** are valid at submission time, not immutable for stream lifetime; `FIXED_FILE_SIZE` refers to the request size, not the file's logical EOF, so growing files do not by themselves invalidate the hint.
- Add `CU_FILE_STREAM_PAGE_ALIGNED_INPUTS` only for `page_aligned_io=true`; validate every file offset, device offset, and request size. Fixed + aligned is the documented optimized case.
- Compile a tiny `CUDACuFileApi` wrapper against the exact targeted `cufile.h` and use its declared function-pointer types/static assertions. The SDK header is a build-time prerequisite for native support even when the library is dynamically loaded; if it is absent, compile only a stub that makes `Native` fail and `Auto` use staging rather than inventing an ABI signature. The current NVIDIA page is inconsistent: `cuFileReadAsync` displays pointer offsets, while the displayed `cuFileWriteAsync` declaration omits `*` but its adjacent parameter descriptions call them pointers. Do not hand-write either signature from prose or assume a CUDA Toolkit version.
- Regardless of that signature drift, allocate one pinned parameter block per in-flight operation containing file offset, buffer offset, request size, and native result. Pass parameters exactly as the header requires and retain the **entire block until native execution/result completion**, not merely submission. This remains correct if fixed hints are ignored and parameters are evaluated at execution. Reuse blocks from a bounded pool with no stack pointers or per-request heap allocation.
- Inspect every `bytes_read`/`bytes_written`. A result other than requested size is an asynchronous I/O error with native code and actual count.

## 5. Native CUDA upload conversion

### Buffer destinations

For `Auto`/`Native` file-to-buffer reads on a capable file:

1. Resolve the source `CUDABuffer` base and view offset.
2. Fill a stable parameter block and invoke `CUDACuFileApi::read_async(file_handle, device_base, parameter_block, cu_stream)` using the exact SDK-signature wrapper.
3. Retain file/buffer/registration and result slots until the native event/result completes.
4. Use cuFile's internal bounce-buffer behavior for unregistered one-shot/large buffers. Use explicit `DStorageBufferRegistration` for repeated workloads; never call `cuFileBufRegister` per request.

Native reads replace both the mmap mapping and the H2D/D2D copy for eligible buffers. `Native` rejects raw/pinned-host destinations and other ineligible variants rather than silently reading through mmap.

### Texture and mip destinations

cuFile consumes linear device addresses, not `CUarray`:

1. Acquire a persistent/stream-ordered linear device staging range sized for the source layout.
2. `cuFileReadAsync` the packed file range into that range.
3. Issue `cuMemcpy3DAsync` from device linear memory to `CUarray`, with the source pitch/slice geometry and region offset.
4. Retire staging only after the 3D copy. Mip chains use one 3D copy per level after one contiguous native read when possible.

The extra device-to-device copy is explicit in traces and never labeled zero-copy. Use a registered linear staging pool for repeated texture transfers.

### Existing nvCOMP path

For compressed reads, native upload reads the compressed blob into a reusable device staging allocation and then invokes the existing nvCOMP manager/decompression destination logic unchanged. Size scratch from the existing request/header contracts and preserve all bounds checks. `Legacy` continues to source compressed bytes from mapped/pinned memory. A native download feature must not change compressor ownership or stream synchronization.

### Native unordered read batches

After stream reads are correct, mirror native write batching for eligible `UnorderedDestinations` read batches:

- Build bounded `CUfileIOParams_t` arrays with `CU_FILE_READ`; include buffer destinations or already-linearized runs, not hidden host fallbacks.
- Submit through the native-I/O worker after prerequisite CUDA readiness, poll `cuFileBatchIOGetStatus`, and inspect every entry.
- Bridge completion to dependent CUDA work with a **device-visible** 64-bit progress word + `cuStreamWaitValue64` only when a later operation needs it. Allocate it with `cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP)` and obtain its device pointer with `cuMemHostGetDevicePointer`, or use device/managed storage; probe API/device support with a real wait before enabling it. Events and `synchronize()` always include batch completion.
- Keep small/latency-sensitive reads on `cuFileReadAsync`; select batches by measured thresholds, not request count alone.

### Legacy fallback and migration gate

`Legacy` remains the initial default and a permanent escape hatch. `Auto` enables native negotiation; changing `Auto`/default policy later requires the full existing upload benchmark plus nvCOMP/WSL/filesystem matrix. If native reads regress or destabilize a configuration, disable them per file/backend without modifying mmap code. CUDA sparse DStorage reads/writes remain unsupported independently of cuFile.

## 6. Native device-to-file writes

### Buffer source

For an unregistered buffer, fill a stable parameter block and invoke `CUDACuFileApi::write_async(file_handle, device_base, parameter_block, cu_stream)` through the exact SDK-signature wrapper. The block retains offsets, request size, and `bytes_written` until completion.

Do not insert D2H in front of a valid native write. For explicitly registered buffers, retain the registration's shared control block, which owns both `Buffer<T>` and native registration, until final write completion. Base/subview offsets are resolved without registering again.

### Texture source

1. Acquire/reuse linear device staging sized for the external layout.
2. Zero only required padding or the staging range before copy.
3. `cuMemcpy3DAsync` from `CUarray` to device linear memory with requested pitches.
4. Enqueue `cuFileWriteAsync` from that linear range.
5. Retire staging after native write completion, using a registered staging pool or stream-ordered allocation.

Mip chains linearize per level into packed offsets and can share one contiguous write. This D2D linearization is profiled explicitly.

### Native unordered write batches

- Use stream writes for ordered/small latency-sensitive requests. For eligible unordered batches, construct bounded `CUfileIOParams_t` arrays with `CU_FILE_WRITE` and chunk at driver limits.
- The native-I/O worker waits prerequisite CUDA readiness before `cuFileBatchIOSubmit`, polls completion, and checks every result. Batch boundaries and actual destination hazards are preserved; disjoint entries may reorder.
- Events, callbacks, backlog, growth commit, and `synchronize()` wait for batch results, not the CUDA event recorded before host submission.
- `cuFileBatchIOCancel` is best-effort; partial output and post-reservation cancellation follow the shared failure rules.

## 7. Growing and append output

Implement the shared reservation/receipt state in the file control block, then use two routes.

### Staged growth baseline

1. Reserve ranges/receipts at submission without waiting for data.
2. A metadata worker prepares physical/logical capacity with `ftruncate`/Windows size operations and `growth_quantum_bytes` lookahead before the first write to a reserved range. Use the shared `fill_range = [old_reserved, frontier_after) - data_range` planner, chain ordered data/fill hazards, and reject unordered data/fill overlap before any zeroing. It never zeroes earlier reservations and never holds a writer-completion lock.
3. GPU D2H continues into independent slots while metadata is pending. Only the growing write's file consumer waits for both slot readiness and metadata readiness.
4. The writer issues positional writes at resolved offsets. Growth commits in contiguous reservation order, then receipts/events publish.

This route supports unaligned appends through buffered I/O and is the correctness reference for native growth.

### Native growth pipeline

Do not make the submitting thread call `ftruncate`/`SetEndOfFile` and do not enqueue a native write before file capacity exists:

- Record CUDA source-readiness for the growing operation and hand its stable native parameters to a growth scheduler.
- The scheduler prepares metadata, waits source readiness, and submits `cuFileWriteAsync`/native batch on a registered growth `CUstream` or small stream pool. It does not use a later unrelated operation's FIFO position as an implicit dependency.
- Independent fixed writes can continue on the download stream. Operations touching the same growing file/range use per-file/range dependency tokens; there is no device-wide append lock and no global download drain.
- Reserve an entire append batch before submission so offsets are stable. Native unordered batches may write their disjoint reserved ranges in parallel.
- `Auto` uses this only after capability/alignment checks and measured benefit. `Native` either uses the native data path or errors; it never silently stages. Strict direct mode rejects unaligned growth.
- Native completion checks bytes, commits the contiguous growth watermark, and releases parameter/result/staging slots. Failure poisons subsequent growth as specified publicly.

If native growth is landed after basic native fixed writes, the intermediate implementation must reject native growing/append requests explicitly rather than silently staging them.

## 8. Host-staged file fallback and upload streaming repair

### Download writer

1. D2H/3D into the pinned download ring.
2. Writer threads consume GPU-ready and metadata-ready slots and issue positional `pwrite`/`pwritev` or Win32 overlapped `WriteFile`.
3. Use vectored writes for contiguous slot runs and configurable threads for independent ranges. Ordered overlap chains remain sequential.
4. Align ring/file offsets for direct I/O. Unaligned requests use documented buffered/aligned-scratch behavior in `Auto`, or fail strict modes.
5. Retire only after GPU and OS consumers finish, optional flush and growth commit complete, and event/error accounting is published.

No writer calls `cuStreamSynchronize` per chunk. GPU readiness comes from events; file readiness comes from OS/native completion.

### Upload positional-read pipeline

The current `_encode_streaming_file_read` performs synchronous `file->read` on the submitting thread and, when the pinned pool is exhausted, allocates pageable memory and calls `cuStreamSynchronize`. Replace that path for `HostStaged`/`Auto` with a bounded producer ring:

- Reader workers fill free pinned slots with positional reads while H2D consumes earlier slots.
- Slot acquisition uses credits and two-stage retirement; no pageable-memory fallback and no per-chunk stream synchronization.
- Keep 1–16 MiB candidates tunable, parallelize independent file reads, coalesce contiguous requests, and preserve ordered overlapping GPU destinations.
- Keep legacy mmap registration and WSL behavior intact. Retrofit the new ring to `Legacy` streaming only after A/B correctness/performance sign-off; otherwise leave `Legacy` as the rollback path.

## 9. Completion, errors, and destruction

- Maintain operation tokens across CUDA work, deferred memcpy, native host-submitted batches, OS writes, and growth commit. Independent operations may complete out of order; publication watermarks remain contiguous.
- Native stream reads/writes use ordinary native event signals only when no host-deferred value is pending. Later signals on an event with a pending host value defer as specified in the command plan.
- Implement `CUDAEvent::signal_from_host` with the existing imported semaphore/notification and finished-value bookkeeping. Public events retain the matching-ICD requirement; internal selective `cuStreamWaitValue64` dependencies do not.
- `synchronize()` drains native CUDA work, raw-host memcpys, native batches, staged writers, metadata jobs, flush, and growth publication.
- Queue status retires bytes only at final completion and avoids encoder/stream double accounting.
- Destruction stops acceptance, drains all routes, deregisters native streams, releases slots/staging/registrations/files, then closes driver/library state. Worker callbacks never outlive stream/extension state.

## 10. CUDA-specific validation and performance checks

- Test cuFile absent, driver-open failure, stream unsupported, compatibility, direct mode, and forced staged/native routes independently for upload and download.
- Verify fixed parameter lifetimes and every byte-count result under thousands of queued reads/writes.
- Compare legacy mmap, improved positional staging, native unregistered, and native registered uploads; include compressed input, large files, and WSL registration safeguards.
- Compare native writes with/without explicit registration, stream versus batch, and fixed versus fixed+aligned flags.
- Exercise positioned growth, gaps, ordered/unordered appends, metadata delay, native growth scheduling, failure poisoning, and receipt commit order.
- Confirm sparse download returns `Unsupported` and does not claim a fallback.
- Exercise a separately opened legacy mmap handle plus a native direct writer on the same OS identity: direct/strict mode rejects or `Auto` selects coherent buffered staging, new mappings during direct writes are refused/downgraded, and buffered ordered reads observe bytes/size only after close/reopen where required.
- Prove native download creation/use does not alter safe legacy upload route selection, mapping lifetime, throughput, or correctness.
- Benchmark below/above the measured stream/batch crossover and record GPU idle, host-copy, metadata, and file-I/O stages using [07_performance_optimization.md](07_performance_optimization.md).

References: NVIDIA cuFile functional specification sections 3.2.4, 3.3, 3.4, and 3.5, and Best Practices Guide “API Usage” (https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html, https://docs.nvidia.com/gpudirect-storage/best-practices-guide/api-usage.html).

Implementation record (phase 03, CUDA staged download engine)

Landed (real, executed on the RTX 4080 SUPER / driver 13050, Windows x64 release).
The "Corrections (2nd pass)" block below lists what changed after an independent
review found correctness defects in the first landing; the statements in it are
the authoritative ones wherever the two disagree.

- Direction-specific streams (§1). CUDADStorageStream is constructed as exactly
  Upload or Download (DStorageStreamType); the read path rejects a Download
  stream and the write path rejects an Upload stream before encoding anything.
  A Download stream owns a dedicated CUDADStorageDownloadEngine ring
  (download_staging_buffer_size budget, download_chunk_size chunks,
  download_ring_slots slots, download_queue_capacity operations) allocated
  from one cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP) arena with one
  CU_EVENT_DISABLE_TIMING event per slot. It never touches
  CUDAStream::_download_pool.
- Bounded operations. await_download_capacity() applies
  download_queue_capacity before a request reserves anything, by completing
  already-queued operations (never by synchronizing the whole stream or
  allocating without limit). query_stream_queue_status().available_slots
  reports the free ring credits on a download stream and keeps the legacy
  0xffffffff on an upload stream.
- Pinned destinations (§3). A MemoryDestination resolving to CUDAPinnedMemory
  with a device alias is written by the D2H/3D copy itself (cuMemcpyDtoHAsync,
  cuMemcpy3DAsync with dstMemoryType = CU_MEMORYTYPE_HOST and the external
  layout's pitch/height). Download-usage memory is never write-combined, a
  Upload-usage (const-originated) range is rejected, and no memcpy staging
  or ring slot is used.
- Raw pageable destinations (§3). Chunked into the ring, one event per chunk, and
  a deferred CUDADStorageRawStage memcpy after that chunk's event. A request
  larger than one slot is split and pipelined; independent later copies never
  wait for an earlier file/raw stage (the queue is submission ordered, so the
  documented ordered case stays correct).
- File destinations (§3/§8). One CUDADStorageFileStage per chunk performs the
  positional WriteFile/pwrite after the chunk's event; FlushOnCompletion
  maps to FlushFileBuffers/fsync before the final publication.
- Writable files (§2). CUDAMappedFile gained the shared writable state: granted
  access, positional read/write/zero-fill/size/flush, and the growth
  coordinator. A writable open/create never maps or pins the file (a ReadWrite
  handle keeps no stale whole-file view), allow_full_mmap is downgraded with a
  warning, and the legacy read-only mmap/registration/streaming path is
  byte-for-byte unchanged (verified by the existing CUDA test).
- Growth/append (§7). Reservation happens at encode time through the frontend
  DStorageFileControl::reserve_positioned()/reserve_append() (the receipt is
  published Reserved with its offset immediately); the gap
  [old_reserved, min(offset, frontier)) is zero-filled from a shared zero page;
  capacity is prepared (SetEndOfFile/ftruncate) inside the first host stage,
  i.e. after the reservation and before the first write, never on the submitting
  thread. Commit is driven by the per-file coordinator: completion is recorded
  per sequence and only the contiguous completed prefix publishes the watermark
  (DStorageFileControl::commit) and completes the append receipts, so a later
  append can never expose EOF or Complete ahead of an unfinished predecessor.
  A failed stage poisons the handle, fails queued receipts and never publishes a
  partial frontier.
- Textures and mips (§3/§4). The external layout is expressed as contiguous
  runs, and the whole download is walked in *external byte space* [0, transfer)
  (see the corrections block: the first landing only covered the copied runs).
- Completion and events (§9). Every operation keeps a token (request count and
  bytes) retired by the stage of its last chunk, so pending_requests /
  pending_bytes only drop at final host completion; the request's own CUDA work
  is bridged by the per-chunk slot events. CUDAStream gained the
  drain_host_stages() hook, called before an event signal and before a user
  callback, after the CUDA drain of synchronize() and by teardown, so
  write << event.signal(), write << callback and synchronize() all mean "the
  file/host bytes are published". No host-deferred event record is needed
  because no host value is ever pending at signal time.
  Stream destruction stops acceptance, drains the queue, then releases the ring.
- Fail-closed routes (§4/§5/§6/§10). CUDA sparse download reports
  Unsupported and supports_sparse_download = false. supports_native_file_
  upload/download, both hardware-direct flags and supports_device_registration
  stay false; a forced Native download stream and require_hardware_direct_io
  are rejected by the generic guard and by create_stream_handle(). A sparse
  tile source, a short fixed destination, an unwritable/foreign control block, a
  null/wrapping raw range, an invalid (0) file/pinned destination handle and an
  over-capacity request all fail loudly instead of being reinterpreted.
- Reporting (§4/§7). query_stream_info_handle() reports direction, ring geometry
  and worker count with native_*_stream_registered = false;
  query_file_info_handle() reports the granted access, the selected upload mode
  (Legacy vs. positional), the Auto download mode, the committed watermark, the
  reservation frontier and the growth-failure flag, with no hardware-direct or
  coherence-limited claim.

Corrections (2nd pass, correctness defects found in review)

Texture external layout (§3)

- The chunk walk now partitions the *whole* external byte space [0, transfer)
  into contiguous windows, so interior row/slice padding, the padding inside the
  last row and the trailing padding after it are all covered. Each window is
  zeroed completely before its copies are emitted, and a chunk only emits the
  copy coverage that intersects it (partial first/last row included), at its
  offset inside the window. Previously the walk started at the first run and
  stopped at the last one, so a padded layout's trailing padding was never
  written (a pre-poisoned destination kept its old bytes) and a padded level was
  decomposed only at run granularity.
- Window boundaries are snapped down to a row boundary, and a run whose rows are
  larger than one ring chunk is split *inside* the row, so a tightly packed
  level larger than a chunk (and a padded row larger than a chunk) is now split
  instead of being rejected for the whole level. For a block-compressed format a
  horizontal split must stay block aligned; a split that cannot be expressed is
  rejected *before* the reservation (honest diagnostic naming the block size and
  the chunk size), never after it.
- A tightly packed level's copy Height is the *block-row* count
  (dstorage_texture_row_count), not the texel height. A BC7 100x64 plane is 16
  row copies of 400 bytes, not 64 rows of 400 bytes (which read 4x past the
  layout).
- A block-compressed region offset is now converted per block: srcXInBytes is
  pixel_storage_size(storage, {offset.x,1,1}) and the source row index is
  offset.y / block.height, so a block-aligned sub-region reads the blocks the
  caller asked for. A non-block-aligned offset is rejected instead of being
  silently misread (before/after: the old formula produced
  offset.x * block_bytes and offset.y as a *block* row).
- The per-row decomposition also gives the custom-pitch (`Custom`) layout its
  real external offsets, so an inter-row/inter-slice hole is zeroed rather than
  skipped.

Pinned memory (§3)

- CU_MEMHOSTREGISTER_READ_ONLY is only requested for an Upload-only range now.
  A Download/Bidirectional range is registered writable, and the legacy
  read-only mapping registration keeps the flag (it is never written).
- A caller-pinned range whose cuMemHostRegister was refused is *pageable*. It is
  still a legal handle (the read path serves it from the host), but a download
  into it is no longer issued as a "direct" async D2H that the driver would
  serialize: it is routed through the bounded ring with a deferred memcpy, the
  same way a raw pageable span is. Legacy upload behaviour is untouched.
- The padding of a texture download into a registered pinned range is zeroed
  with a stream-ordered cuMemsetD8Async on the device alias instead of a host
  memset of caller memory at encode time (that memset could overwrite an earlier
  in-flight D2H into the same range).

Growth and error atomicity (§7)

- Every fallible geometry/chunk-plan decision (source region, block alignment,
  layout expressibility, chunk-plan validation, destination handle, page
  alignment) now happens *before* the reservation. The reservation, the growth
  entry and the Reserved receipt are therefore never created for a request that
  cannot be encoded.
- All chunk stages of one request share a CUDADStorageDownloadOperation: the
  first failure marks the request failed and publishes one error; every later
  chunk sees the flag and neither writes nor finalises (so no chunk can publish
  data or an EOF behind a failed predecessor).
- Only a growing request (Grow/Append) poisons growth: it fails its append
  receipt and calls DStorageFileControl::report_growth_failure(). A failed
  *fixed* write or flush only reports the error, so later appends stay legal.
- CUDAMappedFile::begin_growth() fails closed (invalid_growth_sequence) on an
  already poisoned coordinator, and the encoder then fails the receipt/control
  and rejects instead of queueing stages that could never commit. The previous
  code could leave a Reserved receipt and a GrowthEntry behind forever.
- complete_growth() no longer drops an unknown sequence silently: with a poisoned
  coordinator it fails that sequence's receipt/control and drops the entry, and
  an unknown sequence is reported with a warning. report_growth_failure() now
  poisons the control block of every queued reservation as well as failing its
  receipt.
- Receipts still publish payload before state (DStorageAppendReceipt's guarded
  transitions) and the file reference is retained by the stages and by the
  operation until final completion.

Completion and concurrency (§9)

- CUDAStream::callback() drains the extension host stages before it enqueues the
  callback ticket, so a user callback can never run ahead of a deferred raw/file
  stage (it runs with the dispatch lock held, so the drain takes no lock).
- synchronize() takes _dispatch_mutex around the post-cuStreamSynchronize
  drain_host_stages() call: the ring is stream state that a concurrent encode
  mutates, and the lock is released before waiting for user callbacks.
  sync_if_overlapping_host_download() (always called under dispatch) keeps
  calling the drain without taking the lock, so there is no deadlock between the
  two.
- A slot is acquired and enqueued inside one dispatch-lock section, so no drain
  can observe a busy-but-not-yet-enqueued slot.
- free_slots() is an atomic credit counter (decremented by acquire, incremented
  when a stage retires), so query_queue_status() is race-free; it no longer scans
  the slot table the encoder mutates.
- run_front() compacts the consumed entries as soon as the queue is empty, so
  using acquire() as the backpressure path no longer grows the pending vector
  without bound.

Ring geometry (§1/§5)

- Every derived value is bounded and checked: the budget is clamped to
  [4 KiB, 1 GiB] and aligned down, the chunk to [4 KiB, budget], the slot count
  to [1, min(budget/4 KiB, 64)] (so a hostile download_ring_slots cannot size a
  huge slot table), the queue capacity to [1, 4096], and the arena is
  chunk * slots <= budget with both factors bounded (no wrap). Every clamp is
  reported (LUISA_INFO plus the effective values in query_stream_info).
- acquire() asserts bytes <= chunk_size() instead of silently truncating the
  transfer into a slot-sized copy (which was a buffer overrun source).

Host overlap (§3/§9)

- A raw or pinned destination range is recorded with
  CUDAStream::record_pending_host_download() at encode time, and
  sync_if_overlapping_host_download() now also drains the DStorage host stages
  after its CUDA drain. An ordinary upload that reads an overlapping host range
  therefore observes the published bytes; the download encode itself still runs
  no upload-source scan.

File I/O options (§8)

- A writable/created handle is never opened with FILE_FLAG_NO_BUFFERING: the
  staged positional writer has unaligned offsets/sizes/pointers, so unbuffered
  I/O would fail every write. bypass_os_cache is ignored loudly (one warning per
  open) and the handle uses buffered positional I/O, as the public option's
  "hint" contract allows. The legacy read-only open is unchanged.
- DStorageStreamOption::page_aligned_io is now enforced on the download path: an
  unaligned source offset, destination offset or transfer size is rejected with
  a contract error instead of being served unaligned.

Supervisor final corrections (third pass)

- A queued growing operation now checks the file coordinator before every host
  stage. If another growing request has poisoned the handle, it publishes no more
  bytes and does not try to commit an already-erased sequence. The reserved
  frontier is retained for diagnostics after failure, and the physical file-size
  snapshot is atomic for cross-stream growth/read/write coordination.
- The ordinary host-range tracker cannot retire a DStorage destination merely
  because cuStreamQuery succeeded: has_host_stages() keeps the range protected
  until deferred raw/file publication has drained as well.
- page_aligned_io validates an append's actual reservation frontier, rather than
  a placeholder zero offset. Cancelled and recoverably rejected appends fail their
  receipts instead of leaving them Pending.
- A zero-byte append reserves no new bytes but records an ordered sequence marker
  and a no-data final stage. Its offset is the current frontier and its receipt
  completes at the predecessor watermark; it neither advances EOF nor remains
  Pending. The device test queues this marker behind two multi-chunk appends.
- The positioned-growth test now poisons the physical tail through a second OS
  handle before growing. Its zero-gap assertion therefore tests zero_range(), not
  the OS's implicit zero fill of a previously nonexistent range.

Optional cuFile surface: src/backends/cuda/extensions/cuda_cufile.h declares the
narrowly scoped wrapper (availability, DStorageNativeIOConfig application,
per-direction negotiation, stream/buffer registration, a stable
NativeParamBlock), and the implementation in cuda_dstorage.cpp is a
fail-closed stub because no cufile.h and no cufile*.dll exist on this
machine (checked under CUDA/v13.0|v13.5/include and System32). The stub
invents no ABI signature: available() answers false with a stable reason, every
entry point reports that it could not reach the driver, and Auto therefore uses
the staged engine while Native fails. DStorageNativeIOConfig /
DStorageNativePollMode were appended to the public interface (defaulted) and
are latched by configure() for diagnostics only.

cuda_cufile.cpp was deliberately folded into cuda_dstorage.cpp: adding a new
translation unit changed the unity-build grouping, which exposes a pre-existing
luisa::compute::cuda::detail collision between cuda_dstorage.h and
native_shader_ext.cpp (unrelated to this phase, reported for follow-up).

Verification (release x64 xmake configuration, no reconfiguration)

Build

- xmake build lc-backend-cuda lc-backend-dx lc-backend-vk lc-validation-layer
  test_dstorage_download test_dstorage test_resource_ref_count
  test_dstorage_public_api test_dstorage_stream_option test_dstorage_write_plan
  test_cuda_feature_adoption test_copy test_async_copy_cuda - all build ok.
- python scripts/check_cpp_syntax.py on cuda_dstorage.cpp,
  cuda_command_encoder.cpp, cuda_stream.cpp and test_dstorage_download.cpp:
  0 errors, 0 warnings. (Checking a header standalone reports missing include
  paths - optix.h / luisa/core/logging.h not found - which is a clangd artifact
  of parsing a header without a compile_commands entry.)
- python scripts/check_cpp_no_throw.py: clean (2871 project files).
- clang-format applied to every edited file; git diff --check clean.

New device test test_dstorage_download (registered in src/tests/xmake.lua and
src/tests/CMakeLists.txt)

- xmake run test_dstorage_download cuda -> 163 assertions pass, and the same 163
  with --validation.
- dx/vk -> 1 assertion (download is not advertised, so the device part is
  skipped).
- Covered, in addition to the first landing's cases:
  * non-256-aligned texture rows (60 FLOAT1 texels = a 240-byte tight row)
    downloaded to a *pre-poisoned* (0x5a) file, raw span and pinned range in the
    Tight, RowPitchAligned256 and Custom(288) layouts. The file is poisoned
    through a second handle after create_file, so omitted padding cannot pass on
    the OS zero-fill of a fresh file. This is the case the first landing failed.
  * a 400x512 FLOAT1 texture (1 KiB rows, 800 KiB tight, 896 KiB aligned) on a
    64 KiB-chunk ring, in both layouts: chunk boundaries land inside a row, so
    the row splitting and the external offsets are exercised, and every chunk
    retires.
  * block-compressed output: a BC7 100x64 plane (25x16 blocks, 400-byte block
    rows, 6400 bytes tight) downloaded in the Tight and RowPitchAligned256
    (512-byte pitch, 112 padding bytes per row) layouts to a pre-poisoned file,
    plus a block-aligned sub-region (8x8 blocks at block (8, 8)) whose expected
    bytes come from the uploaded block pattern.
  * texture -> pinned destination with pre-poisoned padding (the stream-ordered
    memset path).
  * a multi-chunk growing file: two 256 KiB appends queued in one submission on
    a 64 KiB-chunk ring, one synchronize; both receipts and the committed
    watermark are checked, as are file.size_bytes(), query_file_info() and the
    file bytes.
  * payload-before-callback ordering (a user callback reads the output file) and
    payload-before-event ordering.
  * a queued destination-to-upload overlap: a raw download followed by an upload
    *in the same dispatch* that reads the same host range, verified through a
    device round trip.
  * ring geometry guards through nonfatal checks: a hostile option
    (100000 slots, 8 MiB chunk, 100000 queue capacity on a 64 KiB budget) still
    creates a bounded stream whose reported geometry stays inside the budget
    (16 x 4096 = 64 KiB) and whose queue capacity is clamped to 4096; that
    stream then downloads a texture whose single row (8 KiB) is larger than its
    chunk (4 KiB), which exercises the in-row split of one run.
  * the fail-closed option guards and the unchanged legacy empty-file/read-only
    rules.
- Fault injection used to prove the new assertions are not vacuous (temporary
  local edits, not committed): disabling the per-chunk zeroing fails the padding
  and multi-chunk texture checks, and restoring the old block-offset formulas
  makes the BC7 sub-region case abort with CUDA_ERROR_INVALID_VALUE.

Regressions

- test_dstorage cuda/dx/vk (250/305/310), test_resource_ref_count cuda (348),
  test_dstorage_public_api (2086), test_dstorage_stream_option (39),
  test_dstorage_write_plan (381), test_cuda_feature_adoption cuda (54,
  including the callback ticket/FIFO/ordering cases),
  test_async_copy_cuda (3) - all pass.
- test_dstorage_download dx (1) and vk (1) pass.

Not implemented in this pass (left fail-closed, each documented in place)

- Native cuFile data path (fixed reads/writes, fixed parameter blocks, stream and
  batch IO, registration): no SDK header/driver on this machine, so only the
  fail-closed stub exists. Native never stages silently; Auto always stages.
- Native growing/append pipeline (§7) and the mapping/direct-writer OS-identity
  registry: both only matter once a native direct writer exists. Writable opens
  never map, no native writer is created, and route_limited_by_mapping_
  coherence is reported false.
- Bounded positional-read upload ring (§8): upload HostStaged stays
  unsupported and rejected; the legacy mmap/streaming upload path is untouched.
- Metadata worker thread, growth_quantum lookahead (exact-size growth keeps
  uncommitted bytes unreadable; the quantum is reported only), parallel host
  writer threads, vectored writes, batched native submission, and all
  measurements of §10/plan 07.
- Unordered batches execute in descriptor order (correct, not parallel), and
  independent operations are not reordered across the ring.

Known limitations and unverified paths to review

- The host stages run on the thread that drains them (the submitting thread on
  synchronize()/event signal/callback, or inside await_download_capacity()), so a
  D2H copy of chunk N overlaps the file write of chunk N-1 only while the queue
  is being drained; there is no dedicated writer thread yet. A user callback
  therefore blocks the submitting thread until its request's host stages ran -
  correct, but not free.
- A block-compressed region offset that is not block aligned is rejected by a
  *fatal* contract error (the shared write plan has no nonfatal reason for it and
  the DX/VK backends legitimately accept such offsets through their own
  repacking), so that rejection path is not exercised by an automated test.
- A block-compressed *volume* (size.z > 1) download is not tested: CUDA cannot
  create a 3D BC array here, so only 2D BC planes are covered. The tight-run
  decomposition does handle slices (rows_per_slice * slices = run length).
- No failure-injection hook was added to the production API. The failure paths of
  the shared operation state (a chunk write failing, a staged copy event
  failing, a poisoned coordinator) are therefore verified by reading, not by an
  executed test; the growth-failure poison is only reached through a genuine I/O
  or CUDA error.
- The DStorage host-stage drain is now also taken inside
  sync_if_overlapping_host_download(), which therefore synchronizes the whole
  stream when an upload overlaps a *raw/pinned* download range. That is the same
  contract the ordinary BufferDownloadCommand overlap path already has, but it
  does serialize an otherwise independent upload.
- test_copy cuda fails on this machine inside cuArray3DCreate
  (cuda_device.cpp:871, CUDA_ERROR_INVALID_VALUE) while creating a test texture,
  before any assertion runs. The failing code is not part of this phase and the
  DStorage path never creates an array there, but the failure was not verified
  against a pristine tree.