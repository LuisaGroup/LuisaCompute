# DirectX Backend Implementation Plan

## 1. Direction policy and integration points

DX supports the existing `Upload` stream and a new `Download` stream as separate objects. Applications order them with existing events; there is no mixed-direction stream contract and no cross-direction queue/host-state machine inside one stream.

Touch:

- `src/backends/dx/DXApi/ext.{h,cpp}`: direction branch, writable/growing file and host creation, capabilities, and stream/file-info forwarding.
- `src/backends/dx/DXRuntime/DStorageCommandQueue.{h,cpp}`: retain the public queue type expected by `LCDevice`, but isolate new logic in a `DxDownloadEngine` member/pimpl so native upload state is not interleaved with readback state.
- `src/backends/dx/Resource/SparseTexture.*`: add a per-resource mapped-tile bitmap/residency state updated by map/unmap and cross-checked with `UpdateTileTracker` at execution; the current tracker records pending `UpdateTileMappings` batches but is not a residency query. Add format-specific native texel-tile-shape metadata for DStorage—`D3D12_SUBRESOURCE_TILING::WidthInTiles`/`HeightInTiles`/`DepthInTiles` are grid dimensions and must not be reinterpreted as texels per tile. Implement one documented D3D12 standard-tile-shape planner keyed by dimension/format/storage and validate its implied grid against `GetResourceTiling`; unsupported/nonstandard tiling fails rather than guessing.
- `src/backends/dx/DXApi/LCEvent.*` only if the existing host `ID3D12Fence::Signal` and event-reference pattern need a small extension.

Upload creation, DirectStorage staging configuration, native requests, copy batching, and cancellation remain direction-specific. Upload `Legacy`/`Auto`/`Native` select native DirectStorage reads; `HostStaged` is unsupported unless separately implemented. Download creation does not initialize upload state.

A download-only stream must not require `dstorage.dll`/`dstoragecore.dll`, create an `IDStorageQueue`, call `_set_config`, or latch DirectStorage's process-global staging setting. Branch before `_init_factory()`. A write-only file and every `create_file_handle` likewise branch before factory initialization and use a Win32 handle with nullable `IDStorageFile`. `ReadWrite` requires the upload factory only when its upload side is actually initialized.

Download queue `Signal`/`Wait`/`Complete`, status/error polling, and host-allocation retirement operate on `DxDownloadEngine`; native DirectStorage members are no-ops in that mode.

## 2. Download engine objects

`DxDownloadEngine` owns:

- one D3D12 COPY queue with mapped priority and suitable GPU-timeout policy;
- a ring of command allocators/lists and a persistent readback fence with submitted/completed watermarks;
- a ring of readback slots, placed footprints, GPU fence values, and host-consumer state;
- metadata and file/raw-host completion queues, IOCP/worker state, and per-range dependency chains;
- a host-only publication fence and operation-token table;
- pending request/byte accounting, cancellation/error records, growth state references, and retained destinations;
- optional direct readback resources behind backend-owned `DStorageHostMemory` handles.

`download_staging_buffer_size` controls readback capacity independently of upload and is never sent to `IDStorageFactory::SetStagingBufferSize`. `download_chunk_size`/`download_ring_slots` select geometry, `download_queue_capacity` bounds outstanding copy/I/O submissions, and actual memory remains within the selected budget. Process-wide `io_threads` is configured before stream creation and controls independent host work, not D3D12 record order. Queries report actual ring geometry, file route, committed/reserved size, and alignment.

## 3. GPU readback encoding

### Buffer sources

Resolve the source `Buffer` and emit `CopyBufferRegion` into a readback slot. Batch adjacent/nonoverlapping copies into command lists where legal and split large requests across the bounded ring. Record exact source ranges as `CopySource` in the barrier tracker or equivalent explicit transitions, then restore canonical source state.

Do not recursively invoke normal `BufferDownloadCommand`: its immediate host-pointer ownership/completion model differs. Share only low-level footprint/copy helpers.

### Texture and mip sources

Use `GetCopyableFootprints` and `CopyTextureRegion` with placed readback destinations and `D3D12_BOX`:

- `RowPitchAligned256`: the placed footprint is the requested external representation; consumers write it directly.
- `Tight`/`Custom`: use the native placed footprint on GPU, then re-pitch once in the host consumer. Do not advertise zero-copy tight textures.
- Mip chains: one placed copy per level at accumulated external footprints, retaining per-mip layout metadata. `Custom` plus mip chain is rejected.

Host consumers write meaningful rows and zero required padding. Validate block-compressed alignment/subresources and restore texture state. Existing footprint arithmetic may be reused while destination ownership stays with the download engine.

## 4. Sparse-tile downloads

DX already supports sparse tile upload through `DSTORAGE_REQUEST_DESTINATION_TILES`; downloads use the native reverse D3D12 operation rather than DirectStorage.

For a validated `SparseTileSource`:

1. Resolve `SparseTexture`, confirm the mip/tile box with the common tile planner, and match the requested shape/64 KiB stride to `GetResourceTiling` metadata.
2. Require all source tiles to be resident and stable during the copy. Check the new per-resource mapped-tile bitmap and drain/order any pending mapping transaction before reading; D3D12 reads from unmapped tiles do not provide a reliable runtime error and must not become an implicit data path. Order mapping/producer work from other streams with events and reject unsupported mip-tail or unproven-residency cases.
3. Emit `CopyTiles` on the download COPY queue with the requested `D3D12_TILED_RESOURCE_COORDINATE`, box-shaped `D3D12_TILE_REGION_SIZE`, 64 KiB-aligned readback-buffer offset, and `D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER`. Slot splits and linear output ranges remain whole 64 KiB tiles.
4. Use `D3D12_TILE_COPY_FLAG_NO_HAZARD` only when the unordered/no-overlap proof covers the operation; never set it merely for throughput.
5. Preserve x-fastest/y/z tile order and one 64 KiB stride per tile. Edge/out-of-mip contents required to be zero are explicitly initialized when the native copy does not establish them.

Split large boxes across slots without changing resource-layout-defined tile indices, and batch tile copies into command lists instead of one fence/submission per tile. Also split when `Height`/`Depth` exceeds the `UINT16` fields of `D3D12_TILE_REGION_SIZE` or `NumTiles` arithmetic exceeds its range; do not rely on lossy casts. Validate source sparse-resource state transitions and preserve the accompanying layout metadata rather than treating output as a portable vendor-swizzled blob.

`supports_sparse_download=true` only for implemented formats/shapes and the new residency bitmap/tracking. There is no implicit tile allocation, unmapped-zero emulation, universal cross-backend tile container, or compression during download.

## 5. Device-to-host destinations

### Backend-owned readback allocation

For `DStorageHostMemoryUsage::Download`, the DX-owned host object holds a `ReadbackBuffer` or equivalent readback resource, not only `_aligned_malloc` upload storage. Its pointer is CPU-read-only after completion. The baseline calls `Map` with the exact CPU read range only after that slot's copy fence and calls `Unmap` after host consumption/before GPU reuse with an empty written range when the CPU only read (or the actual written range for a legal CPU-writable allocation). A persistently mapped variant is optional only if its documented empty-read-range/fence protocol avoids implicit GPU stalls and wins an A/B; never map a readback range before the producing copy completes.

`Bidirectional` uses a CPU-writable upload range plus a separate readback resource when one allocation cannot legally serve both operations. Its download side may include a CPU transition and is not advertised as zero-copy. Never expose a readback-heap pointer as writable merely to appear symmetric.

Buffer sources copy directly into the owned resource. Texture sources use its placed footprint when capacity/alignment permit; otherwise use the ring plus final copy. Completion follows the copy-queue fence and any required CPU transition. Owned resources remain alive through final use.

### External pinned and raw host pointers

DX cannot register an arbitrary existing CPU allocation as a D3D12 readback resource through this API:

- mutable `pin_memory` and raw destinations use a readback slot plus `ReadbackBuffer::CopyData`/memcpy after the GPU fence;
- external-host zero-copy is false, backend-owned zero-copy is true;
- const-originated pins are rejected;
- raw/pinned ranges remain pending until memcpy finishes, with ordered overlap chains where needed.

Use parallel workers only for large independent copies; small copies stay inline and ordered overlaps retain their chain.

## 6. Writable, growing, and append file output

DirectStorage is not used for file output. Extend the DX file object with shared Win32 write/access/growth state:

1. `create_file` establishes initial logical size; non-destructive `ReadWrite` uses `open_file`. Preallocate with allocation-info/zero-filling fallbacks, never a privileged `SetFileValidData` requirement.
2. Submission reserves positioned growth or append ranges and updates receipts without waiting for I/O. Append offsets come from the shared reservation frontier in submission order.
3. A metadata worker prepares logical/physical capacity with `SetEndOfFile`/allocation-information operations and `growth_quantum_bytes` lookahead before the first write to a reserved range. The shared gap planner zeroes only `[old_reserved, frontier_after) - data_range`; ordered data/fill hazards are chained and unordered overlap is rejected before any zeroing, so earlier reservations cannot be erased. Readback and unrelated file writes continue during metadata work.
4. After GPU readback and metadata readiness, issue positional overlapped `WriteFile` through IOCP/bounded completion records. Never use a shared OS file pointer for append.
5. For `FILE_FLAG_NO_BUFFERING`, align mapped address, file offset, and byte count to volume requirements. Buffered/aligned-scratch fallback is allowed only in `Auto`; strict direct requests fail.
6. Coalesce adjacent ranges and split at ring/OS limits. Ordered overlaps use per-range chains; unordered disjoint ranges and independent files may complete concurrently.
7. Commit growth in contiguous reservation order after bytes complete. New gaps read as zero; failure stops the committed watermark and poisons later growth on that handle.
8. Optionally call `FlushFileBuffers`, including size metadata, then publish receipt/event completion. Short writes record `GetLastError`, actual bytes, cancellation tag, and range.

`supports_native_file_download=false` because this is D3D12 readback + Win32 I/O. `download_hardware_direct_io=false` even with no-buffering. Native upload capability remains a separate DirectStorage property.

Close the OS handle only after outstanding overlapped operations complete or cancel and drain. Frontend wrappers may close earlier through deferred shared ownership.

## 7. Fence, event, callback, and synchronization semantics

The copy-queue fence proves only GPU readback:

- Direct backend-owned host destinations with no CPU consumer may enqueue native public signals when no host-deferred event value is pending.
- Add a dedicated host-publication `ID3D12Fence` that the copy queue never signals. The publication coordinator calls `ID3D12Fence::Signal` after memcpy/file write/flush/growth commit in contiguous value order.
- Later independent readback copies do **not** wait for that host fence. Only actual dependencies, slot reuse, and event waits attach the required values. This is the main download-only pipeline optimization.
- Add real `LCEvent::signal_from_host(value)` and host-deferred submission records. While one is pending, later signals on that event defer too; the coordinator publishes in value order, preventing later GPU values from overtaking earlier host values.
- A separate upload stream ordered with `Event::wait` observes final file completion, not merely readback. Account for `device_settings->SignalFence`/`WaitFence` so host-signaled fences are not bypassed by vendor shortcuts.
- `Complete()` waits relevant copy/readback fences plus metadata/I/O/flush/growth publication, runs due callbacks, reaps slots/destinations, and clears cancellation state. It never returns with overlapped writes pending.
- Queue status retires bytes only at final completion; slots require both GPU and host-consumer retirement.

Backpressure uses credits and waitable slot completions without holding worker locks. No per-chunk fence wait on the submitting thread or full download drain is permitted.

## 8. Capabilities and explicit limitations

Report:

- `supports_download=true`;
- sparse download according to `CopyTiles`/format/residency support;
- `supports_zero_copy_host_download=true` only for backend-owned readback allocation, `supports_external_host_download=false`; `Bidirectional` may stage its download side;
- native DirectStorage upload and upload hardware-direct status independently of download;
- `supports_native_file_download=false`, `download_hardware_direct_io=false`;
- multi-subresource support, actual staging/queue geometry, and no-buffering alignment.

Download `Native` mode and `require_hardware_direct_io=true` fail because no GPU-to-storage direct path exists. `Auto` and `HostStaged` select D3D12/Win32 output. These failures are never replaced with a misleading successful route.

## 9. DX-specific validation and performance checks

- Run with DirectStorage DLLs absent and prove download-only streams/files still work; verify upload behavior remains unchanged when DLLs are present.
- Delay overlapped writes and prove events/`Complete()` wait for file/growth completion while unrelated readback continues.
- Verify source state transitions, placed footprints, custom re-pitching, and no slot reuse during pending `WriteFile`.
- Exercise sparse 2D/3D boxes, mip offsets, edge tiles, resource-layout metadata and same-layout 64 KiB upload round trips, packed byte comparisons, map/unmap/pending-transaction residency failures, `NO_HAZARD` eligibility, 64 KiB destination alignment, and `UINT16`-dimension/large tile-box batching.
- Exercise backend-owned zero-copy versus external/raw staging.
- Test positioned growth, zero gaps, append offsets/receipts, commit order, metadata delay/failure, read-view snapshots, flush, short writes, and teardown.
- Benchmark ordinary download + `WriteFile` baselines, fragments, multi-slot files, sparse boxes, append batches, CPU utilization, copy-list/fence coalescing, and overlapped-I/O depth using [07_performance_optimization.md](07_performance_optimization.md).
