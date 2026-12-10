# Vulkan Backend Implementation Plan

## 1. Integration points and direction-specific streams

Extend `src/backends/vk/dstorage_ext.{h,cpp}` and reuse the existing direct transfer machinery:

- `VkDStorageStream` is created as exactly `Upload` or `Download`; read UUIDs belong to upload and write UUIDs to download, with independent backend checks before dispatch flattening.
- Upload keeps the current direct transfer queue, pipelined staging ring, host-coherent completion marker, and internal COPY-stream fallback. It does not allocate download slots or run download hazard logic.
- Download selects one proven GPU engine at creation: the direct transfer queue or the internal COPY queue. It never needs to join opposite-direction queues. If direct mode is unavailable, all download copies use the same internal engine and timeline.
- Add download operation tokens, a readback/completion ring, per-range host-consumer chains, file growth coordination, and a host-only publication timeline. Later independent copies do not wait for an earlier file write.
- Record the selected queue family's `minImageTransferGranularity` and `timestampValidBits`. Validate every texture/mip/sparse image-to-buffer region against transfer granularity (including block-format scaling); select a graphics/compute queue that supports the region or fail the forced route. `Auto` may use a documented whole-mip scratch copy plus host crop when legal and measured, never an invalid sub-region copy.
- A semaphore event does not transfer queue-family ownership. For exclusive-sharing producer buffers/images/sparse images, use the backend's release/acquire barrier pair from the producer family to the selected download family, then the normal semaphore wait. Concurrent-sharing resources still need execution/memory barriers. Batch ownership transitions per submission/slot rather than per tile.

Vulkan has no portable GPU-to-file write API. `supports_native_file_download`, `download_hardware_direct_io`, and `supports_native_file_upload` remain false even when host-imported DMA and asynchronous OS I/O are used. Download `Native` file mode fails clearly; `Auto` and `HostStaged` use the paths below. Upload `Legacy`/`Auto`/`HostStaged` preserve the existing host/transfer path and upload `Native` is unsupported.

## 2. Download readback ring, separate from upload staging

Do not reuse upload `StagingSlot` unchanged: its memory type, usage flags, fill direction, and retirement condition are wrong.

Add a bounded `DownloadSlot` ring containing:

- `ReadbackBuffer`/equivalent host-visible `VkBuffer` with `VK_BUFFER_USAGE_TRANSFER_DST_BIT` and `AccessType::kReadBack` (cached where beneficial);
- capacity/used bytes, coalesced `VkBufferCopy2`/`VkBufferImageCopy2` regions, and reusable command-buffer index;
- GPU timeline value proving D2H completion;
- host-consumer state for invalidation, memcpy/re-pitch, metadata wait, file write, optional flush, growth commit, and final publication;
- retained file/pinned destinations and pending byte/request counts.

`download_staging_buffer_size` bounds download memory independently of upload, `download_chunk_size`/`download_ring_slots` select geometry, and `download_queue_capacity` limits outstanding submissions. Actual slot bytes × count and worker count remain within configured budgets. A slot is reusable only after both GPU production and host consumption finish. Credits allow several D2H and I/O operations in flight; acquiring a credit never holds a completion-worker lock.

The direct engine records/submits download copies through the existing single submission funnel and `queue_submit_plan.h`. Reuse the host marker for polling **GPU readiness** where valid, but never treat it as final file/raw-host completion. Batch command-buffer submissions and readiness polls rather than paying them per fragment.

## 3. Zero-copy host destinations

### Backend-owned `DStorageHostMemory`

Generalize `VkDStoragePinnedMemory` ownership variants:

- `Upload`: current `UploadBuffer` behavior.
- `Download`: `ReadbackBuffer` with `TRANSFER_DST`, cached memory where available, and invalidation support.
- `Bidirectional`: host-visible buffer with `TRANSFER_SRC | TRANSFER_DST` and any existing storage/device-address flags.

A buffer download records `vkCmdCopyBuffer` directly into this destination. After GPU completion, invalidate exact non-coherent ranges and publish host visibility. There is no CPU memcpy. Owned handle destruction remains deferred until GPU writes finish.

### Mutable imported host memory

Extend `VkImportedHostBuffer` so a writable `pin_memory(void *, size)` range can be created with both source and destination transfer usage. Preserve page-alignment, committed-page, memory-type, and `vkGetMemoryHostPointerPropertiesEXT` probes. Never import const-originated memory for writing. The frontend now exposes the role through the usage-aware `pin_host_memory(void *, size_t, DStorageHostMemoryUsage)` virtual (forwarding default): override it to pick the writable import for `Bidirectional`/`Download` and keep `Upload` read-only, instead of inferring the role from a bare address.

For a successful import, copy directly into `base_offset + request_offset`, retain the import through GPU completion, and invalidate if needed. If import fails, `Auto` uses staging and reports the external range as staged. Raw pointers do not create/import a Vulkan object per request; explicit `pin_memory` amortizes that cost.

## 4. Buffer, texture, and mip readback

### Buffer sources

Flatten single/batch writes into reusable descriptor storage. Coalesce adjacent copies and submit regions in batches. Preserve actual ordered overlap dependencies; independent ranges can use copy batching even without the unordered promise, while `UnorderedDestinations` permits broader reordering.

Where source/readback buffers expose device addresses and enabled extensions support it, reuse `copy_command_plan.h` for `VK_KHR_copy_memory_indirect` or `VK_KHR_device_address_commands`. Respect four-byte address/size alignment, stable command-array lifetime, source/destination aliasing rules, and minimum measured batch size. Fall back to direct copy commands without changing semantics.

### Texture and mip sources

Use `vkCmdCopyImageToBuffer2` with:

- `TRANSFER_SRC_OPTIMAL` layout, exact backend barrier/queue-family ownership state for each mip, and a region validated against the selected family's `minImageTransferGranularity`;
- `bufferOffset` at the packed destination offset;
- texel-unit `bufferRowLength`/`bufferImageHeight`, derived for compressed data as `rowLength = (row_pitch / block_bytes) * block_width` and `imageHeight = (slice_pitch / row_pitch) * block_height`;
- `imageSubresource.level`, requested region offset/extent, and BC/ASTC block alignment.

Representable tight/custom/256-byte layouts read back directly. Otherwise record a tight copy and re-pitch once in the host consumer. Mip chains emit one copy per level into consecutive footprints; `Custom` plus mip chain is rejected. Zero only necessary padding, or emit zero pages in vectored file output.

Host-imported/owned destinations require valid `TRANSFER_DST` usage and compatible layout for image copies; otherwise use the internal ring plus one final copy.

## 5. Sparse-tile downloads

Vulkan currently rejects `SparseTileRequest`; add a write-specific implementation using its existing sparse-resource metadata and validation helpers.

### Planning and residency

- Resolve the native `lc::vk::Texture` and verify it is sparse, its `tile_size()`/`sparse_block_size()` match `SparseTileSource`, and the requested mip/grid box is valid. Promote the pure runtime `plan_sparse_texture_tile_region` helper (or a shared nonfatal equivalent) to a backend-accessible internal header instead of duplicating grid arithmetic or calling an assertion-only frontend helper.
- `sparse_block_size()` is the Vulkan resource's memory-requirement alignment and may exceed 64 KiB. Preserve that actual stride in `DStorageSparseTileLayout`; never feed a larger-stride file to the existing hard-coded 64 KiB sparse-upload contract.
- Validate every tile region against the selected queue family's `minImageTransferGranularity` and cross-family ownership. A transfer-only queue reporting zero granularity cannot issue arbitrary sub-region copies; select a compatible queue or reject the shape/route.
- Require every tile to remain mapped throughout the copy. Use `sparse_residency_registry`/binding state to validate known transactions and order earlier binding/producer work with events. Reject unproven or concurrently changing residency rather than reading arbitrary unmapped contents.
- Restrict the request to the standard tile grid; do not infer mip-tail packing. Report `supports_sparse_download` only for shapes/formats whose resource-layout-defined linear representation is implemented.

### Canonical packed output

For each logical tile in x-fastest/y/z order:

1. Compute `texel_offset = tile_coordinate * native_tile_shape` at the selected mip.
2. Intersect the native tile shape with the mip extent to obtain meaningful rows/slices.
3. Emit `vkCmdCopyImageToBuffer2` with tight native-tile-shape pitches into `tile_index * tile_size_bytes`, where the stride is the actual resource value rather than a 64 KiB assumption.
4. Zero texels outside edge extents and every byte after the tight full-tile footprint up to the resource stride. Full interior tiles whose tight footprint fills the stride need no pre-zero pass.

Record all tile copies into the normal batched download command buffers, not one queue submission per tile. Split only at readback slot/chunk limits while retaining resource-layout-defined tile indices. If a shape's tight full-tile footprint exceeds its stride, its layout cannot be represented, transfer granularity/ownership is unsupported, or compressed-block rules fail, fail closed. Raw output requires the accompanying `DStorageSparseTileLayout`; it is not a portable cross-backend container.

The initial sparse route uses GPU image-to-buffer readback. `HostImageCopy` may be selected only if the extension and layout queries explicitly support the sparse image; otherwise `Auto` uses GPU readback and forced host copy errors. No writable sparse mapping, allocation, or vendor-swizzled file format is invented.

## 6. Raw host and optional host-image-copy completion

For each raw destination:

1. Poll/wait GPU readiness without a submitting-thread device wait.
2. Invalidate exact non-coherent ranges.
3. Copy meaningful bytes and re-pitch if necessary; zero required padding.
4. Release credits/backlog and publish final completion.

Use the shared copy worker pool for sufficiently large independent memcpy/re-pitch jobs, capped by `io_threads`; small copies run inline to avoid task overhead. Ordered overlapping raw ranges use consumer chains. Independent raw/file jobs overlap.

### Optional `VK_EXT_host_image_copy`

Negotiate the extension and expose `DStorageTextureDownloadMode::HostImageCopy` only for usable layouts. The I/O worker waits producer readiness and calls `vkCopyImageToMemoryEXT` into the caller extent with texel-unit memory row/image lengths. This is a synchronous host copy on the worker, not DMA and not a hidden wait on the submitting thread.

`Auto` selects it only when feature/layout/performance properties favor it. `GpuReadback` forces the ring; `HostImageCopy` fails clearly if unavailable. File output can consume host bytes directly with asynchronous positional I/O. Benchmark against GPU readback per vendor.

## 7. Writable and growing file objects

Extend `VkDStorageFile` with shared access, committed/reserved size, growth state, write-handle state, and writer references. Upload mappings remain read-only. Output files use positional writes and are not mapped by default. A `ReadWrite` file uses positional reads for upload and never retains a stale whole-file mapping.

Do not make writable mapped-file import the baseline. Existing driver fragility around read-only mapping imports and coherence/lifetime issues make positional output safer. Any future mapping experiment is separately negotiated and benchmarked.

### Metadata and append pipeline

- Submission performs only atomic range reservation/receipt updates.
- A metadata worker uses `ftruncate`/Windows logical-size operations plus physical preallocation and `growth_quantum_bytes` lookahead before the first write to a reserved range. The shared gap planner zeroes only `[old_reserved, frontier_after) - data_range`; ordered data/fill hazards are chained and unordered overlap is rejected before any zeroing, so earlier reservations cannot be erased.
- GPU readback and unrelated writes continue while metadata is pending. A growing file consumer waits for both its data slot and metadata token.
- Same-file growing writes commit in contiguous reservation order. Append offsets are fixed before any I/O reordering; independent files/ranges are not serialized by the growth coordinator.
- Newly exposed gaps read as zero. Failed metadata/write operations stop the committed watermark and poison later growth on the shared handle.
- `preallocate`, growth quantum, and optional flush map to explicit OS operations. Flush includes logical-size metadata before publication.

## 8. Asynchronous OS writes

Use the best available host mechanism without changing completion semantics:

- Windows: overlapped `WriteFile` with IOCP or bounded completion records; no thread per request.
- Linux: `io_uring` when available/permitted, with registered file/slot buffers as optional amortization; otherwise bounded `pwrite`/`pwritev` workers.
- Coalesce contiguous ranges and use vectored writes. Independent ranges may complete in parallel; ordered overlapping writes use per-range chains.
- Align address/file offset/byte count for unbuffered I/O. Other requests use buffered or aligned-scratch output in `Auto`; strict requests fail with the real requirement.
- Growth/append output uses resolved offsets, never a shared OS file pointer. File handles close only after all overlapped operations drain.

Download `Native` remains unsupported because these are host writes after Vulkan readback. `FILE_FLAG_NO_BUFFERING`/`O_DIRECT` alone does not make the route hardware-direct GPU-to-storage.

## 9. Completion and publication without global drains

Add an internal Vulkan timeline semaphore that only the host publication coordinator signals:

- Host consumers record invalidation + memcpy/file write + optional flush + growth commit. Out-of-order completions update operation state; the coordinator advances a contiguous publication watermark and calls `vkSignalSemaphore` in order.
- A later independent transfer does **not** wait for this host timeline. Only actual dependencies, public event waits, and resource/slot reuse attach the necessary timeline value.
- Direct D2H into owned/imported coherent memory needs no writer bridge. Non-coherent invalidation/padding on a worker joins host publication.
- Public events require native `Event::signal_from_host(value)`; `_notify` alone only releases CPU waiters. Signals after host work enter ordered host-deferred records, and later signals on the same event defer until earlier values publish.
- `synchronize()` waits the GPU engine, deferred raw copies, host-image-copy jobs, metadata/I/O, flush, and growth publication. Callbacks and queue status use the same final watermark.

Slot credits, per-range chains, and bounded queues provide backpressure. No `vkDeviceWaitIdle`, queue-wide wait after each staged write, or lock cycle between submitter and completion worker is permitted.

## 10. Capability reporting and failure behavior

Report separately:

- download support: true; native upload/download file I/O and hardware-direct download: false;
- Sparse download: true only for supported native tile shapes/formats, queue transfer granularities, and residency tracking; the global flag means at least one layout, not every resource;
- backend-owned host download allocation: true;
- external host zero-copy: true only when writable host import is enabled and succeeds; otherwise staged external downloads remain available;
- multi-subresource download and host image copy: according to actual format/extension support;
- actual download staging size/depth and file/direct-I/O alignment.

Wrong direction, unsupported `Native`/`HostImageCopy`, illegal texture/sparse layout, invalid residency, unaligned strict requests, and growth after file failure are runtime errors. `Auto` import/allocation failures produce one informative fallback message and truthful status, not per-fragment warning floods.

## 11. Vulkan-specific validation and performance checks

- Run direct transfer and internal COPY fallback, host marker on/off, coherent/non-coherent memory, and host-import enabled/disabled/refused.
- Validate two-phase slot retirement under delayed I/O and prove unrelated D2H work continues during a delayed file write.
- Verify texture layouts, compressed row calculations, invalidation ranges, custom-pitch fallback, `minImageTransferGranularity`, and exclusive/concurrent queue-family handoffs. Cover timestamp-capable and fence-only queue families.
- Exercise sparse 2D/3D boxes, nonzero offsets/mips, edge tiles, resource-defined strides (including values above 64 KiB), packed order, residency/unmap rejection, binding/producer event ordering, and same-layout upload round trips only where the existing input contract permits; run Vulkan validation layers.
- Test positioned growth, zero gaps, append reservations/receipts, contiguous commit, metadata delay/failure, and file reopen/read-view snapshots.
- Prove public events wait for actual file/growth completion and cannot be overtaken by later GPU values.
- Benchmark imported/owned D2H versus staged raw pointers, sparse tile batch sizes, `io_uring`/overlapped versus workers, and indirect copy batching only where supported. Use the stage metrics and A/B gates in [07_performance_optimization.md](07_performance_optimization.md).
