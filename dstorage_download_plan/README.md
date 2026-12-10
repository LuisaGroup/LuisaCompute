# DStorage Download and Native I/O Design Plan

Status and scope

Implementation in progress, phase by phase, in supervised increments. The documents in this directory remain the design of record, but the source tree is now changing as the phases land, so this section records what has actually been implemented and what is still design only.

Implemented so far -- phase 1, the cross-cutting stream-direction foundation:

- `DStorageStreamType` in `include/luisa/backends/ext/dstorage_ext_interface.h` with exactly two values, `Upload = 0` and `Download = 1`. There is no mixed-direction value, and an out-of-range enum value is rejected like any unsupported direction.
- `DStorageStreamOption::type`, appended after every pre-existing field and defaulted to `Upload`, so `DStorageStreamOption{}`, `DStorageStreamOption{source, staging_bytes}` and every longer brace list keep compiling with their old upload-only meaning. Nothing else in the option changed.
- `DStorageCapabilities::supports_download`, appended and defaulted to `false`, plus `DStorageExt::supports_stream_type()`. `DStorageExt::create_stream()` runs a generic fail-closed direction guard from that capability before any backend work, and the validation layer repeats the guard on its forwarding creation path so enabling validation cannot bypass it.
- Metal/Metal4 stay upload-only: their `create_stream_handle()` now rejects anything but `Upload` explicitly. No backend gained a download engine in this phase, so every backend currently rejects `Download` at stream creation.
- Host-only unit coverage: `src/tests/unit/ext/test_dstorage_stream_option.cpp` (registered in `src/tests/xmake.lua` and `src/tests/CMakeLists.txt`) pins the two enum values, the `Upload` default, the aggregate/`constexpr` compatibility of the legacy option initialisers, the conservative `supports_download` default, and the fail-closed direction predicate (`supports_stream_type()`) through a device-free mock extension. The fatal rejection inside `create_stream()` itself still needs a child process on a real backend and is left to the direction negative tests of phase 02.

Still design only, i.e. not implemented by phase 1: write commands, descriptors and batches; host and file destinations; growing and append-only output; append receipts; sparse-tile downloads; per-direction I/O modes, alignment hints and route/capability reporting beyond `supports_download`; the CUDA cuFile/native upload migration; the DX/Vulkan/CUDA download engines; the benchmark expansion; and rollout/performance work. Those arrive with the phases below.

The work extends the existing DStorageExt in include/luisa/backends/ext/; it does not add a parallel extension. The expanded scope covers device-to-host/file downloads, growing and append-only file output, sparse-tile downloads where the resource foundation exists, native CUDA upload migration, and systematic pipeline optimization on DX, Vulkan, and CUDA.

Direction is part of the stream contract: upload and download streams are composed with existing events when an application needs both directions, so neither direction has to serialize against the other. Metal/Metal4 remain upload-only and reject Download (enforced at creation, see above); CUDA additionally rejects sparse DStorage commands until its sparse-resource foundation exists.

## Current-tree facts that drive the design

- `DStorageReadCommand` and `DStorageReadBatchCommand` are custom commands on `StreamTag::CUSTOM` streams. Their source handles are backend-private. Read destinations cover buffers, texture regions, raw host memory, mip chains, and sparse tiles.
- `DStorageStreamOption` describes source type, staging, priority, queue capacity, and (appended, defaulted to `Upload`) the stream direction. Download-specific limits, I/O modes and alignment hints still have to be appended after those, preserving the same aggregate-initialization compatibility.
- DX uses native `IDStorageQueue2`/`IDStorageQueue3` read queues. DirectStorage reads into memory/D3D12 resources, including sparse tiles, but exposes no GPU-to-file write request.
- Vulkan has a direct transfer engine, a pipelined upload ring, `VK_EXT_external_memory_host` imports, ordinary readback support, and sparse textures with native tile-shape metadata. It has no native GPU-to-storage file API and currently rejects sparse DStorage reads.
- CUDA has asynchronous D2H/H2D copies, pinned pools, copy batching, and nvCOMP integration. Its current DStorage file-upload path is mmap/pinning based, with a positional-read fallback and a WSL registration workaround. CUDA currently has no sparse-texture DStorage foundation.
- `src/tests/benchmark/benchmark_dstorage.cpp` already measures ten upload patterns from both file and pinned-host sources, with optional batching, verification, warmup/round statistics, and CSV output. It currently synchronizes once around each pre-recorded case and has no download matrix or internal-stage timing.
- Existing commands provide cancellation tags, unordered batches, explicit texture layouts, asynchronous errors, queue status, and backend-owned host allocations. New paths must preserve those contracts.

## Recommended design at a glance

| Backend | `Upload` stream | `Download` stream | Sparse-tile download | Device-to-host fast path | Device-to-file fast path |
|---|---|---|---|---|---|
| DX | Existing DirectStorage path; direction-specific queue batching | New D3D12 readback engine | `CopyTiles` with linear-buffer output, when residency is known | Direct copy into backend-owned readback memory; staged external pointers | Readback ring + overlapped Win32 I/O |
| Vulkan | Existing transfer/upload ring; no download-state checks | New readback ring on one direction-specific engine | Tile-shaped `vkCmdCopyImageToBuffer2` copies for resident tiles | Direct copy into owned/imported writable memory; staged fallback | Readback ring + overlapped/`io_uring`/worker writes |
| CUDA | mmap/pinning retained; opt-in `cuFileReadAsync`/batch migration with staged fallback | New D2H and cuFile-write paths | Unsupported without CUDA sparse resources | Async D2H/3D into pinned memory; dedicated DStorage readback-ring fallback | `cuFileWriteAsync`, eligible native batches, staged fallback |

`DStorageStreamOption::type` defaults to `Upload`, so existing source retains its behavior. `Upload` accepts only read commands; `Download` accepts only write commands. Every backend checks this itself even when validation is absent. Direction-specific streams have no cross-direction ordering gate and can use specialized upload/download rings, hazard checks, and submission policies.

## Goals and core decisions

1. **Mirror reads with writes.** Add `DStorageWriteCommand`, `DStorageWriteDesc`, `DStorageWriteBatchCommand`, and a builder. Sources cover buffers, texture regions, mip chains, and supported sparse-tile regions; destinations cover files, pinned/owned memory, and raw memory.
2. **Support deterministic growth and append.** New positioned-write APIs may extend EOF and zero-fill gaps. New append commands atomically reserve ranges and publish a committed-size watermark only after ordered predecessors finish. Existing read views remain immutable snapshots; a view created after the completion event observes the new committed size. Existing read clamping and bounds behavior does not change.
3. **Keep growth failure explicit.** Reservation is not transactional I/O. Short writes/errors never report success, never advance the committed watermark past a failed range, and poison later growth on that handle until it is closed/recreated. Physical allocation beyond the committed size is not part of the public logical-size result.
4. **Add sparse downloads as a capability.** DX uses native tiled-resource copies with a new mapped-tile residency tracker. Vulkan expands logical tile boxes using the resource's actual tile shape and queue transfer granularity. Output uses an explicit resource-layout-defined tile shape/stride, not an assumed universal 64 KiB cross-backend format. Every source tile must be resident and mapping/producer work ordered before copy. CUDA reports no support rather than emulating a nonexistent resource.
5. **Expose the actual route.** Capabilities distinguish upload/download support, sparse downloads, zero-copy host destinations, native file reads/writes, and hardware-direct I/O. Per-file status reports selected upload and download routes independently. Forced native mode never silently falls back.
6. **Keep staging costs visible.** Owned/pinned host memory is the zero-copy API. Raw pageable pointers use bounded readback slots and deferred memcpy. Growth, texture re-pitching, CUDA texture linearization, direct-I/O alignment, registration, flush, and file preallocation costs are all represented in traces and benchmarks.
7. **Define completion at the final destination.** Cache invalidation, deferred memcpy, file writes, growth commit, and optional flush precede events, callbacks, retirement, and `synchronize()`. Independent operations may finish out of order; event values still publish monotonically. There is no stream-wide host wait after every staged write.
8. **Pipeline by dependency, not by global serialization.** GPU copies, CPU memcpy/re-pitching, file metadata, and OS I/O overlap through bounded rings and credits. Only slot reuse and real destination hazards wait for an older host consumer. Ordered overlapping writes remain ordered; independent writes need not drain one another.
9. **Convert CUDA uploads without removing the legacy path.** Add native `cuFileReadAsync` and eligible native batch reads behind an upload-specific mode. The mmap/pinning/nvCOMP path remains available, including its WSL workaround, until native upload correctness and performance gates pass. Native download work must not change safe upload defaults or registration lifetimes. A device-scoped OS-file-identity guard prevents an unbuffered native writer from coexisting unsafely with a legacy mapped view of the same file.
10. **Make downloaded bytes deterministic.** Texture padding is zero, sparse output has a documented resource-layout-defined packed order/stride and explicit metadata, growth gaps read as zero and commit through the growth frontier, and tests compare complete output including padding/gaps.
11. **Optimize from measurements.** Extend `benchmark_dstorage.cpp` with symmetric download workloads, growth/append and sparse cases, internal-stage timelines, route counters, and baselines. Upload-only and download-only fast paths are tuned independently; no optimization lands solely because it uses a newer API.

## Documents

- [01_public_api.md](01_public_api.md): two stream types, writable/growing files, append receipts, sparse sources, capabilities, examples, and lifetimes.
- [02_command_and_validation.md](02_command_and_validation.md): command schema, growth/append ordering, sparse layout, direction checks, hazards, and completion.
- [03_cuda_backend.md](03_cuda_backend.md): CUDA downloads, cuFile writes, mmap-preserving cuFile upload conversion, batching, and registration.
- [04_vulkan_backend.md](04_vulkan_backend.md): Vulkan readback, host imports, sparse tile copies, asynchronous file output, and growth coordination.
- [05_directx_backend.md](05_directx_backend.md): D3D12 readback, `CopyTiles`, overlapped writes, append/growth, and host-signaled events.
- [06_testing_and_rollout.md](06_testing_and_rollout.md): implementation stages, XMake/test/debug workflows, correctness coverage, and rollout gates.
- [07_performance_optimization.md](07_performance_optimization.md): benchmark expansion, pipeline-bubble diagnosis, backend optimizations, and performance acceptance criteria.

## Non-goals after the expanded scope

- Compression or decompression hidden inside a download command. `DStorageCompressor` and existing read-side decompression remain explicit operations; native CUDA upload may feed an existing compressed destination pipeline only with the same byte contract.
- Pretending DirectStorage can write GPU memory to disk, or that Vulkan has a portable GPU-to-storage API. Host-staged DX/Vulkan output is never reported as native file download or hardware-direct GPU-to-storage DMA.
- Download implementations for Metal/Metal4, or a new CUDA sparse-texture runtime/resource allocator. CUDA sparse DStorage support can be reconsidered only after that independent foundation exists.
- Reading unmapped sparse tiles, implicitly allocating sparse backing storage, or hiding tile-residency changes. Residency and mapping dependencies remain caller obligations backed by validation where practical.
- A self-describing or portable cross-backend sparse-tile container and automatic tile-shape/stride conversion. Raw sparse output requires its `DStorageSparseTileLayout`; existing 64 KiB sparse-upload round trips are guaranteed only for matching supported layouts.
- Assuming coherence between a legacy CUDA mapped upload view and an unbuffered native writer on another handle. Unsafe combinations select coherent buffered output in `Auto` or fail forced direct modes.
- Automatic cross-stream producer/consumer inference, a device-wide file-range lock, or serialization of unrelated files/streams. Existing events remain the explicit ordering mechanism.
- Transactional append rollback, crash-atomic multi-write output, or implicit crash durability. `FlushOnCompletion` is explicit; failed growth may require recreating/truncating the output through a separate recovery operation.
- Changing existing `DStorageFileView` read bounds, read-command clamping, existing upload aggregate semantics, or the default mmap upload route as a side effect of adding downloads. New growth behavior belongs to the new write APIs.
- Removing the legacy CUDA mmap/pinning/nvCOMP implementation, silently enabling it under WSL, or making cuFile a mandatory CUDA dependency.
- Hidden synchronous pageable-D2H/pread fallbacks, per-chunk device synchronization, unbounded staging, thread-per-request I/O, or full-stream drains presented as performance optimizations.
- Writable mapped-file import as the Vulkan baseline, privileged Windows `SetFileValidData` as a requirement, or per-request CUDA buffer/file registration in the steady state.
