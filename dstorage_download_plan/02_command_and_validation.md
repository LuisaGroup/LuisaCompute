# Command Contract and Validation Design

## 1. Custom commands and source variants

Append two UUIDs in the DStorage range of `CustomCommandUUID` and add their `to_string` cases:

- `DSTORAGE_WRITE` for one device-to-host/file request.
- `DSTORAGE_WRITE_BATCH` for a contiguous descriptor array.

Both command classes use `LUISA_MAKE_COMMAND_COMMON(StreamTag::CUSTOM)`, like the read commands. `copy_to`/`copy_from`/`append_from` manufacture commands; `stream << command` remains the submission point.

### Single write command

```cpp
class DStorageWriteCommand : public CustomCommand {
public:
    using BufferSource = DStorageReadCommand::BufferRequest;
    using TextureSource = DStorageReadCommand::TextureRequest;
    using MultiSubresourceTextureSource =
        DStorageReadCommand::MultiSubresourceTextureRequest;

    struct SparseTileSource {
        DStorageReadCommand::SparseTileRequest request;
        uint32_t tile_shape[3u]; // native texel/block shape, from the runtime resource
        size_t tile_size_bytes;  // DX = 64 KiB; Vulkan = actual resource stride
    };

    using Source = luisa::variant<
        BufferSource, TextureSource, MultiSubresourceTextureSource, SparseTileSource>;

    enum class FileWriteMode : uint8_t { Fixed = 0, Grow = 1 };
    struct FileDestination {
        uint64_t handle;
        size_t offset_bytes;
        size_t size_bytes; // fixed capacity; Grow uses required source bytes
        FileWriteMode mode{FileWriteMode::Fixed};
        // Shared frontend control block of `handle`.  Factories always
        // populate it, so the command/descriptor/batch keeps it alive
        // through backend completion; a manually built destination
        // without it is rejected by validation (fail closed).
        luisa::shared_ptr<DStorageFileControl> control;
    };
    struct AppendFileDestination {
        uint64_t handle;
        size_t size_bytes; // required source bytes
        luisa::shared_ptr<DStorageAppendReceipt> receipt;
        luisa::shared_ptr<DStorageFileControl> control;
    };
    struct MemoryDestination { uint64_t handle; size_t offset_bytes; size_t size_bytes; };
    struct RawMemoryDestination { void *data; size_t size_bytes; };

    using Destination = luisa::variant<
        FileDestination, AppendFileDestination, MemoryDestination, RawMemoryDestination>;

    // source(), destination(), cancellation_tag(), set_cancellation_tag()
    // required_destination_size_bytes(), effective_transfer_size()
    // texture_download_mode(), flags(), including FlushOnCompletion
};
```

Reusing read request structures preserves one buffer/texture ABI. Their comments become “external file/host layout” without changing old read behavior. Sparse download adds shape/stride metadata because the read request alone cannot describe a portable output tile.

No compression field is added to writes. Manually constructed commands still receive full runtime validation; an unsupported variant is never reinterpreted as a buffer.

### Required sizes

- `BufferSource`: exactly `size_bytes` from the selected source view.
- `TextureSource`: `dstorage_texture_source_size(storage, size, layout, row_pitch, slice_pitch)` using checked arithmetic.
- Mip chain: `dstorage_multi_subresource_source_size(...)`, packed in ascending level order. `Custom` plus mip chain is rejected because the existing structure has no per-level custom pitches.
- `SparseTileSource`: checked `tile_count.x * tile_count.y * tile_count.z * tile_size_bytes`. `tile_shape`, `tile_size_bytes`, storage, mip, and grid range must match the actual sparse resource.
- A zero-byte buffer request is a no-op. Zero-extent texture/mip/sparse requests are rejected explicitly.
- Fixed destinations smaller than required are construction-time assertions where known and always runtime errors. Larger fixed-destination tails remain unchanged. Raw destinations require non-null storage for nonzero writes.
- Check overflow in offset + size, tile products, pitch × rows, mip totals, and reservation-frontier addition before any backend work.

## 2. Positioned growth and append command semantics

### Reservation sequence

Each writable file control block contains:

- `committed_size`: logical EOF exposed to `DStorageFile::size_bytes()` and new read views;
- `reserved_size`: upper frontier allocated to submitted growing/append commands;
- a growth sequence number and contiguous completion/commit watermark;
- a failure flag and synchronization for same-file reservation;
- physical allocation metadata independent of logical size.

At submission, the backend performs a short reservation transaction without waiting for GPU or file I/O:

1. Validate access, arithmetic, strict alignment, and prior growth failure.
2. For `Grow`, save `old_reserved = reserved_size`, compute `end = offset + required_bytes` and `frontier_after = max(old_reserved, end)`, then advance `reserved_size` to that frontier. Record both the actual data range and `fill_range = [old_reserved, frontier_after) - data_range`. The fill range is empty when the frontier does not advance. It never includes bytes below `old_reserved` or any earlier reservation.
3. For append, assign `offset = reserved_size`, compute `frontier_after = offset + required_bytes`, advance to that frontier, store the offset in the receipt, and mark it `Reserved`.
4. Attach the file's growth sequence and enqueue metadata preparation. Cancellation before this step leaves no reservation or receipt offset.

Same-stream reservations follow record order. Same-file cross-stream reservations are atomic but ordered only by actual submission scheduling. Applications needing deterministic cross-stream placement use events.

### Data and commit sequence

- Metadata preparation ensures the OS file can hold every reserved range before its first write. Newly exposed gaps read as zero. Physical `growth_quantum_bytes` reservation may run ahead but never changes `committed_size` by itself.
- A fixed overwrite entirely below `committed_size` needs no growth sequence and can pipeline normally. A growing/append write completes its actual data and any fill range, then marks its growth sequence complete.
- The file coordinator processes growth sequences in reservation order. After a sequence's actual data **and fill range**, every predecessor, and required metadata complete, it commits `committed_size = max(committed_size, sequence.frontier_after)`. The fill range covers only newly reserved gaps, so it cannot erase an earlier append/write. The frontier still commits a positioned gap instead of leaving the watermark stuck at the first data byte. A later append may finish early, but its receipt and the public file size cannot become `Complete` ahead of an earlier unfinished growth.
- The frontend primitive is only `DStorageFileControl::commit(frontier_after)`. It is monotone (`max`) and publishes the frontier it is given, but it does **not** wait for, observe or sequence other growth sequences: a later sequence that commits first would still expose EOF beyond an unfinished predecessor. The predecessor ordering above is therefore enforced by this coordinator, never by the primitive, and phase 02's implementation must call it only for a sequence whose predecessors have completed.
- An unordered batch reserves every entry before zeroing or I/O reordering. Append entries have disjoint data and empty fill ranges by construction. Positioned growing entries participate only when every resolved **data and fill range** is disjoint from every other entry's data/fill ranges. This rejects reverse-positioned growth whose earlier zero-fill gap would cover a later entry's data; ordered execution instead serializes that data/fill hazard.
- Once all ranges are known, independent nonoverlapping writes may run in parallel even in an ordered batch. “Ordered” constrains overlapping destinations, not unrelated I/O completion.
- A short write/error/cancellation after reservation marks that growth sequence failed. The committed watermark stops before it, subsequent growth on that handle fails closed, and dependent receipts become `Failed`. There is no hidden rollback or zero-fill repair pass.
- `FlushOnCompletion` includes file data and logical-size metadata before the final event/receipt completion.

## 3. Batched writes

Mirror the read batch representation:

```cpp
struct DStorageWriteDesc {
    DStorageWriteCommand::Source source;
    DStorageWriteCommand::Destination destination;
    DStorageTextureDownloadMode texture_download_mode{Auto};
    DStorageWriteFlags flags{None};
};

enum class DStorageWriteBatchFlags : uint32_t {
    None = 0u,
    UnorderedDestinations = 1u << 0u,
    FlushOnCompletion = 1u << 1u
};

class DStorageWriteBatchCommand : public CustomCommand {
    luisa::vector<DStorageWriteDesc> _requests;
    DStorageWriteBatchFlags _flags{DStorageWriteBatchFlags::None};
    uint64_t _cancellation_tag;
};
```

`DStorageWriteBatchFlags` is independent of the existing read-batch enum; read bits and values do not change. Single writes use `DStorageWriteFlags` for their flush choice. `DStorageWriteBatchBuilder` owns the vector and supports `reserve`, `clear`, positioned/fixed/append destinations, `set_tag`, `set_unordered`, flush selection, and `build`.

Ordering and cancellation:

- Default overlapping writes retain descriptor order. Independent ranges may overlap in execution where the backend can prove no hazard.
- `UnorderedDestinations` promises that every resolved final destination byte range is disjoint. Source ranges may overlap. This enables native cuFile batches, parallel staged writes, and aggressive copy coalescing.
- The validator/backend checked overlap key of a registered destination is `(destination file control-block handle, resolved offset, size)` for each data and zero-fill range; wrapper copies of one handle share that key. A raw host destination participates with its absolute address interval `[p, p + size)` (checked address arithmetic), so two different pointers that cover the same bytes are reported in an unordered command. A registered host destination whose CPU base is known carries both handle and address identities, which also detects raw/registered and differently handled aliases of one allocation. Aliasing between independently opened handles of one OS file, or between registered host handles whose CPU addresses are unknown, remains an explicit caller obligation: OS identity probing and device-wide range coordination are not part of batch validation.
- `UnorderedDestinations` is a promise **inside one batch command**, not across the commands of a dispatch. The checked range set is command-scoped and its policy is fixed at construction (ordered or unordered), so mixed ordered/unordered records are unrepresentable. Ordered records chain any data/fill overlap; an unordered command rejects it among its own entries. Two separate commands - ordered or unordered, in either order - may write the same ranges; stream record order then decides which write lands last.
- Append/grow planning is simulated per dispatch by `DStorageWriteReservationCursor`: it seeds each file from the pre-reservation state on first use and, after every successful growing/append plan, advances only its own tentative frontier. Two 256-byte appends from `reserved = 1024` therefore plan at 1024 and 1280, and an append after a grow starts at the grow's frontier. No `DStorageFileControl` is reserved, zeroed or committed by validation.
- Host overlap uses registered/raw ranges when known. GPU source ranges are reads and may overlap each other.
- Cancellation is best-effort. Before reservation it drops the request cleanly; after reservation a canceled growing request follows the failed-growth rule. Partial output is never rolled back.

## 4. External texture and sparse layouts

`DStorageTextureLayout` describes external bytes in either direction:

| Layout | External byte contract |
|---|---|
| `RowPitchAligned256` | Every row/block row starts at a 256-byte boundary; slices are contiguous |
| `Tight` | Row pitch = tight block-row bytes; slice pitch = row pitch × block rows |
| `Custom` | Caller row/slice pitches; zero falls back to tight values; not valid for mip chains |

For Vulkan, `VkBufferImageCopy2::bufferRowLength` and `bufferImageHeight` are **texel units**, not blocks or bytes. For compressed data:

- `block_bytes = pixel_storage_size(storage, {block_width, block_height, 1})`;
- `rowLength = (row_pitch_bytes / block_bytes) * block_width`;
- `imageHeight = (slice_pitch_bytes / row_pitch_bytes) * block_height`.

The **plan** contract of a `Custom` layout is only: nonzero extent, a legal enum value, explicit pitches only for `Custom`, `row_pitch_bytes >= tight row pitch`, and `slice_pitch_bytes >= row_pitch_bytes * block_rows` (checked arithmetic). It deliberately does **not** require `row_pitch_bytes % block_bytes == 0`, `slice_pitch_bytes % row_pitch_bytes == 0`, or 256-byte alignment: those are native Vulkan/D3D12 copy constraints, not properties of the external bytes. A backend whose native copy cannot express a legal custom layout (non-integral block pitch, non-integral row count, alignment) issues a **tight GPU copy plus one host re-pitch** instead of rejecting the request; plan-level rejection is reserved for requests that cannot describe the bytes at all. Discriminating valid cases: BC1 16x8 with `row_pitch_bytes = 34` (tight is 32, not block-integral) and BYTE4 16x8x2 with `slice_pitch_bytes = 600` (packed slice is 512, not a row multiple).

**Texture output padding is zero.** Backends may zero only padding, use a reusable zero page in vectored output, or zero staging before copy. Whole-file/host tests compare padding and benchmarks isolate its cost.

### Sparse-tile output

The sparse source describes a box in the resource's logical tile grid, not a texel box:

- Validate `tile_offset + tile_count` against the mip's tile grid using the same planning helper as `SparseImage`/`SparseVolume` tile operations. Reject mip-tail regions that the standard grid contract cannot describe.
- Output tiles are x-fastest, then y, then z. Each has the resource's explicit `tile_size_bytes` stride: 64 KiB on DX, the driver-reported resource value on Vulkan. The layout is deterministic for `DStorageSparseTileLayout`, not a universal cross-backend format.
- A full tile contains tight actual-native-tile-shape rows in the resource-layout-defined linear representation. Edge tiles remain full-stride; out-of-mip texels and all remaining representation padding are zero. The caller preserves layout metadata with the raw bytes.
- DX uses `CopyTiles` with `D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER` plus format-specific native tile-shape planning. Vulkan emits one or more `vkCmdCopyImageToBuffer2` regions per native tile shape and explicitly zeroes edge/padding areas.
- If a tight full-tile footprint does not fit the advertised stride, the shape is confused with tile-grid dimensions, or sparse copy restrictions prevent the defined output, reject that shape/format in capability and dispatch checks. Existing 64 KiB sparse-upload round trips are guaranteed only when the existing input contract and shape match.
- Every tile must remain mapped for the entire copy. Mapping changes and producer writes on another stream require events. Validation records the exact tile box; native residency trackers are consulted where available. Unsupported/unproven residency fails rather than silently returning arbitrary bytes.

## 5. Direction, access, and resource enforcement

Enforcement occurs at three levels:

1. **Construction:** file/host access, source bounds, fixed destination capacity, growth arithmetic, texture/sparse layout, const-originated memory, and forced modes where known. Download-only host memory cannot be an upload source.
2. **Validation layer:** an `Upload` stream registers read UUIDs; a `Download` stream registers write UUIDs. Store file access, host-memory usage, and the file control-block handle in `RWResource`. Before forwarding, validate the pre-reservation request and every range already known; the validation layer does not participate in later backend reservation.
3. **Backend dispatch:** independently check UUID, stream direction, resource access/usage, ranges, tile metadata, and growth state before emitting work. Immediately after reservation, the backend rechecks resolved offset+size arithmetic, fixed/grow/append rules, access, and unordered disjointness before any metadata/GPU/I/O operation. Wrong-direction commands produce `LUISA_ERROR_WITH_LOCATION` naming the command and stream type.
   A file destination whose `control` is null or names a different handle (`has_file_control() == false`) is rejected by validation and dispatch: without the frontend control block neither access nor growth/commit state can be verified, so a manually built destination is fail-closed.

`DStorageExt::create_stream` checks `supports_download` before backend creation. Default/upload-only backends reject `Download` without requiring accidental support in Metal. Forced native, sparse, alignment, and strict-direct failures are runtime errors, not silent fallbacks.

### Usage and hazard tracking

For `DStorageWriteCommand`:

- Buffer source: registered `BUFFER`, `Usage::READ`, exact byte range.
- Texture/mip source: registered `TEXTURE`, `Usage::READ`, exact mip/region range.
- Sparse source: a registered **sparse** texture, `Usage::READ`, exact mip/tile box and residency dependency. Validation registers a sparse texture with the existing `TEXTURE` resource tag plus an `is_sparse` flag, so a sparse branch requires the tag *and* the flag (a normal texture is rejected as a sparse source) without changing any existing texture check. The **effective** source stride (`tile_size_bytes`, or the 64 KiB contract when it is 0) must equal a known nonzero resource stride, so stride 0 cannot bypass a 128 KiB resource mismatch.
- File destination: registered `DSTORAGE_FILE`, `Usage::WRITE`, fixed/resolved data range plus any newly reserved zero-fill range and writable access.
- Pinned/owned destination: registered `DSTORAGE_PINNED_MEMORY`, `Usage::WRITE`, exact range and mutable access.
- Raw host destination: no resource handle; validate non-null for nonzero size and use the host-range tracker.

Keep existing upload validation unchanged. A download-only stream needs no cross-direction RAW/WAR state machine:

- Record write-command **sources** as reads so validation can diagnose cross-stream dependencies when resources are tracked.
- Within the download stream, order actual file/host/sparse-destination WAW hazards. GPU-source read/read sharing is harmless.
- Ordered overlapping writes are legal; unordered actual destination overlap is rejected.
- There is no same-stream upload whose CPU-consuming source could race a deferred download memcpy. That entire mixed-direction rejection path is removed.
- Separate upload/download streams and separate file handles require explicit events. The validator remains per dispatch, not a device-wide range lock.

Forward writable/growing file creation/open, stream/file info, registration, and capabilities through `lc::validation::DStorageExtImpl`.

## 6. Completion without pipeline drains or fence overtaking

A write may require GPU copy, cache invalidation, deferred memcpy/re-pitch, metadata preparation, file write, growth commit, and optional flush. It is complete only after all requested stages. Completion drives `synchronize()`, events, callbacks, retirement, queue counters, receipts, and errors.

### Operation tracking, not a global host gate

Give each submitted operation a sequence/token covering its GPU and host prerequisites:

- Maintain GPU submission watermarks and a host-consumer completion table. Out-of-order completions set operation state; a contiguous watermark advances for status/event publication.
- A later GPU copy **does not** wait merely because an earlier unrelated write is performing memcpy or file I/O. It waits only for a free slot whose prior host consumer has retired, or for a proven data hazard.
- Host writers serialize only overlapping ranges in the same file/host destination. Independent files/ranges use available I/O concurrency.
- Native CUDA batch completion is bridged back to CUDA with a **device-visible** 64-bit progress word and `cuStreamWaitValue64(..., CU_STREAM_WAIT_VALUE_GEQ)` **only when later native work actually depends on that batch**. Allocate the word with `cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP)` plus `cuMemHostGetDevicePointer`, or use device/managed memory; an ordinary pinned host pointer is insufficient. Probe API/device support and a smoke wait before enabling the bridge. It is not inserted after every staged write.
- Vulkan's host-only timeline and DX's host-only `ID3D12Fence` are signaled by host coordinators, never GPU copy queues. They represent ordered host publication; slot credits and per-range dependency chains provide the actual backpressure/hazard waits.
- Backpressure never holds a lock required by a completion worker. Workers must always retire slots independently of a blocked submitter.

### Public events are ordered host-deferred records

Add a real native `signal_from_host(value)` path for each event implementation (Vulkan `vkSignalSemaphore`, CUDA's imported semaphore/notification path, DX `ID3D12Fence::Signal`) plus finished-watermark/wakeup handling.

A signal after host-consuming work becomes an ordered host-deferred record containing its event/value and all GPU/native/I/O/growth prerequisites. Its expected value is marked at submission so later waits are legal, but the native fence is not signaled early.

**Monotonicity rule:** while any host-deferred value is pending on an event, every later signal on that event—on any stream—is also host-deferred with its own prerequisites. Values must increase. A device/event coordinator holds event references and publishes records in value order after prerequisites and preceding values complete. A later GPU signal can never overtake an earlier host value, become a no-op below a D3D12 fence's current value, or violate Vulkan timeline rules.

This preserves `writeA << event.signal(1) << writeB << event.signal(2)` even if independent write B finishes first. Execution may overlap; event publication remains ordered. Once records drain, ordinary native signals may resume. Internal CUDA dependency waits do not require a matching Vulkan ICD even though public CUDA events retain the existing event-creation requirement.

Native `cuFileWriteAsync` and GPU-only pinned downloads use ordinary native signals when no host-deferred event is pending. `Wait(event)` before a write attaches to its first GPU/native operation; host-native batch workers explicitly wait the corresponding readiness token.

## 7. Errors, flushing, and flow control

Reuse `DStorageErrorRecord`, callbacks, cancellation tags, native error codes, and queue accounting. Add `bytes_transferred` and file offset/receipt identity where useful. A short write is `IoError` or a distinct `ShortWrite`, never success.

Wrong direction/access/layout, unsupported sparse/native mode, illegal growth (including growth/append on pinned memory), invalid residency, and strict alignment failures are runtime-contract errors. Asynchronous OS/driver/write errors use the recoverable callback when installed and fail-loud behavior otherwise.

Define `DStorageWriteFlags::{None, FlushOnCompletion}` and an equivalent batch flush choice without changing read flags. Flush executes after bytes/growth metadata and before event/receipt publication. Ordinary completion does not promise crash durability.

`download_queue_capacity` bounds outstanding readback/I/O work. Native CUDA writes use native limits where exposed. Queue status remains a logical count across GPU and host stages; growing bytes remain pending until commit. Slot acquisition waits for credits rather than allocating without limit or synchronizing the entire stream.

## 8. Implementation status (phase 02: command + frontend + validation slice)

Phase 02 landed the command contract, the shared checked planning and the
validation/registration of the write direction. It deliberately landed no backend
download engine and no growth/event coordinator (those stay with plans 03-07).

Implemented and host-tested (no GPU required):

- Checked planning (§1/§4). `include/luisa/backends/ext/dstorage_write_plan.h`
  provides `dstorage_checked_{add,mul}`, `dstorage_checked_address_end`,
  `dstorage_checked_texture_source_size`,
  `dstorage_checked_multi_subresource_source_size`,
  `dstorage_check_texture_write_layout` (explicit pitch outside `Custom`, custom
  row pitch below the tight row, custom slice pitch below
  `row_pitch * block_rows`, `Custom` + mip chain, zero extent, unknown layout
  value - and *no* block-integral/row-integral requirement, see §4),
  `dstorage_check_multi_subresource_write_layout` (called before any level is
  iterated, so a hostile `level_count` cannot drive a loop or a size product),
  `dstorage_check_sparse_tile_write_layout` (zero shape/count, tight tile
  footprint above the advertised stride, wrapped product) and
  `dstorage_check_sparse_tile_grid` (the same tile-grid rule as
  `detail::plan_sparse_texture_tile_region`). `dstorage_check_write_source()`
  factors the checked size/layout of one `DStorageWriteCommand::Source` and is
  shared by the planner and by `DStorageDeviceView::_set_source()`, so an
  overflowing/self-contradictory source can never become a small, believable
  `_required_bytes` at construction time either. `dstorage_plan_write()` resolves
  one request into a `DStorageWritePlan`: required/data bytes, resolved offset,
  frontier, and the `[old_reserved, min(offset, frontier))` zero-fill gap. It is
  pure: it never reserves, zeroes or commits. Rejections are enumerated in
  `DStorageWriteReject` (`ZeroExtentSource`, `SourceSizeOverflow`,
  `CustomLayoutMipChain`, `InvalidTextureLayout`, `InvalidSparseLayout`,
  `SparseTileOutOfRange`, `DestinationTooSmall`, `DestinationOffsetOverflow`,
  `MissingFileControl`, `DestinationNotWritable`, `FixedBeyondCommitted`,
  `GrowthFailed`, `MissingAppendReceipt`, `DestinationSizeMismatch`,
  `NullRawDestination`, `InvalidDestinationHandle`, `AppendReceiptNotPending`,
  `RawAddressOverflow`, `InvalidFileWriteMode`). A zero-byte buffer request is a `no_op` that reserves
  nothing; zero-extent texture/mip/sparse requests are rejected.
- Fail-closed destination structure (§2/§3/§5). A fixed file write may not extend
  EOF. A growing/append destination must be *known*, must record its own handle
  (`state.handle == destination.handle`; `invalid_resource_handle` is **not** a
  wildcard) and must not name an invalid handle at all, and its recorded size must
  equal the source size. An append additionally requires a non-null receipt whose
  `size_bytes()` matches the append size and which is still `pending()`: a receipt
  publishes exactly one reservation, so an already reserved/completed/failed one is
  `AppendReceiptNotPending`. These *structural* checks (control-block identity,
  receipt presence/size/state, granted access) run before the no-op shortcut, so an
  unverifiable destination stays fail-closed even for a zero-byte request. A raw
  destination whose `data + size` wraps the address space is `RawAddressOverflow`
  instead of a tiny, believable interval.
- Destination state (§2/§3/§5). `DStorageWriteDestinationState` snapshots access,
  committed size, reservation frontier, growth failure and the handle it was read
  from; `dstorage_write_destination_state(DStorageFileControl const &)` and the
  convenience `dstorage_plan_write(command|desc)` overloads live in
  `dstorage_ext.hpp`, where the complete control type is available. A destination
  whose control block is null *or belongs to another handle* is rejected.
- Reservation frontier simulation (§2/§3). `DStorageWriteReservationCursor` keeps
  the tentative per-file frontiers of **one dispatch** in stream record order: it
  seeds each file from the supplied pre-reservation state on first use, plans
  against that tentative frontier, and after each successful growing/append plan
  advances only its own cursor to `plan.frontier_after_bytes`. It never mutates a
  real `DStorageFileControl`, so validation does not reserve, zero or commit
  anything. The pure single-request `dstorage_plan_write()` stays the backend's
  entry point. Host tests pin two 256-byte appends from `reserved = 1024` planning
  at 1024/1280 (frontiers 1280/1536), grow-then-append starting at the grow's
  frontier, and fixed/poisoned plans leaving the cursor alone.
- Overlap policy (§3/§5), command-scoped. `DStorageWriteRange`/`DStorageWriteRangeSet`
  implement the documented key `(destination identity, offset, size)` over data *and*
  zero-fill ranges. The set is constructed per command with its policy fixed
  (`unordered` or not), so mixed ordered/unordered records are unrepresentable:
  an unordered command rejects an overlap among its own entries, an ordered one
  never does, and two separate commands - in either order - may write the same
  ranges (stream record order decides the winner). A raw host destination has no
  handle and participates with its absolute address interval `[p, p + size)`, so
  two different overlapping pointers are reported. Registered host destinations
  record their CPU base in `RWResource` when available and carry both handle and
  address identities, so raw/registered and differently handled aliases of one
  allocation are checked too. Independently opened OS-file handles and unknown
  host addresses remain explicit caller obligations.
- Construction-time checks (§1/§5). `DStorageDeviceView` region/volume constructors
  assert per-axis `offset <= mip && size <= mip - offset` (no `uint32` addition),
  `mips()` asserts `first_level <= mip_levels && level_count <= mip_levels -
  first_level`, and the static `tiles()` factories assert
  `dstorage_check_sparse_tile_grid()` over the resource's base extent, tile shape
  and mip count.
- Direction, access and registration (§5). `lc::validation::DStorageExtImpl`
  registers `DSTORAGE_READ`/`DSTORAGE_READ_BATCH` for an `Upload` stream and
  `DSTORAGE_WRITE`/`DSTORAGE_WRITE_BATCH` for a `Download` stream, and records the
  direction on the validation `Stream`, so a wrong-direction command fails closed
  at the stream's custom-command check. `lc::validation::Stream` validates a write
  in `custom()`: source handles must be valid (only a zero-byte buffer source may
  omit one and stay a no-op), buffer ranges are checked, texture/mip storage must
  match the registered texture format, mip layout/`level_count` is validated
  before any level is iterated, and a sparse-tile source must be a **sparse**
  texture (`TEXTURE` tag + `Texture::is_sparse()`, set by
  `Device::create_sparse_texture()`) whose tile shape, *effective* stride, mip and
  tile box all agree. The destination is checked against the shared plan
  (cursor-aware) before its data/fill ranges are marked `Usage::WRITE` and
  recorded in the command's own range set. The shared texture-region bound check is
  per-axis and overflow-safe. The file access/mutability recorded in `RWResource`
  is enforced, and pinned host destinations must be `Download`/`Bidirectional`; the
  recorded host size (`RWResource::dstorage_host_size()`) bounds the range and
  `RWResource::dstorage_host_ptr()` supplies the optional absolute overlap
  identity. A known host state must also belong to the destination handle, and an
  unknown `FileWriteMode` is rejected instead of being treated as `Fixed`.
- Fail-loud default dispatch (§5). No backend claims a download engine, so a
  write command is rejected before any work: the validation registration refuses
  the wrong direction, and the backends' existing custom-command paths refuse
  unknown UUIDs. DX's DirectStorage queue now names the write UUIDs explicitly
  instead of reporting a generic "not a DStorage command". No backend implements a
  dummy successful write.
- Diagnostics. A rejected write reports the plan's reject name plus the source's
  own checked size (and whether it overflowed `size_t`), never a
  `plan.data_size_bytes` that was not assigned yet.
- Tests. `src/tests/unit/ext/test_dstorage_write_plan.cpp` pins the appended UUID
  values/names, the checked sizes against the read-path helpers, every layout/mip/
  sparse rejection (plus the plan-legal custom pitches BC1 16x8/34 and BYTE4
  16x8x2/600), fixed/grow/append planning (capacity, EOF, frontier, gap geometry,
  zero-byte no-op), the fail-closed destination state (missing/foreign/unrecorded
  handle, invalid destination handle, missing/wrong-size/already-reserved receipt,
  null and wrapping raw destination), the command-scoped ordered/unordered overlap
  policy (handle keys *and* raw address intervals), the reservation cursor, and the
  batch representation/builder. It is host-only (no device, driver or file) and
  runs in every configuration.

Verification actually performed (Windows x64, `release` xmake configuration):

- `python scripts/check_cpp_syntax.py` on `src/backends/validation/stream.cpp`
  (0 errors; the 3 `unused-includes` warnings are pre-existing) and on
  `src/tests/unit/ext/test_dstorage_write_plan.cpp` (0 errors, no warnings);
  all edited C++ was run through the repository `.clang-format`.
- `xmake build test_dstorage_write_plan test_dstorage_public_api
  test_dstorage_stream_option test_dstorage test_resource_ref_count
  lc-validation-layer lc-backend-dx lc-backend-cuda lc-backend-vk`: all build ok.
- Host tests, all passing: `test_dstorage_write_plan` (381 assertions in 28
  cases), `test_dstorage_public_api` (2086 assertions in 20 cases), and
  `test_dstorage_stream_option` (39 assertions in 5 cases).
- Existing device regression tests, all passing on the RTX 4080 SUPER:
  `test_dstorage dx` (305 assertions), `test_dstorage vk` (310 assertions),
  `test_dstorage cuda` (250 assertions), and `test_resource_ref_count dx`
  (363 assertions in 10 cases).
- **Not** verified end-to-end: no backend advertises `supports_download`, so no
  download stream can be created and no `DSTORAGE_WRITE` request can reach a
  device. The write path is compiled and host-unit-covered only; there is no
  end-to-end download validation result to report, and nothing here claims one.

Deliberately deferred (unchanged design; each is a backend-plan item):

- Reservation at submission, growth-sequence ordering, zero-fill execution, commit
  publication, receipt completion, flush ordering and the completion/event
  coordinator (§2, §6, §7) - the frontend primitives and the checked plan exist,
  nothing calls `reserve_*`/`commit` yet.
- Backend execution of `DSTORAGE_WRITE`/`DSTORAGE_WRITE_BATCH` (CUDA/Vulkan/DX),
  sparse-tile copies, `HostImageCopy`, multi-subresource downloads and
  `download_queue_capacity` flow control.
- Capability advertisement: `supports_download` and `supports_sparse_download` stay
  false everywhere, so a Download stream still cannot be created in practice; the
  validation-layer write path is therefore compiled and unit-covered but not
  exercisable end-to-end until plan 03/04/05 lands a download engine.
