# Public API Design

## 1. Stream direction and I/O selection

Append new fields **after every existing field** of `DStorageStreamOption`. Existing aggregates such as `DStorageStreamOption{DStorageStreamSource::FileSource, staging_bytes}` must continue to compile with their old meaning.

```cpp
enum class DStorageStreamType : uint8_t {
    Upload = 0,
    Download = 1
};

enum class DStorageFileIOMode : uint8_t {
    Auto = 0,       // prefer native download I/O, otherwise documented staging
    Native = 1,     // require native file writes; never silently stage
    HostStaged = 2  // force readback + host file I/O
};

enum class DStorageUploadFileIOMode : uint8_t {
    Legacy = 0,     // preserve the backend's existing upload route
    Auto = 1,       // allow a measured native/staged choice
    Native = 2,     // require native file reads for file-to-device requests
    HostStaged = 3  // force positional reads + upload ring where supported
};

struct DStorageStreamOption {
    // Existing fields and their order/default meanings stay unchanged:
    DStorageStreamSource source{DStorageStreamSource::FileSource};
    size_t staging_buffer_size{default_staging_buffer_size};
    bool supports_hdd{false};
    DStoragePriority priority{DStoragePriority::Normal};
    uint32_t queue_capacity{0u};

    // Appended fields:
    DStorageStreamType type{DStorageStreamType::Upload};
    DStorageFileIOMode download_file_io_mode{DStorageFileIOMode::Auto};
    DStorageUploadFileIOMode upload_file_io_mode{DStorageUploadFileIOMode::Legacy};
    size_t download_staging_buffer_size{0u}; // 0 = backend default
    uint32_t download_queue_capacity{0u};    // 0 = backend default operation depth
    size_t download_chunk_size{0u};          // 0 = backend default; staged/copy chunk target
    uint32_t download_ring_slots{0u};        // 0 = backend default; bounded by memory budget
    bool page_aligned_io{false};
    bool require_hardware_direct_io{false};
};
```

Rules:

- The enum has no mixed-direction value. `Upload` accepts read commands only; `Download` accepts write commands only. Applications use separate streams and events for file/device round trips.
- `source`, `staging_buffer_size`, and `queue_capacity` retain their upload semantics. Download limits are independent; the old native DirectStorage queue depth is never reinterpreted as a host-ring size.
- `source` restricts upload origins only and is ignored by a download stream, whose destinations may be files or host memory. Upload-only options on a download stream are either ignored by documented rule or rejected when contradictory; they never allocate an unused upload engine.
- `download_file_io_mode` applies only to `Download`; `upload_file_io_mode` applies only to file-backed `Upload`. Native download support must not change the default `Legacy` upload route, especially CUDA mmap/pinning behavior.
- On CUDA, `Legacy` retains mmap/pinning/positional-read/nvCOMP behavior. `Auto` may select cuFile after negotiation and measurements. `Native` requires cuFile for eligible file-to-device requests and rejects ineligible host destinations or sparse commands instead of silently using mmap. `HostStaged` forces the positional-read pipeline.
- Upload mode support is direction-specific: on DX, upload `Legacy`/`Auto`/`Native` select native DirectStorage reads and upload `HostStaged` is unsupported unless separately added; on Vulkan, upload `Legacy`/`Auto`/`HostStaged` select the existing transfer/staging path and upload `Native` is unsupported. Download `Auto`/`HostStaged` remain valid on both. These modes never claim a native capability the platform lacks.

| Backend | Upload `Legacy` | Upload `Native` | Upload `HostStaged` | Download `Native` | Download `HostStaged` |
|---|---|---|---|---|---|
| DX | DirectStorage | DirectStorage | Unsupported | Unsupported | D3D12 + Win32 |
| Vulkan | Existing transfer/staging | Unsupported | Existing transfer/staging | Unsupported | Vulkan readback + OS I/O |
| CUDA | mmap/pinning/positional fallback | cuFile where eligible | Bounded positional-read ring | cuFile where eligible | Bounded D2H + OS I/O |
- `DStorageExt::create_stream` performs a generic direction/capability guard before backend creation, so upload-only backends fail closed. Each backend repeats direction checks at dispatch because validation is optional.
- `Native` download mode means native **file** I/O (`cuFileWriteAsync` or native cuFile batch on CUDA). It does not promise that a raw host pointer is DMA-visible.
- `require_hardware_direct_io` applies to the stream's selected file direction and is stricter than `Native`: compatibility mode is insufficient. CUDA requires native driver/stream support, a supported filesystem, direct-I/O open mode, successful native handle registration without a compatibility descriptor, and disabled compatibility fallback. DX upload may use its proven DirectStorage/BypassIO path; Vulkan upload and DX/Vulkan download reject the option. If proof is unavailable per file/direction, strict mode fails.
- `page_aligned_io` promises that every native file/device offset and byte count is 4 KiB aligned. CUDA adds `CU_FILE_STREAM_PAGE_ALIGNED_INPUTS`; staged backends may use it for direct/unbuffered OS I/O. Violations fail loudly. Combining strict hardware-direct I/O with `HostStaged` is contradictory and errors.
- Backends without download support reject `Download` at stream creation. Existing `Upload` behavior is unchanged.

On upload streams, legacy `queue_capacity` retains its existing meaning and download-only fields are ignored. On download streams, `queue_capacity` is ignored; `download_queue_capacity` bounds operations, while `download_ring_slots`, `download_chunk_size`, and `download_staging_buffer_size` bound geometry/memory. `DStorageQueueStatus.available_slots` reports native upload capacity for upload, free readback/I/O credits for staged download, and native/logical capacity for CUDA native writes. Existing upload-sentinel behavior is not retroactively changed. Process-wide `DStorageConfig::io_threads` is configured before stream creation; per-stream geometry never silently overrides that worker budget.

## 2. Writable, growing files

Preserve `open_file(path)` exactly: read-only, existing file, and an empty file remains invalid on that legacy overload. Add access to the option-aware overload and a separate creation API:

```cpp
enum class DStorageFileAccess : uint8_t {
    ReadOnly = 0,
    WriteOnly = 1,
    ReadWrite = 2
};

struct DStorageFileOpenOption {
    bool sequential_access{true};
    bool bypass_os_cache{false};
    bool allow_full_mmap{false};
    DStorageFileAccess access{DStorageFileAccess::ReadOnly}; // appended
    size_t growth_quantum_bytes{0u};                         // appended allocation hint
};

struct DStorageFileCreateOption {
    bool sequential_access{true};
    bool bypass_os_cache{false};
    bool preallocate{false};
    size_t growth_quantum_bytes{0u}; // physical reservation hint, not logical size
};

// Keep the existing one-argument overload and forward it to ReadOnly defaults.
DStorageFile open_file(string_view path) noexcept;
// Keep this overload without a default argument so open_file(path) is not ambiguous.
DStorageFile open_file(string_view path,
                       const DStorageFileOpenOption &option) noexcept;
DStorageFile create_file(string_view path, size_t initial_size_bytes,
                         const DStorageFileCreateOption &option = {}) noexcept;
```

`create_file` creates or truncates/resizes to exactly `initial_size_bytes`; subsequent new write APIs may grow it. Use `open_file(..., ReadWrite)` for non-destructive access. A zero-length writable file is valid, including zero-length views and append/growing writes, whether returned by `create_file(path, 0)` or opened from an existing empty file with `WriteOnly`/`ReadWrite`. This does not relax the legacy read-only empty-file rule. `FileCreationInfo::valid()` remains handle-based.

Access and size are shared state, not values trapped in one wrapper copy:

- `FileCreationInfo` carries `DStorageFileAccess`.
- The backend's *granted* `FileCreationInfo::access` is authoritative: the option-aware `open_file()` rejects (and closes) a handle whose grant does not cover the request, `create_file()` rejects a non-writable grant instead of widening it, and the control block records the granted value. The legacy `open_file(path)` overload forces `ReadOnly` whatever a backend leaves in the legacy record.
- `DStorageFile` stores a shared control block containing access, an atomic committed logical size, a reservation frontier, growth failure state, and the backend handle. Wrapper copies observe the same growth.
- Write commands and descriptors retain that control block (a `luisa::shared_ptr` in every file/append destination, populated by the single and batch factories) through backend completion, so closing the last `DStorageFile` wrapper right after dispatch cannot lose the access/growth state a later commit updates. A manually built destination without a matching control block is fail-closed for validation (`has_file_control()`).
- `DStorageFile::size_bytes()` returns the **committed** logical size. It is unchanged for existing read-only files. Add `reserved_size_bytes()` for diagnostics; reserved bytes are not readable through new views until committed.
- `DStorageFileView` stores access/writability and its existing immutable offset/size. It exposes `is_writable()`. Its bounds never expand after creation.
- Mutable `pin_memory(void *, size)` marks its view writable; the `const void *` overload remains upload-only. `DStorageHostMemory` stores its usage.
- `lc::validation::RWResource` retains access/usage so validation does not depend on backend interpretation.
- The access-bearing virtual `open_file_handle(path, option)` must not silently forward writable opens to the legacy read-only overload. Its default forwards only `ReadOnly`; other access returns invalid with a diagnostic. Add explicit create/stream-info/file-info/registration virtuals with conservative defaults.

### Positioned overwrite and transparent growth

The new write API distinguishes fixed views from growing file destinations:

```cpp
file.copy_from(device_source);                 // positioned at 0; may grow
file.copy_from(offset_bytes, device_source);   // positioned; may grow
file.view(offset, size).copy_from(device_source); // fixed view; never grows

device_view.copy_to(file);                     // same as file.copy_from
device_view.copy_to(file_view);                // fixed view; never grows
```

Contract:

- A write copies the full device-source request. A short fixed destination is an error, never a truncated transfer. A larger fixed destination leaves its tail unchanged.
- `file.copy_from` and `file.copy_from(offset, ...)` reserve `frontier_after = max(current_reserved_size, offset + required_bytes)`. Each operation that extends or overwrites uncommitted growth receives a growth sequence containing that frontier. Let `old_reserved` be the frontier immediately before this reservation. Its zero-fill range is `[old_reserved, frontier_after)` **minus its actual data range**; it is empty when no new frontier is reserved. It never zero-fills below `old_reserved` or bytes owned by an earlier reservation. When all growth sequences through that operation complete, commit sets `committed_size = max(committed_size, frontier_after)`, so the gap cannot stall the watermark forever.
- Zero-fill ranges participate in hazard tracking exactly like data writes. Ordered operations serialize any data/fill overlap. An unordered batch is legal only when every resolved data and fill range is disjoint from every other operation's data/fill ranges; reservation of the whole batch precedes this check and any zeroing.
- `file.view(offset, size)` validates against the committed size at construction and remains a fixed snapshot. It cannot be used to grow the file, even if later appends commit. A `Fixed` write whose requested range exceeds that view/committed bound is rejected at construction and again at dispatch; only `Grow`/`Append` advance EOF. Call `file.view()` again after the completion event to obtain the new whole-file view.
- Growth applies only to actual OS files. A pinned-memory `DStorageFile` destination always produces fixed `MemoryDestination` semantics bounded by the pinned range; positioned grow/append on pinned memory is rejected, and its `size_bytes()` never comes from a file-growth watermark.
- Overwriting a middle range preserves prefix/suffix bytes. Growing does not implicitly shrink a file, and there is no implicit truncate-on-close.
- `preallocate=true` requests physical initial allocation. POSIX uses `posix_fallocate` where appropriate. Windows uses allocation-info/zero-filling fallbacks; privileged `SetFileValidData` is not required.
- `growth_quantum_bytes` is a physical reservation/allocation hint used to amortize metadata work. It does not make uncommitted bytes readable, change view bounds, or license writes beyond the requested range. Zero selects the backend default.
- Read access requires `ReadOnly`/`ReadWrite`; write and growth require `WriteOnly`/`ReadWrite`.
- A `ReadWrite` file does not retain a stale whole-file read mapping on CUDA/Vulkan. Its upload side uses positional or native reads. `allow_full_mmap=true` with `ReadWrite` is rejected or downgraded with a prominent warning. Separate streams/handles still require event ordering for overlapping ranges.

### Append commands and receipts

Append is a command mode, not a mutable global file pointer read on the submitting thread:

```cpp
class DStorageAppendReceipt {
public:
    enum class State : uint8_t { Pending, Reserved, Complete, Failed };
    State state() const noexcept;
    size_t offset_bytes() const;        // valid in Reserved/Complete
    size_t size_bytes() const noexcept; // source size known at construction
    size_t committed_size() const;      // valid in Complete
};

struct DStorageAppendRequest {
    luisa::unique_ptr<DStorageWriteCommand> command;
    luisa::shared_ptr<DStorageAppendReceipt> receipt;
};

DStorageAppendRequest file.append_from(device_source) const noexcept;
```

- Reservation occurs in backend submission/encode order, not when an unsubmitted command object is manufactured. The receipt becomes `Reserved` when the backend atomically allocates `[old_reserved, old_reserved + required_bytes)` from the file's shared reservation frontier.
- Same-stream appends reserve in record order. Appends on different streams are atomic but their relative order is submission scheduling order; use events when deterministic cross-stream placement is required.
- An ordered append batch reserves descriptor ranges contiguously in descriptor order. An unordered batch still receives nonoverlapping deterministic reservations before its I/O may reorder.
- Actual file size metadata is prepared before any write to a reserved range. Each growth sequence records its `frontier_after`; completion commits that frontier only after the sequence and every predecessor finish. A positioned grow's zero-filled extension is included in that frontier, and a later fast append cannot expose a logical EOF beyond an earlier unfinished growth.
- The frontend primitive `DStorageFileControl::commit(frontier_after)` does not sequence anything: it is monotone (`max`) and publishes the frontier it is given. Calling it for a later sequence while an earlier one is unfinished would still expose EOF beyond the unfinished range, so the predecessor ordering above belongs to the backend/plan-02 coordinator, which must call the primitive only after the sequence and all predecessors completed.
- `receipt->offset_bytes()` may be read after `Reserved`; output bytes and `committed_size()` require `Complete`, normally observed after the ordered event or `synchronize()`.
- A failed growing/append operation becomes `Failed`, reports actual bytes/error, does not advance the committed watermark across the failure, and rejects subsequent growth on that handle. Already completed prefixes remain valid; reserved/physical tails and partial bytes are not transactional. Recreate it with `create_file`, or repair/truncate it outside DStorage and reopen it before further growth; recovery is never implicit.
- Append receipts use shared ownership so command destruction does not invalidate caller status. Non-append writes do not pay receipt allocation cost.
- Receipt transitions publish payload before state under one guard: a thread that observes `Reserved` also sees the reserved offset, and a thread that observes `Complete` also sees the committed size. A failed transition never publishes a reservation that did not happen (the offset of a reservation that failed later stays readable, by design).

## 3. Host destinations and usage hints

Append usage to `DStorageHostMemoryOption`; old aggregate initialization and legacy upload behavior remain intact:

```cpp
enum class DStorageHostMemoryUsage : uint8_t {
    Upload = 0,
    Download = 1,
    Bidirectional = 2
};

struct DStorageHostMemoryOption {
    bool write_combined{false}; // legacy upload hint
    bool gpu_read_only{true};   // legacy upload-only hint
    DStorageHostMemoryUsage usage{DStorageHostMemoryUsage::Upload}; // appended
};
```

- `Upload` and `Bidirectional` memory may be a `MemorySource`; `Download`-only memory may not be an upload source. Construction, validation, and backend dispatch all enforce this.
- `Download` and `Bidirectional` select CPU-readable memory. Legacy `gpu_read_only=true` applies only to `Upload`; `write_combined=true` for a CPU-read destination is rejected or downgraded with a prominent warning.
- Download memory on DX is CPU-read-only after completion. `Bidirectional` may need separate upload/readback allocations and a CPU transition on DX; zero-copy is reported only for the direction that actually has it.
- A mutable `pin_memory` range may be a download destination; a const-originated range is rejected.
- Backend-owned memory is retained through final use. Caller-pinned and raw ranges remain caller-owned and must remain alive and unread until completion.

## 4. Device-source views, textures, and sparse tiles

Introduce a lightweight, non-owning `DStorageDeviceView`, analogous to `DStorageFileView`. It manufactures commands but does not submit them:

```cpp
DStorageDeviceView{buffer_or_view};
DStorageDeviceView{image_or_volume, layout, row_pitch, slice_pitch};
DStorageDeviceView{image_or_volume, offset, size, mip, layout, row_pitch, slice_pitch};
DStorageDeviceView::mips(image_or_volume, first_level, level_count, layout);
DStorageDeviceView::tiles(sparse_image_or_volume, tile_offset, tile_count, mip);

device_view.copy_to(file_or_fixed_writable_view);
device_view.copy_to(host_memory_or_view);
device_view.copy_to(void *raw_host, size_t size);
device_view.copy_to(mutable_span);
```

No method is added to `Buffer`, `Image`, `Volume`, `SparseImage`, or `SparseVolume`, avoiding a runtime-header dependency on the extension. `DStorageFile::copy_from` continues to distinguish actual files from pinned memory through `_is_pinned_memory`.

### Texture layout

The default remains `RowPitchAligned256`, matching upload. `Tight` and `Custom` are explicit. Mip chains support `RowPitchAligned256` and `Tight`; `Custom` plus a mip chain remains rejected because `MultiSubresourceTextureRequest` has no per-level custom pitch fields. Output padding is zero.

Optional Vulkan host-image-copy selection is carried by the write command:

```cpp
enum class DStorageTextureDownloadMode : uint8_t {
    Auto = 0,
    GpuReadback = 1,
    HostImageCopy = 2
};
```

`HostImageCopy` requires `VK_EXT_host_image_copy` and errors elsewhere. The synchronous host copy runs on an I/O worker after the producer fence, never as a hidden wait on the submitting thread.

### Sparse-tile byte contract

`DStorageDeviceView::tiles` reuses `DStorageReadCommand::SparseTileRequest` as a **source** description and adds explicit layout metadata. It addresses the same logical tile grid as `SparseImage::map_tile`/`SparseVolume::map_tile`; it is not a texel-region request.

```cpp
struct DStorageSparseTileLayout {
    PixelStorage storage;
    uint32_t mip_level;
    uint3 tile_shape;       // actual native texel/block extent, not tile-grid dimensions
    size_t tile_size_bytes; // output stride; DX = 64 KiB, Vulkan = resource value
    uint3 tile_offset;
    uint3 tile_count;
};

DStorageSparseTileLayout DStorageDeviceView::sparse_layout() const;
```

- Output is packed x-fastest, then y, then z in request order. Every tile occupies exactly the resource's `tile_size_bytes()`. DX uses 64 KiB; Vulkan uses its driver-reported sparse block/alignment value, which must not be assumed to be 64 KiB.
- Inside a full tile, bytes use a deterministic **resource-layout-defined** linear representation: tight texel/block rows of the actual native tile shape, x-fastest. DX obtains this from its linear tile-copy contract and a format-specific tile-shape planner; Vulkan emits copies with its native granularity. It is not a universal cross-backend file format.
- Edge tiles retain their full stride. Texels outside the mip extent and every byte between the tight full-tile footprint and `tile_size_bytes()` are zero. A shape whose tight full-tile footprint exceeds that stride is rejected.
- The raw output has no implicit header. Callers must preserve `DStorageSparseTileLayout` alongside the bytes. Existing sparse upload accepts its hard-coded 64 KiB representation only on supporting backends; download→upload round trips are guaranteed only when that existing input contract and tile shape match. Otherwise the output remains valid resource-layout-defined data but is not promised to be upload-compatible or portable to another resource.
- Every requested tile must be resident and mapped for the entire copy. Mapping/unmapping and producer commands on another stream must be joined with events. Unmapped reads are not silently converted to zero.
- Mip-tail packing and compressed sparse downloads are not inferred. The request covers only the explicitly validated standard tile region.
- DX advertises sparse download only after `CopyTiles`, format-specific shape planning, and a new mapped-tile residency tracker are available. Vulkan advertises it when its sparse shape/copy path supports the resource and queue transfer granularity. CUDA reports false while CUDA sparse resources are absent.

## 5. Examples

### Growing positioned output and append

```cpp
DStorageStreamOption option;
option.type = DStorageStreamType::Download;
option.download_staging_buffer_size = 16u * 1024u * 1024u;
auto stream = ext->create_stream(option);
auto output = ext->create_file("output.bin", 0u);

stream << ready_event.wait(ready_value)
       << output.copy_from(buffer)             // grows from empty
       << synchronize();

auto append = output.append_from(another_buffer);
stream << std::move(append.command) << synchronize();
auto offset = append.receipt->offset_bytes();
auto new_size = output.size_bytes();

// Existing read views did not grow. Create a new snapshot after completion.
auto whole_file_again = output.view();
```

The producer `Event::wait` is required whenever another stream produced the source. A later upload stream reading the resulting file must wait for the download completion event before constructing or executing a dependent read.

### Zero-copy and staged host destinations

```cpp
DStorageHostMemoryOption host_option;
host_option.usage = DStorageHostMemoryUsage::Download;
auto pinned = ext->allocate_host_memory(buffer.size_bytes(), host_option);
stream << ready_event.wait(ready_value) << pinned.copy_from(buffer) << synchronize();

luisa::vector<std::byte> pageable(buffer.size_bytes());
stream << ready_event.wait(ready_value)
       << DStorageDeviceView{buffer}.copy_to(luisa::span{pageable}) << synchronize();
```

### Sparse tiles

```cpp
auto bytes = tile_count.x * tile_count.y * sparse_image.tile_size_bytes();
auto output = ext->create_file("tiles.bin", bytes);
auto tiles = DStorageDeviceView::tiles(
    sparse_image, tile_offset, tile_count, mip_level);
stream << sparse_ready_event.wait(sparse_ready_value)
       << tiles.copy_to(output) << synchronize();
```

## 6. Optional native registration hook

The public API includes a conservative registration virtual and templated RAII wrapper, implemented by CUDA:

```cpp
auto registration = ext->register_buffer(buffer); // DStorageBufferRegistration<T>
stream << DStorageDeviceView{registration.buffer()}.copy_to(output);
```

The wrapper exposes `buffer()` and shares a control block owning a `Buffer<T>` copy plus the native registration handle. Every in-flight native read/write retains it, so destroying the wrapper after dispatch is safe. Registration/deregistration occurs once per wrapper, never per request. Other backends return invalid registration and report `supports_device_registration=false`. Device teardown defensively drains leaked registrations.

Native upload and download registrations use direction-specific file/stream state even when they refer to the same `ReadWrite` OS file. Creating a native download must not deregister, remap, or synchronize a legacy upload source.

A shared `ReadWrite` handle never creates a legacy whole-file mapping, so its positional/native routes avoid mapping coherence problems. Separately opened handles need an additional CUDA safeguard: a legacy mmap/pinned read view and an unbuffered native writer are not assumed coherent, even when event ordered. The CUDA extension keeps a device-scoped registry keyed by OS file identity (Windows volume/file ID, POSIX device/inode), not just path text. While a legacy full mapping is alive, `Auto` selects buffered host-staged output, `Native` may use only a proven buffered/coherent cuFile compatibility route, and strict hardware-direct mode fails. While a native direct writer is alive, a new legacy full-mapping request is refused or downgraded to positional streaming with a prominent diagnostic. Registry references retire only after the mapping/writer's final in-flight operation. This is an open-mode coherence guard, not a file-range lock.

## 7. Capability and active-path reporting

Extend `DStorageCapabilities` conservatively; new fields default false/zero:

```cpp
bool supports_download;
bool supports_sparse_download;
bool supports_zero_copy_host_download;
bool supports_external_host_download;
bool supports_native_file_upload;
bool supports_native_file_download;
bool upload_hardware_direct_io;
bool download_hardware_direct_io;
bool supports_device_registration;
bool supports_multi_subresource_download;
bool supports_host_image_copy;
size_t download_staging_buffer_size;
size_t upload_file_offset_alignment;
size_t download_file_offset_alignment;
size_t download_file_size_alignment;
size_t download_device_offset_alignment;
```

Keep legacy capability fields source-compatible. `hardware_direct_io`, `effective_staging_buffer_size`, and `file_offset_alignment` remain upload-oriented legacy values; new upload/download fields are explicit and are not inferred from one another. A native API's presence alone never proves hardware-direct DMA.

Path reporting is per stream and per file:

```cpp
struct DStorageStreamInfo {
    DStorageStreamType type;
    bool native_upload_stream_registered;
    bool native_download_stream_registered;
    size_t effective_download_staging_buffer_size;
    uint32_t effective_download_queue_capacity;
    size_t effective_download_chunk_size;
    uint32_t effective_download_ring_slots;
    uint32_t effective_io_threads;
};

struct DStorageFileInfo {
    DStorageFileAccess access;
    size_t committed_logical_size;
    size_t reserved_size;
    bool growth_failed;
    DStorageUploadFileIOMode selected_upload_mode;
    DStorageFileIOMode selected_download_mode;
    bool hardware_direct_upload;
    bool hardware_direct_download;
    bool physical_preallocation_completed;
    bool route_limited_by_mapping_coherence;
    size_t upload_file_offset_alignment;
    size_t download_file_offset_alignment;
    size_t download_file_size_alignment;
};

DStorageStreamInfo query_stream_info(const Stream &stream) const noexcept;
DStorageFileInfo query_file_info(const DStorageFile &file) const noexcept;
```

Add matching backend virtuals and validation forwarding. Queue status retires writes only after final host/file/growth completion. Forced native plus host fallback is always an error; a documented native compatibility mode is still native but never hardware-direct. `Auto` records the selected route and coherence limitation per file/direction and emits one informative fallback diagnostic. `supports_sparse_download=true` means at least one advertised resource layout is supported; per-resource shape/format/queue checks remain authoritative.

## 8. Lifetime and visibility summary

- An unsubmitted view/command does not own GPU resources or host pointers. Unless explicit registration retains a source, GPU resources must remain alive until their write completes.
- File and backend-owned host handles are retained after dispatch until final I/O, optional flush, and growth commit. Closing a wrapper immediately after dispatch is safe.
- Caller-pinned and raw ranges must remain allocated and unread/unmodified until completion. Unpinning cannot extend the caller allocation's lifetime.
- Append reservations and file control blocks outlive frontend wrappers through all submitted operations. Receipts contain no borrowed backend pointer after final retirement.
- Two streams/handles accessing overlapping file, sparse, or host ranges require caller ordering. No process-wide range lock is added. Wrapper copies of one handle share growth state; independently opened handles do not. After another handle grows a file, close/reopen it after the ordering event to obtain a new committed-size/read-view snapshot and a coherent upload route.
- File visibility at completion means the OS write and committed logical-size update have completed for the writing handle. It is not crash durability. `FlushOnCompletion` requests `fsync`/`FlushFileBuffers`, including required size metadata, before publication.

## 9. Implementation status (phase 02: public API slice)

Phase 02 landed the public surface and the shared frontend state machinery of
this document; it deliberately did **not** land any backend download engine. The
status of each section below is the source of truth a reviewer can check against
`git show`.

Implemented (public API + frontend state, host-testable, no GPU required):

- **Stream options (§1).** `DStorageFileIOMode {Auto, Native, HostStaged}` and
  `DStorageUploadFileIOMode {Legacy, Auto, Native, HostStaged}` are appended to
  `DStorageStreamOption` after `type`, together with
  `download_staging_buffer_size`, `download_queue_capacity`,
  `download_chunk_size`, `download_ring_slots`, `page_aligned_io` and
  `require_hardware_direct_io`. Every field is defaulted, so all pre-existing
  aggregate initialisations keep their old upload-only meaning, and `Legacy`
  (not `Auto`) remains the upload default so the CUDA mmap/pinning path cannot
  change as a side effect. `dstorage_selected_file_io_mode()`,
  `dstorage_requests_host_staged_io()`, `dstorage_stream_option_error(option)`
  and `dstorage_stream_option_error(option, capabilities)` encode the
  direction-specific selection and the documented contradictions (unknown
  enum values, strict hardware-direct plus a host-staged mode). Both
  `DStorageExt::create_stream()` and the validation layer's forwarding creation
  path run the capability-aware check before any backend work, so a forced
  `Native`/hardware-direct request fails closed instead of being served by a
  staged route.
    `DStorageCapabilities::supports_upload_host_staged_io` was appended and
    defaults to `false`: a forced upload `HostStaged` request is now rejected
    by the capability guard, because DX has no staged upload path and CUDA's
    bounded positional-read ring is not implemented yet (both also repeat the
    rejection in their `create_stream_handle()`). Vulkan reports it `true`,
    because its existing transfer/staging route *is* the documented host-staged
    path. `Native` upload/download stays a separate, unadvertised capability.
- **Writable/growing files (§2).** `DStorageFileAccess`,
  `DStorageFileOpenOption::access`/`growth_quantum_bytes`,
  `DStorageFileCreateOption`, `DStorageExt::create_file()` and the new
  `open_file(path, option)` overload (declared without a default argument, so
  `open_file(path)` stays unambiguous). `open_file(path)` is byte-for-byte the
  legacy read-only path, including "an empty file is invalid".
  `FileCreationInfo::access` was appended (`valid()` stays handle-based) and the
  shared gate `DStorageExt::open_file_handle_read_only_forward()` rejects a
  writable request instead of forwarding it to the legacy opener; DX, VK and
  CUDA call it (or an equivalent explicit rejection), Metal/Metal4 inherit it.
  `create_file_handle()` has a fail-closed default that reports "unsupported"
  with a diagnostic, so no backend can answer with a handle it did not create.
  `DStorageFileControl` is the shared control block (access, atomic committed
  size, reservation frontier, growth-failure flag) used by every `DStorageFile`
  wrapper copy: `size_bytes()` is the committed size, `reserved_size_bytes()` is
  the diagnostic frontier, `view()` is validated against the committed size and
  stays an immutable snapshot, and `reserve_positioned()`/`reserve_append()`/
  `commit()`/`report_growth_failure()` are the atomic primitives the phase 02
  backends drive at submission/commit time. `DStorageFileView` carries the
  access (`is_writable()`), a pinned range produces fixed memory-destination
  semantics, and a mutable `pin_memory(void *, size)` is writable while the
  `const void *` overload stays upload-only. `DStorageWriteCommand` (`Fixed`
  vs. `Grow` vs. append destinations, `required_destination_size_bytes()`,
  `destination_capacity()`, `destination_too_small()`,
  `effective_transfer_size()`), `DStorageAppendReceipt` (Pending/Reserved/
  Complete/Failed, shared ownership) and `DStorageAppendRequest`
  (`file.append_from()`) exist; the frontend rejects a short fixed destination,
  growth of a pinned range, growth after a failed growth, and keeps only
  `Grow`/`Append` able to extend EOF.
    The *granted* `FileCreationInfo::access` is authoritative: the
    option-aware `open_file()` closes (and returns invalid) a handle whose grant
    does not cover the request, and `create_file()` rejects a non-writable grant
    instead of widening it to `ReadWrite`; the control block records the granted
    value. Every file/append destination carries a `luisa::shared_ptr` to that
    control block (populated by all single/batch factories), so commands,
    descriptors and batches keep the access/growth state alive through backend
    completion even after the last wrapper is destroyed; a manually built
    destination without a matching block fails `has_file_control()` and stays
    fail-closed for validation. Sparse-tile source sizes use checked arithmetic
    (`source_size_overflow()`, `DStorageSparseTileLayout::
    output_size_overflow()`), the batch builder's `add_append()` repeats the
    growth-failure gate, and `DStorageAppendReceipt` publishes its offset/size
    *before* the `Reserved`/`Complete` state under one guard, so observing a
    state also observes its payload.
- **Host destinations (§3).** `DStorageHostMemoryUsage {Upload, Download,
  Bidirectional}` is appended to `DStorageHostMemoryOption`;
  `DStorageHostMemory` stores it (`usage()`, `is_upload_source()`,
  `is_download_destination()`), a `Download`-only range is refused as a
  `MemorySource`, and `allocate_host_memory()` downgrades a conflicting
  `write_combined`/`gpu_read_only` for a CPU-readable usage with a prominent
  warning instead of trusting backends to know `usage`.
- **Device views and sparse metadata (§4).** `DStorageDeviceView` with the
  buffer / whole-texture / texel-region / `mips()` / `tiles()` constructors and
  `copy_to(file|fixed view|host memory|raw span)` factories,
  `DStorageSparseTileLayout` plus `sparse_layout()`, and
  `DStorageTextureDownloadMode`. No method was added to
  `Buffer`/`Image`/`Volume`/`SparseImage`/`SparseVolume`.
- **Capabilities and route reporting (§7).** The appended
  `DStorageCapabilities` fields (`supports_sparse_download`,
  `supports_zero_copy_host_download`, `supports_external_host_download`,
  `supports_native_file_upload`, `supports_native_file_download`,
  `upload_hardware_direct_io`, `download_hardware_direct_io`,
  `supports_device_registration`, `supports_multi_subresource_download`,
  `supports_host_image_copy`, `download_staging_buffer_size` and the four
  upload/download alignments), `DStorageStreamInfo`, `DStorageFileInfo`,
  `query_stream_info()`/`query_file_info()` with conservative backend
  `query_*_info_handle()` virtuals, and validation forwarding.
  `query_file_info()` overlays the frontend control block's access/sizes/growth
  state, so those values are correct on every backend even where the backend has
  no route to report.
- **Optional registration hook (§6).** `register_buffer_handle()` /
  `unregister_buffer_handle()` virtuals with a fail-closed default,
  `DStorageExt::register_buffer<T>()` and the header-only
  `DStorageBufferRegistration<T>` RAII wrapper (shared control block owning the
  `Buffer<T>` copy plus the native handle, one registration/deregistration per
  wrapper). `supports_device_registration == false` short-circuits before any
  backend call.
  - **Validation state (§2/§3).** `lc::validation::RWResource` records the
    *granted* file access and the host range's `DStorageHostMemoryUsage` (plus
    its access), and `DStorageExtImpl` forwards `create_file_handle`,
    `query_*_info_handle`, `register_buffer_handle` and
    `unregister_buffer_handle`, so validation never depends on a backend's
    interpretation of an opaque handle and never widens what the backend
    granted. The option-aware pin virtual
    `pin_host_memory(void *, size_t, DStorageHostMemoryUsage)` has a default
    that forwards to the legacy `pin_host_memory(void *, size_t)`, so no backend
    has to implement a new pure virtual; validation forwards the usage, which
    keeps a mutable `pin_memory()` `Bidirectional`/`ReadWrite` (a legal download
    destination) and a `const` pin `Upload`/`ReadOnly` (upload-only).
- **Commands/descriptors for phase 02 (§2/§4).**
  `DStorageWriteCommand`, `DStorageWriteDesc`, `DStorageWriteBatchCommand`,
  `DStorageWriteFlags`, `DStorageWriteBatchFlags`, `DStorageWriteBatchBuilder`,
  and the `DSTORAGE_WRITE`/`DSTORAGE_WRITE_BATCH` UUIDs (appended after the read
  UUIDs). No stream registers those UUIDs yet, so submitting a write fails
  closed at the stream's custom-command check rather than being accepted and
  dropped.
  - **Tests.** `src/tests/unit/ext/test_dstorage_public_api.cpp` (registered in
    `src/tests/xmake.lua` and `src/tests/CMakeLists.txt`) pins the option/
    capability/info defaults, aggregate compatibility, the option guards, the
    fail-closed option-aware open/create/registration defaults, the shared control
    block (positioned growth, ordered commit after predecessors, separate
    monotone/no-shrink behaviour, gap geometry, overflow, growth-failure
    poisoning, concurrent atomic reservation), the append receipt state machine
    (including payload-before-state publication under a concurrent reader and
    "a failed transition never publishes an offset"), the write command/
    descriptor destination semantics, control-block retention through
    commands/descriptors/batches, the granted-access rules, the usage-aware pin
    seam, the forced-upload-HostStaged guard, checked sparse sizes, the short
    fixed-destination rejection and the device-view source sizing - 20 cases,
    about 2086 assertions (a couple of them are conditional on two-thread interleavings), no device.

Deliberate deferrals to phase 02+ (unchanged design, not implemented yet):

- Reservation *at submission*, growth-sequence ordering, zero-fill execution,
  commit publication, receipt completion and flush ordering are backend work:
  the frontend primitives exist and are tested, but no backend calls them yet.
    In particular `DStorageFileControl::commit(frontier_after)` is only a
    monotone publish primitive; it does not observe or sequence other growth
    sequences, so the "never commit past an unfinished predecessor" rule is plan
    02's coordinator responsibility, not something the primitive can enforce.
  - Forced upload `HostStaged` is rejected on DX and CUDA until their staged
    upload engines exist (DX: none; CUDA: the bounded positional-read ring of
    plan 03). Vulkan's existing staged path advertises it.
- `create_file_handle()` is implemented by no backend, so writable opens and
  zero-length writable files still return invalid handles in practice; the
  frontend does not reject them, which is what lets a backend land creation
  without touching the public API again.
- Backend `query_stream_info_handle()`/`query_file_info_handle()` reports, the
  `Auto` route/coherence diagnostics, per-file alignment proofs, hardware-direct
  establishment and the CUDA OS-file-identity coherence registry.
- `DStorageWriteCommand` scheduling, validation and hazard tracking,
  `UnorderedDestinations` disjointness enforcement, sparse-tile copies,
  `HostImageCopy` execution, multi-subresource downloads, native cuFile I/O and
  every benchmark.
- Vulkan/DX/Metal sparse-download capability advertisement; `supports_*` stays
  `false` everywhere.

Deliberate deviations from this document (and why):

  - A backend-granted `FileCreationInfo::access` is authoritative. The
    option-aware open closes (and returns invalid) a handle whose grant does not
    cover the request, and creation rejects a non-writable grant instead of
    widening it. This is stricter than "the requested access is what the handle
    has" and is what keeps a real `ReadOnly` grant from being mislabeled
    `ReadWrite`.
  - `DStorageCapabilities::supports_upload_host_staged_io` is appended (default
    `false`), which is exactly the conservative default §7 asks for, and turns
    the direction-specific "never claim a mode the platform lacks" rule into a
    generic fail-closed check.
  - The usage-aware `pin_host_memory` overload is a *virtual with a forwarding
    default* rather than a new pure virtual, so every existing backend keeps
    compiling and behaviour unchanged while validation can still record the
    mutable-vs-const role.
- The four new alignment fields default to **1** ("no requirement") instead of
  the blanket "new fields default false/zero", matching the pre-existing
  `file_offset_alignment{1u}` convention; 0 would be a meaningless alignment.
- `DStorageFileInfo::selected_upload_mode`/`selected_download_mode` default to
  `Legacy`/`Auto` (the option defaults) rather than a "none" value, because the
  record has no "unreported" bit. A backend that does not implement the virtual
  leaves them untouched; callers combine them with the capability booleans.
- `DStorageDeviceView::tiles()` reports `tile_size_bytes =
  dstorage_sparse_tile_size` (the existing 64 KiB sparse contract) and
  `tile_shape = resource.tile_size()`, because the runtime resource exposes the
  tile shape but not a per-resource sparse stride. A backend with a native
  stride (Vulkan) will report and use its own value when sparse downloads land.
- `DStorageFileControl` lives in the public `dstorage_ext.hpp` (namespace
  `luisa::compute`) instead of an internal detail namespace, because the
  committed/reserved/growth semantics are part of this slice and are covered by
  host tests; `DStorageDeviceView`/`DStorageWriteBatchBuilder` helpers live in
  `luisa::compute::detail`.
- `allocate_host_memory()` downgrades instead of rejecting a conflicting
  `write_combined`/`gpu_read_only` combination (the document allows "rejected or
  downgraded with a prominent warning"); the downgrade keeps a legal call legal
  while still guaranteeing CPU-readable memory.
- Write batch/single-write flags are two separate enums
  (`DStorageWriteFlags`, `DStorageWriteBatchFlags`) with the documented bit
  values, and neither defines `operator|`: a namespace-scope bitwise operator in
  `luisa::compute` would break the DSL's ADL-only `Expr<T>` operator lookup.
