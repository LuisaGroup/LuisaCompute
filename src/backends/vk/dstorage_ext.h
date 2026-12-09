#pragma once
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <luisa/core/blob.h>
#include <luisa/core/logging.h>
#include <luisa/core/spin_mutex.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/vector.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/backends/ext/dstorage_cmd.h>
#include "device.h"
// `CustomStream` uses the complete `lc::vk::Stream`/`Event` types (the internal
// COPY stream is signalled/waited through them), not just the forward
// declarations `device.h` carries.
#include "stream.h"
#include "upload_buffer.h"

namespace lc::vk {

class VkDStorageExt;
class VkAccelArchiveExt;

/// File-local copy-engine types.  The engine itself (worker threads, job
/// publication, wake-up protocol) is entirely inside
/// `src/backends/vk/dstorage_ext.cpp`; only the plain task record has to be
/// visible here, because `VkDStorageStream` batches its host copies in a
/// `luisa::vector<StagingCopyTask>`.
namespace vk_dstorage_detail {
/// One deferred host copy into the staging slot: `size` bytes from `src` to
/// `dst_off` bytes into the slot's mapping.
struct StagingCopyTask {
    const std::byte *src{nullptr};
    size_t dst_off{0u};
    size_t size{0u};
};
class CopyWorkerPool;

/// Zero-copy Vulkan buffer imported from an existing host pointer via
/// `VK_EXT_external_memory_host` (handles pinned host memory and mapped files).
/// Stays invalid (`vk_buffer() == VK_NULL_HANDLE`) whenever the extension is
/// unavailable, disabled, or rejects the pointer/protection/alignment so callers
/// fall back transparently to the staging ring.
class VkImportedHostBuffer {
    VkDevice _vk_device{VK_NULL_HANDLE};
    VkBuffer _buffer{VK_NULL_HANDLE};
    VkDeviceMemory _memory{VK_NULL_HANDLE};
    size_t _base_offset{0u};
    size_t _imported_size{0u};

public:
    VkImportedHostBuffer() noexcept = default;
    ~VkImportedHostBuffer() noexcept { reset(); }
    VkImportedHostBuffer(VkImportedHostBuffer const &) noexcept = delete;
    VkImportedHostBuffer &operator=(VkImportedHostBuffer const &) noexcept = delete;
    VkImportedHostBuffer(VkImportedHostBuffer &&other) noexcept;
    VkImportedHostBuffer &operator=(VkImportedHostBuffer &&other) noexcept;

    [[nodiscard]] bool try_import(Device *device, const void *ptr, size_t size_bytes,
                                  bool is_file_mapping) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return _buffer != VK_NULL_HANDLE; }
    [[nodiscard]] VkBuffer vk_buffer() const noexcept { return _buffer; }
    [[nodiscard]] size_t base_offset() const noexcept { return _base_offset; }
    [[nodiscard]] size_t imported_size() const noexcept { return _imported_size; }
};
}// namespace vk_dstorage_detail

/// A host range registered through `DStorageExt::pin_host_memory()`.
///
/// The handle the extension hands out is the address of one of these objects, so
/// resolving a request is a single pointer dereference - no per-request hash-map
/// lookup and no spin lock anywhere in the extension.
class VkDStoragePinnedMemory {
    const std::byte *_host_ptr{nullptr};
    size_t _size_bytes{0u};
    /// Zero-copy import of the pinned range, invalid when the extension or the
    /// pointer rejects it (requests then use the staging ring as before).
    vk_dstorage_detail::VkImportedHostBuffer _imported;
    /// Set when the range is a backend allocation (`allocate_host_memory()`):
    /// a host-visible `VkBuffer` that is natively DMA-ready on the transfer
    /// queue, so a memory source never touches the staging ring nor
    /// `VK_EXT_external_memory_host`.
    vstd::unique_ptr<UploadBuffer> _owned_upload;
    /// Intrusive reference count.  The frontend handle owns one reference (given
    /// up by `unpin_host_memory()` / `free_host_memory_handle()`), and every
    /// in-flight zero-copy transfer that reads `native_vk_buffer()` retains one
    /// more until its timeline fence retires (see
    /// `VkDStorageStream::RetiredSource`).  The object - and therefore the
    /// `VkBuffer` / the driver registration underneath it - is destroyed with the
    /// last reference, so unpinning never has to stall or drain another stream.
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    /// Wrap a caller-owned host range (`pin_host_memory`).
    VkDStoragePinnedMemory(Device *device, const void *ptr, size_t size_bytes) noexcept;
    /// Allocate a backend-owned DMA-ready range (`allocate_host_memory`).
    VkDStoragePinnedMemory(Device *device, size_t size_bytes,
                           const DStorageHostMemoryOption &option) noexcept;
    VkDStoragePinnedMemory(VkDStoragePinnedMemory const &) noexcept = delete;
    VkDStoragePinnedMemory(VkDStoragePinnedMemory &&) noexcept = delete;
    VkDStoragePinnedMemory &operator=(VkDStoragePinnedMemory const &) noexcept = delete;
    VkDStoragePinnedMemory &operator=(VkDStoragePinnedMemory &&) noexcept = delete;

    /// Take one more reference (an in-flight transfer now reads this range).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Give one reference back; the last one destroys the object (and with it the
    /// `VkBuffer` / the host registration it owns).
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) { delete this; }
    }
    [[nodiscard]] auto references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }

    [[nodiscard]] const std::byte *host_ptr() const noexcept { return _host_ptr; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }
    [[nodiscard]] vk_dstorage_detail::VkImportedHostBuffer const &imported_buffer() const noexcept {
        return _imported;
    }
    /// True when the range is a backend allocation (see `_owned_upload`).
    [[nodiscard]] bool owned() const noexcept { return _owned_upload != nullptr; }
    /// Vulkan buffer a request may copy from, or `VK_NULL_HANDLE` when the range
    /// has to go through the staging ring.
    [[nodiscard]] VkBuffer native_vk_buffer() const noexcept;
    /// Offset inside `native_vk_buffer()` of `host_ptr()[0]`.
    [[nodiscard]] size_t native_vk_offset() const noexcept;
    /// True when a host write has to be flushed before the GPU can read it.
    [[nodiscard]] bool needs_host_flush() const noexcept;
    /// Makes `[offset, offset + size)` of the range visible to the device.
    void flush_host_range(size_t offset, size_t size) const noexcept;
};

/// A file opened by the Vulkan direct-storage fallback.
///
/// The whole file is mapped read-only, so the common case (an uncompressed
/// `FileSource` read) is a plain `memcpy` out of the mapping instead of a
/// seek + read pair per request, and no CRT file cursor is involved at all.  The
/// OS handle stays open next to the mapping so `read()` can still serve a
/// request through positional reads when the mapping could not be created (e.g.
/// virtual-address exhaustion); the destructor releases the mapping, the mapping
/// object and the file handle, so a temporary file can be deleted right after
/// `close_file_handle`.
class VkDStorageFile {
    luisa::string _path;
    size_t _size_bytes{0u};
    // Opaque OS handles, kept as `void *` so <windows.h> never has to leak into
    // this header: on Windows these are `HANDLE`s, on POSIX `_file_handle` is the
    // encoded file descriptor and `_file_mapping` stays null.
    void *_file_handle{nullptr};
    void *_file_mapping{nullptr};
    /// True when the file was opened in streaming mode: no mapping exists and
    /// every request is served by a positional `read()` straight into the
    /// staging ring (which is what keeps a multi-gigabyte file from exhausting
    /// the address space and from filling the OS page cache).
    bool _streaming{false};
    /// Read-only view of the whole file, or null when the mapping failed and
    /// `read()` has to fall back to positional reads.
    const std::byte *_mapped_data{nullptr};
    /// Zero-copy import of the mapping, invalid when the extension or the view
    /// rejects it (requests then use the staging ring as before).
    vk_dstorage_detail::VkImportedHostBuffer _imported;
    /// Intrusive reference count, same contract as `VkDStoragePinnedMemory`: the
    /// frontend `DStorageFile` owns one reference (given up by
    /// `close_file_handle()`) and every in-flight zero-copy transfer retains one
    /// more until its timeline fence retires.  Closing a file therefore never
    /// drains another stream, and a temporary file can still be deleted right
    /// after `close_file_handle()` on POSIX (on Windows after `synchronize()`,
    /// which is what actually closes the OS handle).
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    VkDStorageFile(Device *device, luisa::string_view path,
                   const DStorageFileOpenOption &option = {}) noexcept;
    ~VkDStorageFile() noexcept;
    VkDStorageFile(VkDStorageFile const &) noexcept = delete;
    VkDStorageFile(VkDStorageFile &&) noexcept = delete;
    VkDStorageFile &operator=(VkDStorageFile const &) noexcept = delete;
    VkDStorageFile &operator=(VkDStorageFile &&) noexcept = delete;
    /// Take one more reference (an in-flight transfer now reads the mapping).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Give one reference back; the last one unmaps the file and closes its OS
    /// handle.
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) { delete this; }
    }
    [[nodiscard]] auto references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool valid() const noexcept { return _file_handle != nullptr; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }
    [[nodiscard]] luisa::string_view path() const noexcept { return _path; }
    /// Base of the read-only file mapping, or null when the file could not be
    /// mapped (`read()` then serves every request with positional reads).
    [[nodiscard]] const std::byte *mapped_data() const noexcept { return _mapped_data; }
    /// True when the file was opened in streaming mode: no mapping exists at all
    /// and every request is served by a positional read into the staging ring.
    [[nodiscard]] bool is_streaming() const noexcept { return _streaming; }
    [[nodiscard]] vk_dstorage_detail::VkImportedHostBuffer const &imported_buffer() const noexcept {
        return _imported;
    }
    /// Read `size` bytes at `offset` into `dst`.  Returns false (without
    /// touching `dst`) when the range is out of bounds or the read fails.
    [[nodiscard]] bool read(uint64_t offset, size_t size, void *dst) noexcept;
};

/// Host-staged direct-storage stream for the Vulkan backend.
///
/// Requests are split across a ring of persistent host-visible staging buffers.
/// Each slot is filled on the CPU and then submitted as a batch of coalesced
/// `vkCmdCopyBuffer` regions, so the GPU transfer of one slot overlaps with the
/// host filling the next one instead of waiting for a single monolithic staging
/// allocation.  Raw-memory destinations are written directly on the host and emit
/// no GPU command at all.
///
/// By default (`LUISA_VK_DSTORAGE_STAGING_MEM` unset or `auto`) the ring is coherent
/// *cached* system memory kept small enough to stay resident in the CPU's last-level
/// cache - four 4 MiB slots - and its fill is fanned out over several threads.  That
/// removes two of the three DRAM round-trips a write-combined slot costs per staged
/// byte (the host store and the GPU's DMA read both hit L3), so a 256 MiB read moves
/// 256 MiB of DRAM traffic instead of 768 MiB: 14.3 ms -> 10.4 ms, i.e. ~26 GB/s on
/// the reference DDR5-4800 machine.  A single-threaded stream, or a device without
/// coherent cached host memory, keeps the write-combined ring instead (see
/// `vk_dstorage_detail::StagingMem`).
///
/// Two submission engines exist behind this one interface:
///
/// * the **direct transfer engine** (used whenever the device has no
///   `VulkanDeviceConfigExt` and a real transfer queue): the batch is recorded
///   into a pre-allocated command buffer of a private ring and submitted
///   straight to `Device::copy_queue()` with a native timeline semaphore as the
///   only signal.  No `Stream::dispatch`, no command reordering, no resource
///   barrier pass, no per-dispatch `Command` allocation and no retirement
///   thread are involved - the whole hot path is one queue submission per
///   staging slot.
/// * the historical **internal COPY stream** fallback (`config_ext() != nullptr`,
///   or no transfer queue): the batch becomes a list of `BufferCopyCommand`s
///   dispatched on a lazily created `StreamTag::COPY` stream.  The same stream
///   serves texture uploads, `signal()` and `set_log_callback()` in both modes,
///   because those need the backend's full command/binding machinery.
class VkDStorageStream final : public CustomStream {
public:
    /// Upper bound of slots in the pipelined staging ring.  The *actual* count is
    /// `_ring_slot_count`, derived from the staging budget and the slot size (see
    /// the constructor), so a 32 MiB budget with 2 MiB slots runs 16 slots while a
    /// small budget keeps the historical 4.
    static constexpr size_t kMaxRingSlots = 16u;
    /// Slots of a `cached` ring: the whole ring is kept hot in the CPU's last-level
    /// cache, so the GPU's PCIe DMA reads snoop it instead of going to DRAM and the
    /// host fill never *writes* DRAM either.  `4 x 4 MiB = 16 MiB` measured 10.4 ms
    /// on a 256 MiB case where the 16-slot (64 MiB) ring - which thrashes L3 and
    /// lands back on the write-combined number - took 14.1 ms, so pipeline depth is
    /// *not* worth the extra footprint in this mode.
    static constexpr size_t kCachedRingSlots = 4u;
    /// Command buffers of the direct transfer ring.  Matches `kMaxRingSlots` so
    /// every in-flight slot submission always finds a free command buffer.
    static constexpr size_t kCmdSlots = 16u;

    struct StagingSlot {
        vstd::unique_ptr<UploadBuffer> buffer;
        size_t capacity{0u};
        /// Timeline value that retires the last batch reading this slot (0 when
        /// the slot is free or no timeline event is available).
        uint64_t pending_fence{0u};
        /// Marker sequence written at the tail of that batch's command buffer
        /// (0 when the batch carried no host completion marker), so
        /// `_acquire_slot()` can observe completion with one atomic load
        /// instead of a semaphore counter query.
        uint32_t pending_marker{0u};
        /// Bytes of this slot already carried by submitted copies, i.e. the start of the
        /// range the next submission adds.  Reset when `_acquire_slot()` hands the slot
        /// out and advanced after every successful submission, so
        /// `slot_used - submitted` is both the byte count and the host-flush range of one
        /// submission (a partial flush submits a suffix of the slot, never the whole used
        /// prefix again).
        size_t submitted{0u};
    };

    /// One staged buffer-to-buffer copy.  Consecutive chunks of the same request
    /// stay contiguous inside the slot so they merge into a single native copy.
    struct CoalescedCopy {
        uint64_t dst_handle{0u};
        size_t src_offset{0u};
        size_t dst_offset{0u};
        size_t size{0u};
    };

    /// One zero-copy buffer-to-buffer transfer directly from a `VK_EXT_external_memory_host`
    /// imported host buffer or mapped file into a GPU destination buffer.
    struct DirectCopy {
        VkBuffer src_buffer{VK_NULL_HANDLE};
        uint64_t dst_handle{0u};
        size_t src_offset{0u};
        size_t dst_offset{0u};
        size_t size{0u};
        /// The copy came from an `UnorderedDestinations` batch, i.e. the caller
        /// promised that its destinations are pairwise disjoint.  That is what
        /// lets `_flush_direct_copies` skip the conservative overlap barrier
        /// between two sources writing the same destination buffer.
        bool unordered{false};
    };

    /// A zero-copy source whose lifetime a submitted batch extends: the
    /// submission's timeline value is the fence that retires it, and until then
    /// the source object (its `VkBuffer`, its mapping, its registration) stays
    /// alive because it holds one extra reference.
    struct RetiredSource {
        uint64_t fence_value{0u};
        VkDStorageFile *file{nullptr};
        VkDStoragePinnedMemory *pinned{nullptr};
    };

    /// One submitted batch, kept only for the backlog counters
    /// (`query_stream_queue_status`).  Retired by the same fence sweep that
    /// retires `_retired_sources`.
    struct PendingSubmission {
        uint64_t fence_value{0u};
        uint64_t bytes{0u};
        uint32_t requests{0u};
    };

    /// One active cancellation filter: a request whose cancellation tag matches
    /// `(tag & mask) == value` is dropped instead of transferred.  Recorded by
    /// `cancel_requests()` and cleared by `synchronize()`.
    struct CancelRule {
        uint64_t mask{0u};
        uint64_t value{0u};
    };

private:
    /// One acquired command buffer of the direct transfer ring.
    struct CmdSlot {
        VkCommandBuffer cmd{VK_NULL_HANDLE};
        size_t index{0u};
    };

    Device *_device{nullptr};
    /// Back-pointer to the owning extension, cleared by
    /// `VkDStorageExt::~VkDStorageExt` through `detach_ext()`.  Atomic because
    /// `~VkDStorageStream` reads it before taking any lock (see
    /// `VkDStorageExt::_streams_mtx` for the lock ordering).
    std::atomic<VkDStorageExt *> _ext{nullptr};
    /// Guards every piece of per-stream state.  `mutable` so the const
    /// `query_stream_queue_status()` can reap retired work before answering.
    mutable luisa::spin_mutex _mtx;

    // ---- direct transfer engine (allocated once, never per dispatch) -------
    /// True when batches are submitted straight to `_copy_queue`.
    bool _direct_mode{false};
    VkQueue _copy_queue{VK_NULL_HANDLE};
    VkCommandPool _cmd_pool{VK_NULL_HANDLE};
    /// Primary command buffers of the ring; `_cmd_fences[i]` is the timeline value
    /// of the submission that last used buffer `i` (0 when it is free).
    VkCommandBuffer _cmd_buffers[kCmdSlots]{};
    uint64_t _cmd_fences[kCmdSlots]{};
    size_t _next_cmd{0u};
    /// Native timeline semaphore that retires direct submissions, its next value
    /// and the host's cached completion watermark.
    VkSemaphore _timeline_sem{VK_NULL_HANDLE};
    uint64_t _timeline_value{0u};
    uint64_t _completed_value{0u};
    /// GPU host-coherent completion marker of the direct engine
    /// (`LUISA_VK_DSTORAGE_HOST_MARKER`, created in `_init_direct_engine()`):
    /// every direct command buffer ends with a `vkCmdFillBuffer` of the next
    /// `_marker_seq` value into this tiny HOST_VISIBLE | HOST_COHERENT buffer,
    /// so `synchronize()` / `_acquire_slot()` observe GPU completion with one
    /// atomic load (~the DMA time itself) instead of a
    /// `vkGetSemaphoreCounterValue` that pays the ~19 us WDDM KMD fence
    /// propagation on Windows.  `_timeline_sem` stays on every submission for
    /// command-buffer retirement, blocking waits, callbacks and teardown.
    VkBuffer _marker_buffer{VK_NULL_HANDLE};
    VmaAllocation _marker_allocation{VK_NULL_HANDLE};
    std::atomic<uint32_t> *_marker_ptr{nullptr};
    uint32_t _marker_seq{0u};
    /// Timeline value and marker sequence of the most recent direct submission
    /// that carried a marker (0 when none did), so `synchronize()` knows it may
    /// wait on the marker alone.
    uint64_t _last_marked_timeline{0u};
    uint32_t _last_marked_seq{0u};
    /// Timeline value of the most recent direct submission that carried an
    /// external `Event` wait (0 when none is still in flight).  Subsequent direct
    /// submissions wait on `(_timeline_sem, _wait_chain_fence)` until it retires
    /// so a multi-slot split or follow-up batch can never overtake an earlier
    /// external wait on the GPU.
    uint64_t _wait_chain_fence{0u};
    /// How long `_wait_timeline_sem` / `_wait_marker_or_timeline` busy-poll
    /// before they block on the semaphore.
    /// `LUISA_VK_DSTORAGE_SYNC_SPIN_US` (microseconds, 0 disables), default 500
    /// (kept in sync with `vk_dstorage_detail::kDefaultSpinUs`, which lives in the
    /// `.cpp` and therefore cannot be named here).
    uint32_t _spin_us{500u};

    // ---- lazily created internal COPY stream ------------------------------
    uint64_t _copy_stream_handle{0u};
    Stream *_copy_stream{nullptr};
    /// Set whenever anything was dispatched or signalled on `_copy_stream`, so
    /// `synchronize()`/teardown know they have to drain it.
    bool _copy_stream_dirty{false};

    // ---- pipelined staging ring -------------------------------------------
    size_t _slot_size{0u};
    /// Number of ring slots actually in use (`2..kMaxRingSlots`).
    size_t _ring_slot_count{4u};
    /// VMA access type the slots are allocated with, chosen once per stream from
    /// `LUISA_VK_DSTORAGE_STAGING_MEM` (cached, the `auto` default / wc / upload).
    AccessType _staging_access{AccessType::kHostSequentialUpload};
    /// The *effective* mode name after the auto selection and the BAR-size guard, as
    /// a string literal (so it can be reported without the enum living here).
    const char *_staging_mem_name{"wc"};
    StagingSlot _slots[kMaxRingSlots]{};
    size_t _next_slot{0u};
    /// Fallback only (no direct engine): the timeline event that retires a staged
    /// batch submitted on `_copy_stream`.
    uint64_t _ring_event_handle{0u};
    Event *_ring_event{nullptr};
    uint64_t _ring_fence{0u};

    /// Copies staged for the next submission.  Members, not per-dispatch locals:
    /// a batch of 1024 fragments must not allocate (and grow) two vectors per
    /// flush.
    luisa::vector<CoalescedCopy> _pending_copies;
    /// Zero-copy transfers from imported host buffers / mapped files, recorded
    /// while the requests are walked and submitted by `_flush_direct_copies`.
    luisa::vector<DirectCopy> _direct_copies;
    /// Sources `_direct_copies` reads, retained once per batch (consecutive
    /// duplicates are collapsed, so 4096 fragments of one buffer retain it
    /// exactly once).  Moved into `_retired_sources` when the batch is submitted,
    /// tagged with that submission's timeline value.
    luisa::vector<VkDStorageFile *> _batch_direct_files;
    luisa::vector<VkDStoragePinnedMemory *> _batch_direct_pinned;
    /// Submitted batches whose retained sources have not retired yet, ordered by
    /// fence value.  Reaped by `_reap_retired_sources_locked()`.
    luisa::vector<RetiredSource> _retired_sources;
    /// Submitted batches, for the backlog counters only.
    luisa::vector<PendingSubmission> _pending_submissions;
    /// Backlog counters reported by `query_stream_queue_status()`; updated under
    /// `_mtx`, read atomically so a query never blocks on a running dispatch.
    std::atomic<uint32_t> _pending_requests{0u};
    std::atomic<uint64_t> _pending_bytes{0u};
    /// Active cancellation filters (`cancel_requests()`); cleared by
    /// `synchronize()`.
    luisa::vector<CancelRule> _cancel_rules;

    // ---- asynchronous error reporting -------------------------------------
    /// Guards `_error_callback` / `_has_error_handler` / `_last_error`.  A
    /// dedicated mutex (not `_mtx`) so a callback can never deadlock against the
    /// stream lock, and so `set_error_callback()` from another thread is safe.
    mutable std::mutex _error_mtx;
    DStorageErrorCallback _error_callback;
    /// Atomic so the hot path can ask "may this failure be reported instead of
    /// aborting?" without taking `_error_mtx`.
    std::atomic_bool _has_error_handler{false};
    DStorageErrorRecord _last_error;
    /// Records collected while `_mtx` is held, delivered by
    /// `_deliver_pending_errors()` right after it has been released, so a user
    /// callback never runs under the stream lock.  Guarded by `_error_mtx`.
    luisa::vector<DStorageErrorRecord> _pending_error_records;
    /// Native copy regions of the run currently being recorded.
    luisa::vector<VkBufferCopy> _copy_regions;
    /// Waits no submission has carried yet; resolved on the GPU by the next
    /// direct submission, `signal()`, or texture upload (or on the host by
    /// `synchronize()` / host-destination `MemoryRequest`).
    luisa::vector<EventWaitEntry> _pending_waits;
    /// External waits currently represented by `_wait_chain_fence`, kept only
    /// until `_timeline_sem` retires `_wait_chain_fence` so a follow-up texture
    /// upload on `_copy_stream` can also attach them on the GPU without host sync.
    luisa::vector<EventWaitEntry> _active_ext_waits;

    // ---- deferred, optionally multi-threaded host staging -------------------
    /// Host copies of the slot currently being filled.  They are *recorded* while
    /// the requests are walked and only executed by `_materialize_slot_copies`,
    /// which every flush path runs before it publishes the slot to the GPU.
    luisa::vector<vk_dstorage_detail::StagingCopyTask> _slot_copies;
    /// Scratch task list with the large tasks pre-split, so both "a few huge
    /// copies" and "many small copies" reduce to one contiguous index partition.
    luisa::vector<vk_dstorage_detail::StagingCopyTask> _split_copies;
    /// Total bytes recorded in `_slot_copies`, tracked while appending so the
    /// serial/parallel decision is a single compare.
    size_t _slot_copy_bytes{0u};
    /// Shared with every other DStorage stream of this device (see
    /// `VkDStorageExt::_copy_pool`), so a device with several streams still owns
    /// at most one worker set and the pool always outlives the streams.
    std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> _copy_pool;
    /// Total threads used for one slot's copies, including this stream's thread
    /// (`1` = purely inline, no workers at all).  `LUISA_VK_DSTORAGE_COPY_THREADS`.
    uint32_t _copy_threads{1u};
    /// Staged bytes of a whole `dispatch()` below which a batch is always copied
    /// inline; summed over the batch's buffer requests by the validation pass
    /// (`LUISA_VK_DSTORAGE_PARALLEL_KB`, 0 = never fan out).
    size_t _parallel_threshold{0u};

    // Reusable host scratch, only needed for a texture request whose source is
    // not mapped and/or whose rows have to be repacked to tight rows.  Blobs,
    // so growing them never zero-initializes the bytes that are about to be
    // overwritten anyway.
luisa::DefaultBlob<> _reusable_file_scratch;
        luisa::DefaultBlob<> _reusable_tight_scratch;
        /// Decompressed bytes of a `GDeflate` payload.  A blob for the same reason
        /// as the two above: it is reused across dispatches, so a repeated
        /// compressed read performs no allocation at all.
        luisa::DefaultBlob<> _reusable_decomp_scratch;

    /// Next ring slot whose previous GPU reads have completed, allocated on first
    /// use.
    [[nodiscard]] StagingSlot &_acquire_slot() noexcept;
    /// Creates the command pool, the command buffer ring and the timeline
    /// semaphore.  Returns false (leaving the direct engine unusable) when the
    /// device refuses any of them, so the constructor falls back to the COPY
    /// stream.
    [[nodiscard]] bool _init_direct_engine() noexcept;
    /// The internal COPY stream, created on first use.  Never null on success.
    [[nodiscard]] Stream *_ensure_copy_stream() noexcept;
    /// Blocks until the direct timeline reached `target` (no-op at/below the
    /// cached completion watermark).  Busy-polls for `_spin_us` microseconds
    /// first when `allow_spin`, so the overwhelmingly common "the GPU already
    /// finished" case costs a counter query instead of a kernel-side
    /// block/wakeup pair.
    void _wait_timeline_sem(uint64_t target, bool allow_spin = true) noexcept;
    /// Waits for the direct submission that ended with marker `target_seq`
    /// (timeline value `target_timeline`): one atomic load of the host-coherent
    /// marker plus a bounded spin, then `_wait_timeline_sem` *without* spinning
    /// again.  Falls back to `_wait_timeline_sem` outright when the marker is
    /// unavailable.  This is the `synchronize()` / `_acquire_slot()` fast path
    /// that skips the WDDM KMD fence propagation a semaphore counter query pays
    /// on Windows.
    void _wait_marker_or_timeline(uint64_t target_timeline,
                                  uint32_t target_seq) noexcept;
    /// Next free command buffer of the ring, together with its index.
    [[nodiscard]] CmdSlot _acquire_cmd() noexcept;
    /// Satisfies every outstanding wait on the host and clears the list.
    void _drain_pending_waits_on_host() noexcept;
    /// Refreshes `_wait_chain_fence` with a non-blocking counter query and clears
    /// `_active_ext_waits` once the direct timeline has retired it.
    void _refresh_wait_chain() noexcept;
    /// Forwards `entries` to `stream` as GPU-side waits (no host blocking).
    static void _forward_waits_to_copy_stream(
        Stream *stream, luisa::span<const EventWaitEntry> entries) noexcept;
    /// Submits a single external wait on `_copy_queue` signaling `_timeline_sem`
    /// and advancing `_wait_chain_fence`, with no host wait.
    void _submit_direct_wait_only(EventWaitEntry const &entry) noexcept;
    /// Runs `callbacks` once everything this stream submitted so far completed,
    /// then clears them.  The direct engine has no retirement thread to notify, so
    /// completion is observed on the stream's own timeline.
    void _run_callbacks_after_drain(
        luisa::vector<luisa::move_only_function<void()>> &callbacks) noexcept;
    /// Submit the coalesced copies staged in `slot` (plus a trailing timeline
    /// signal) with the optional callbacks attached to that very batch.
    void _flush_slot(StagingSlot &slot, size_t slot_used,
                     luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept;
    /// Submit coalesced zero-copy transfers from imported host buffers / mapped files
    /// in a single direct transfer command buffer, then run `final_callbacks` if any.
    void _flush_direct_copies(
        luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept;
    /// Runs every host copy recorded for the slot currently being filled, inline or
    /// fanned out over the shared worker pool, then clears the task list.  Called
    /// by `_flush_slot` before the slot is published to the GPU, so *every* flush
    /// path (slot full, alignment overflow, texture request, end of dispatch) sees
    /// fully materialised bytes.
    void _materialize_slot_copies(StagingSlot &slot) noexcept;
    /// Submits the already-ended command buffer `cb` (recorded in ring buffer
    /// `cmd_index`) on the transfer queue: tail wait, timeline signal, fence
    /// bookkeeping.  `slot_or_null` is the staging slot whose host fill that
    /// submission publishes, or null for a command buffer that must not be
    /// attributed to a slot.  Shared by `_flush_slot` and the fallback, so
    /// everything submits through exactly one code path.
    /// Returns the timeline value the submission signalled.
    uint64_t _submit_direct_cmd(VkCommandBuffer cb, size_t cmd_index,
                                StagingSlot *slot_or_null,
                                uint64_t bytes = 0u, uint32_t requests = 0u) noexcept;

    /// Retire every retained source / backlog entry whose fence value is at or
    /// below the stream's current completion watermark.  Requires `_mtx`.
    void _reap_retired_sources_locked() noexcept;
    /// Releases *every* retired source and backlog entry unconditionally (used by
    /// the destructor, after the device has been drained).
    void _release_all_retired_sources() noexcept;
    /// Non-blocking read of the direct timeline's completion watermark (the
    /// cached value is also advanced).
    [[nodiscard]] uint64_t _poll_completed_timeline() noexcept;
    /// Account one submitted batch, keyed by the timeline value that retires it.
    /// Requires `_mtx`.
    void _account_submission_locked(uint64_t fence_value, uint64_t bytes,
                                    uint32_t requests) noexcept;
    /// True when one of the active cancellation filters matches `tag`.
    /// Requires `_mtx`.
    [[nodiscard]] bool _is_cancelled_locked(uint64_t tag) const noexcept {
        for (auto const &rule : _cancel_rules) {
            if ((tag & rule.mask) == rule.value) { return true; }
        }
        return false;
    }
    /// Record one asynchronous error.  Requires `_mtx`; the callback itself is
    /// invoked by `_deliver_pending_errors()` once `_mtx` has been released.
    void _report_error_locked(DStorageErrorCode code, int64_t native_code,
                              uint64_t tag, luisa::string message) noexcept;
    /// Hand every collected record to the installed callback (no lock held).
    void _deliver_pending_errors() noexcept;

public:
    VkDStorageStream(
        Device *device, VkDStorageExt *ext, size_t staging_buffer_size,
        std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> copy_pool) noexcept;
    ~VkDStorageStream() noexcept override;
    VkDStorageStream(VkDStorageStream const &) noexcept = delete;
    VkDStorageStream(VkDStorageStream &&) noexcept = delete;

    [[nodiscard]] bool valid() const noexcept { return _direct_mode || _copy_stream != nullptr; }
    /// True when host-staged buffer copies are submitted straight to the transfer
    /// queue (no command reordering, no retirement thread on that path).
    [[nodiscard]] bool uses_direct_transfer() const noexcept { return _direct_mode; }
    /// True when direct submissions end with the GPU host-coherent completion
    /// marker (`LUISA_VK_DSTORAGE_HOST_MARKER`), so host-side completion is
    /// observed with an atomic load instead of a semaphore counter query.
    [[nodiscard]] bool uses_host_marker() const noexcept { return _marker_ptr != nullptr; }
    [[nodiscard]] VkQueue queue() const noexcept {
        return _copy_queue != VK_NULL_HANDLE ?
                   _copy_queue :
                   (_copy_stream == nullptr ? VK_NULL_HANDLE : _copy_stream->queue());
    }
    /// Number of slots in the pipelined staging ring (2..kMaxRingSlots).
    [[nodiscard]] size_t ring_slot_count() const noexcept { return _ring_slot_count; }
    /// Size of one staging slot in bytes.
    [[nodiscard]] size_t slot_size() const noexcept { return _slot_size; }
    /// Busy-poll window of `_wait_timeline_sem` / `_wait_marker_or_timeline`,
    /// in microseconds (0 = block at once).
    [[nodiscard]] uint32_t sync_spin_us() const noexcept { return _spin_us; }
    /// Threads used to fill one staging slot (1 = purely inline).
    [[nodiscard]] uint32_t copy_threads() const noexcept { return _copy_threads; }
    /// Batch staged-bytes threshold below which a dispatch is filled by this thread only.
    [[nodiscard]] size_t parallel_threshold_bytes() const noexcept { return _parallel_threshold; }
    /// Staging memory mode the slots are allocated with.
    [[nodiscard]] AccessType staging_access() const noexcept { return _staging_access; }
    /// The effective staging memory mode name ("wc" / "upload" / "cached").
    [[nodiscard]] const char *staging_memory_mode_name() const noexcept { return _staging_mem_name; }
    /// Blocks until the direct timeline drained everything submitted so far.
    /// `VkDStorageExt` calls this before releasing an imported host range or
    /// mapped file whose VkBuffer may still source an in-flight direct copy.
    void drain_timeline() noexcept;
    /// Clears the back-pointer to the extension (`~VkDStorageExt`).  After this
    /// the destructor no longer calls `unregister_stream`.
    void detach_ext() noexcept;

    void dispatch(CommandList &&list) noexcept override;
    void synchronize() noexcept override;
    void signal(Event *event, uint64_t fence) noexcept override;
    void wait(Event *event, uint64_t fence) noexcept override;
    void set_log_callback(const DeviceInterface::StreamLogCallback &callback) noexcept override;

    // ---- Phase 3: error reporting & flow control --------------------------
    /// Install (or clear, with a null callback) the asynchronous error handler.
    /// While one is installed a recoverable I/O / decompression / cancellation
    /// failure is reported through it and the offending request is skipped;
    /// without one the historical fail-loud `LUISA_ERROR` diagnostic is kept.
    void set_error_callback(DStorageErrorCallback callback) noexcept;
    /// Pop and clear this stream's last asynchronous error.
    [[nodiscard]] DStorageErrorRecord poll_last_error() noexcept;
    /// Record a cancellation filter: every request submitted afterwards whose
    /// cancellation tag matches `(tag & mask) == value` is dropped instead of
    /// transferred.  The filter is cleared by `synchronize()`.
    void cancel_requests(uint64_t mask, uint64_t value) noexcept;
    /// Backlog of this stream (completed work is reaped first).
    [[nodiscard]] DStorageQueueStatus query_status() const noexcept;
};

/// Vulkan `DStorageExt`: a host-staged fallback (no native DirectStorage).
///
/// Supported:
///   * file- and pinned-memory-sourced reads into buffers, textures and raw
///     memory, split by a staging ring on the CPU side;
///   * `Compression::None` only (`supports_compression` reports exactly that).
/// Not supported (reported, never silently ignored): compressed reads, sparse
/// destinations and custom decompression queues.
class VkDStorageExt final : public DStorageExt {
    Device *_device{nullptr};
    /// Guards the lazy creation of `_copy_pool`: `create_stream_handle` may be called
    /// from several threads at once, and the pool is device-wide.
    luisa::spin_mutex _pool_mtx;
    /// The device-wide staging copy pool, created with the first DStorage stream
    /// and shared by all of them (`VkDStorageStream` keeps its own `shared_ptr`), so
    /// destroying the extension before its streams can never dangle.
    std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> _copy_pool;
    /// Live streams, registered by `create_stream_handle` and unregistered at
    /// the very top of `~VkDStorageStream` (before it touches any of its own
    /// state, and *without* holding `VkDStorageStream::_mtx`).  The lock
    /// ordering is always `_streams_mtx` -> `VkDStorageStream::_mtx`: the lock
    /// may be held while calling `stream->drain_timeline()` /
    /// `stream->detach_ext()`, because a destructing stream blocks in
    /// `unregister_stream()` until the lock is released - which keeps every
    /// listed stream alive here and never takes the two locks in the opposite
    /// order, so no deadlock is possible.
    std::mutex _streams_mtx;
    luisa::vector<VkDStorageStream *> _streams;
    /// Values latched by `configure()`.  The host-staged fallback has no
    /// process-global state, so a re-configuration simply updates them (it only
    /// affects streams created afterwards).
    bool _configured{false};
    size_t _configured_staging_buffer_size{DStorageStreamOption::default_staging_buffer_size};
    uint32_t _configured_io_threads{0u};

public:
    friend class VkAccelArchiveExt;
    explicit VkDStorageExt(Device *device) noexcept : _device{device} {}
    ~VkDStorageExt() noexcept;

protected:
    [[nodiscard]] DeviceInterface *device() const noexcept override { return _device; }
    [[nodiscard]] ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept override;
    [[nodiscard]] bool configure(const DStorageConfig &config) noexcept override;
    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept override;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path) noexcept override;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path,
                                                   const DStorageFileOpenOption &option) noexcept override;
    void close_file_handle(uint64_t handle) noexcept override;
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept override;
    void unpin_host_memory(uint64_t handle) noexcept override;
    [[nodiscard]] HostMemoryInfo allocate_host_memory_handle(size_t size_bytes,
                                                             const DStorageHostMemoryOption &option) noexcept override;
    void free_host_memory_handle(uint64_t handle) noexcept override;
    // ---- Phase 3: asynchronous errors & flow control ----------------------
    // The handle of a DStorage stream is the `VkDStorageStream` itself (see
    // `create_stream_handle`), so every one of these is one cast plus a forward.
    void set_stream_error_callback(uint64_t stream_handle,
                                   DStorageErrorCallback callback) noexcept override;
    [[nodiscard]] DStorageErrorRecord poll_stream_last_error(
        uint64_t stream_handle) noexcept override;
    void cancel_stream_requests(uint64_t stream_handle,
                                uint64_t mask, uint64_t value) noexcept override;
    [[nodiscard]] DStorageQueueStatus query_stream_queue_status(
        uint64_t stream_handle) const noexcept override;

public:
    /// Size of the host range the opaque `handle` refers to (0 for a null
    /// handle).  The handle is the address of the `VkDStoragePinnedMemory` that
    /// `pin_host_memory()` allocated, so this is one load - no map, no lock.
    [[nodiscard]] size_t pinned_memory_size(uint64_t handle) noexcept;
    /// Stream registration, see `_streams_mtx` for the lock ordering.
    void register_stream(VkDStorageStream *stream) noexcept;
    void unregister_stream(VkDStorageStream *stream) noexcept;
    /// Blocks until every registered stream's direct timeline drained.  Called
    /// before an imported host range or mapped file is released, because its
    /// VkBuffer may still be the source of an in-flight direct copy.
    void drain_all_stream_timelines() noexcept;
[[nodiscard]] bool supports_compression(Compression algorithm) const noexcept override {
            // `GDeflate` is decoded (and encoded) by the shared Microsoft-compatible
            // CPU codec, so the fallback is binary compatible with `dstorage.dll` in
            // both directions.
            return algorithm == Compression::None ||
                   algorithm == Compression::GDeflate;
        }
void compress(const void *data, size_t size_bytes,
            Compression algorithm, CompressionQuality quality,
            luisa::vector<std::byte> &result) noexcept override;
        /// `None` and `GDeflate` both get a zero-allocation compressor: the
        /// caller's buffer is written directly by the shared CPU codec, so a
        /// repeated compression loop neither allocates nor takes a lock.
        [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_compressor(
            Compression algorithm,
            CompressionQuality quality = CompressionQuality::Default,
            uint32_t threads = 0u) noexcept override;
        };

}// namespace lc::vk