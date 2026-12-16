#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <thread>
#include <luisa/core/blob.h>
#include <luisa/core/logging.h>
#include <luisa/core/spin_mutex.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage_command.h>
/// The shared, backend-independent write planner/validator (`DStorageWritePlan`,
/// `dstorage_plan_write`, `DStorageWriteReservationCursor`).  The Vulkan download
/// engine plans every request through it instead of re-deriving the destination
/// arithmetic, so a request is rejected here exactly like on CUDA/DX.
#include <luisa/runtime/rhi/dstorage_write_plan.h>
#include "device.h"
// The native DStorage stream uses the complete `lc::vk::Stream`/`Event` types
// (its internal COPY stream is signalled/waited through them), not just the
// forward declarations `device.h` carries.
#include "stream.h"
// Sparse downloads retain read-only residency leases in GPU-completion callbacks.
#include "sparse_residency_registry.h"
#include "upload_buffer.h"

namespace luisa::platform {
struct ConcurrentFileReader;
}// namespace luisa::platform

namespace lc::vk {

class VkDStorageState;
class VkDStorageFile;

/// File-local copy-engine types.  The engine itself (worker threads, job
/// publication, wake-up protocol) is entirely inside
/// `src/backends/vk/dstorage.cpp`; only the plain task record has to be
/// visible here, because `VkDStorageStream` batches its host copies in a
/// `luisa::vector<StagingCopyTask>`.
namespace vk_dstorage_detail {
/// One deferred host copy into the staging slot: `size` bytes from `src` (memory)
/// or from `file` at `file_offset` to `dst_off` bytes into the slot's mapping.
struct StagingCopyTask {
    const std::byte *src{nullptr};
    VkDStorageFile *file{nullptr};
    uint64_t file_offset{0u};
    uint64_t cancellation_tag{0u};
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

    /// Import `[ptr, ptr + size_bytes)` as a `VkBuffer`.
    ///
    /// `writable` selects the usage mask: an upload source is imported with
    /// `VK_BUFFER_USAGE_TRANSFER_SRC_BIT` only, while a `Download` /
    /// `Bidirectional` role additionally carries `VK_BUFFER_USAGE_TRANSFER_DST_BIT`
    /// so the range may legally be the *destination* of a `vkCmdCopyBuffer`
    /// (VUID-vkCmdCopyBuffer-dstBuffer-00032).  Const-originated memory is never
    /// imported for writing.
    ///
    /// The probe requires `HOST_VISIBLE | HOST_COHERENT` memory, so a successful
    /// import never needs an explicit `vmaInvalidateAllocation` after the copy.
    [[nodiscard]] bool try_import(Device *device, const void *ptr, size_t size_bytes,
                                  bool is_file_mapping, bool writable) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return _buffer != VK_NULL_HANDLE; }
    [[nodiscard]] VkBuffer vk_buffer() const noexcept { return _buffer; }
    [[nodiscard]] size_t base_offset() const noexcept { return _base_offset; }
    [[nodiscard]] size_t imported_size() const noexcept { return _imported_size; }
};
}// namespace vk_dstorage_detail

/// A host range registered through `Device::pin_dstorage_memory()`.
///
/// The runtime handle is the address of one of these objects, so resolving a
/// request is a single pointer dereference - no per-request hash-map lookup and
/// no spin lock in the device state.
class VkDStoragePinnedMemory {
    const std::byte *_host_ptr{nullptr};
    size_t _size_bytes{0u};
    /// Role of the range (`DStorageHostMemoryUsage`).  Only `Download` /
    /// `Bidirectional` may be a write destination, so the download encoder repeats
    /// that check instead of inferring it from a bare address.
    DStorageHostMemoryUsage _usage{DStorageHostMemoryUsage::Upload};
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
    VkDStoragePinnedMemory(Device *device, const void *ptr, size_t size_bytes,
                           DStorageHostMemoryUsage usage = DStorageHostMemoryUsage::Upload) noexcept;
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
    /// Role this range was registered/allocated with.
    [[nodiscard]] DStorageHostMemoryUsage usage() const noexcept { return _usage; }
    /// True when the range may be a download (write) destination.
    [[nodiscard]] bool writable() const noexcept {
        return dstorage_host_memory_is_cpu_readable(_usage);
    }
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
    /// VMA allocation behind an owned range (invalid for an imported one), so the
    /// download completion path can invalidate a non-coherent range after the GPU
    /// wrote it.
    [[nodiscard]] VmaAllocation native_vma_allocation() const noexcept;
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
    /// Committed logical size.  Atomic because a growing handle commits from the
    /// completion worker while the caller may read `size_bytes()`.
    std::atomic<size_t> _size_bytes{0u};
    /// Access this handle was granted (`FileCreationInfo::access` is
    /// authoritative).  A `WriteOnly`/`ReadWrite` handle is opened positionally and
    /// is never mapped, so a `ReadWrite` file never carries a stale whole-file read
    /// view.
    DStorageFileAccess _access{DStorageFileAccess::ReadOnly};
    /// Physical growth granularity requested at open/create time (0 = default).
    size_t _growth_quantum_bytes{0u};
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
    /// Concurrent positional reader wrapping `_file_handle` for read-only,
    /// non-overlapped unmapped handles. Destroyed before `_file_handle`.
    luisa::platform::ConcurrentFileReader *_concurrent_reader{nullptr};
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

    // ---- growth coordinator (download direction) ---------------------------
    /// Guards the fields below.  Every growing/append request of this handle
    /// registers its reservation frontier in submission order and completes it once
    /// its data, gap fill and metadata are done; the *commit* value is only ever the
    /// contiguous completed prefix, so a later reservation that finishes early can
    /// never expose EOF (or `Complete`) past an unfinished predecessor.
    mutable std::mutex _growth_mtx;
    /// Serialises the *OS* metadata operations (`SetEndOfFile` / `ftruncate` /
    /// `SetFileInformationByHandle` / `posix_fallocate`) themselves, so two streams
    /// growing one handle can never interleave a truncate with a write.  Lock order
    /// is `_os_mtx` -> `_growth_mtx`; nothing takes them in the other order.
    mutable std::mutex _os_mtx;
    /// Sequence numbers start at 1: 0 is the "no growth" sentinel a download stage
    /// carries, so the first real reservation must not collide with it.
    uint64_t _next_growth_sequence{1u};
    uint64_t _next_commit_sequence{1u};
    struct GrowthEntry {
        uint64_t sequence{0u};
        size_t frontier{0u};
        bool done{false};
        luisa::shared_ptr<DStorageFileControl> control;
        luisa::shared_ptr<DStorageAppendReceipt> receipt;
    };
    luisa::vector<GrowthEntry> _pending_growth;
    /// Logical/physical capacity already prepared by the metadata step.
    size_t _prepared_physical_size{0u};
    /// Highest contiguous frontier already published through
    /// `DStorageFileControl::commit()`.  Atomic because the read-only `read()` bound
    /// and `query_file_info_handle()` observe it without taking `_growth_mtx`.
    /// Only `complete_growth()` advances it - never `set_size()`, which merely makes
    /// the *reserved* range addressable.
    std::atomic<size_t> _committed_frontier{0u};
    /// Highest reservation frontier ever recorded (retained after a failure clears
    /// the pending list, so route diagnostics never shrink).
    size_t _reserved_frontier{0u};
    /// True once a growing/append write of this handle failed: further growth is
    /// rejected (`DStorageWriteReject::GrowthFailed`).
    std::atomic_bool _growth_failed{false};
    /// True once the OS really granted the physical reservation (a successful
    /// `FileAllocationInfo` / `posix_fallocate`), i.e. `physical_preallocation_completed`
    /// is a *proof*, not a request hint.
    std::atomic_bool _physical_preallocation_done{false};

public:
    /// Read-only open (the legacy entry point).
    VkDStorageFile(Device *device, luisa::string_view path,
                   const DStorageFileOpenOption &option = {}) noexcept;
    /// Create (or truncate) `path` to exactly `initial_size_bytes` and open it
    /// writable.  Nothing is mapped: a created output is never pinned as a whole
    /// file, so downloads write positionally.
    VkDStorageFile(Device *device, luisa::string_view path,
                   size_t initial_size_bytes,
                   const DStorageFileCreateOption &option) noexcept;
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
    [[nodiscard]] size_t size_bytes() const noexcept {
        return _size_bytes.load(std::memory_order_acquire);
    }
    /// Highest *published* (committed) logical size.  This - not `size_bytes()` -
    /// is what a read may address: a reservation that was prepared but not yet
    /// committed is not part of the file's visible contents.
    [[nodiscard]] size_t committed_size_bytes() const noexcept {
        return _committed_frontier.load(std::memory_order_acquire);
    }
    [[nodiscard]] DStorageFileAccess access() const noexcept { return _access; }
    [[nodiscard]] bool writable() const noexcept { return dstorage_file_access_writable(_access); }
    [[nodiscard]] bool readable() const noexcept { return dstorage_file_access_readable(_access); }
    [[nodiscard]] size_t growth_quantum_bytes() const noexcept { return _growth_quantum_bytes; }
    [[nodiscard]] luisa::string_view path() const noexcept { return _path; }
    /// Base of the read-only file mapping, or null when the file could not be
    /// mapped (`read()` then serves every request with positional reads).
    [[nodiscard]] const std::byte *mapped_data() const noexcept { return _mapped_data; }
    /// True when this file has a lock-free concurrent positional reader attached.
    [[nodiscard]] bool has_concurrent_reader() const noexcept { return _concurrent_reader != nullptr; }
    /// True when the file was opened in streaming mode: no mapping exists at all
    /// and every request is served by a positional read into the staging ring.
    [[nodiscard]] bool is_streaming() const noexcept { return _streaming; }
    [[nodiscard]] vk_dstorage_detail::VkImportedHostBuffer const &imported_buffer() const noexcept {
        return _imported;
    }
    /// Read `size` bytes at `offset` into `dst`.  Returns false (without
    /// touching `dst`) when the range is out of bounds or the read fails.
    [[nodiscard]] bool read(uint64_t offset, size_t size, void *dst) noexcept;
    /// Positional write of `size` bytes at `offset`.  It never extends the file: the
    /// growth step prepares capacity first (`set_size`), so a short write is an
    /// error instead of a silently truncated output.
    [[nodiscard]] bool write(uint64_t offset, size_t size, const void *src) noexcept;
    /// Write `size` zero bytes at `offset` (the newly exposed gap of a reservation).
    [[nodiscard]] bool zero_range(uint64_t offset, size_t size) noexcept;
    /// Ensure the OS file can hold `size_bytes` (grow only, never shrinks) and
    /// commit the logical size.  Also preallocates up to the next growth quantum
    /// when the platform allows it.
    [[nodiscard]] bool set_size(size_t size_bytes) noexcept;
    /// Flush this file's data *and* its size metadata.
    [[nodiscard]] bool flush() noexcept;
    /// Ensure logical/physical capacity for `frontier_bytes` before the first
    /// write of a reserved range.
    [[nodiscard]] bool prepare_capacity(size_t frontier_bytes) noexcept;
    /// Record one growing/append reservation.  Returns its sequence, or
    /// `invalid_growth_sequence` when this handle is already poisoned for growth; the
    /// caller must then fail its own receipt/control instead of queueing stages, so a
    /// poisoned coordinator can never leave a receipt `Reserved` forever.
    static constexpr uint64_t invalid_growth_sequence = ~uint64_t{0u};
    [[nodiscard]] uint64_t begin_growth(
        size_t frontier_bytes,
        luisa::shared_ptr<DStorageFileControl> control = nullptr,
        luisa::shared_ptr<DStorageAppendReceipt> receipt = nullptr) noexcept;
    /// Mark growth sequence `sequence` complete.  Every sequence that now forms a
    /// contiguous completed prefix publishes its frontier through
    /// `DStorageFileControl::commit()` and completes its append receipt, in
    /// reservation order.
    void complete_growth(uint64_t sequence) noexcept;
    /// Poison further growth of this handle and fail every reservation still waiting
    /// for its commit.
    void report_growth_failure() noexcept;
    /// Diagnostic snapshot used by `query_file_info_handle()`.
    void growth_snapshot(size_t &committed_size_bytes, size_t &reserved_size_bytes,
                         bool &failed) noexcept;
    [[nodiscard]] bool growth_failed() const noexcept;
    /// True only when the OS actually granted the physical reservation.
    [[nodiscard]] bool physical_preallocation_completed() const noexcept {
        return _physical_preallocation_done.load(std::memory_order_acquire);
    }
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
class VkDStorageStream final {
public:
    /// Upper bound of slots in the pipelined staging ring.  The *actual* count is
    /// `_ring_slot_count`, derived from the staging budget and the slot size (see
    /// the constructor), so a 32 MiB budget with 2 MiB slots runs 16 slots while a
    /// small budget keeps the historical 4.
    static constexpr size_t kMaxRingSlots = 16u;
    /// Upper bound of the download readback ring.  Independent of any upload bound:
    /// the two rings never share a slot, a memory type or a retirement condition.
    static constexpr size_t kMaxDownloadSlots = 64u;
    /// Slots of a `cached` ring: the whole ring is kept hot in the CPU's last-level
    /// cache, so the GPU's PCIe DMA reads snoop it instead of going to DRAM and the
    /// host fill never *writes* DRAM either.  `4 x 4 MiB = 16 MiB` measured 10.4 ms
    /// on a 256 MiB case where the 16-slot (64 MiB) ring - which thrashes L3 and
    /// lands back on the write-combined number - took 14.1 ms, so pipeline depth is
    /// *not* worth the extra footprint in this mode.
    static constexpr size_t kCachedRingSlots = 4u;
    /// Command buffers of the direct transfer ring *base* allocation.  Matches
    /// `kMaxRingSlots` so every in-flight upload slot submission always finds a free
    /// command buffer; the download direction owns a deeper readback ring
    /// (`kMaxDownloadSlots`), so a download stream grows this ring up to
    /// `kMaxCmdSlots` on first use (`_reserve_cmd_capacity_for_download()`) instead of
    /// letting the command ring become its depth limiter.  The base allocation is what
    /// an upload stream keeps: the extra buffers are allocated lazily and only for a
    /// direct download stream.
    static constexpr size_t kCmdSlots = 16u;
    /// Upper bound of the command-buffer ring: the deeper of the two data rings, so
    /// neither direction's `_acquire_download_slot`/`_acquire_slot` depth is capped by
    /// command-buffer reuse.  `_cmd_slot_count` is the number actually allocated.
    static constexpr size_t kMaxCmdSlots =
        kMaxRingSlots > kMaxDownloadSlots ? kMaxRingSlots : kMaxDownloadSlots;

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

    /// A zero-copy *upload* source whose lifetime a submitted batch extends: the
    /// submission's timeline value is the fence that retires it, and until then
    /// the source object (its `VkBuffer`, its mapping, its registration) stays
    /// alive because it holds one extra reference.
    ///
    /// A download stage never uses this: its host publication can only run after
    /// the GPU fence of its own copy was observed (`_wait_download_stage_gpu`), so
    /// the reference it took at encode time is given back right there
    /// (`_publish_download_stage_locked`) instead of being reaped against a
    /// timeline that may belong to the other engine.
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

    /// One slot of the *download* readback ring.
    ///
    /// Deliberately not a `StagingSlot`: a download slot is filled by the GPU
    /// (`VK_BUFFER_USAGE_TRANSFER_DST_BIT`) and read by the host, i.e. the opposite
    /// memory type, usage flag, fill direction and retirement condition.  A slot is
    /// reusable only after *both* phases finished - the GPU copy (`gpu_fence`) and
    /// the host consumption that publishes the bytes (`host_pending`).
    ///
    /// The storage is an `UploadBuffer` (a `Buffer` subclass) because the internal
    /// COPY-stream fallback and the texture readback address the destination
    /// through a plain buffer handle (`BufferCopyCommand` /
    /// `TextureToBufferCopyCommand`), exactly like the upload ring does.
    struct DownloadSlot {
        vstd::unique_ptr<UploadBuffer> buffer;
        void *mapped{nullptr};
        size_t capacity{0u};
        /// True when the granted memory is HOST_COHERENT, i.e. no explicit
        /// `vmaInvalidateAllocation` is needed before the host reads the slot.
        bool coherent{false};
        /// True from the moment a copy is recorded into the slot until its host stage
        /// published the bytes: the only condition that keeps a slot out of the free
        /// list (so the two-phase retirement is one flag, not a state machine).
        bool host_pending{false};
    };

    /// What a deferred host stage does with the bytes of its slot once the GPU copy
    /// retired.
    enum class DownloadStageKind : uint8_t {
        /// Copy into a pageable caller pointer / pinned range without a native
        /// `VkBuffer` (the ring exists exactly for this case).
        RawCopy = 0,
        /// Positional write into a file (plus growth preparation/commit).
        FileWrite = 1,
        /// The bytes already went into a native (owned/imported) host `VkBuffer`:
        /// only invalidation and the growth/flush publication remain.
        NativeDestination = 2,
    };

    /// Which engine (and therefore which timeline) retires a stage's GPU copy.
    enum class DownloadGpu : uint8_t {
        /// Recorded but not submitted yet: not runnable.
        Pending = 0,
        /// The stage carries no GPU copy at all (a zero-byte append).
        None = 1,
        /// The direct transfer queue's timeline semaphore (`gpu_fence`/`gpu_marker`).
        DirectTimeline = 2,
        /// The internal COPY stream's timeline event (`_ring_event`).
        CopyStreamEvent = 3,
        /// Claimed by the thread that owns the submission section right now
        /// (`_dl_submitting`): its command buffer is being recorded and submitted
        /// with `_dl_mtx` *released*.  Exactly like `Pending` this is "not
        /// runnable", so the publication worker never publishes a copy that is not
        /// in flight yet and no second flusher submits the same stage twice.  A
        /// claimed stage can never be dropped by the queue compaction either,
        /// because publication (and therefore `_download_pending_head`) stops at
        /// the first stage that is not runnable - which is exactly this one.
        Submitting = 4,
    };

    /// One `vkCmdCopyImageToBuffer` region of a texture chunk: the chunk is a
    /// contiguous window of the request's *external* layout, and every piece is one
    /// (row / row-range) of it, written tightly into the slot at `slot_offset`.
    struct DownloadPiece {
        uint32_t level{0u};
        PixelStorage storage{PixelStorage::BYTE1};
        uint3 tex_offset{uint3::zero()};
        uint3 tex_size{uint3{1u}};
        size_t slot_offset{0u};
        /// Native-pitch override of the recorded copy (`0` = tightly packed at
        /// `tex_size.x`).  A sparse tile is stored at its *native* tile shape while
        /// the `imageExtent` stays clipped at the mip edge, so its row pitch is the
        /// tile width and its slice pitch the tile height (both in texels).
        uint32_t buffer_row_pitch{0u};
        uint32_t buffer_image_height{0u};
    };

    /// One download *operation*: the request a stage came from.  A request is
    /// several stages (a buffer/texture request is split into ring-sized chunks), and
    /// a failure anywhere in it is terminal for the whole request:
    ///
    ///  * a stage that fails marks the operation, so every *later* stage of the same
    ///    request fails closed instead of publishing (a hole in the middle of a
    ///    growing append must never be exposed by the last chunk's commit);
    ///  * a request that owns a growth reservation poisons the handle's growth
    ///    coordinator once, which fails its receipt and stops the committed
    ///    watermark - a fixed write, a `flush()` or a transient credit shortage owns
    ///    no reservation and therefore leaves growth untouched.
    ///
    /// Shared by every stage of the request (`shared_ptr`), so the worker can observe
    /// it across the copies it makes of a stage.
    struct DownloadOperation {
        /// Set by the first failing stage of the request.
        std::atomic_bool failed{false};
        /// True when this request registered a growth reservation
        /// (`VkDStorageFile::begin_growth`) - the only case that may poison growth.
        bool growth_owned{false};
    };

    /// Host-side re-pitch of one `vkCmdCopyImageToBuffer` window whose external
    /// row/slice pitch is not a 4-byte multiple (and therefore cannot be expressed
    /// as a `VkBufferImageCopy2.bufferOffset` grid).
    ///
    /// The GPU writes `rows` *tight* rows (`tight_row` bytes each) back to back at
    /// `slot_offset`; the host stage expands them into the external layout, which
    /// is `rows * eff_row` bytes (plus the slice tail padding, which stays zero).
    /// Row `j` of the window therefore lands at `window_offset + j * eff_row`, so
    /// no per-row table is needed.
    struct DownloadRepitch {
        /// First external byte this window covers.
        size_t window_offset{0u};
        /// External bytes of the window (zeros + re-pitched rows).
        size_t window_bytes{0u};
        /// Finite offset in the slot of the first tight row.
        size_t slot_offset{0u};
        size_t tight_row{0u};
        size_t eff_row{0u};
        /// Rows the GPU copy produced.
        uint32_t rows{0u};
    };

    /// One deferred host stage of a download operation.
    struct DownloadStage {
        DownloadStageKind kind{DownloadStageKind::RawCopy};
        /// Slot index, or `kNoSlot` for a copy that wrote straight into a native
        /// host buffer.
        size_t slot{kNoSlot};
        static constexpr size_t kNoSlot = std::numeric_limits<size_t>::max();
        // ---- GPU copy to record ------------------------------------------
        /// Source `Buffer` handle of a buffer chunk (0 for a texture chunk or a
        /// stage without a GPU copy).
        uint64_t src_handle{0u};
        /// First source byte of a buffer chunk.
        size_t src_offset{0u};
        /// Piece range of a texture chunk inside `_download_pieces`.
        size_t piece_begin{0u};
        size_t piece_end{0u};
        bool is_texture{false};
        /// True when the texture is a sparse resource: the stage's residency box has
        /// to be proven mapped again right before it is submitted.  The proof is owned
        /// by the COPY stream's GPU-completion callback, independently of `_dl_mtx`.
        bool sparse{false};
        /// Texture resource of a texture chunk (borrowed; the caller owns it).
        Texture *texture{nullptr};
        /// Native host `VkBuffer` a direct (no-ring) copy writes into.
        VkBuffer native_buffer{VK_NULL_HANDLE};
        VmaAllocation native_allocation{VK_NULL_HANDLE};
        /// First byte of the native destination range (offset inside the buffer).
        size_t native_offset{0u};
        // ---- host publication --------------------------------------------
        /// Destination of a `RawCopy` (absolute address of the first published byte).
        std::byte *raw_dst{nullptr};
        /// Destination file of a `FileWrite` / `NativeDestination` publication.
        VkDStorageFile *file{nullptr};
        /// File destination offset of the first byte (`FileWrite`).
        size_t file_offset{0u};
        /// Bytes the GPU wrote into the slot / the native destination.
        size_t copy_bytes{0u};
        /// Whether the OS file must be flushed before the completion publishes.
        bool flush{false};
        /// Growth sequence to complete after data + gap fill (0 = no growth).  Only
        /// the *last* chunk of a request carries it.
        uint64_t growth_sequence{0u};
        /// Reservation frontier whose capacity preparation must happen before the
        /// first write of the range.  Only the *first* chunk carries it.
        size_t growth_frontier{0u};
        /// True for *every* stage of a growing request (not only the first/last): a
        /// failure in a middle chunk has to stop the watermark and fail the receipt,
        /// which only `report_growth_failure()` does.  Fixed writes and flush-only
        /// stages leave it false, so they never poison growth.
        bool growth_owned{false};
        /// The request this stage belongs to (failure is operation-scoped, see
        /// `DownloadOperation`).
        std::shared_ptr<DownloadOperation> operation;
        /// Bytes of the zero-fill gap that precedes `file_offset` (0 = none).  Only
        /// the first chunk carries them.
        size_t zero_fill_offset{0u};
        size_t zero_fill_size{0u};
        /// Cancellation tag of the request this stage came from, so a failed publication
        /// reports the same tag the request carried (diagnostics only).
        uint64_t cancellation_tag{0u};
        /// Backlog this stage retires when it publishes.
        uint32_t retire_requests{0u};
        uint64_t retire_bytes{0u};
        /// Retained ranges this stage keeps alive until it published.
        VkDStorageFile *retained_file{nullptr};
        VkDStoragePinnedMemory *retained_pinned{nullptr};
        /// Set when the engine could not even submit this stage (no usable COPY
        /// stream for an image copy).  Such a stage never runs a copy and never
        /// publishes slot bytes: the worker fails it closed instead.
        bool failed{false};
        /// True when the slot holds *tight* rows that the host has to re-pitch
        /// (see `DownloadRepitch`).
        bool repitch{false};
        DownloadRepitch repitch_info{};
        // ---- completion --------------------------------------------------
        /// Engine that retires the copy, its timeline value and (direct engine only)
        /// the host-marker sequence observed by `_wait_marker_or_timeline`.
        DownloadGpu gpu{DownloadGpu::Pending};
        uint64_t gpu_fence{0u};
        uint32_t gpu_marker{0u};
    };

    /// One deferred completion action that may only run once `after_stages` stages
    /// of this stream have published: a batch of user callbacks and/or a public
    /// event signal.  Ordered, so a later GPU value can never overtake the host
    /// publication of an earlier download.
    struct DownloadPublishOp {
        size_t after_stages{0u};
        /// *Wait token* of the event to signal, not a raw `Event *`.
        ///
        /// A deferred signal outlives the caller's `signal()` call by design, so a
        /// bare pointer would dangle the moment the caller destroys its
        /// `luisa::compute::Event` wrapper (`~Event` knows nothing about a publish
        /// op).  `Event::~Event` clears `token->evt` under `token->mtx` *before* it
        /// destroys the timeline semaphore, so the worker resolves the pointer under
        /// that same lock: it either signals a live event or observes `nullptr` and
        /// skips, and the semaphore can never be destroyed under it.
        std::shared_ptr<EventWaitToken> event_token;
        uint64_t event_fence{0u};
        luisa::vector<luisa::move_only_function<void()>> callbacks;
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

    /// Everything one direct-engine queue submission has to resolve *under*
    /// `_dl_mtx`, so that the driver work itself (`vkBeginCommandBuffer`,
    /// `vkCmdCopyBuffer`, the marker tail, `vkEndCommandBuffer`, `vkQueueSubmit`)
    /// runs with the lock released.
    ///
    /// The split is safe because of `_dl_submitting`: at most one such submission
    /// exists at a time, which is what keeps the reserved timeline values in
    /// submission order (a later submitter can never take a lower value and signal
    /// it first) and stops a second flusher from submitting the same stages.  Every
    /// field below is *copied* under the lock; nothing here points into
    /// `_download_pending` or `_download_pieces`, both of which the owning thread may
    /// still be appending to while the lock is released.
    struct DirectSubmission {
        VkCommandBuffer cmd{VK_NULL_HANDLE};
        size_t cmd_index{0u};
        /// Timeline value this submission signals (reserved under the lock).
        uint64_t signal_value{0u};
        /// Host-marker sequence at the tail of the command buffer (0 = no marker).
        uint32_t marker_seq{0u};
        /// Timeline value that has to retire before the command buffer may be
        /// recorded into again (0 = free).  Waited for outside the lock, *before*
        /// the value this submission signals is reserved.
        uint64_t cmd_reuse_fence{0u};
        /// `_wait_chain_fence` as it was when the submission was resolved.
        uint64_t wait_chain_fence{0u};
        /// Resolved *tail* wait of `_pending_waits` (an external event this
        /// submission has to wait for on the GPU).
        VkSemaphore wait_semaphore{VK_NULL_HANDLE};
        uint64_t wait_value{0u};
        VkFence wait_fence{VK_NULL_HANDLE};
        Event *wait_event{nullptr};
        EventWaitEntry tail_entry{};
        std::shared_ptr<EventWaitToken> token;
        /// `token->mtx` / `event->_submission_mtx`, held from the resolution until the
        /// submission that carries the wait recorded its fence (the semaphore must not
        /// be destroyed in between: VUID-vkDestroySemaphore-semaphore-05149).
        std::unique_lock<std::mutex> token_lock;
        std::unique_lock<std::mutex> submission_lock;
        /// Drops both event locks; never called before `vkQueueSubmit` recorded the
        /// wait fence.
        void release_event_locks() noexcept {
            if (submission_lock.owns_lock()) { submission_lock.unlock(); }
            if (token_lock.owns_lock()) { token_lock.unlock(); }
        }
    };

    /// Private, always-atomic home of `DStorageStreamCounters`.
    ///
    /// `query_stream_info_handle()` must never take a lock (it may run while the
    /// encoder or the publication worker holds `_dl_mtx`), so every reported number
    /// is one relaxed `std::atomic<uint64_t>`: the snapshot it returns is a set of
    /// individually monotonic reads, not one atomic instant, which the public
    /// contract explicitly allows.  Fields that this engine cannot observe stay 0 and
    /// are documented at their increment site.
    struct CounterSet {
        std::atomic<uint64_t> commands{0u};
        std::atomic<uint64_t> descriptors{0u};
        std::atomic<uint64_t> coalesced_copies{0u};
        std::atomic<uint64_t> copy_submissions{0u};
        std::atomic<uint64_t> io_submissions{0u};
        std::atomic<uint64_t> io_writes{0u};
        std::atomic<uint64_t> command_buffers{0u};
        std::atomic<uint64_t> fences{0u};
        std::atomic<uint64_t> events{0u};
        std::atomic<uint64_t> callbacks{0u};
        std::atomic<uint64_t> slot_acquires{0u};
        std::atomic<uint64_t> slot_waits{0u};
        std::atomic<uint64_t> slot_wait_microseconds{0u};
        std::atomic<uint64_t> slot_reuses{0u};
        std::atomic<uint64_t> gpu_ready_requests{0u};
        std::atomic<uint64_t> gpu_ready_bytes{0u};
        std::atomic<uint64_t> host_retired_requests{0u};
        std::atomic<uint64_t> host_retired_bytes{0u};
        std::atomic<uint64_t> allocation_operations{0u};
        std::atomic<uint64_t> registration_operations{0u};
        std::atomic<uint64_t> staged_fallbacks{0u};
        std::atomic<uint64_t> direct_io_failures{0u};
        std::atomic<uint64_t> d2h_copies{0u};
        std::atomic<uint64_t> d2h_bytes{0u};
        std::atomic<uint64_t> host_memcpy_bytes{0u};
        std::atomic<uint64_t> repitch_bytes{0u};
        std::atomic<uint64_t> zero_fill_bytes{0u};
        std::atomic<uint64_t> bytes_read{0u};
        std::atomic<uint64_t> bytes_written{0u};
        std::atomic<uint64_t> short_writes{0u};
        std::atomic<uint64_t> texture_staging_allocations{0u};
        std::atomic<uint64_t> sparse_tile_copies{0u};
        std::atomic<uint64_t> metadata_operations{0u};
        std::atomic<uint64_t> preallocation_operations{0u};
        std::atomic<uint64_t> append_reservations{0u};
        std::atomic<uint64_t> commit_stalls{0u};
        std::atomic<uint64_t> flush_operations{0u};
        std::atomic<uint64_t> flush_microseconds{0u};
        std::atomic<uint64_t> delay_injections{0u};
        std::atomic<uint64_t> injected_delay_microseconds{0u};
        std::atomic<uint64_t> peak_readback_bytes{0u};
        std::atomic<uint64_t> peak_pinned_bytes{0u};
        std::atomic<uint64_t> peak_device_staging_bytes{0u};
        std::atomic<uint64_t> peak_operation_depth{0u};
        std::atomic<uint64_t> peak_worker_queue_depth{0u};
        std::atomic<uint64_t> lock_wait_microseconds{0u};
        std::atomic<uint64_t> lock_hold_microseconds{0u};
        std::atomic<uint64_t> poll_operations{0u};
        std::atomic<uint64_t> spin_operations{0u};
        std::atomic<uint64_t> block_operations{0u};
        /// Copy every field into `out` with relaxed loads (no lock, no ordering
        /// claim beyond "each field is monotonic on its own").
        void snapshot(DStorageStreamCounters &out) const noexcept;
    };

    Device *_device{nullptr};
    /// Back-pointer to the owning device state, cleared by
    /// `VkDStorageState::~VkDStorageState` through `detach_ext()`.  Atomic because
    /// `~VkDStorageStream` reads it before taking any lock (see
    /// `VkDStorageState::_streams_mtx` for the lock ordering).
    std::atomic<VkDStorageState *> _ext{nullptr};
    /// Guards every piece of per-stream state.  `mutable` so the const
    /// `query_stream_queue_status()` can reap retired work before answering.
    mutable luisa::spin_mutex _mtx;

    // ---- direct transfer engine (allocated once, never per dispatch) -------
    /// True when batches are submitted straight to `_copy_queue`.
    bool _direct_mode{false};
    VkQueue _copy_queue{VK_NULL_HANDLE};
    VkCommandPool _cmd_pool{VK_NULL_HANDLE};
    /// Primary command buffers of the ring; `_cmd_fences[i]` is the timeline value
    /// of the submission that last used buffer `i` (0 when it is free).  Only the
    /// first `_cmd_slot_count` entries are allocated.
    VkCommandBuffer _cmd_buffers[kMaxCmdSlots]{};
    uint64_t _cmd_fences[kMaxCmdSlots]{};
    /// Number of allocated command buffers of the ring: `kCmdSlots` by default (the
    /// upload geometry, where ring depth == command depth), grown to the readback ring
    /// depth by `_reserve_cmd_capacity_for_download()` on a direct download stream.
    size_t _cmd_slot_count{kCmdSlots};
    size_t _next_cmd{0u};
    /// Native timeline semaphore that retires direct submissions, its next value
    /// and the host's cached completion watermark.  The watermark is atomic because
    /// the download publication worker polls it while the submitting thread may be
    /// submitting, or waiting for, the same timeline.
    VkSemaphore _timeline_sem{VK_NULL_HANDLE};
    uint64_t _timeline_value{0u};
    std::atomic<uint64_t> _completed_value{0u};
    /// Highest timeline value whose `vkQueueSubmit` already returned (0 before the
    /// first submission).  `_timeline_value` is *reserved* in
    /// `_begin_direct_submission_locked()` and signalled only later, outside the lock,
    /// so a reader that must not wait for work it does not control - the publication
    /// worker's re-entrant `synchronize()`, whose caller is still encoding - waits on
    /// this value instead: everything in flight, nothing merely reserved.
    std::atomic<uint64_t> _last_submitted_timeline{0u};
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
    /// `synchronize()`/teardown know they have to drain it.  Atomic: the download
    /// publication worker performs deferred event signals on that stream.
    std::atomic_bool _copy_stream_dirty{false};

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
    // ---- direction and the download engine --------------------------------
    /// A stream is created as exactly one direction; a command of the other
    /// direction is rejected at dispatch before any work is recorded.
    DStorageStreamType _type{DStorageStreamType::Upload};
    /// Selected download file I/O mode: `Auto` and `HostStaged` are the modes this
    /// backend can honour (`Native` is rejected at creation because Vulkan has no
    /// portable GPU-to-file write).
    DStorageFileIOMode _download_file_io_mode{DStorageFileIOMode::Auto};
    /// `DStorageStreamOption::page_aligned_io`: a caller promise the download
    /// encoder verifies instead of silently accepting an unaligned transfer.
    bool _page_aligned_io{false};
    /// Bytes of the download readback ring budget actually granted.
    size_t _download_budget{0u};
    /// Chunk size of one download slot (`download_chunk_size`).
    size_t _download_chunk{0u};
    /// Number of download ring slots actually allocated.
    size_t _download_slot_count{0u};
    /// Bound on outstanding download operations (`download_queue_capacity`).
    uint32_t _download_queue_capacity{0u};
    DownloadSlot _download_slots[kMaxDownloadSlots]{};
    /// First slot candidate for the next acquire (a rotating hint, never a
    /// correctness requirement).
    size_t _next_download_slot{0u};
    /// Submission-ordered host stages of the download ring.  `_download_pending_head`
    /// is the oldest one, i.e. the only stage allowed to publish.
    luisa::vector<DownloadStage> _download_pending;
    size_t _download_pending_head{0u};
    /// Flat piece list of the texture chunks currently queued (`DownloadPiece`).
    /// Entries are only ever released at a *safe* boundary: one where no queued
    /// stage and no in-flight encode can still reference the index range.  Clearing
    /// it from the publication path is a lifetime bug (the encoder appends a
    /// window's pieces *before* it may block for a ring slot, so a published stage
    /// does not prove the ranges are unused); see
    /// `_trim_download_pieces_locked`.
    luisa::vector<DownloadPiece> _download_pieces;
    /// Number of piece ranges the encoder recorded but has not turned into a queued
    /// stage yet (a window between `_download_pieces.emplace_back` and the stage
    /// actually being appended).  Non-zero disables piece compaction, because the
    /// encoder holds absolute indices into `_download_pieces` while it may sleep for
    /// a ring slot.
    uint32_t _download_pieces_live{0u};
    /// Free ring credits, readable from any thread for `query_stream_queue_status()`.
    std::atomic<uint32_t> _download_free_credits{0u};
    /// Deferred completion actions (callbacks / event signals) of the download
    /// engine, ordered by the number of published stages they wait for.
    luisa::vector<DownloadPublishOp> _download_publish_ops;
    /// Monotone counters of the download stage queue: stages ever queued, stages
    /// already published (the contiguous host-publication watermark).
    size_t _download_stages_queued{0u};
    size_t _download_stages_published{0u};
    /// Number of publish ops that were dequeued and are executing right now: a
    /// `synchronize()` must not return while a callback of its own batch still runs.
    size_t _download_ops_running{0u};
    /// `download_queue_capacity` credits: the number of write requests that may be
    /// in flight at once.  Acquired at encode time, returned when a request's last
    /// stage published (0 capacity keeps the historical unbounded behaviour).
    uint32_t _download_request_credits{0u};
    /// The whole download engine (ring, stage queue, submission state, retired
    /// sources, backlog bookkeeping) is guarded by this mutex - *not* by `_mtx`.
    /// It is a plain `std::mutex` (with `_dl_cv`) because the publication worker
    /// blocks on it, and because an upload stream never touches it.  A single
    /// direction per stream is what makes the two locks safe to keep apart.
    mutable std::mutex _dl_mtx;
    std::condition_variable _dl_cv;
    /// True while a thread owns the *unlocked* driver section of
    /// `_flush_download_submission` (guarded by `_dl_mtx`).
    ///
    /// It is the single "one submission in flight" token: a second flusher returns
    /// immediately instead of submitting the same stages twice, and the owner
    /// rescans `_download_pending` after it re-takes the lock, so a stage queued
    /// during the unlocked window is never stranded.  It also freezes
    /// `_trim_download_pieces_locked()`, because the owner holds absolute
    /// `_download_pieces` indices across the window and a compaction would move
    /// them under it.
    bool _dl_submitting{false};
    /// Thread that owns the section above (meaningful only while `_dl_submitting`).
    ///
    /// A bare flag cannot tell "another thread owns the driver section" from "I own
    /// it": a re-entrant `synchronize()`/`dispatch()` from a completion callback that
    /// runs on the *owning* thread (the COPY-stream dispatch, a deferred signal) would
    /// then wait for itself forever.  `_drain_download_submissions_locked()` therefore
    /// returns instead of waiting when this is the calling thread.
    std::thread::id _dl_submit_owner{};
    /// `LUISA_VK_DSTORAGE_SCHEDULE=serial`: a *diagnostic* schedule that completes the
    /// GPU readback and the host stage of one submission before the next one is
    /// issued.  Never a production policy, never selected by `Auto`, and reported by
    /// `DStorageStreamInfo::schedule` so a measured serial baseline is labelled.
    bool _dl_serial{false};
    /// `LUISA_VK_DSTORAGE_DELAY_US=<us>[:write|metadata|flush|all]`: a real delay
    /// injected at the publication worker's file write / metadata / flush point (the
    /// only place a sleep is allowed; no submitter or coordinator ever sleeps).
    /// `_dl_delay_mask == 0` (the default) disables the hook completely.
    uint64_t _dl_delay_us{0u};
    uint32_t _dl_delay_mask{0u};
    /// Relaxed, lock-free diagnostics of this stream (see `CounterSet`).
    CounterSet _counters;
    /// Bytes of native (imported/pinned) download destinations currently in flight,
    /// so `peak_pinned_bytes` is an observed high-water mark instead of a guess.
    std::atomic<uint64_t> _inflight_native_bytes{0u};
    /// Reusable region/run lists of one direct download submission: members (not
    /// locals) so a batch of thousands of fragments allocates nothing per flush, and
    /// safe to reuse because `_dl_submitting` allows one submission at a time.
    luisa::vector<VkBufferCopy> _download_copy_regions;
    /// One coalesced `vkCmdCopyBuffer` call: a consecutive region of
    /// `[region_begin, region_end)` in `_download_copy_regions`.
    struct DownloadCopyRun {
        VkBuffer src{VK_NULL_HANDLE};
        VkBuffer dst{VK_NULL_HANDLE};
        size_t region_begin{0u};
        size_t region_end{0u};
    };
    luisa::vector<DownloadCopyRun> _download_copy_runs;
    /// The single publication worker of this stream: it waits for a stage's GPU
    /// fence, runs the host side (positional write / raw memcpy / invalidation),
    /// releases its slot credit and advances the publication watermark.  Nothing on
    /// the submitting path ever runs a host stage inline except at teardown.
    std::thread _dl_worker;
    bool _dl_worker_running{false};
    /// Set by the destructor: the worker drains the queue and then exits.
    bool _dl_stop{false};
    /// Active cancellation filters (`cancel_requests()`); cleared by
    /// `synchronize()`.  A dedicated mutex, because `cancel_requests()` may be
    /// called from any thread while the download encoder walks the list under
    /// `_dl_mtx`.
    mutable std::mutex _cancel_mtx;
    luisa::vector<CancelRule> _cancel_rules;
    /// Test-only fault injection (`LUISA_VK_DSTORAGE_FAULT_STAGE`, 0 = disabled):
    /// the 1-based index of the host stage of this stream that fails exactly like a
    /// failing OS write, so the "a failed *fixed* write must not poison growth" and
    /// "a publication failure reaches the error handler" contracts are testable
    /// without a real short write.
    uint32_t _fault_stage{0u};
    /// Host stages this stream already executed (fault-injection index).
    std::atomic<uint32_t> _dl_stages_executed{0u};
    // ---- image-copy legality of the selected COPY queue family --------------
    /// `VkQueueFamilyProperties::minImageTransferGranularity` of the queue family
    /// every image copy of this stream is submitted on (the transfer/COPY family,
    /// in both the direct and the COPY-stream engine).  A texture/mip/sparse region
    /// that does not respect it is an invalid copy, so it is rejected fail-closed
    /// instead of being recorded.
    uint3 _image_transfer_granularity{uint3{1u, 1u, 1u}};
    /// The same family's `timestampValidBits`, recorded per the plan.  The download
    /// path waits on timeline semaphores, so it needs no timestamp; the value is
    /// recorded (and logged) so the capability of the selected engine is known
    /// instead of assumed.
    uint32_t _image_transfer_timestamp_valid_bits{0u};
    /// False when the queue family of the selected engine could not be resolved
    /// (an ignored/out-of-range index): every image copy is then *unproven* and is
    /// rejected rather than submitted with an assumed 1x1x1 granularity.
    bool _image_copy_granularity_proven{false};

    // ---- asynchronous error reporting -------------------------------------
    /// Guards `_error_callback` / `_has_error_handler` / `_last_error`.  A
    /// dedicated mutex (not `_mtx`) so a callback can never deadlock against the
    /// stream lock, and so `set_error_callback()` from another thread is safe.
    mutable std::mutex _error_mtx;
    /// The installed handler, owned through a `shared_ptr` so `_deliver_pending_errors()`
    /// can *snapshot* it under `_error_mtx` and then call it with **no lock held**:
    /// replacing the callback (from another thread, or re-entrantly from the handler
    /// itself) then only drops one reference instead of destroying the very functor that
    /// is being executed.
    std::shared_ptr<DStorageErrorCallback> _error_callback;
    /// Atomic so the hot path can ask "may this failure be reported instead of
    /// aborting?" without taking `_error_mtx`.
    std::atomic_bool _has_error_handler{false};
    DStorageErrorRecord _last_error;
    /// Records collected while `_mtx` is held, delivered by
    /// `_deliver_pending_errors()` right after it has been released, so a user
    /// callback never runs under the stream lock.  Guarded by `_error_mtx`: the
    /// delivery *swaps* them out under that lock and only then runs user code, so the
    /// handler never observes `_error_mtx` held against it.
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
    /// `VkDStorageState::_copy_pool`), so a device with several streams still owns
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

    // ---- download engine ---------------------------------------------------
    /// Allocates the bounded readback ring.  Returns false (leaving the stream
    /// without a download engine, which `create_stream_handle` rejects) when the
    /// device refuses the host-visible TRANSFER_DST buffers.
    [[nodiscard]] bool _init_download_ring(size_t budget, size_t chunk,
                                          size_t slots) noexcept;
    /// Frees every ring buffer after the device drained this stream.
    void _destroy_download_ring() noexcept;
    /// Starts the single publication worker (idempotent).
    void _start_download_worker() noexcept;
    /// Stops the publication worker after it drained its queue.  Requires that
    /// every queued submission was submitted and the device drained.
    void _stop_download_worker() noexcept;
    /// The publication worker's main loop.
    void _run_download_worker() noexcept;
    /// Reserve one ring slot for a chunk.  Blocks on `_dl_cv` (finishing older
    /// stages through the worker, *never* inline and never by draining the whole
    /// stream) while the ring is exhausted, so a request is never silently
    /// truncated.
    [[nodiscard]] DownloadSlot *_acquire_download_slot(
        std::unique_lock<std::mutex> &lk) noexcept;
    /// Take one `download_queue_capacity` credit for a new request, blocking on
    /// `_dl_cv` while the configured number of requests is already in flight.
    [[nodiscard]] bool _await_download_request_credit(
        std::unique_lock<std::mutex> &lk) noexcept;
    /// Submit every stage that is recorded but not submitted yet, in encode order.
    ///
    /// The lock is held for every decision (which stages form the next run, their
    /// `Submitting` claim, the wait chain, the timeline value, the command buffer) and
    /// released for the driver work: command recording, `vkQueueSubmit` and the
    /// COPY-stream dispatch all run with `_dl_mtx` released.  Requires `_dl_mtx` on
    /// entry and returns with it held.
    void _flush_download_submission(std::unique_lock<std::mutex> &lk) noexcept;
    /// True when a queued stage still has to be submitted.
    [[nodiscard]] bool _has_unsubmitted_stage_locked() const noexcept;
    /// True when a queued stage can be published (its copy retired or it carries
    /// no GPU copy at all).  A `Submitting` stage is *not* ready: its copy is being
    /// submitted by the thread that owns `_dl_submitting`.
    [[nodiscard]] bool _stage_ready_locked(DownloadStage const &stage) const noexcept;
    /// Wait for a stage's GPU copy to retire (blocking, no lock held).
    void _wait_download_stage_gpu(DownloadStage const &stage) noexcept;
    /// Execute one stage's host side (no lock held; the slot cannot be reused
    /// while its stage is unpublished).
    void _execute_download_stage(DownloadStage const &stage) noexcept;
    /// Terminal failure of one stage: poisons growth *only* when the stage owns a
    /// growth commitment (a fixed write or a failed flush must not brick the
    /// handle), then records the asynchronous error.  No lock held.
    void _fail_download_stage(DownloadStage const &stage, luisa::string_view what) noexcept;
    /// Union of the texel boxes of a sparse stage's pieces, i.e. the exact residency
    /// box the copy is about to read.  Returns false when the stage has no piece.
    [[nodiscard]] bool _download_stage_residency_box(
        DownloadStage const &stage, detail::SparseImageResidencyBox &box) const noexcept;
    /// Account one published stage: slot credit, retained sources, backlog
    /// counters and the publication watermark.  Requires `_dl_mtx`.
    void _publish_download_stage_locked(DownloadStage const &stage) noexcept;
    /// Release piece ranges that no queued stage and no in-flight encode can still
    /// reference.  Requires `_dl_mtx`.  This is the *only* place entries are
    /// dropped (plus the destructor), because the encoder records a window's pieces
    /// before it may block for a ring slot.
    void _trim_download_pieces_locked() noexcept;
    /// True when every recorded piece of `[begin, end)` respects the selected COPY
    /// family's `minImageTransferGranularity` (block/texel rules and the mip-edge
    /// exception).  Requires `_dl_mtx`; `false` means the request is rejected
    /// fail-closed instead of recording an invalid copy.
    [[nodiscard]] bool _download_pieces_granularity_legal(
        Texture *texture, size_t begin, size_t end) const noexcept;
    /// Run every deferred publish op (callbacks / event signals) whose stage
    /// watermark was reached.  Requires `_dl_mtx`; drops it while running user
    /// code, so no callback ever runs under the stream lock.
    void _run_download_publish_ops_locked(std::unique_lock<std::mutex> &lk) noexcept;
    /// The whole download `dispatch()` path (direction-checked commands only).
    void _dispatch_download(DStorageCommandList &&list) noexcept;
    /// Blocks until every queued stage published and the engine drained; used by
    /// `synchronize()`, `drain_timeline()` and the destructor.
    ///
    /// The re-entrancy test (`tls_download_publisher`) is the *first* thing this does:
    /// a call from a publication callback / error handler must never submit and must
    /// never wait for *publication*, because the calling worker is the only thread that
    /// can publish the stages a submitting encoder is waiting for (deadlock in the
    /// serial schedule).  Waiting for GPU work that is already in flight - the direct
    /// timeline and the internal COPY stream - is allowed and is all the re-entrant
    /// branch does; the publication accounting itself stays untouched there.
    void _synchronize_download() noexcept;
    /// Submit every pending stage, waiting out a submission that another thread
    /// currently owns (`_dl_submitting`).  Used by `synchronize()` and the destructor,
    /// which must not leave a recorded stage unsubmitted (the publication worker
    /// could never publish it).  Requires `_dl_mtx`; returns with it held.
    ///
    /// Two callers are *not* waiters and return immediately:
    ///  * the publication worker (`tls_download_publisher`) - it must never wait for
    ///    `_dl_submitting`, which the encoder owns while it waits for that very worker;
    ///  * the thread that owns `_dl_submit_owner` (a re-entrant drain from a callback
    ///    running on the submitting thread) - the owner's own flush loop submits what
    ///    is left, so waiting here would be waiting on itself.
    void _drain_download_submissions_locked(std::unique_lock<std::mutex> &lk) noexcept;
    /// One real wait point of the publication worker at which
    /// `LUISA_VK_DSTORAGE_DELAY_US` may inject a delay.  A bitmask, so the selector
    /// can cover several points; `0` (the default) disables the hook entirely.
    enum DownloadDelayPoint : uint32_t {
        DelayMetadata = 1u << 0u,
        DelayWrite = 1u << 1u,
        DelayFlush = 1u << 2u,
        DelayAll = DelayMetadata | DelayWrite | DelayFlush,
    };
    /// Sleep for the configured delay when `point` is selected, and count it (both the
    /// number of injections and the injected microseconds) so a trace proves the delay
    /// really fired.  Runs only on the publication worker.
    void _inject_download_delay(DownloadDelayPoint point) noexcept;
    /// Bump `peak` up to `value` with a compare-exchange loop (a plain
    /// `fetch_max`-style helper: `std::atomic::fetch_max` is C++26).
    static void _bump_peak(std::atomic<uint64_t> &peak, uint64_t value) noexcept;
    /// True when the backend's shared Vulkan tracer is enabled
    /// (`LUISA_VK_GPU_TIMELINE_PATH`).  Call sites test it *before* formatting a tag,
    /// so a disabled tracer costs one predictable branch and no allocation.
    [[nodiscard]] bool _tracing() const noexcept {
        return _device != nullptr && _device->gpu_timeline() != nullptr;
    }
    /// Emit one DStorage marker on the backend's existing `VkGpuTimeline` tracer
    /// (`LUISA_VK_GPU_TIMELINE_PATH`); a no-op when that tracer is disabled.  Host
    /// markers are diagnostic evidence only: they can never stand in for GPU
    /// timestamps in an overlap claim.
    void _trace_marker(luisa::string_view tag) noexcept;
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
    ///
    /// Upload-only, and only valid on the *base* ring: it advances `_next_cmd` modulo
    /// `kCmdSlots` rather than `_cmd_slot_count`, so it asserts
    /// `_cmd_slot_count == kCmdSlots`.  A download stream must submit through
    /// `_reserve_cmd()`, which honours the grown ring.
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
    /// Reserve the next command buffer of the ring *without* waiting for its previous
    /// submission: the value it still has to retire is returned through
    /// `cmd_reuse_fence`, so the download engine can wait for it outside `_dl_mtx`.
    [[nodiscard]] CmdSlot _reserve_cmd(uint64_t &cmd_reuse_fence) noexcept;
    /// Allocate the command buffers a direct *download* stream needs beyond the base
    /// `kCmdSlots` ring, up to the readback ring depth (never beyond `kMaxCmdSlots`).
    /// Called once from `_init_download_ring()`, i.e. after the direction of the stream
    /// and its ring depth are known, so an upload stream pays nothing for it.  Returns
    /// the number of command buffers actually available afterwards; on allocation
    /// failure the ring depth is clamped to that number (with a warning) instead of
    /// letting the submitter exceed the command capacity.
    size_t _reserve_cmd_capacity_for_download(size_t wanted) noexcept;
    /// Resolve everything one direct submission needs while the caller holds the lock
    /// (`_mtx` on the upload path, `_dl_mtx` on the download path): the host-marker
    /// sequence, the wait chain, the tail wait with its event locks, the timeline
    /// value, the `_pending_waits` handover and the command-buffer bookkeeping.
    /// Performs no driver call other than the non-blocking `_refresh_wait_chain()`
    /// poll and (for a *multi*-entry `_pending_waits`) the GPU-only wait-only chaining
    /// submissions, which keep their historical place inside the lock.
    void _begin_direct_submission_locked(DirectSubmission &submission) noexcept;
    /// Record the marker tail, end the command buffer and submit it (plus the waits
    /// `_begin_direct_submission_locked` resolved).  Performs no stream-state
    /// mutation, so it must run with the stream lock *released* when the caller is the
    /// download engine.
    void _execute_direct_submission(DirectSubmission &submission) noexcept;
    /// Submit coalesced zero-copy transfers from imported host buffers / mapped files
    /// in a single direct transfer command buffer, then run `final_callbacks` if any.
    void _flush_direct_copies(
        luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept;
    /// Runs every host copy recorded for the slot currently being filled, inline or
    /// fanned out over the shared worker pool, then clears the task list.  Called
    /// by `_flush_slot` before the slot is published to the GPU, so *every* flush
    /// path (slot full, alignment overflow, texture request, end of dispatch) sees
    /// fully materialised bytes. Returns false when a deferred file read failed
    /// (the failure was already reported).
    [[nodiscard]] bool _materialize_slot_copies(StagingSlot &slot) noexcept;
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
    /// Record one asynchronous error.  Requires `_mtx`; the callback itself is
    /// invoked by `_deliver_pending_errors()` once `_mtx` has been released.
    void _report_error_locked(DStorageErrorCode code, int64_t native_code,
                              uint64_t tag, luisa::string message) noexcept;
    /// Hand every collected record to the installed callback.
    ///
    /// The pending records and the handler are *snapshotted* under `_error_mtx`, and the
    /// user code then runs with **no lock held** - neither the stream lock (`_mtx` /
    /// `_dl_mtx`) nor `_error_mtx`.  A handler may therefore dispatch, synchronize or
    /// query the stream, and it may also call `poll_last_error()` /
    /// `set_error_callback()` on *this* stream (or trigger a nested delivery) without
    /// deadlocking and without invalidating the functor it is running in.  Records
    /// pending at the snapshot go to the handler that was installed at that moment.
    /// Every record is delivered exactly once; records appended after the snapshot are
    /// taken by the next call - from any thread - so two concurrent deliveries may
    /// interleave (publication order is not part of the contract).
    void _deliver_pending_errors() noexcept;

public:
    /// Upload stream (legacy behaviour).
    VkDStorageStream(
        Device *device, VkDStorageState *ext, size_t staging_buffer_size,
        std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> copy_pool) noexcept;
    /// Direction-aware constructor: a `Download` stream allocates the bounded
    /// readback ring described by `option` and keeps the upload staging ring
    /// untouched (it is never filled by a download).
    VkDStorageStream(
        Device *device, VkDStorageState *ext, const DStorageStreamOption &option,
        std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> copy_pool) noexcept;
    ~VkDStorageStream() noexcept;
    VkDStorageStream(VkDStorageStream const &) noexcept = delete;
    VkDStorageStream(VkDStorageStream &&) noexcept = delete;

    [[nodiscard]] bool valid() const noexcept {
        if (_type == DStorageStreamType::Download) {
            // A download stream needs an allocated readback ring *and* one proven
            // engine: the direct transfer queue when the device provides it, the
            // internal COPY queue otherwise.  A partially initialised download stream
            // must fail closed.
            return _download_slot_count != 0u &&
                   (_direct_mode || _copy_stream != nullptr);
        }
        return _direct_mode || _copy_stream != nullptr;
    }
    /// Direction this stream was created with.
    [[nodiscard]] DStorageStreamType type() const noexcept { return _type; }
    [[nodiscard]] bool is_download() const noexcept {
        return _type == DStorageStreamType::Download;
    }
    [[nodiscard]] DStorageFileIOMode download_file_io_mode() const noexcept {
        return _download_file_io_mode;
    }
    [[nodiscard]] bool page_aligned_io() const noexcept { return _page_aligned_io; }
    /// Effective geometry of the download readback ring (0 on an upload stream).
    [[nodiscard]] size_t download_budget_bytes() const noexcept { return _download_budget; }
    [[nodiscard]] size_t download_chunk_bytes() const noexcept { return _download_chunk; }
    [[nodiscard]] size_t download_slot_count() const noexcept { return _download_slot_count; }
    [[nodiscard]] uint32_t download_queue_capacity() const noexcept { return _download_queue_capacity; }
    [[nodiscard]] uint32_t download_free_credits() const noexcept {
        return _download_free_credits.load(std::memory_order_relaxed);
    }
    /// True when host-staged buffer copies are submitted straight to the transfer
    /// queue (no command reordering, no retirement thread on that path).
    [[nodiscard]] bool uses_direct_transfer() const noexcept { return _direct_mode; }
    /// True when direct submissions end with the GPU host-coherent completion
    /// marker (`LUISA_VK_DSTORAGE_HOST_MARKER`), so host-side completion is
    /// observed with an atomic load instead of a semaphore counter query.
    [[nodiscard]] bool uses_host_marker() const noexcept { return _marker_ptr != nullptr; }
    /// True when this stream runs the diagnostic forced-serial schedule
    /// (`LUISA_VK_DSTORAGE_SCHEDULE=serial`).  Reported through
    /// `DStorageStreamInfo::schedule`, so a measured serial baseline is labelled
    /// instead of being mistaken for the pipelined default.
    [[nodiscard]] bool serial_schedule() const noexcept { return _dl_serial; }
    /// Which evidence the DStorage timestamps of this stream are based on.  Never
    /// `GpuTimestamp`: this engine records no DStorage GPU timestamps, so it reports
    /// the host-coherent completion marker when one exists and a fence/timeline
    /// observation otherwise.  `DStorageStreamInfo::timestamp_valid_bits` consequently
    /// stays 0 - the COPY family's `timestampValidBits` is a capability of the queue,
    /// not proof that DStorage measures anything with it.
    [[nodiscard]] DStorageTimestampSource timestamp_source() const noexcept {
        return _marker_ptr != nullptr ? DStorageTimestampSource::HostMarker
                                      : DStorageTimestampSource::Fence;
    }
    /// Relaxed snapshot of the private counters (no lock taken, no stream state read).
    void snapshot_counters(DStorageStreamCounters &out) const noexcept;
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
    /// `VkDStorageState` calls this before releasing an imported host range or
    /// mapped file whose VkBuffer may still source an in-flight direct copy.
    void drain_timeline() noexcept;
    /// Clears the back-pointer to the device state (`~VkDStorageState`). After this
    /// the destructor no longer calls `unregister_stream`.
    void detach_ext() noexcept;

    void dispatch(DStorageCommandList &&list) noexcept;
    void synchronize() noexcept;
    void signal(Event *event, uint64_t fence) noexcept;
    void wait(Event *event, uint64_t fence) noexcept;
    void set_log_callback(const DeviceInterface::StreamLogCallback &callback) noexcept;

    // ---- Phase 3: error reporting & flow control --------------------------
    /// Install (or clear, with a null callback) the asynchronous error handler.
    /// While one is installed a recoverable I/O / decompression / cancellation
    /// failure is reported through it and the offending request is skipped;
    /// without one the historical fail-loud `LUISA_ERROR` diagnostic is kept.
    /// The handler always runs with **no stream lock and no `_error_mtx` held**
    /// (on the caller's thread or on the publication worker), so it may query,
    /// synchronize or reinstall this stream's handler from inside itself.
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

/// Vulkan direct storage: a host-staged fallback (no native DirectStorage).
///
/// Supported:
///   * file- and pinned-memory-sourced reads into buffers, textures and raw
///     memory, split by a staging ring on the CPU side;
///   * `Compression::None` only (`supports_compression` reports exactly that).
/// Not supported (reported, never silently ignored): compressed reads, sparse
/// destinations and custom decompression queues.
class VkDStorageState final {
  public:
      using Compression = DStorageCompression;
      using CompressionQuality = DStorageCompressionQuality;
      using FileCreationInfo = DStorageFileCreationInfo;
      using PinnedMemoryInfo = DStoragePinnedMemoryInfo;
      using HostMemoryInfo = DStorageHostMemoryInfo;

    Device *_device{nullptr};
    /// Guards the lazy creation of `_copy_pool`: `create_stream_handle` may be called
    /// from several threads at once, and the pool is device-wide.
    luisa::spin_mutex _pool_mtx;
    /// The device-wide staging copy pool, created with the first DStorage stream
    /// and shared by all of them (`VkDStorageStream` keeps its own `shared_ptr`), so
    /// destroying the device state before its streams can never dangle.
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
    explicit VkDStorageState(Device *device) noexcept : _device{device} {}
    ~VkDStorageState() noexcept;

public:
    [[nodiscard]] DeviceInterface *device() const noexcept { return _device; }
    [[nodiscard]] ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept;
    [[nodiscard]] bool configure(const DStorageConfig &config) noexcept;
    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path) noexcept;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path,
                                                   const DStorageFileOpenOption &option) noexcept;
    [[nodiscard]] FileCreationInfo create_file_handle(
        luisa::string_view path, size_t initial_size_bytes,
        const DStorageFileCreateOption &option) noexcept;
    void close_file_handle(uint64_t handle) noexcept;
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept;
    /// Usage-aware pin: a mutable (`Bidirectional`) range is a legal download
    /// destination and is imported with both transfer usages, a `Upload`-only range
    /// keeps the read-only import of the legacy entry point.
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(
        void *ptr, size_t size_bytes,
        DStorageHostMemoryUsage usage) noexcept;
    void unpin_host_memory(uint64_t handle) noexcept;
    [[nodiscard]] HostMemoryInfo allocate_host_memory_handle(size_t size_bytes,
                                                             const DStorageHostMemoryOption &option) noexcept;
    void free_host_memory_handle(uint64_t handle) noexcept;
    // ---- Phase 3: asynchronous errors & flow control ----------------------
    // The handle of a DStorage stream is the `VkDStorageStream` itself (see
    // `create_stream_handle`), so every one of these is one cast plus a forward.
    void set_stream_error_callback(uint64_t stream_handle,
                                   DStorageErrorCallback callback) noexcept;
    [[nodiscard]] DStorageErrorRecord poll_stream_last_error(
        uint64_t stream_handle) noexcept;
    void cancel_stream_requests(uint64_t stream_handle,
                                uint64_t mask, uint64_t value) noexcept;
    [[nodiscard]] DStorageQueueStatus query_stream_queue_status(
        uint64_t stream_handle) const noexcept;
    /// Route of one direct-storage stream: direction plus the effective download ring
    /// geometry.  Native registration is reported honestly (`false`) because Vulkan
    /// has no native file engine.
    [[nodiscard]] DStorageStreamInfo query_stream_info_handle(
        uint64_t stream_handle) const noexcept;
    /// Route of one file handle: granted access, selected per-direction modes,
    /// hardware-direct proof (never claimed) and the alignments this backend
    /// actually requires.
    [[nodiscard]] DStorageFileInfo query_file_info_handle(
        uint64_t file_handle) const noexcept;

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
[[nodiscard]] bool supports_compression(Compression algorithm) const noexcept {
            // `GDeflate` is decoded (and encoded) by the shared Microsoft-compatible
            // CPU codec, so the fallback is binary compatible with `dstorage.dll` in
            // both directions.
            return algorithm == Compression::None ||
                   algorithm == Compression::GDeflate;
        }
void compress(const void *data, size_t size_bytes,
            Compression algorithm, CompressionQuality quality,
            luisa::vector<std::byte> &result) noexcept;
        /// `None` and `GDeflate` both get a zero-allocation compressor: the
        /// caller's buffer is written directly by the shared CPU codec, so a
        /// repeated compression loop neither allocates nor takes a lock.
        [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_compressor(
            Compression algorithm,
            CompressionQuality quality = CompressionQuality::Default,
            uint32_t threads = 0u) noexcept;
        };

}// namespace lc::vk