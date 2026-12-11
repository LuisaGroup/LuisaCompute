#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <limits>
#include <mutex>
#include <thread>

#include <cuda.h>

#include <luisa/core/stl.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>

namespace luisa::compute::cuda {

class CUDADStorageStream;
class CUDAMappedFile;

/// Bounded positional-reader / pinned-H2D ring of one *upload* stream.
///
/// The historical streaming-file path allocated out of `CUDAStream::_upload_pool`
/// and, when that pool was exhausted, staged the next chunk through `malloc`ed
/// pageable memory followed by a submitter-wide `cuStreamSynchronize`.  Neither is
/// acceptable: the pageable copy is silently synchronous and the stream
/// synchronization serializes every unrelated command that was already queued.
///
/// This engine replaces that path with a fixed, pre-allocated ring:
///
/// * `slots` fixed-size chunks of `chunk` bytes in one
///   `cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP)` arena (bounded by the stream's
///   `staging_buffer_size`), so the pinned footprint never grows past the
///   configured budget and no request ever allocates pageable staging;
/// * `reader_count` worker threads that perform the *positional* file reads
///   (`CUDAMappedFile::read`, i.e. `pread`/`ReadFile` or a mapping memcpy into a
///   slot).  They never touch the CUDA API, so no context juggling is needed on
///   them and the stream stays the only CUDA consumer;
/// * one `CUevent` per slot.  A slot is reusable only after the `cuMemcpyHtoDAsync`
///   that *read* it completed, which is the two-stage retirement: the read side
///   (worker finished writing the slot) and the device side (the H2D that reads it)
///   both have to retire;
/// * ring pressure is applied by waiting for the *oldest* in-flight slot event.
///   The copies of one stream are ordered, so that wait can only be conservative
///   and it never synchronizes the whole stream, never blocks on unrelated work and
///   never allocates.
///
/// The engine pipelines the positional read of chunk N+1 with the H2D copy of chunk
/// N: the next chunk's read is posted *before* the current chunk is awaited, so a
/// request whose size exceeds one slot still overlaps file I/O with the device copy
/// whenever the ring has a second free slot.  A single-slot ring (only produced by a
/// degenerate budget that cannot be split) degenerates to read-then-copy, which is
/// still correct and still bounded; it never falls back to pageable memory.
///
/// The ring is **lazy**.  Construction only resolves and bounds the geometry, so a
/// stream that never issues a positional (streaming) read - in particular an `Auto`
/// upload stream whose files keep their mapping - never pins a byte and never starts
/// a thread.  `ensure_ring()` creates the arena and the reader pool on first use and
/// is idempotent; a failure is latched into `ring_error()` so every later request
/// reports the same reason instead of retrying an allocation that cannot succeed.
/// The stream that owns the engine creates the ring eagerly only when the caller
/// *forced* `DStorageUploadFileIOMode::HostStaged`, which is the one case where the
/// stream promises that no request will ever take the mapped/registration route.
class CUDADStorageUploadEngine {

public:
    /// One ring slot plus the state a reader/H2D pair needs.
    struct Slot {
        enum class State : uint32_t {
            /// Nobody owns the slot; `acquire()` may hand it out.
            free,
            /// Handed to the encoder, no read posted yet.
            leased,
            /// A positional read is queued in `_jobs` (not started yet).
            queued,
            /// A reader thread is filling the slot right now.
            reading,
            /// The read finished (`io_ok` reports its result); the H2D may run.
            ready,
            /// The H2D copy was enqueued and `event` was recorded after it; the
            /// device may read the slot until that event completes.
            in_flight
        };
        std::byte *host{nullptr};
        CUdeviceptr device{0u};
        CUevent event{nullptr};
        State state{State::free};
        /// Read job of this slot (valid while `queued`/`reading`/`ready`).
        CUDAMappedFile *file{nullptr};
        uint64_t offset{0u};
        size_t bytes{0u};
        /// Result of the positional read.
        bool io_ok{false};
    };

    /// One slot handed to the encoder.  `capacity` is the chunk size.
    struct Lease {
        size_t index{std::numeric_limits<size_t>::max()};
        std::byte *host{nullptr};
        CUdeviceptr device{0u};
        size_t capacity{0u};
        [[nodiscard]] bool valid() const noexcept { return host != nullptr; }
    };

private:
    CUDADStorageStream *_stream;
    size_t _budget{0u};
    size_t _chunk{0u};
    size_t _arena_size{0u};
    uint32_t _slot_count{0u};
    uint32_t _reader_count{0u};
    uint32_t _prefetch_depth{0u};
    /// Why this stream cannot create a ring at all (empty = the geometry is usable).
    /// A caller `staging_buffer_size` that cannot be honoured is reported through
    /// this instead of being rounded up into a bigger ring than was asked for.
    luisa::string _geometry_error;
    /// Why the lazy ring creation failed (empty until `ensure_ring()` tried).
    luisa::string _ring_error;
    void *_arena_host{nullptr};
    luisa::vector<Slot> _slots;
    /// Slots whose H2D copy is still queued, in H2D submission order.  The front is
    /// the oldest copy, so retiring it is the weakest wait that frees a slot.
    luisa::vector<size_t> _in_flight;
    size_t _in_flight_head{0u};
    /// Slot indices with a queued positional read (bounded by `_slots.size()`).
    luisa::vector<size_t> _jobs;
    size_t _jobs_head{0u};
    /// Guards every field above and the two condition variables below.  It is
    /// never held across a CUDA event wait, a file read or a `wait`.
    mutable std::mutex _mutex;
    std::condition_variable _job_cv;
    std::condition_variable _slot_cv;
    /// Serializes `ensure_ring()` (first use) against teardown.  It is never taken
    /// by the encoder's steady-state path, which only reads `_has_ring`.
    std::mutex _init_mutex;
    luisa::vector<std::thread> _readers;
    bool _stopping{false};
    /// Set once the pinned arena, the slot events and the reader pool exist.  The
    /// encoder is single-threaded per stream, so a relaxed read there is enough;
    /// the flag is published with a release store after the ring is complete.
    std::atomic_bool _has_ring{false};
    /// Free ring credits, i.e. `slots` minus the currently leased ones.  The
    /// encoder is the only consumer, so this is a diagnostic view: it is kept as an
    /// atomic so a concurrent read never races the ring, and it is *not* published
    /// through `DStorageQueueStatus::available_slots` (an upload stream keeps the
    /// documented `0xffffffff` sentinel).
    std::atomic<uint32_t> _free_credits{0u};

private:
    /// Worker body: pop a queued job, fill its slot positionally, publish the
    /// result.  A worker never calls into CUDA.
    void reader_loop() noexcept;
    /// Complete the oldest in-flight H2D copy (wait its event, mark the slot
    /// free).  Called without `_mutex`.
    void retire(size_t index) noexcept;
    /// Publish one failed positional read through the stream's error contract.
    void report_read_failure(uint64_t offset, size_t bytes,
                             uint64_t cancellation_tag) noexcept;
    void report_device_failure(CUresult result, luisa::string_view what) noexcept;
    /// Latch why the ring could not be created, log it once and unwind whatever
    /// the failed attempt already allocated.  Called with `_init_mutex` held.
    [[nodiscard]] bool fail_ring(luisa::string_view what, CUresult result) noexcept;
    [[nodiscard]] bool fail_ring(luisa::string_view what) noexcept;
    /// Destroy slot events and release the arena of a failed/partial creation.
    void release_partial_ring() noexcept;

public:
    CUDADStorageUploadEngine(CUDADStorageStream *stream,
                             const DStorageStreamOption &option,
                             uint32_t io_threads) noexcept;
    ~CUDADStorageUploadEngine() noexcept;
    CUDADStorageUploadEngine(const CUDADStorageUploadEngine &) = delete;
    CUDADStorageUploadEngine &operator=(const CUDADStorageUploadEngine &) = delete;

    /// True when the requested geometry is usable, i.e. `ensure_ring()` can be
    /// attempted.  It does not say that the ring exists yet (`has_ring()`).
    [[nodiscard]] bool geometry_valid() const noexcept { return _geometry_error.empty(); }
    /// Why the requested geometry is unusable (empty when `geometry_valid()`).
    [[nodiscard]] luisa::string_view geometry_error() const noexcept { return _geometry_error; }
    /// True once the pinned arena and the reader pool exist.
    [[nodiscard]] bool has_ring() const noexcept { return _has_ring.load(std::memory_order_acquire); }
    /// Why the last `ensure_ring()` attempt failed (empty while it never failed).
    [[nodiscard]] luisa::string_view ring_error() const noexcept { return _ring_error; }
    /// Create the pinned arena and start the reader pool (idempotent).  Requires the
    /// CUDA context to be current, so it is called from stream creation (forced
    /// `HostStaged`) or from the stream encoder (first positional read).  Returns
    /// false when the geometry was rejected at construction or the allocation
    /// failed; the reason is in `geometry_error()` / `ring_error()` and nothing was
    /// left behind.  Callers must only use the ring through this class (never the
    /// arena directly).
    [[nodiscard]] bool ensure_ring() noexcept;
    /// Bytes of pinned staging this stream actually allocated, i.e.
    /// `chunk_size() * slot_count()` and never more than the configured budget;
    /// `0` while the ring has not been created (lazy `Auto` stream).
    [[nodiscard]] size_t arena_bytes() const noexcept {
        return has_ring() ? _arena_size : 0u;
    }
    /// Configured staging budget (`DStorageStreamOption::staging_buffer_size`,
    /// or the backend default for `0`), never exceeded by `arena_bytes()`.
    [[nodiscard]] size_t budget_bytes() const noexcept { return _budget; }
    [[nodiscard]] size_t chunk_size() const noexcept { return _chunk; }
    [[nodiscard]] uint32_t slot_count() const noexcept { return _slot_count; }
    /// Reader threads actually running (`0` while the ring has not been created).
    [[nodiscard]] uint32_t reader_count() const noexcept {
        return has_ring() ? _reader_count : 0u;
    }
    /// Chunks a request may keep in the ring ahead of the copy that is being
    /// encoded (`0` for a single-slot ring).
    [[nodiscard]] uint32_t prefetch_depth() const noexcept { return _prefetch_depth; }
    [[nodiscard]] uint32_t free_slots() const noexcept {
        return _free_credits.load(std::memory_order_relaxed);
    }

    /// Acquire a free slot.  When the ring is exhausted this retires the oldest
    /// in-flight H2D copy (a bounded wait on *its* event) instead of allocating or
    /// synchronizing the stream.  Returns an invalid lease only when the caller
    /// holds every slot itself, which the pipeline below never does.
    [[nodiscard]] Lease acquire() noexcept;
    /// Queue the positional read of `[offset, offset + bytes)` of `file` into
    /// `lease` (`bytes <= chunk_size()`).  The caller keeps the file alive; every
    /// posted read completes before `read_into_device` returns.
    void post_read(const Lease &lease, CUDAMappedFile *file,
                   uint64_t offset, size_t bytes) noexcept;
    /// Wait until `lease`'s positional read finished.  Returns its result; a
    /// failed slot is released again.
    [[nodiscard]] bool wait_ready(const Lease &lease) noexcept;
    /// Release a lease that will not be copied (a failed request): its read is
    /// waited for (so no worker writes into reused memory) and the slot returns to
    /// the ring.  An in-flight slot stays owned by the ring.
    void cancel(const Lease &lease) noexcept;
    /// Enqueue `cuMemcpyHtoDAsync` of `bytes` from `lease` to `dst` on `stream` and
    /// record the slot event after it, so the slot is reused only once the device
    /// read it.
    void enqueue_copy(const Lease &lease, CUdeviceptr dst, size_t bytes,
                      CUstream stream) noexcept;
    /// Stream `[offset, offset + bytes)` of `file` into `dst` on `stream` through
    /// this ring, pipelining the read of the next chunk with the copy of the
    /// current one.  Returns false when a positional read failed; the failure is
    /// already published (recoverable with an error handler, fatal otherwise).
    [[nodiscard]] bool read_into_device(CUDAMappedFile *file, uint64_t offset,
                                        size_t bytes, CUdeviceptr dst,
                                        CUstream stream,
                                        uint64_t cancellation_tag) noexcept;
    /// Retire every in-flight H2D copy (wait its slot event, free the slot).  Called
    /// by teardown (idempotent): the arena may only be released once no device copy
    /// still reads it.  Queued positional reads are drained by the destructor, which
    /// joins the readers before this call.
    void drain() noexcept;
};

}// namespace luisa::compute::cuda
