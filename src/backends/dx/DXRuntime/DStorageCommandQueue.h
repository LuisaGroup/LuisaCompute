#pragma once
#include <dstorage/dstorage.h>
#include <DXRuntime/Device.h>
#include <DXRuntime/DxDownloadEngine.h>
#include <DXRuntime/DxFileIoService.h>
#include <luisa/core/blob.h>
#include <luisa/vstl/lockfree_array_queue.h>
#include <DXRuntime/DxPtr.h>
#include <DXApi/CmdQueueBase.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <condition_variable>
#include <deque>
#include <mutex>

namespace luisa::compute {
class DStorageFileControl;
class DStorageAppendReceipt;
}// namespace luisa::compute

namespace lc::dx {

using namespace luisa::compute;

class LCEvent;
class DxDStorageState;

class DStorageFileImpl : public vstd::IOperatorNewBase {
private:
    /// Intrusive reference count.  The frontend `DStorageFile` owns one
    /// reference (given up by `DxDStorageState::close_file_handle`), and every
    /// submission that reads the file retains one more until its native queue
    /// fence retires it (see `DStorageCommandQueue::RetiredFile`).  The
    /// `IDStorageFile` - and therefore the Windows file handle - is released
    /// together with the last reference, so closing a file is non-blocking *and*
    /// never races an in-flight DMA.
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    /// DirectStorage read handle.  Null for a purely Win32 handle (a created or
    /// WriteOnly file): a download stream never needs `dstorage.dll` and a
    /// created file has no upload side.  A `ReadWrite` handle opens it lazily on
    /// the first upload read.
    ComPtr<IDStorageFile> file;
    /// Win32 handle used for positional writes (and reads of a writable file).
    /// `INVALID_HANDLE_VALUE` for a legacy read-only DirectStorage file.
    HANDLE os_handle{INVALID_HANDLE_VALUE};
    /// Committed logical size.  Read-only handles keep it immutable; a writable
    /// handle advances it only through a contiguous growth commit.
    size_t size_bytes;
    /// Access this handle was granted (authoritative, see `DStorageFileCreationInfo`).
    DStorageFileAccess access{DStorageFileAccess::ReadOnly};
    /// Owning device state (used to open the DirectStorage read handle of a
    /// `ReadWrite` file lazily). Set by the factory that creates the handle.
    DxDStorageState *owner{nullptr};
    /// Native error code of the last failed positional read/write/metadata call.
    mutable std::atomic_uint32_t last_error{0u};
    /// Bytes a failing positional write still accepted (short write diagnostics).
    mutable std::atomic_size_t short_write_bytes{0u};
    /// UTF-16 name of the file.  Only touched by the *slow* path: a `Tight` or
    /// `Custom` texture source whose row pitch is not the 256-byte D3D12
    /// alignment has to be read on the CPU and repacked before
    /// `DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION` can consume it, and a
    /// positional `ReadFile` is cheaper than a second `IDStorageFile`.
    luisa::wstring wide_path;
    /// ---- download/growth state (shared by every wrapper of this handle) ----
    /// Physical growth granularity requested by the caller (0 = backend default).
    size_t growth_quantum_bytes{0u};
    bool created_file{false};
    size_t initial_size_bytes{0u};
    /// Guards the growth coordinator below and the OS metadata operations.
    std::mutex growth_mtx;
    /// Serialises positional *synchronous* reads and metadata operations of this
    /// handle.  An asynchronous write never takes it: writes are issued as
    /// overlapped records and their ordering is the job queue below.
    std::mutex io_mtx;
    struct GrowthEntry {
        uint64_t sequence{0u};
        size_t frontier{0u};
        bool done{false};
        luisa::shared_ptr<DStorageFileControl> control;
        luisa::shared_ptr<DStorageAppendReceipt> receipt;
        /// Set by the owning download publication after it retires queue accounting.
        /// Shared with the operation so a cross-stream predecessor can publish this
        /// receipt later without keeping the publication itself alive.
        luisa::shared_ptr<std::atomic_bool> accounting_retired;
    };
    static constexpr uint64_t invalid_growth_sequence = std::numeric_limits<uint64_t>::max();
    /// Whether the lazy DirectStorage read handle of a writable file was already
    /// requested (a failed attempt is not retried on every read).
    bool dstorage_file_attempted{false};
    size_t reserved_frontier{0u};
    std::atomic<size_t> committed_frontier{0u};
    luisa::vector<GrowthEntry> pending_growth;
    /// Growth commits whose receipt publication is deferred until the publication
    /// that owns each receipt has retired its queue accounting. `complete_growth`
    /// runs on an I/O worker, before that retirement, so publishing immediately
    /// would let a caller observe `receipt->complete()` while `pending_requests`
    /// still counts the request. The per-entry flag is essential when several
    /// streams grow one file: one publication must not complete another stream's
    /// receipt. Guarded by `growth_mtx` and kept in commit order.
    luisa::vector<GrowthEntry> ready_receipts;
    uint64_t next_growth_sequence{0u};
    uint64_t next_commit_sequence{0u};
    std::atomic_bool growth_failed{false};
    std::atomic_bool physical_preallocation_done{false};
    size_t prepared_physical_size{0u};

    /// ---- asynchronous file I/O (plan 05 section 6) -------------------------
    /// Shared completion-record service this handle writes through.  Resolved
    /// lazily on the first queued job (a download stream creates it), so an
    /// upload-only process never spawns I/O workers.  The handle keeps a *strong*
    /// reference, so a file that outlives the device state (or an engine that is
    /// still draining) can never call `associate`/`dissociate`/`issue_write` on a
    /// destroyed service.
    std::shared_ptr<DxFileIoService> io_service;
    /// The Win32 handle was opened with `FILE_FLAG_OVERLAPPED`: every write is a
    /// positional overlapped operation drained through the service's IOCP, and a
    /// synchronous caller (`read_at`) waits for its own record.  Once the handle
    /// is associated with the service it belongs to the backend: a caller must
    /// not issue its own *overlapped* I/O on it.
    bool overlapped_handle{false};
    /// Deterministic 1-based creation ordinal of this writable file, used by the
    /// test-only delay hook (`LUISA_DX_DSTORAGE_IO_DELAY_FILE`).
    uint32_t io_ordinal{0u};
    /// Test-only per-file completion delay: every write completion of this file
    /// is held back by this many milliseconds (see `configure_io_hooks`).
    uint32_t io_delay_ms{0u};
    /// Serialises the injected delay: every write completion of this file is
    /// held back (in turn), so a chunked request really stays pending instead of
    /// letting a concurrent completion skip the delay.  The gate is a mutex, not
    /// an atomic flag, because a *skipped* delay made the "still pending" rows
    /// timing-dependent: with N chunks in flight only one paid the sleep and the
    /// others published immediately.
    std::mutex io_delay_mtx;
    /// Guards `io_service`/`io_delay_ms` initialisation.
    std::mutex assoc_mtx;
    /// Ordered job queue of this handle: `PrepareCapacity`/`ZeroFill`/`Flush`/
    /// `CommitGrowth` are barriers over everything submitted before them, a
    /// `Write` only waits for an earlier *overlapping* write.  This is what makes
    /// several download streams writing one file safe without serialising all of
    /// their writes.
    std::mutex job_mtx;
    std::deque<DxFileJob *> jobs;
    uint64_t next_job_sequence{0u};
    /// Single-drainer hand-off of `advance_jobs()`.
    std::mutex advance_mtx;
    bool advancing{false};
    bool advance_again{false};

    DStorageFileImpl(ComPtr<IDStorageFile> &&file, size_t size_bytes,
                     luisa::wstring wide_path = {}) noexcept;
    /// Win32-only handle (created / write-only / read-write file).
    DStorageFileImpl(HANDLE os_handle, size_t size_bytes, size_t initial_size_bytes,
                     DStorageFileAccess access, luisa::wstring wide_path,
                     size_t growth_quantum_bytes, bool created) noexcept;
    ~DStorageFileImpl() noexcept;
    /// Take one more reference (a submitted batch now reads/writes this file).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Give one reference back; the last one releases the native handles (and
    /// therefore happens only after every in-flight I/O drained).
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) { delete this; }
    }
    [[nodiscard]] auto references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool writable() const noexcept {
        return dstorage_file_access_writable(access);
    }
    /// Lazily open the DirectStorage read handle of a writable file (the upload
    /// side of a `ReadWrite` handle).  Returns null when DirectStorage is
    /// unavailable, i.e. the upload direction cannot read this file.
    [[nodiscard]] IDStorageFile *ensure_dstorage_file() noexcept;
    /// Positional read/write through the Win32 handle.  A write reports a short
    /// write as a failure (the caller records `GetLastError`).  Both work on an
    /// overlapped handle: the operation is issued with an explicit offset and the
    /// caller waits for its own completion record.
    [[nodiscard]] bool read_at(size_t offset, void *dst, size_t size) noexcept;
    [[nodiscard]] bool write_at(size_t offset, const void *src, size_t size) noexcept;
    /// Make `[0, frontier)` addressable and physically prepare it (allocation
    /// information + zero-fill fallbacks; `SetFileValidData` is never used).
    [[nodiscard]] bool prepare_capacity(size_t frontier) noexcept;
    [[nodiscard]] bool zero_range(size_t offset, size_t size) noexcept;
    [[nodiscard]] bool flush() noexcept;
    /// Sample the test-only I/O hooks of this file (`io_ordinal`,
    /// `LUISA_DX_DSTORAGE_IO_DELAY_MS`/`_FILE`).
    void configure_io_hooks(uint32_t ordinal) noexcept;
    /// Associate this handle with the shared completion service exactly once.
    [[nodiscard]] bool ensure_io_association() noexcept;
    /// Queue one ordered file job.  Thread-safe; the job stays the caller's
    /// until its `done` callback ran, and it must not be freed before that.
    [[nodiscard]] bool submit_job(DxFileJob *job) noexcept;
    /// Start every job whose ordering constraints are satisfied (single drainer;
    /// a concurrent caller just asks the drainer to re-run).
    void advance_jobs() noexcept;
    /// Growth coordinator: register a reservation, complete its data/gap, and
    /// publish the contiguous completed prefix (never a later sequence first).
    [[nodiscard]] uint64_t begin_growth(
        size_t frontier_bytes,
        luisa::shared_ptr<DStorageFileControl> control,
        luisa::shared_ptr<DStorageAppendReceipt> receipt,
        luisa::shared_ptr<std::atomic_bool> accounting_retired) noexcept;
    void complete_growth(uint64_t sequence) noexcept;
    /// Publish every committed growth receipt whose own publication has retired
    /// its queue accounting. Called from publication tails and from a later
    /// cross-stream growth commit that makes an already-retired receipt ready.
    void publish_ready_receipts() noexcept;
    void report_growth_failure() noexcept;
    void growth_snapshot(size_t &committed_size_bytes,
                         size_t &reserved_size_bytes,
                         bool &failed) noexcept;

private:
    enum class JobStart : uint8_t {
        Started = 0,
        /// The job was a forced short write: it "completed" without issuing I/O.
        CompletedShort = 1,
        Failed = 2,
        Skipped = 3,
    };
    struct JobReport {
        DxFileJob *job;
        DxFileJob::Status status;
        size_t bytes;
        uint32_t error;
    };
    /// Start one job that the ordering rules already admitted (no file lock is
    /// held: issuing an overlapped write may complete on another worker).
    [[nodiscard]] JobStart start_job(DxFileJob *job, uint32_t &error,
                                     size_t &short_bytes) noexcept;
    /// Issue the next 1 MiB (at most) zero-fill chunk of `job`.
    [[nodiscard]] bool issue_zero_chunk(DxFileJob *job) noexcept;
    /// Collect the ordered-queue jobs that may start now (`job_mtx` held).
    void collect_startable_locked(luisa::vector<DxFileJob *> &out) noexcept;
    /// Mark the job finished and hand it to its owner, then let later jobs start.
    void finish_job(DxFileJob *job, DxFileJob::Status status, size_t bytes,
                    uint32_t error) noexcept;
    /// Trampolines of the embedded `DxFileIoRecord`.
    static void job_record_complete(DxFileIoRecord *record, bool ok, size_t bytes,
                                    uint32_t error) noexcept;
    static void job_record_work(DxFileIoRecord *record) noexcept;
    /// Synchronous helper: issue one overlapped read/write and wait for it.
    [[nodiscard]] bool overlapped_sync_io(bool write, size_t offset, void *dst,
                                          const void *src, size_t size) noexcept;
};

/// One GPU-side texture copy produced by splitting a DirectStorage texture
/// request so that its pitch-aligned source region fits into the staging
/// buffer.  `source_bytes` is the number of *padded* source bytes this
/// sub-request consumes (rows are aligned to
/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`).
struct DStorageTextureSubRegion {
    uint32_t offset[3];
    uint32_t size[3];
    size_t source_bytes;
};

/// Split a texture region into sub-regions whose pitch-aligned source size
/// (`dstorage_texture_row_pitch(storage, width) * rows`) never exceeds
/// `staging_buffer_size`.  Whole planes are taken when they fit; otherwise a
/// plane is split by rows (by *block* rows for BC / ASTC formats, so every
/// sub-region stays block aligned).  Sub-regions come out in the source's
/// row-major (z, y, x) order so a caller may consume the padded source
/// sequentially.  Pure function, unit-testable.
void dstorage_split_texture_region(
    luisa::compute::PixelStorage storage,
    uint32_t const *offset, uint32_t const *size,
    size_t staging_buffer_size,
    luisa::DefaultBlob<alignof(DStorageTextureSubRegion)> &result) noexcept;

class DStorageCommandQueue : public CmdQueueBase {
    /// Callback work item: wait for the native queues of this submission and
    /// then run the user callbacks.  `file_fence` / `memory_fence` are the
    /// persistent-fence values signalled by `Execute` (0 means "not used").
    struct CallbackWork {
        uint64_t file_fence{0u};
        uint64_t memory_fence{0u};
        vstd::vector<vstd::function<void()>> funcs;
    };
    struct CallbackEvent {
        using Variant = vstd::variant<
            CallbackWork,
            LCEvent const *>;
        Variant evt;
        /// Submission frame (`++lastFrame`) this item belongs to; published to
        /// `_executed_callback_frame` when the item has been processed so
        /// `Complete()` can wait for callbacks/events.
        uint64_t frame;
        /// Timeline value to wait for when `evt` is an `LCEvent` (unused for
        /// `CallbackWork`).
        uint64_t value;
        template<typename Arg>
            requires(luisa::is_constructible_v<Variant, Arg &&>)
        CallbackEvent(Arg &&arg,
                      uint64_t frame,
                      uint64_t value)
            : evt{std::forward<Arg>(arg)}, frame{frame}, value{value} {}
    };
    std::atomic_bool enabled = true;
    std::atomic_uint64_t lastFrame = 0;
    mutable luisa::spin_mutex exec_mtx;
    // `option.source == AnySource` creates both queues; otherwise exactly one
    // of them is created and requests of the wrong source type are rejected.
    DxDStorageState *_ext{nullptr};
    ComPtr<IDStorageQueue2> _file_queue;
    ComPtr<IDStorageQueue2> _memory_queue;
    ComPtr<IDStorageQueue3> _file_queue3;
    ComPtr<IDStorageQueue3> _memory_queue3;
    luisa::compute::DStorageStreamSource _source_hint;
    // Persistent fences: one per native queue, signalled with the submission
    // frame of every `Execute` that used that queue.  Replaces the per-submit
    // Win32 event + worker-thread hop.
    ComPtr<ID3D12Fence> _file_fence;
    ComPtr<ID3D12Fence> _memory_fence;
    std::atomic_uint64_t _last_file_submitted{0u};
    std::atomic_uint64_t _last_memory_submitted{0u};
    std::atomic_uint64_t _last_callback_frame{0u};
    /// Bytes of native request data this stream has submitted but not yet seen
    /// retire (`query_queue_status().pending_bytes`).  An approximation on this
    /// backend: it is reset whenever every submitted batch has completed.
    std::atomic_uint64_t _pending_bytes{0u};
    std::atomic_uint64_t _executed_callback_frame{0u};
    // Device-side fence waits queued through `Wait()` and attached to subsequent
    // DirectStorage submissions via `IDStorageQueue3::EnqueueRequests`.  When
    // multiple distinct fences must be joined, or a `Wait()` is followed by
    // `Signal()` with no intervening requests, or an AnySource `Signal()` must
    // join both native queues, `_join_queue` performs the join purely on the GPU.
    struct PendingWait {
        ComPtr<ID3D12Fence> fence;
        uint64_t value{0u};
    };
    vstd::vector<PendingWait> _pending_waits;
    bool _wait_uncovered{false};
    ComPtr<ID3D12CommandQueue> _join_queue;
    ComPtr<ID3D12Fence> _join_fence;
    std::atomic_uint64_t _last_join_submitted{0u};
    bool _queue3_wait_warned{false};
    // Whether a native queue holds work that no fence signal has covered yet.
    // `Signal` only signals queues that are actually in flight so an idle queue
    // (e.g. the memory queue of an AnySource stream serving a file read) cannot
    // advance the shared fence ahead of the real work.
    bool _file_pending{false};
    bool _memory_pending{false};
    /// Native queue the most recent request was enqueued to.  An `AnySource`
    /// stream owns two *independent* native queues, so a source switch is a
    /// potential WAW/RAW hazard (the memory queue can overtake the file queue).
    /// Cleared whenever `Complete()` drains every submission.
    enum class ActiveSource : uint8_t { None, File, Memory };
    ActiveSource _last_active_source{ActiveSource::None};
    /// Error events reported by `IDStorageQueue2::GetErrorEvent`.  The caller
    /// owns the returned handle (the GDK documents "Call CloseHandle after the
    /// title no longer needs the event"), so they are cached here and closed in
    /// the destructor.  Polled asynchronously by `Complete()` and by the callback
    /// thread, which turns a failed request into a diagnostic instead of silently
    /// leaving the destination untouched.
    HANDLE _file_error_event{nullptr};
    HANDLE _memory_error_event{nullptr};
    vstd::SingleThreadArrayQueue<CallbackEvent> executedAllocators;
    // Guards the producer/consumer hand-off of `executedAllocators`, the
    // `_last/_executed_callback_frame` bookkeeping and the idle wait below.
    std::mutex _cb_mtx;
    std::condition_variable _cb_cv;
    std::condition_variable _cb_done_cv;
    /// ---- download direction ------------------------------------------------
    /// The whole readback engine of a `Download` stream (D3D12 COPY queue, ring,
    /// host stages, publication coordinator).  Null on an `Upload` stream, which
    /// keeps the legacy DirectStorage reader unchanged.  Every direction-specific
    /// entry point below branches on this pointer, so readback state is isolated
    /// in one pimpl-owned object instead of being interleaved with native upload
    /// queue members.
    luisa::unique_ptr<DxDownloadEngine> _download_engine;
    // Sub-regions of the texture request currently being expanded into native
    // requests.  A blob instead of a fresh `vstd::vector` per request, so
    // growing it never zero-initializes entries that are overwritten right
    // away.  Guarded by `exec_mtx`.
    luisa::DefaultBlob<alignof(DStorageTextureSubRegion)> _texture_sub_regions;
    /// Host-side repacked texture sources that have been enqueued but not yet
    /// consumed by the GPU.  A `Tight` / `Custom` source whose pitch differs from
    /// the 256-byte D3D12 alignment cannot be described by
    /// `DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION`, so it is expanded into a
    /// staging buffer that has to stay alive until the memory queue has finished
    /// the submission tagged with `fence_frame`.
    struct RetiredRepack {
        uint64_t fence_frame{0u};
        luisa::vector<std::byte> data;
    };
    vstd::vector<RetiredRepack> _retired_repacks;
    /// Guards `_retired_repacks` only (always taken after `exec_mtx`).
    std::mutex _repack_mtx;
    /// One retained file source, tagged with the fence value of the submission
    /// that reads it.  Released once the file queue has passed that value.
    struct RetiredFile {
        uint64_t fence_frame{0u};
        DStorageFileImpl *file{nullptr};
    };
    /// One retained backend-owned host allocation (`allocate_host_memory()`,
    /// whose handle is the host pointer), retired with the memory queue's fence.
    struct RetiredHostAlloc {
        uint64_t fence_frame{0u};
        uint64_t handle{0u};
    };
    vstd::vector<RetiredFile> _retired_files;
    vstd::vector<RetiredHostAlloc> _retired_host_allocs;
    /// Guards `_retired_files` / `_retired_host_allocs` (always taken after
    /// `exec_mtx`).
    std::mutex _retire_mtx;
    /// Polls both native fences and releases everything that has retired.
    void _reap_retired_sources() noexcept;
    /// Moves the sources retained while walking one submission into the
    /// graveyard, tagged with the fence value of the queue they were submitted
    /// to.  No-ops when nothing was retained.
    void _retire_file_sources(DStorageFileImpl *const *files, size_t count,
                              uint64_t fence_frame) noexcept;
    void _retire_host_allocs(const uint64_t *handles, size_t count,
                             uint64_t fence_frame) noexcept;
    /// Releases every remaining retired source (destructor path, after the GPU
    /// has been drained).
    void _release_all_retired_sources() noexcept;

    // ---- asynchronous error reporting (Phase 3) ---------------------------
    /// Guards `_error_callback` / `_last_record`.  `_has_error_handler` is atomic
    /// so the hot path can ask "may this failure be reported instead of aborting?"
    /// without taking the lock.
    mutable std::mutex _error_mtx;
    luisa::compute::DStorageErrorCallback _error_callback;
    std::atomic_bool _has_error_handler{false};
    luisa::compute::DStorageErrorRecord _last_record;
    /// Store one error record and hand it to the installed callback (if any).
    /// Never aborts - the caller decides whether a missing handler is fatal.
    void report_error(luisa::compute::DStorageErrorCode code, int64_t native_code,
                      uint64_t tag, luisa::string message,
                      uint32_t failure_count = 1u) noexcept;
    /// Native queue parameters, kept so the memory queue can be created lazily
    /// for a file-only stream that receives a repacked texture request.
    IDStorageFactory *_factory{nullptr};
    DSTORAGE_PRIORITY _native_priority{DSTORAGE_PRIORITY_NORMAL};
    UINT16 _native_capacity{DSTORAGE_MAX_QUEUE_CAPACITY};
    void _reap_retired_repacks() noexcept;
    [[nodiscard]] bool _ensure_memory_queue_locked();
    void _ensure_join_queue_locked();
    /// Record a pending GPU wait (`exec_mtx` held, de-duplicated per fence).
    void _add_pending_wait_locked(ID3D12Fence *fence, UINT64 value);
    /// Enqueue `fence = value` on the join queue (which already waits everything
    /// that has to precede it).  `exec_mtx` held.
    void _signal_join_locked(ID3D12Fence *fence, UINT64 value);
    void _prune_completed_waits_locked();
    std::pair<ID3D12Fence *, UINT64> _resolve_wait_fence_locked();
    /// Report a failed request on `queue` (whose error event is `error_event`).
    /// Never blocks: the event is polled with a zero timeout.
    void _check_queue_errors(IDStorageQueue2 *queue,
                             HANDLE error_event,
                             char const *name) noexcept;
    void ExecuteThread();

public:
    size_t staging_buffer_size = DSTORAGE_STAGING_BUFFER_SIZE_32MB;
    void Signal(ID3D12Fence *fence, UINT64 value);
    /// @brief GPU signal of `fence` that may not overtake `wait_fence`.
    /// @details The wait and the signal are recorded with one submission lock, so
    /// no other thread's `Signal` can consume the wait before *this* signal owns
    /// it (that would let the signal reach the GPU without waiting).  Used for the
    /// host-publication ordering edge of an `LCEvent` (`LCEvent::signal`).
    /// @brief Signal `fence` after `wait_fence` reached `wait_value`.
    /// @details When `mirror_fence` is given the same value is signalled on the
    /// *same* native submission (every queue that holds work of it), which is what
    /// makes an event's completion mirror prove exactly the same work as the public
    /// fence it mirrors.
    void SignalAfterWait(ID3D12Fence *fence, UINT64 value,
                         ID3D12Fence *wait_fence, UINT64 wait_value,
                         ID3D12Fence *mirror_fence = nullptr,
                         UINT64 mirror_value = 0u);
    void Wait(ID3D12Fence *fence, UINT64 value);
    uint64_t LastFrame() const { return lastFrame; }
    /// `priority` selects the native queue priority (`DSTORAGE_PRIORITY_*`) and
    /// `queue_capacity` its depth (0 = `DSTORAGE_MAX_QUEUE_CAPACITY`; an explicit
    /// value is clamped to
    /// [`DSTORAGE_MIN_QUEUE_CAPACITY`, `DSTORAGE_MAX_QUEUE_CAPACITY`]).
    DStorageCommandQueue(DxDStorageState *ext,
                         IDStorageFactory *factory,
                         Device *device,
                         luisa::compute::DStorageStreamSource source,
                         size_t staging_buffer_size,
                         luisa::compute::DStoragePriority priority,
                         uint32_t queue_capacity);
    /// Download-stream constructor: no `IDStorageFactory` (and therefore no
    /// `dstorage.dll`, no `IDStorageQueue` and no process-global staging
    /// configuration) is touched.  `option.type` must be `Download`.
    DStorageCommandQueue(DxDStorageState *ext, Device *device,
                         const luisa::compute::DStorageStreamOption &option,
                         const luisa::compute::DStorageConfig &config) noexcept;
    [[nodiscard]] bool is_download() const noexcept {
        return _download_engine != nullptr;
    }
    [[nodiscard]] DxDownloadEngine *download_engine() noexcept {
        return _download_engine.get();
    }
    void AddEvent(LCEvent const *evt, uint64_t fenceIdx);
    // ---- Phase 3: error reporting & flow control --------------------------
    /// Install (or clear, with a null callback) the asynchronous error handler of
    /// this stream.
    void set_error_callback(luisa::compute::DStorageErrorCallback callback) noexcept;
    /// Poll the native queues' error records and pop the accumulated error.
    [[nodiscard]] luisa::compute::DStorageErrorRecord poll_last_error() noexcept;
    /// Best-effort cancellation of the requests whose cancellation tag matches
    /// `(tag & mask) == value` (`IDStorageQueue::CancelRequestsWithTag`).
    void cancel_requests(uint64_t mask, uint64_t value) noexcept;
    /// Backlog of the native queues: pending requests, free slots and the bytes
    /// this stream still has in flight.
    [[nodiscard]] luisa::compute::DStorageQueueStatus query_status() const noexcept;
    uint64_t Execute(
        const luisa::vector<luisa::compute::DStorageCommand> &commands,
        luisa::vector<luisa::move_only_function<void()>> &&funcs);
    void Complete(uint64_t fence);
    void Complete();
    KILL_MOVE_CONSTRUCT(DStorageCommandQueue)
    KILL_COPY_CONSTRUCT(DStorageCommandQueue)
    ~DStorageCommandQueue();
private:
    // make sure thread always construct after all members
    std::thread thd;
};
}// namespace lc::dx
