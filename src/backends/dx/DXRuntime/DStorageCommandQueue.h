#pragma once
#include <DXRuntime/Device.h>
#include <DXRuntime/DxUploadEngine.h>
#include <DXRuntime/DxDownloadEngine.h>
#include <DXRuntime/DxFileIoService.h>
#include <luisa/core/blob.h>
#include <luisa/vstl/lockfree_array_queue.h>
#include <DXRuntime/DxPtr.h>
#include <DXApi/CmdQueueBase.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <deque>
#include <mutex>

namespace luisa::compute {
class DStorageFileControl;
class DStorageAppendReceipt;
}// namespace luisa::compute

namespace luisa::platform {
struct ConcurrentFileReader;
}// namespace luisa::platform

namespace lc::dx {

using namespace luisa::compute;

class LCEvent;
class DxDStorageState;

class DStorageFileImpl : public vstd::IOperatorNewBase {
private:
    /// Intrusive reference count.  The frontend `DStorageFile` owns one
    /// reference (given up by `DxDStorageState::close_file_handle`), and every
    /// submission that reads the file retains one more until the exact upload
    /// submission using it retired (see `DxUploadEngine::Impl::FrameRecord`).  The
    /// Windows file handle is released together with the last reference, so
    /// closing a file is non-blocking *and* never races an in-flight read.
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    /// Owned Win32 handle.  Every file of this backend (read-only, read-write and
    /// created) is opened with `CreateFileW`; there is no native DirectStorage
    /// file object any more.
    HANDLE os_handle{INVALID_HANDLE_VALUE};
    /// Committed logical size.  Read-only handles keep it immutable; a writable
    /// handle advances it only through a contiguous growth commit.
    size_t size_bytes;
    /// Access this handle was granted (authoritative, see `DStorageFileCreationInfo`).
    DStorageFileAccess access{DStorageFileAccess::ReadOnly};
    /// Owning device state (I/O-service resolution). Set by the factory that
    /// creates the handle.
    DxDStorageState *owner{nullptr};
    /// Native error code of the last failed positional read/write/metadata call.
    mutable std::atomic_uint32_t last_error{0u};
    /// Bytes a failing positional write still accepted (short write diagnostics).
    mutable std::atomic_size_t short_write_bytes{0u};
    /// UTF-16 name of the file (diagnostics and re-open on the slow path).
    luisa::wstring wide_path;
    /// ---- read-only memory mapping (software upload fast path) ----------------
    /// `CreateFileMappingW` section of a *read-only* handle, or null when the handle
    /// is writable, opened with `bypass_os_cache`, larger than the mapping cap, or
    /// the section could not be created (a positional `ReadFile` is then used).
    HANDLE file_mapping{nullptr};
    /// `MapViewOfFile` view of `file_mapping` (`mapped_data()`), null when unmapped.
    std::byte const *mapped_view{nullptr};
    /// Concurrent positional reader wrapping `os_handle` (read-only, non-overlapped,
    /// unmapped handles only). Destroyed in `~DStorageFileImpl` BEFORE `os_handle`.
    luisa::platform::ConcurrentFileReader *concurrent_reader{nullptr};
    /// Read-only view of the whole file, or null.  A non-null view turns every
    /// upload read into a plain `memcpy` with no syscall and no `io_mtx` (the same
    /// route the Vulkan and CUDA backends use).
    [[nodiscard]] std::byte const *mapped_data() const noexcept { return mapped_view; }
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

    /// Opening a file always produces a Win32 handle (`CreateFileW`).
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
    /// Whether this handle may be an upload source (`ReadOnly` / `ReadWrite`).
    [[nodiscard]] bool readable() const noexcept {
        return access == DStorageFileAccess::ReadOnly ||
               access == DStorageFileAccess::ReadWrite;
    }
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

/// Stream handle of one direct-storage direction.
///
/// The class is the opaque public handle and the home of `DStorageFileImpl` and
/// the shared file/growth code.  Everything direction-specific is forwarded to
/// exactly one engine:
///
///  - an `Upload`/`AnySource` stream owns a `DxUploadEngine` (software
///    host-staged uploader: one D3D12 COPY queue, a bounded staging ring, CPU
///    GDeflate decode, event/callback/error publication);
///  - a `Download` stream owns a `DxDownloadEngine` (D3D12 readback ring plus
///    Win32/IOCP host writer).
///
/// `is_download()` stays authoritative for the `LCEvent` host-publication vs GPU
/// publication split.  Each direction repeats its own wrong-direction validation,
/// independently of the frontend/validation layer.
/// Classify a Win32 (`GetLastError`) or D3D12 `HRESULT` failure of the software
/// direct-storage routes.
[[nodiscard]] luisa::compute::DStorageErrorCode
dstorage_classify_native_error(int64_t native_code) noexcept;

class DStorageCommandQueue : public CmdQueueBase {
    std::atomic_uint64_t lastFrame = 0;
    DxDStorageState *_ext{nullptr};
    luisa::compute::DStorageStreamSource _source_hint;

    // ---- asynchronous error reporting -------------------------------------
    /// Guards `_error_callback` / `_last_record`.  `_has_error_handler` is atomic
    /// so the hot path can ask "may this failure be reported instead of aborting?"
    /// without taking the lock.
    mutable std::mutex _error_mtx;
    luisa::shared_ptr<luisa::compute::DStorageErrorCallback> _error_callback;
    std::atomic_bool _has_error_handler{false};
    luisa::compute::DStorageErrorRecord _last_record;
    /// Store one error record and hand it to the installed callback (if any).
    /// Never aborts - the caller decides whether a missing handler is fatal.
    void report_error(luisa::compute::DStorageErrorCode code, int64_t native_code,
                      uint64_t tag, luisa::string message,
                      uint32_t failure_count = 1u) noexcept;

    /// ---- upload direction ---------------------------------------------
    /// The whole software uploader of an `Upload`/`AnySource` stream.  Null on a
    /// `Download` stream.
    luisa::unique_ptr<DxUploadEngine> _upload_engine;
    /// ---- download direction --------------------------------------------
    /// The whole readback engine of a `Download` stream.  Null on an upload
    /// stream.  Every direction-specific entry point below branches on these two
    /// pointers, so readback state is isolated in one pimpl-owned object instead
    /// of being interleaved with upload state.
    luisa::unique_ptr<DxDownloadEngine> _download_engine;

public:
    /// Staging budget of this stream (resolved at creation).
    size_t staging_buffer_size = luisa::compute::DStorageStreamOption::default_staging_buffer_size;

    void Signal(ID3D12Fence *fence, UINT64 value);
    /// @brief Signal `fence` after `wait_fence` reached `wait_value`.
    /// @details When `mirror_fence` is given the same value is signalled on the
    /// *same* native submission, which is what makes an event's completion mirror
    /// prove exactly the same work as the public fence it mirrors.
    void SignalAfterWait(ID3D12Fence *fence, UINT64 value,
                         ID3D12Fence *wait_fence, UINT64 wait_value,
                         ID3D12Fence *mirror_fence = nullptr,
                         UINT64 mirror_value = 0u);
    void Wait(ID3D12Fence *fence, UINT64 value);
    uint64_t LastFrame() const { return lastFrame; }
    /// Direction-aware constructor: validates the option, resolves the
    /// direction's configured defaults and constructs exactly one engine.  A
    /// failed engine leaves both pointers null, so `create_stream_handle()` can
    /// report an invalid handle.
    DStorageCommandQueue(DxDStorageState *ext, Device *device,
                         const luisa::compute::DStorageStreamOption &option,
                         const luisa::compute::DStorageConfig &config) noexcept;
    [[nodiscard]] bool is_download() const noexcept {
        return _download_engine != nullptr;
    }
    [[nodiscard]] bool is_upload() const noexcept {
        return _upload_engine != nullptr;
    }
    [[nodiscard]] DxDownloadEngine *download_engine() noexcept {
        return _download_engine.get();
    }
    [[nodiscard]] DxUploadEngine *upload_engine() noexcept {
        return _upload_engine.get();
    }
    void AddEvent(LCEvent const *evt, uint64_t fenceIdx);
    // ---- error reporting & flow control -----------------------------------
    /// Install (or clear, with a null callback) the asynchronous error handler of
    /// this stream.
    void set_error_callback(luisa::compute::DStorageErrorCallback callback) noexcept;
    /// Whether an error handler is installed (recoverable failures are reported
    /// instead of aborting).
    [[nodiscard]] bool has_error_handler() const noexcept {
        return _has_error_handler.load(std::memory_order_acquire);
    }
    /// Report one failure from an engine (never called while holding a stream
    /// lock, so a user handler may re-enter this queue).
    void report_engine_error(luisa::compute::DStorageErrorCode code, int64_t native_code,
                            uint64_t tag, luisa::string message) noexcept {
        report_error(code, native_code, tag, std::move(message));
    }
    /// Pop the accumulated error.
    [[nodiscard]] luisa::compute::DStorageErrorRecord poll_last_error() noexcept;
    /// Best-effort cancellation of the requests whose cancellation tag matches
    /// `(tag & mask) == value`.
    void cancel_requests(uint64_t mask, uint64_t value) noexcept;
    /// Backlog: pending requests/bytes this stream still has in flight.
    [[nodiscard]] luisa::compute::DStorageQueueStatus query_status() const noexcept;
    uint64_t Execute(
        const luisa::vector<luisa::compute::DStorageCommand> &commands,
        luisa::vector<luisa::move_only_function<void()>> &&funcs);
    void Complete(uint64_t fence);
    void Complete();
    KILL_MOVE_CONSTRUCT(DStorageCommandQueue)
    KILL_COPY_CONSTRUCT(DStorageCommandQueue)
    ~DStorageCommandQueue() noexcept;
};

}// namespace lc::dx
