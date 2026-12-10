#pragma once
#include <windows.h>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <luisa/core/stl/vector.h>

namespace lc::dx {

class DStorageFileImpl;

/// One completion record of the shared asynchronous file-I/O service.
///
/// A record is embedded in the object that owns the operation (a download file
/// job) and its address has to stay stable until `complete` ran: an IOCP
/// completion packet only carries the `OVERLAPPED *`, so the worker recovers
/// the record from it.
struct DxFileIoRecord {
    /// Must stay the *first* member: the port hands back `&overlapped`.
    OVERLAPPED overlapped{};
    /// Caller context, passed back verbatim.
    void *owner{nullptr};
    /// Invoked exactly once, from a worker thread, after the operation reached a
    /// terminal state.  `bytes` is the *actual* transferred byte count (so a
    /// short write is visible as `ok == true` with `bytes < requested`) and
    /// `error` is the Win32 code when `ok` is false.
    void (*complete)(DxFileIoRecord *, bool ok, size_t bytes, uint32_t error) noexcept{nullptr};
    /// Blocking/CPU-side body of an internal work item posted with
    /// `DxFileIoService::post_work` (metadata, flush, growth commit, ...).  A
    /// work item has no `OVERLAPPED` phase: `work` runs and then `complete` is
    /// invoked with `ok == true, bytes == 0`.
    void (*work)(DxFileIoRecord *) noexcept{nullptr};
};

static_assert(offsetof(DxFileIoRecord, overlapped) == 0u,
              "an IOCP completion packet must map onto the record");

/// Delay accounting of one download stream, updated by an I/O worker that really
/// blocked in an injected stage delay.
///
/// The counters are incremented *after* the worker returned from the sleep, i.e.
/// only when a delay actually occupied the worker; arming one (a job that is
/// skipped, rejected, or never dispatched) is never counted.  The owning engine
/// keeps the object alive for the whole life of every job that points at it (a
/// job's payload is freed only after its completion ran, which is before the
/// engine drops its coordinator/jobs).
struct DxFileIoDelayCounter {
    std::atomic_uint64_t injections{0u};
    std::atomic_uint64_t microseconds{0u};
};

/// One ordered file job of a download stream.
///
/// The caller owns the job until `done` ran; the target file only queues the
/// pointer.  Jobs of one handle run in *submission* order for everything that
/// overlaps, while disjoint write ranges and independent files may be in flight
/// at the same time.  `PrepareCapacity`, `ZeroFill`, `Flush` and `CommitGrowth`
/// are barriers over every earlier job of the handle, which is what keeps a
/// reservation's metadata, gap fill, data and commit ordered.
struct DxFileJob {
    enum class Kind : uint8_t {
        Write = 0,
        ZeroFill = 1,
        PrepareCapacity = 2,
        Flush = 3,
        CommitGrowth = 4,
    };
    enum class Status : uint8_t {
        Ok = 0,
        /// The operation already failed (or was cancelled) before this stage ran:
        /// the job never touched the file and its bytes must not be published.
        Skipped = 1,
        /// The OS call failed, or the write completed short.
        Failed = 2,
    };

    Kind kind{Kind::Write};
    void (*done)(DxFileJob *, Status, size_t bytes, uint32_t error) noexcept{nullptr};
    /// Operation-wide failure flag shared by every chunk/stage of one request:
    /// once set, queued jobs are skipped instead of writing more of its range.
    std::atomic_bool const *abort{nullptr};
    /// The file that owns the scheduler state of this job.
    DStorageFileImpl *file{nullptr};
    /// Caller context (`done` uses it to find its owner).
    void *owner{nullptr};
    const void *src{nullptr};
    size_t offset{0u};
    size_t bytes{0u};
    /// `PrepareCapacity` target frontier.
    size_t frontier{0u};
    /// `CommitGrowth` reservation sequence.
    uint64_t growth_sequence{0u};
    /// Test-only per-stage delay (`LUISA_DX_DSTORAGE_HOST_DELAY_MS`), applied by
    /// the file scheduler inside `start_job` (before the job is queued, *not* on an
    /// I/O worker: the drain loop may run on the submitting thread).  Use
    /// `delay_us` below for a delay that provably blocks a worker.
    uint32_t delay_ms{0u};
    /// Test-only injected stage delay in microseconds
    /// (`LUISA_DX_DSTORAGE_DELAY_US`).  Armed by the engine (which leaves the field
    /// zero for the stages a typed selector does not match) and always applied by
    /// an I/O worker, never by the scheduler/submitting thread:
    ///  * a metadata stage (`PrepareCapacity`/`Flush`/`CommitGrowth`) is delayed in
    ///    `job_record_work`, immediately before its real OS/metadata call;
    ///  * a range stage (`Write`/`ZeroFill`) is *issued* by the scheduler thread
    ///    inside `start_job`, so its only worker-only point is the completion
    ///    dequeue in `job_record_complete`, which is where it is delayed.
    /// In both cases the sleep blocks a real `DxFileIoService` worker, so a
    /// measured pipeline bubble is attributable to a blocked worker.
    uint32_t delay_us{0u};
    /// Stream counters the worker updates *after* it really slept; arming a delay
    /// (see `apply_delay_hook`) never touches them.
    DxFileIoDelayCounter *delay_counter{nullptr};
    /// Test-only fault injection (`LUISA_DX_DSTORAGE_FAULT_STAGE`): complete the
    /// job as failed without issuing the OS call.
    bool force_fail{false};
    /// Test-only fault injection: report the write as a short completion (half
    /// of the requested bytes, no OS error) instead of writing it.
    bool force_short{false};

    /// ---- scheduler state, owned by the target file ----
    DxFileIoRecord record{};
    /// Submission order within the file (0 = not submitted).
    uint64_t sequence{0u};
    /// Bytes left for a chained `ZeroFill`.
    size_t remaining{0u};
    /// Outcome of a worker-executed barrier body (`work`), read by `complete`.
    bool work_ok{true};
    uint32_t work_error{0u};
    bool started{false};
    bool finished{false};
    /// Whether the job is a barrier over every earlier job of the handle.
    bool barrier{false};

    [[nodiscard]] bool range() const noexcept {
        return kind == Kind::Write || kind == Kind::ZeroFill;
    }
};

/// Shared, bounded completion-record I/O service of the DirectX download
/// engine.
///
/// It owns one real IOCP (`CreateIoCompletionPort`) and the configured number of
/// host workers (`DStorageConfig::io_threads`, 0 = auto).  Writable/download
/// files are associated with it once and every asynchronous write is a
/// positional `WriteFile` against a record drained by `GetQueuedCompletionStatus`;
/// blocking metadata work (`SetEndOfFile`, allocation information,
/// `FlushFileBuffers`) is posted as an internal work item so it never occupies
/// the caller's thread.  The service is per device/extension (`DStorageExtImpl`)
/// and shared by every download stream, so several streams writing one file are
/// ordered by the file's own job queue instead of by one engine owning the
/// handle.
///
/// Ownership: the Win32 handle of a writable file belongs to the backend.  Once
/// it is associated here, a caller must never issue its own *overlapped* I/O on
/// that handle (the completion packet would be routed to this service); a plain
/// synchronous call (no `OVERLAPPED`) is still fine.
///
/// Lifetime: the service is owned by a `std::shared_ptr` that the extension, the
/// download engines and every associated file retain.  A file (or a publication
/// worker that still has to dissociate its handle) therefore can never touch a
/// destroyed service, even when the extension is torn down first.
class DxFileIoService {
public:
    /// Resolve `DStorageConfig::io_threads` into a real worker count: an explicit
    /// value is honoured (clamped to [1, 64]), 0 means "auto" and yields a small
    /// pool that can run a metadata op and an I/O completion at the same time.
    [[nodiscard]] static uint32_t resolve_worker_count(uint32_t configured) noexcept;

    explicit DxFileIoService(uint32_t workers) noexcept;
    ~DxFileIoService() noexcept;
    DxFileIoService(DxFileIoService const &) = delete;
    DxFileIoService &operator=(DxFileIoService const &) = delete;

    [[nodiscard]] bool valid() const noexcept { return _iocp != nullptr; }
    [[nodiscard]] uint32_t worker_count() const noexcept { return _worker_count; }
    /// Records posted/issued but not completed yet (backlog diagnostics).
    [[nodiscard]] uint32_t outstanding() const noexcept {
        return _outstanding.load(std::memory_order_acquire);
    }

    /// Associate a `FILE_FLAG_OVERLAPPED` handle with this service exactly once.
    /// Returns false when the handle cannot be associated (a handle opened
    /// without `FILE_FLAG_OVERLAPPED` cannot be, which is why every writable
    /// download file is created with it).
    ///
    /// The OS association is always (re-)issued, so a handle value that the OS
    /// reused after a close can never "inherit" a stale association: the table
    /// below only tracks reference counts for diagnostics.
    [[nodiscard]] bool associate(HANDLE handle) noexcept;
    /// Bookkeeping of one handle close (Windows drops the association itself).
    void dissociate(HANDLE handle) noexcept;
    [[nodiscard]] uint32_t associated_handles() noexcept;

    /// Issue one positional overlapped write.  Returns false when the OS refused
    /// to start it (the caller completes its own record then); on true the
    /// record's `complete` is invoked exactly once from a worker thread.
    [[nodiscard]] bool issue_write(HANDLE handle, DxFileIoRecord *record,
                                   const void *src, size_t size, size_t offset) noexcept;
    /// Issue one positional overlapped read or write (used by the synchronous
    /// positional helper of a `ReadWrite` handle, which then waits on its own
    /// record instead of blocking the issuing thread inside `ReadFile`).
    [[nodiscard]] bool issue_transfer(HANDLE handle, DxFileIoRecord *record,
                                      bool write, void *dst, const void *src,
                                      size_t size, size_t offset) noexcept;
    /// Post a blocking internal work item (`record->work` then `record->complete`).
    [[nodiscard]] bool post_work(DxFileIoRecord *record) noexcept;

    /// A process-wide read-only zero block used by `ZeroFill` jobs (the write
    /// source of an async gap fill, never written).
    [[nodiscard]] const void *zero_block(size_t &bytes) const noexcept {
        bytes = _zero_block_bytes;
        return _zero_block;
    }

    /// Wait until every posted/issued record completed (teardown proof).  Never
    /// used to declare an operation successful.
    [[nodiscard]] bool wait_idle(std::chrono::milliseconds timeout) noexcept;

    /// Largest single `WriteFile` this service issues (the Win32 byte count is a
    /// 32-bit field; larger ranges are chained by the caller).
    static constexpr size_t max_io_bytes = 1ull << 30u;

private:
    enum : ULONG_PTR {
        key_work = 1u,
        key_stop = 2u,
    };
    void _worker_loop() noexcept;
    void _finish(DxFileIoRecord *record, bool ok, size_t bytes, uint32_t error) noexcept;

    HANDLE _iocp{nullptr};
    uint32_t _worker_count{0u};
    luisa::vector<std::thread> _workers;
    std::atomic_uint32_t _outstanding{0u};
    std::atomic_bool _stopping{false};
    std::mutex _idle_mtx;
    std::condition_variable _idle_cv;
    std::mutex _handle_mtx;
    /// (handle, association count) of the files associated with this service.
    luisa::vector<std::pair<uint64_t, uint32_t>> _associated;
    void *_zero_block{nullptr};
    size_t _zero_block_bytes{0u};
};

}// namespace lc::dx