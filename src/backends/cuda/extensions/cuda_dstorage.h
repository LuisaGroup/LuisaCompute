#pragma once

// X11's X.h defines `None` as a macro; this header names the
// DStorageCompression::None enumerator below, so follow the same guard as
// luisa/runtime/rhi/device_interface.h and luisa/runtime/rhi/dstorage.h.
#ifdef None
#undef None
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include "../cuda_device.h"
#include "cuda_dstorage_upload_engine.h"

namespace luisa::platform {
struct ConcurrentFileReader;
}// namespace luisa::platform

#ifdef LUISA_COMPUTE_ENABLE_NVCOMP

#include <nvcomp/gdeflate.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/snappy.hpp>
#include <nvcomp/cascaded.hpp>
#include <nvcomp/bitcomp.hpp>
#include <nvcomp/ans.hpp>

namespace luisa::compute::cuda::detail {

[[nodiscard]] inline auto to_string(nvcompStatus_t status) noexcept {
    using namespace std::string_view_literals;
    switch (status) {
        case nvcompSuccess: return "Success"sv;
        case nvcompErrorInvalidValue: return "ErrorInvalidValue"sv;
        case nvcompErrorNotSupported: return "ErrorNotSupported"sv;
        case nvcompErrorCannotDecompress: return "ErrorCannotDecompress"sv;
        case nvcompErrorBadChecksum: return "ErrorBadChecksum"sv;
        case nvcompErrorCannotVerifyChecksums: return "ErrorCannotVerifyChecksums"sv;
        case nvcompErrorOutputBufferTooSmall: return "ErrorOutputBufferTooSmall"sv;
        case nvcompErrorWrongHeaderLength: return "ErrorWrongHeaderLength"sv;
        case nvcompErrorAlignment: return "ErrorAlignment"sv;
        case nvcompErrorChunkSizeTooLarge: return "ErrorChunkSizeTooLarge"sv;
        case nvcompErrorCudaError: return "CudaError"sv;
        case nvcompErrorInternal: return "ErrorInternal"sv;
        default: break;
    }
    return "Unknown"sv;
}

}// namespace luisa::compute::cuda::detail

#define LUISA_CHECK_NVCOMP(...)                                 \
    do {                                                        \
        if (auto ec = __VA_ARGS__; ec != nvcompSuccess) {       \
            LUISA_ERROR_WITH_LOCATION(                          \
                "nvCOMP error: {}",                             \
                ::luisa::compute::cuda::detail::to_string(ec)); \
        }                                                       \
    } while (false)

#endif

namespace luisa::compute {
// Forward declarations of the download growth/receipt state: the file control
// block and append receipt are only needed through `luisa::shared_ptr` here, so
// the backend header stays free of the frontend `luisa/runtime/dstorage.h` include.
class DStorageFileControl;
class DStorageAppendReceipt;
}// namespace luisa::compute

namespace luisa::compute::cuda {

#ifdef LUISA_COMPUTE_ENABLE_NVCOMP

class CUDACompressionStream : public CUDAStream {

private:
    spin_mutex _mutex;
    luisa::unique_ptr<nvcomp::GdeflateManager> _gdeflate;
    luisa::unique_ptr<nvcomp::CascadedManager> _cascaded;
    luisa::unique_ptr<nvcomp::LZ4Manager> _lz4;
    luisa::unique_ptr<nvcomp::SnappyManager> _snappy;
    luisa::unique_ptr<nvcomp::BitcompManager> _bitcomp;
    luisa::unique_ptr<nvcomp::ANSManager> _ans;

public:
    explicit CUDACompressionStream(CUDADevice *device) noexcept
        : CUDAStream{device} {}
    [[nodiscard]] auto gdeflate() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_gdeflate) {
            _gdeflate = luisa::make_unique<nvcomp::GdeflateManager>(
                nvcompGdeflateCompressionMaxAllowedChunkSize,
                nvcompBatchedGdeflateDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _gdeflate.get();
    }
    [[nodiscard]] auto cascaded() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_cascaded) {
            _cascaded = luisa::make_unique<nvcomp::CascadedManager>(
                nvcompCascadedCompressionMaxAllowedChunkSize,
                nvcompBatchedCascadedDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _cascaded.get();
    }
    [[nodiscard]] auto lz4() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_lz4) {
            _lz4 = luisa::make_unique<nvcomp::LZ4Manager>(
                nvcompLZ4CompressionMaxAllowedChunkSize,
                nvcompBatchedLZ4DefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _lz4.get();
    }
    [[nodiscard]] auto snappy() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_snappy) {
            _snappy = luisa::make_unique<nvcomp::SnappyManager>(
                nvcompSnappyCompressionMaxAllowedChunkSize,
                nvcompBatchedSnappyDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _snappy.get();
    }
    [[nodiscard]] auto bitcomp() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_bitcomp) {
            _bitcomp = luisa::make_unique<nvcomp::BitcompManager>(
                nvcompBitcompCompressionMaxAllowedChunkSize,
                nvcompBatchedBitcompDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _bitcomp.get();
    }
    [[nodiscard]] auto ans() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_ans) {
            _ans = luisa::make_unique<nvcomp::ANSManager>(
                nvcompANSCompressionMaxAllowedChunkSize,
                nvcompBatchedANSDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _ans.get();
    }
    [[nodiscard]] nvcomp::PimplManager *compressor(DStorageCompression algorithm) noexcept {
        switch (algorithm) {
            case DStorageCompression::GDeflate: return gdeflate();
            case DStorageCompression::Cascaded: return cascaded();
            case DStorageCompression::LZ4: return lz4();
            case DStorageCompression::Snappy: return snappy();
            case DStorageCompression::Bitcomp: return bitcomp();
            case DStorageCompression::ANS: return ans();
            default: break;
        }
        return nullptr;
    }
};
#else
using CUDACompressionStream = CUDAStream;
#endif

class CUDADStorageStream;
class CUDADStorageDownloadEngine;
class CUDAMappedFile;

/// One submitted download request, shared by every chunk stage it is split into.
///
/// A request larger than one ring chunk becomes several stages that run in
/// submission order.  They must behave as *one* operation: the first failure has
/// to stop the remaining chunks from writing/finalising, and it has to publish
/// exactly one error, poison the frontend growth state of a growing request and
/// fail that request's append receipt.  Every stage therefore points at the same
/// instance of this object instead of carrying its own copy of the control
/// block.
class CUDADStorageDownloadOperation {

private:
    std::atomic_bool _failed{false};
    /// True for a `Grow`/`Append` request, i.e. for the only kind of request
    /// whose failure may poison the file's growth state (a failed fixed write or
    /// flush must not disable later appends).
    bool _poisons_growth{false};
    luisa::shared_ptr<DStorageFileControl> _control;
    luisa::shared_ptr<DStorageAppendReceipt> _receipt;

public:
    CUDADStorageDownloadOperation(bool poisons_growth,
                                  luisa::shared_ptr<DStorageFileControl> control,
                                  luisa::shared_ptr<DStorageAppendReceipt> receipt) noexcept
        : _poisons_growth{poisons_growth},
          _control{std::move(control)}, _receipt{std::move(receipt)} {}
    CUDADStorageDownloadOperation(const CUDADStorageDownloadOperation &) = delete;
    CUDADStorageDownloadOperation &operator=(const CUDADStorageDownloadOperation &) = delete;
    [[nodiscard]] bool failed() const noexcept {
        return _failed.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool poisons_growth() const noexcept { return _poisons_growth; }
    /// Mark the whole request failed.  Returns true for the first caller only, so
    /// the failure is published exactly once.
    [[nodiscard]] bool mark_failed() noexcept {
        return !_failed.exchange(true, std::memory_order_acq_rel);
    }
    /// Poison the frontend growth state of a growing request and fail its append
    /// receipt.  A fixed write never calls this.  Defined out of line because the
    /// frontend control/receipt classes are only forward declared here.
    void poison() noexcept;
};

/// One deferred host stage of a download operation.
///
/// The CUDA side of a download (D2H or a 3D texture copy) is encoded on the
/// stream; the bytes then have to reach a raw host pointer or a file, which the
/// GPU cannot do for a pageable/file destination.  Each such stage is queued with
/// the ring slot it reads and is executed **by the stream's download worker**
/// after that slot's CUDA event completed, strictly in submission order.
/// Ordering, zero-fill and growth commit therefore never depend on thread
/// scheduling, and the submitting thread never runs a stage itself - including on
/// the ring's backpressure path and in the serial diagnostic schedule.
class CUDADStorageDownloadStage {

public:
    virtual ~CUDADStorageDownloadStage() noexcept = default;
    /// Run the host side.  `data` points at the first valid byte of the slot (or
    /// is null for a stage that only finalises an operation) and `bytes` is the
    /// number of bytes the GPU wrote into it.
    virtual void run(const std::byte *data, size_t bytes) noexcept = 0;
    /// The GPU copy of this stage failed: publish the failure (poison growth,
    /// fail the receipt) instead of writing bytes that never arrived.
    virtual void cancel() noexcept {}
    /// Whether this stage's bytes really reached their *host consumer* (file write,
    /// caller memcpy, receipt publication).  The answer is the shared operation's
    /// existing failure state: a stage whose consumer failed - or that skipped its
    /// consumer because an earlier chunk of the same request already failed - reports
    /// false, and the worker then withholds the `host_retired_*` watermark for that
    /// entry (a successful GPU fence alone is not enough).  A slot-less direct-D2H
    /// retirement has no stage at all: the GPU wrote caller memory, so those bytes
    /// are host-retired as soon as the event proved them.
    [[nodiscard]] virtual bool host_consumer_succeeded() const noexcept { return true; }
};

/// Diagnostic delay injection of one download stream.
///
/// Armed once at stream creation from `LUISA_CUDA_DSTORAGE_DELAY_US` and the
/// optional `LUISA_CUDA_DSTORAGE_DELAY_STAGE` (`write`, `prepare`, `commit`,
/// `flush`, `zero`, `host`).  It is a *fault-injection* control for pipeline
/// experiments, never a performance knob: the sleep happens on the download
/// worker at the real host I/O / metadata / commit / zero-fill / host-copy wait,
/// never on the submitting thread and never in a benchmark harness.  A stream
/// that did not arm it pays one predictable branch per stage.
struct CUDADStorageDownloadDelay {
    enum Stage : uint32_t {
        none = 0u,
        write = 1u << 0u,
        prepare = 1u << 1u,
        commit = 1u << 2u,
        flush = 1u << 3u,
        zero = 1u << 4u,
        host = 1u << 5u,
        all = write | prepare | commit | flush | zero | host,
    };
    /// Delay in microseconds; `0` disarms the hook entirely.
    uint32_t microseconds{0u};
    /// Bit mask of `Stage` values the delay applies to.
    uint32_t stages{none};
    [[nodiscard]] bool armed(uint32_t stage) const noexcept {
        return microseconds != 0u && (stages & stage) != 0u;
    }
};

/// Private, measurement-safe counters of one staged download stream.
///
/// Every field is a relaxed atomic that only the submitting thread (encode side)
/// or the download worker (host-pipeline side) updates, so publishing a snapshot
/// can never block, reorder or slow down the pipeline.  Counters the CUDA staged
/// route does not have (descriptor lists, command buffers, native/registered I/O,
/// sparse tiles, re-pitch, callbacks) are simply not stored here and stay `0` in
/// the published `DStorageStreamCounters`, which is the honest value.
struct CUDADStorageDownloadCounters {
    /// ---- encode side (submitting thread) ---------------------------------
    std::atomic<uint64_t> commands{0u};
    std::atomic<uint64_t> descriptors{0u};
    std::atomic<uint64_t> copy_submissions{0u};
    std::atomic<uint64_t> events{0u};
    std::atomic<uint64_t> slot_acquires{0u};
    std::atomic<uint64_t> slot_waits{0u};
    std::atomic<uint64_t> slot_wait_microseconds{0u};
    std::atomic<uint64_t> slot_reuses{0u};
    std::atomic<uint64_t> staged_fallbacks{0u};
    std::atomic<uint64_t> append_reservations{0u};
    /// Every zero byte this stream produced, whichever engine produced it: the CPU
    /// `memset` of the staging padding of a texture window, the stream-ordered
    /// `cuMemsetD8Async` of a registered destination, and the OS zero-fill write of
    /// a reservation gap.  The published counter block has a single `zero_fill_bytes`
    /// field, so the three sources are deliberately summed here instead of being
    /// reported as one uninstrumented number; the split is a documented limitation.
    std::atomic<uint64_t> zero_fill_bytes{0u};
    std::atomic<uint64_t> peak_readback_bytes{0u};
    std::atomic<uint64_t> peak_pinned_bytes{0u};
    std::atomic<uint64_t> peak_operation_depth{0u};
    std::atomic<uint64_t> peak_worker_queue_depth{0u};
    std::atomic<uint64_t> allocation_operations{0u};
    /// ---- host pipeline (download worker) ---------------------------------
    /// `cuEventSynchronize` observations: one per retired ring event.
    std::atomic<uint64_t> fences{0u};
    /// Bytes an *observed* event proved ready (a ring slot, or caller memory for
    /// the slot-less direct-D2H route) and the GPU copies that produced them.  Both
    /// routes carry their real count, so `d2h_bytes == 0` is never the signature of
    /// a native zero-copy download here: that is proven by
    /// `DStorageStreamInfo::native_download_stream_registered`, not by a zero.
    std::atomic<uint64_t> gpu_ready_requests{0u};
    std::atomic<uint64_t> gpu_ready_bytes{0u};
    std::atomic<uint64_t> d2h_copies{0u};
    std::atomic<uint64_t> d2h_bytes{0u};
    /// Bytes whose *host consumer* (file write / caller memcpy) finished, plus the
    /// bytes a slot-less retirement published straight into caller memory.  Both
    /// slot routes carry their real byte count (`PendingStage::copy_bytes`), so a
    /// staged download never looks like a zero-copy native route here.  The gate is
    /// the consumer, not the GPU fence: an entry whose write / capacity preparation /
    /// flush / receipt publication failed (or that was skipped because an earlier
    /// chunk of the same request failed) contributes nothing, so a failure row can
    /// never read as host-retired bytes.
    std::atomic<uint64_t> host_retired_requests{0u};
    std::atomic<uint64_t> host_retired_bytes{0u};
    /// Positional OS I/O syscalls (`WriteFile`/`pwrite`): `io_submissions` counts
    /// every call *issued* (one per slice the helper really sends, so a 16 MiB
    /// growth gap is `ceil(16 MiB / 64 KiB)` calls and not one), `io_writes` the
    /// calls that reported success, and `bytes_written` the *data* bytes they moved
    /// (the zero fill of a growth gap is counted in `zero_fill_bytes`, not here).
    std::atomic<uint64_t> io_submissions{0u};
    std::atomic<uint64_t> io_writes{0u};
    std::atomic<uint64_t> bytes_written{0u};
    std::atomic<uint64_t> host_memcpy_bytes{0u};
    /// Capacity metadata: `metadata_operations` counts the `SetEndOfFile`/
    /// `ftruncate` calls a request really issued (`0` for a no-op preparation, so it
    /// scales with growth quanta), `preallocation_operations` the subset that
    /// actually made the OS file larger.
    std::atomic<uint64_t> metadata_operations{0u};
    std::atomic<uint64_t> preallocation_operations{0u};
    std::atomic<uint64_t> flush_operations{0u};
    std::atomic<uint64_t> flush_microseconds{0u};
    std::atomic<uint64_t> delay_injections{0u};
    std::atomic<uint64_t> injected_delay_microseconds{0u};
    /// Condition-variable waits (worker waiting for work, submitter waiting for a
    /// credit / admission / retirement).  The engine never spins or polls.
    std::atomic<uint64_t> block_operations{0u};
    /// Publish one snapshot.  Reads every field exactly once with relaxed order;
    /// the result is a per-field snapshot, not an atomic cut through the pipeline.
    void snapshot(DStorageStreamCounters &counters) const noexcept;
};

/// Pageable/raw host destination stage: copies the slot bytes to `dst` after the
/// GPU copy completed.
[[nodiscard]] luisa::unique_ptr<CUDADStorageDownloadStage>
cuda_dstorage_make_raw_stage(CUDADStorageDownloadEngine *engine,
                             luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                             void *dst, size_t size) noexcept;

/// File destination stage: positional write of the slot bytes plus, for a
/// growing/append request, the ordered capacity preparation (`prepare_capacity`),
/// zero-fill of the reservation gap and contiguous growth commit
/// (`finalize`), the optional flush and the append-receipt publication.
[[nodiscard]] luisa::unique_ptr<CUDADStorageDownloadStage>
cuda_dstorage_make_file_stage(CUDADStorageDownloadEngine *engine,
                              CUDADStorageStream *stream, CUDAMappedFile *file,
                              luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                              size_t offset, size_t size, bool flush,
                              bool prepare_capacity, bool finalize, bool has_growth,
                              size_t frontier, size_t zero_fill_offset,
                              size_t zero_fill_size,
                              uint64_t growth_sequence) noexcept;

/// Bounded readback/output ring of one download stream, plus the single worker
/// that consumes it.
///
/// It is deliberately *not* `CUDAStream::_download_pool`: that fixed 32 MiB arena
/// serves unrelated commands and cannot express DStorage sizing/retirement.  The
/// ring owns one pinned allocation, `slots` fixed-size chunks of `chunk` bytes,
/// one `CUevent` per slot and a submission-ordered queue of pending host stages.
///
/// The submitter only *encodes*: it appends the GPU copies to the stream, records
/// the slot event, enqueues the stage and keeps going.  Exactly one worker thread
/// per stream waits the slot events and executes the host/file stages, so a
/// submitter never blocks on `cuEventSynchronize` or a synchronous file write,
/// and a slot credit is only returned after the stage that consumes the slot's
/// bytes has finished (the two-phase GPU/host retirement the plan asks for).
/// Backpressure (`acquire`, `await_admission`, and the serial diagnostic) is a
/// condition-variable wait on that worker, never an inline drain.
///
/// **Explicitly unmet gate (not a pass).**  This engine runs exactly one worker per
/// stream and `_pending` is a single strict FIFO, so:
///
/// * `DStorageConfig::io_threads` is *not* honoured on the download direction (the
///   upload ring honours it; here every value maps to one worker, and
///   `effective_io_threads` reports `1` so no row can claim otherwise);
/// * a delayed or slow host stage is **head-of-line blocking for the whole stream**:
///   while request A's file write/prepare/commit is held, the worker cannot reach
///   request B's D2H retirement, so B's ring credits are not returned and - once the
///   ring is exhausted - the submitting thread blocks in `acquire()`.  The plan's
///   "no global bubble"/independence gate therefore does **not** pass with this
///   shape, and the same-stream delayed-write HOL is a documented limitation, not a
///   measured pass.  Per-file/per-destination dispatch with a bounded worker pool is
///   deliberately out of scope for this correction.
class CUDADStorageDownloadEngine {

public:
    struct Slot {
        void *host{nullptr};
        CUdeviceptr device{0u};
        CUevent event{nullptr};
        /// True while a lease is outstanding (encoder side) or a queued stage
        /// still reads the slot.
        bool busy{false};
        /// How often this slot was handed out; a nonzero value on `acquire` is a
        /// genuinely reused credit (`slot_reuses`).
        uint32_t generation{0u};
    };

    /// A slot handed out for one copy.  `capacity` is the chunk size.
    struct Lease {
        size_t index{std::numeric_limits<size_t>::max()};
        void *host{nullptr};
        CUdeviceptr device{0u};
        size_t capacity{0u};
        [[nodiscard]] bool valid() const noexcept { return host != nullptr; }
    };

    /// A queued stage together with the slot event it waits for.
    struct PendingStage {
        size_t slot{std::numeric_limits<size_t>::max()};
        CUevent event{nullptr};
        /// Bytes the GPU wrote into the slot (0 for a stage that needs none) *or*
        /// straight into caller memory (the slot-less direct-D2H retirement); the
        /// count is what `gpu_ready_bytes`/`d2h_bytes` publish, exactly once per
        /// entry.  `host_retired_bytes` publishes it under one extra condition: the
        /// entry's host consumer really finished (see
        /// `CUDADStorageDownloadStage::host_consumer_succeeded`), so a failed write /
        /// capacity preparation / flush contributes nothing there.
        size_t copy_bytes{0u};
        /// GPU copy submissions this entry accounts for (`d2h_copies`); a staged
        /// ring entry is one copy, a slot-less direct-D2H request is one per
        /// `cuMemcpyDtoHAsync`/`cuMemcpy3DAsync` it emitted.
        uint32_t copy_count{0u};
        uint32_t retire_requests{0u};
        uint64_t retire_bytes{0u};
        /// Submission sequence of this stage; the worker publishes the retirement
        /// of the oldest one, so `_retired_sequence` never goes backwards.
        uint64_t sequence{0u};
        luisa::unique_ptr<CUDADStorageDownloadStage> stage;
    };

private:
    CUDADStorageStream *_stream;
    size_t _budget{0u};
    size_t _chunk{0u};
    uint32_t _slot_count{0u};
    uint32_t _queue_capacity{0u};
    /// Workers actually started (`0` when the ring could not be created).  One
    /// worker per stream is the documented shape; the configured
    /// `DStorageConfig::io_threads` budget is honoured by never exceeding it.  It is
    /// written *before* the worker is started, so the value another thread reads
    /// through `io_threads()` is never a torn "not published yet" zero.
    uint32_t _io_threads{0u};
    void *_arena_host{nullptr};
    size_t _arena_size{0u};
    luisa::vector<Slot> _slots;
    /// Guards every mutable field below (the slot table, the queue and the
    /// booked credits).  It is never held across a CUDA call, a file write or a
    /// condition-variable wait that another thread has to unblock.
    mutable std::mutex _mutex;
    /// Worker: "there is a queued stage" / "stop".
    std::condition_variable _work_cv;
    /// Submitter *and* waiter side: a credit was returned, a stage retired, or
    /// the outstanding-request count dropped.
    std::condition_variable _retire_cv;
    std::thread _worker;
    bool _stopping{false};
    luisa::vector<PendingStage> _pending;
    size_t _pending_head{0u};
    /// Leases handed out but not enqueued yet.  The encoder is single-threaded, so
    /// this is `0` between two `acquire()` calls; a leftover value would be a
    /// caller bug that could only surface as a wait for a credit that never
    /// returns, which is why `acquire()` asserts on it.
    uint32_t _leased_not_enqueued{0u};
    /// Bytes of the currently leased slots (peak watermark of the readback ring).
    uint64_t _leased_bytes{0u};
    bool _valid{false};
    CUevent _retire_event{nullptr};
    /// Submitted / retired stage sequence.  Both are atomics because
    /// `has_pending()` (`has_host_stages()`) is a const query that may run on any
    /// thread, including under another lock.
    std::atomic<uint64_t> _submitted_sequence{0u};
    std::atomic<uint64_t> _retired_sequence{0u};
    /// Free ring credits, i.e. `slots` minus the currently leased ones.
    /// `query_queue_status()` reads this from any thread, so the count is an
    /// atomic instead of a scan of `_slots` (which the worker mutates).
    std::atomic<uint32_t> _free_credits{0u};
    /// Diagnostic schedule sampled once at creation (see
    /// `LUISA_CUDA_DSTORAGE_SCHEDULE`).
    DStorageStreamSchedule _schedule{DStorageStreamSchedule::Pipelined};
    /// Diagnostic delay hook sampled once at creation.
    CUDADStorageDownloadDelay _delay;
    CUDADStorageDownloadCounters _counters;

private:
    /// Worker body: pop the oldest queued stage, wait its slot event, run its
    /// host side, return the slot credit and publish the retirement.  It binds the
    /// device context for its whole lifetime and never takes the stream's dispatch
    /// lock, so a submitter waiting for it can never deadlock.
    void worker_loop() noexcept;
    /// Execute one dequeued stage (worker only).
    void run_entry(PendingStage &entry) noexcept;
    /// Take the oldest free slot, or return `max()` when none is free.  Requires
    /// `_mutex` to be held.
    [[nodiscard]] size_t find_free_slot_locked() noexcept;
    /// Block until the worker retired stage `sequence` (used by the serial
    /// diagnostic schedule).  Never runs a stage inline.
    void wait_retired(uint64_t sequence) noexcept;
    /// Bump a peak counter without a lock.
    static void update_peak(std::atomic<uint64_t> &peak, uint64_t value) noexcept;

public:
    CUDADStorageDownloadEngine(CUDADStorageStream *stream,
                               const DStorageStreamOption &option,
                               uint32_t io_threads = 0u) noexcept;
    ~CUDADStorageDownloadEngine() noexcept;
    CUDADStorageDownloadEngine(const CUDADStorageDownloadEngine &) = delete;
    CUDADStorageDownloadEngine &operator=(const CUDADStorageDownloadEngine &) = delete;

    [[nodiscard]] bool valid() const noexcept { return _valid; }
    [[nodiscard]] size_t budget_bytes() const noexcept { return _budget; }
    [[nodiscard]] size_t chunk_size() const noexcept { return _chunk; }
    [[nodiscard]] uint32_t slot_count() const noexcept { return _slot_count; }
    [[nodiscard]] uint32_t queue_capacity() const noexcept { return _queue_capacity; }
    [[nodiscard]] uint32_t io_threads() const noexcept { return _io_threads; }
    [[nodiscard]] DStorageStreamSchedule schedule() const noexcept { return _schedule; }
    /// Per-field validity of `snapshot()`: one `DStorageCounterField` bit per
    /// counter this engine actually maintains.  `counters_reported` alone cannot
    /// separate a measured zero (a fresh stream, an idle hook) from an
    /// unimplemented counter, so a gate has to test the bit of every field it reads.
    /// Every field written through the encode side, the worker or one of the
    /// `note_*()` helpers is listed; fields that are hard-zeroed (`coalesced_copies`,
    /// `command_buffers`, `callbacks`, `registration_operations`,
    /// `direct_io_failures`, `repitch_bytes`, `bytes_read`, `short_writes`,
    /// `texture_staging_allocations`, `sparse_tile_copies`, `commit_stalls`,
    /// `peak_device_staging_bytes`, `lock_*`, `poll_operations`, `spin_operations`)
    /// are deliberately **not** claimed.
    ///
    /// `DelayInjections`/`InjectedDelayMicroseconds` are claimed: a delay gate reads
    /// both and a zero means "the armed hook never fired", which is a measurement,
    /// not a missing counter.
    [[nodiscard]] static constexpr uint64_t counter_validity_mask() noexcept {
        using Field = DStorageCounterField;
        return dstorage_counter_bit(Field::Commands) |
               dstorage_counter_bit(Field::Descriptors) |
               dstorage_counter_bit(Field::CopySubmissions) |
               dstorage_counter_bit(Field::IoSubmissions) |
               dstorage_counter_bit(Field::IoWrites) |
               dstorage_counter_bit(Field::Fences) |
               dstorage_counter_bit(Field::Events) |
               dstorage_counter_bit(Field::SlotAcquires) |
               dstorage_counter_bit(Field::SlotWaits) |
               dstorage_counter_bit(Field::SlotWaitMicroseconds) |
               dstorage_counter_bit(Field::SlotReuses) |
               dstorage_counter_bit(Field::GpuReadyRequests) |
               dstorage_counter_bit(Field::GpuReadyBytes) |
               dstorage_counter_bit(Field::HostRetiredRequests) |
               dstorage_counter_bit(Field::HostRetiredBytes) |
               dstorage_counter_bit(Field::AllocationOperations) |
               dstorage_counter_bit(Field::StagedFallbacks) |
               dstorage_counter_bit(Field::D2hCopies) |
               dstorage_counter_bit(Field::D2hBytes) |
               dstorage_counter_bit(Field::HostMemcpyBytes) |
               dstorage_counter_bit(Field::ZeroFillBytes) |
               dstorage_counter_bit(Field::BytesWritten) |
               dstorage_counter_bit(Field::MetadataOperations) |
               dstorage_counter_bit(Field::PreallocationOperations) |
               dstorage_counter_bit(Field::AppendReservations) |
               dstorage_counter_bit(Field::FlushOperations) |
               dstorage_counter_bit(Field::FlushMicroseconds) |
               dstorage_counter_bit(Field::DelayInjections) |
               dstorage_counter_bit(Field::InjectedDelayMicroseconds) |
               dstorage_counter_bit(Field::PeakReadbackBytes) |
               dstorage_counter_bit(Field::PeakPinnedBytes) |
               dstorage_counter_bit(Field::PeakOperationDepth) |
               dstorage_counter_bit(Field::PeakWorkerQueueDepth) |
               dstorage_counter_bit(Field::BlockOperations);
    }
    /// Mutable view for the encode side and the host stages (they own their
    /// counters), and a read-only view for reporting.
    [[nodiscard]] CUDADStorageDownloadCounters &counters() noexcept { return _counters; }
    [[nodiscard]] const CUDADStorageDownloadCounters &counters() const noexcept { return _counters; }
    /// True while a stage is queued *or* running on the worker.  Lock-free, so
    /// `has_host_stages()` can call it from any thread.
    [[nodiscard]] bool has_pending() const noexcept {
        return _retired_sequence.load(std::memory_order_acquire) !=
               _submitted_sequence.load(std::memory_order_acquire);
    }
    /// Free output credits (a slot is a credit).  Race-free for a concurrent
    /// `query_queue_status()`.
    [[nodiscard]] uint32_t free_slots() const noexcept {
        return _free_credits.load(std::memory_order_relaxed);
    }

    /// Acquire a free slot of `bytes` (<= `chunk_size()`) worth of capacity.
    /// When the ring is exhausted this *waits for the worker to return a credit*;
    /// it never runs a host stage itself, never allocates without limit and never
    /// synchronizes the whole stream.  A request larger than one slot is a caller
    /// bug (the encoder splits the transfer), so it is asserted instead of being
    /// truncated into a buffer overrun.
    [[nodiscard]] Lease acquire(size_t bytes) noexcept;
    /// Queue `stage` for `lease` after recording the slot's CUDA event.  In the
    /// serial diagnostic schedule this waits until the worker retired this very
    /// stage; it never runs the stage inline.
    void enqueue(const Lease &lease, luisa::unique_ptr<CUDADStorageDownloadStage> stage,
                 size_t copy_bytes, uint32_t retire_requests, uint64_t retire_bytes) noexcept;
    /// Return a lease that will never be queued (the encoder failed between
    /// `acquire()` and `enqueue()`), so a failed encode cannot leak a ring credit or
    /// trip the `_leased_not_enqueued` contract assertion of the next submission.
    /// Defensive and idempotent: a lease that was already queued (nothing is leased)
    /// or never acquired is ignored.  Any GPU copy the failed encode already
    /// recorded on the stream stays ordered before every later copy on that stream,
    /// so a re-leased slot is still written in order and its own event still proves
    /// its bytes - only the abandoned chunk's bytes are lost, which is exactly what
    /// the failed request reports.
    void abandon(const Lease &lease) noexcept;
    /// Queue a stage that needs no slot (its bytes already went straight into caller
    /// visible pinned memory); only its CUDA event has to retire.  `copy_bytes` is
    /// the real D2H byte count and `copy_count` the number of GPU copies that
    /// produced it, so the entries cannot look like a native zero-copy route (that
    /// is proven by `native_download_stream_registered`, never by a zero here).
    void enqueue_without_slot(luisa::unique_ptr<CUDADStorageDownloadStage> stage,
                              CUevent event, size_t copy_bytes, uint32_t copy_count,
                              uint32_t retire_requests, uint64_t retire_bytes) noexcept;
    /// Wait until the worker retired every stage enqueued before this call.  This
    /// is the drain of `synchronize()`, an event signal and teardown: the bytes,
    /// the file writes, the growth commits and the receipts are complete when it
    /// returns.  It never executes a stage on the calling thread.
    void wait_all() noexcept;
    /// Apply `download_queue_capacity` backpressure: wait (on the worker's
    /// retirement notifications) until at most `capacity - 1` requests are still
    /// outstanding.  Bounded and non-blocking for everything that is unrelated.
    void await_admission(uint32_t capacity) noexcept;
    /// Event used to retire a request whose bytes went straight into pinned
    /// caller memory (no slot, no host stage): it is re-recorded in stream order,
    /// so waiting on it can only be conservative.
    [[nodiscard]] CUevent retire_event() const noexcept { return _retire_event; }

    /// Sleep `_delay.microseconds` when `stage` is armed, and count it.  Called by
    /// the host stages, i.e. only ever on the download worker.
    void inject_delay(uint32_t stage) noexcept;
    /// One GPU copy was submitted for this stream (D2H / 3D D2H).
    void note_copy_submission() noexcept {
        _counters.copy_submissions.fetch_add(1u, std::memory_order_relaxed);
    }
    /// `bytes` of zero fill / zero padding were produced for this stream.
    void note_zero_fill(size_t bytes) noexcept {
        _counters.zero_fill_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    /// Observe the current outstanding-request count (`peak_operation_depth`).
    void note_operation_depth(uint64_t depth) noexcept {
        update_peak(_counters.peak_operation_depth, depth);
    }
};

/// The stream a `CUDADStorageState` hands out: a normal `CUDAStream` (an
/// `nvCOMP`-capable `CUDACompressionStream` when nvCOMP is enabled) plus the
/// per-stream asynchronous-error and backlog state Phase 3 needs.
///
/// `CUDADevice::destroy_stream` deletes it through the virtual `~CUDAStream`, so
/// no extra bookkeeping is required in the device.
class CUDADStorageStream final : public CUDACompressionStream {

public:
    /// One active cancellation filter (`cancel_requests()`).
    struct CancelRule {
        uint64_t mask{0u};
        uint64_t value{0u};
    };

private:
    /// Guards `_error_callback` / `_last_record` / `_cancel_rules`.
    mutable std::mutex _error_mtx;
    /// The installed handler is held through a `shared_ptr` so `report_error()` can
    /// *snapshot* it under `_error_mtx`, release the lock and only then invoke it.
    /// `DStorageErrorCallback` is move-only, so a plain copy could not be taken;
    /// without the indirection a handler that calls back into `poll_last_error()` /
    /// `set_error_callback()` / `cancel_requests()` would self-deadlock on the
    /// non-recursive mutex - and a staged download reports from its worker thread,
    /// so that deadlock would stop every later retirement of the stream.
    luisa::shared_ptr<luisa::compute::DStorageErrorCallback> _error_callback;
    /// Atomic so the encode path can ask "may this failure be reported instead of
    /// aborting?" without taking `_error_mtx`.
    std::atomic_bool _has_error_handler{false};
    luisa::compute::DStorageErrorRecord _last_record;
    /// Requests whose cancellation tag matched an active filter; kept until the
    /// next `cancel_requests()` so a caller can observe what was dropped.
    std::atomic_uint32_t _cancelled_requests{0u};
    luisa::vector<CancelRule> _cancel_rules;
    /// Backlog (`query_queue_status`): added on encode, subtracted by the recycler
    /// that the stream event of the same submission runs.
    std::atomic_uint32_t _pending_requests{0u};
    std::atomic_uint64_t _pending_bytes{0u};
    /// ---- direction and download engine -----------------------------------
    /// A stream is created as exactly one direction; a command of the other
    /// direction is rejected at dispatch before any work.
    DStorageStreamType _type{DStorageStreamType::Upload};
    /// The bounded readback/output ring of a `Download` stream *and* the single
    /// worker that drains it; null on an `Upload` stream (whose file requests use
    /// either their mapping or, for a positional/streaming file and a forced
    /// `HostStaged` stream, the bounded positional-read ring below).
    luisa::unique_ptr<CUDADStorageDownloadEngine> _download_engine;
    /// Selected download file I/O mode (`Auto`/`HostStaged` are the modes this
    /// build can honour; `Native` is rejected at creation).
    DStorageFileIOMode _download_file_io_mode{DStorageFileIOMode::Auto};
    /// Selected upload file I/O mode.  `Auto` (the default) keeps the historical
    /// mmap/registration route for a mapped file; `HostStaged` forces every
    /// uncompressed file request through the bounded positional-read ring.
    DStorageUploadFileIOMode _upload_file_io_mode{DStorageUploadFileIOMode::Auto};
    /// The bounded positional-reader / pinned-H2D ring of an `Upload` stream; null
    /// on a `Download` stream (whose readback ring is `_download_engine`).
    ///
    /// It exists on every `Upload` stream, but it is *lazy*: it only holds geometry
    /// until `ensure_ring()` succeeds, which happens on the first positional
    /// (streaming) read - or at creation for a stream that forces
    /// `DStorageUploadFileIOMode::HostStaged`.  An `Auto` stream that only
    /// ever reads mapped files therefore pins no staging memory and starts no
    /// reader thread.
    luisa::unique_ptr<CUDADStorageUploadEngine> _upload_engine;
    /// `DStorageStreamOption::page_aligned_io` of this stream.  It is a caller
    /// promise ("every native file/device offset and byte count is 4 KiB
    /// aligned"), so the download encoder verifies it instead of silently
    /// accepting an unaligned transfer.
    bool _page_aligned_io{false};

public:
    explicit CUDADStorageStream(CUDADevice *device,
                                DStorageStreamType type = DStorageStreamType::Upload) noexcept
        : CUDACompressionStream{device}, _type{type} {}
    /// Construct a stream of `option.type` plus its direction-specific engine: the
    /// bounded readback/output ring for a `Download` stream (allocated eagerly), the
    /// geometry of the bounded positional-reader/H2D ring for an `Upload` stream
    /// (allocated on first use, see `_upload_engine`).  `io_threads` is the
    /// configured worker budget (`DStorageConfig::io_threads`, 0 = backend
    /// default) and never silently overrides the per-stream geometry.
    ///
    /// Construction itself never allocates pinned memory for an upload stream, so
    /// the default `Auto` route keeps its cost; `create_stream_handle()` is what
    /// creates the ring eagerly (and can reject the stream) for a forced
    /// `HostStaged` stream.
    CUDADStorageStream(CUDADevice *device, const DStorageStreamOption &option,
                       uint32_t io_threads = 0u) noexcept;
    ~CUDADStorageStream() noexcept override;
    [[nodiscard]] bool is_dstorage_stream() const noexcept override { return true; }
    [[nodiscard]] auto type() const noexcept { return _type; }
    [[nodiscard]] bool is_download() const noexcept {
        return _type == DStorageStreamType::Download;
    }
    [[nodiscard]] CUDADStorageDownloadEngine *download_engine() noexcept {
        return _download_engine.get();
    }
    /// The upload engine of this stream (its ring may still be uncreated; ask
    /// `upload_engine()->has_ring()`).  Null only on a `Download` stream.
    [[nodiscard]] CUDADStorageUploadEngine *upload_engine() noexcept {
        return _upload_engine.get();
    }
    [[nodiscard]] auto download_file_io_mode() const noexcept { return _download_file_io_mode; }
    [[nodiscard]] auto upload_file_io_mode() const noexcept { return _upload_file_io_mode; }
    /// True when the caller forced positional host reads for every file request of
    /// this upload stream (`DStorageUploadFileIOMode::HostStaged`), i.e. no request
    /// may take the mapped/registration route behind its back.  Such a stream
    /// creates its ring at stream creation; every other upload stream creates it on
    /// the first positional read.
    [[nodiscard]] bool upload_host_staged() const noexcept {
        return _upload_file_io_mode == DStorageUploadFileIOMode::HostStaged;
    }
    /// Whether the caller promised 4 KiB alignment for this stream.
    [[nodiscard]] bool page_aligned_io() const noexcept { return _page_aligned_io; }
    /// Host stages of this stream that must finish before a stream-ordered event
    /// may be signalled (or before `synchronize()` returns / the stream dies).
    /// It waits for the download worker to retire everything already enqueued; it
    /// never runs a stage on the calling thread.
    void drain_download_stages() noexcept;
    /// Apply `download_queue_capacity` backpressure: while the outstanding
    /// download count reached the configured capacity, wait for the download
    /// worker to retire older operations instead of letting the backlog grow
    /// without limit.  It never synchronizes the whole stream, never runs a host
    /// stage on the submitting thread and never reorders what was submitted.
    void await_download_capacity() noexcept;
    /// Requests submitted but not yet retired by the download worker (the value
    /// `DStorageQueueStatus::pending_requests` reports).
    [[nodiscard]] uint32_t pending_requests() const noexcept {
        return _pending_requests.load(std::memory_order_relaxed);
    }
    /// Alias kept for the generic `CUDAStream` hook.
    void drain_host_stages() noexcept override { drain_download_stages(); }
    /// Conservative retirement guard for the ordinary host-download tracker.
    /// A completed CUDA stream does not imply that deferred raw/file stages ran.
    [[nodiscard]] bool has_host_stages() const noexcept override {
        return _download_engine != nullptr && _download_engine->has_pending();
    }

    [[nodiscard]] bool has_error_handler() const noexcept {
        return _has_error_handler.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool cancelled(uint64_t tag) const noexcept;
    /// Store one error and hand it to the installed callback (if any).  The handler
    /// is invoked *outside* `_error_mtx` (see `_error_callback`), so it may call
    /// `poll_last_error()`/`set_error_callback()`/`cancel_requests()` without a
    /// self-deadlock.  It is still forbidden to synchronize the same stream from the
    /// callback (public contract), and it may run on the download worker thread.
    void report_error(luisa::compute::DStorageErrorCode code, int64_t native_code,
                      uint64_t tag, luisa::string message) noexcept;
    void set_error_callback(luisa::compute::DStorageErrorCallback callback) noexcept {
        std::lock_guard lck{_error_mtx};
        if (callback) {
            _error_callback = luisa::make_shared<luisa::compute::DStorageErrorCallback>(
                std::move(callback));
        } else {
            _error_callback.reset();
        }
        // Publish the flag last: a reporter that observes it always finds the
        // callback it describes.
        _has_error_handler.store(static_cast<bool>(_error_callback), std::memory_order_release);
    }
    [[nodiscard]] luisa::compute::DStorageErrorRecord poll_last_error() noexcept {
        std::lock_guard lck{_error_mtx};
        auto record = std::move(_last_record);
        _last_record = luisa::compute::DStorageErrorRecord{};
        return record;
    }
    void cancel_requests(uint64_t mask, uint64_t value) noexcept {
        std::lock_guard lck{_error_mtx};
        _cancel_rules.emplace_back(CancelRule{mask, value});
        _cancelled_requests.store(0u, std::memory_order_relaxed);
    }
    /// Encode-side bookkeeping.
    void account_submitted(uint64_t bytes) noexcept {
        auto requests = _pending_requests.fetch_add(1u, std::memory_order_relaxed) + 1u;
        _pending_bytes.fetch_add(bytes, std::memory_order_relaxed);
        // Backlog watermark of the staged download pipeline (diagnostics only).
        if (_download_engine != nullptr) { _download_engine->note_operation_depth(requests); }
    }
    /// Completion-side bookkeeping (run by the recycler of the submission).
    void account_completed(uint32_t requests, uint64_t bytes) noexcept {
        if (requests != 0u) { _pending_requests.fetch_sub(requests, std::memory_order_relaxed); }
        if (bytes != 0u) { _pending_bytes.fetch_sub(bytes, std::memory_order_relaxed); }
    }
    void note_cancelled() noexcept {
        _cancelled_requests.fetch_add(1u, std::memory_order_relaxed);
    }
    [[nodiscard]] luisa::compute::DStorageQueueStatus query_status() const noexcept {
        luisa::compute::DStorageQueueStatus status{};
        status.pending_requests = _pending_requests.load(std::memory_order_relaxed);
        status.pending_bytes = _pending_bytes.load(std::memory_order_relaxed);
        if (_download_engine != nullptr) {
            // A staged download reports its free readback/output credits: that is
            // the backpressure a caller can actually observe (plan 01 §1).
            status.available_slots = _download_engine->free_slots();
            return status;
        }
        // No native queue on the upload direction: nothing ever rejects a request.
        status.available_slots = 0xffffffffu;
        return status;
    }
};

/// One direct-storage file object.
///
/// Phase 03 kept the historical `CUDAMappedFile` name (every upload path and the
/// legacy mmap/registration behaviour below is unchanged) but widened the object
/// into the shared *file control block* the download plan asks for:
///
/// * a read-only handle keeps exactly the legacy state (OS handle, mapping,
///   `cuMemHostRegister` device address, streaming fallback, intrusive
///   refcount);
/// * a writable handle (`WriteOnly`/`ReadWrite`) is opened positionally: nothing
///   is mapped and nothing is registered, so a `ReadWrite` file never carries a
///   stale whole-file read view.  It serves uploads through the existing
///   positional `read()` path and downloads through `write()`;
/// * the growth coordinator (reservation sequence -> contiguous committed
///   watermark) lives here, i.e. in the backend object every wrapper copy of one
///   handle shares.
class CUDAMappedFile {

private:
    void *_file_handle;
    void *_file_mapping;
    void *_mapped_pointer;
    /// Concurrent positional reader wrapping `_file_handle` for read-only,
    /// non-overlapped streaming handles. Destroyed before `_file_handle`.
    luisa::platform::ConcurrentFileReader *_concurrent_reader{nullptr};
    CUdeviceptr _device_address;
    /// Physical size/capacity snapshot. Growth on independent download streams
    /// may prepare capacity concurrently with positional reads/writes.
    std::atomic<size_t> _size_bytes;
    /// Access this handle was granted (authoritative, see `FileCreationInfo`).
    DStorageFileAccess _access{DStorageFileAccess::ReadOnly};
    /// Physical growth granularity of this handle (0 = backend default).
    size_t _growth_quantum_bytes{0u};
    /// ---- growth coordinator (download direction) ---------------------------
    /// Guards the four fields below.  Every growing/append request of this
    /// handle records its sequence and frontier at submission and completes it
    /// when its data, zero-fill gap and metadata are done; the *commit* value is
    /// only ever the contiguous prefix, so a later sequence that finishes early
    /// cannot expose EOF past an unfinished predecessor.
    mutable std::mutex _growth_mutex;
    uint64_t _next_growth_sequence{0u};
    uint64_t _next_commit_sequence{0u};
    struct GrowthEntry {
        uint64_t sequence{0u};
        size_t frontier{0u};
        bool done{false};
        /// Frontend growth state and append receipt of the operation, so the
        /// coordinator publishes the watermark/`Complete` in reservation order
        /// instead of letting a later operation overtake an unfinished one.
        luisa::shared_ptr<DStorageFileControl> control;
        luisa::shared_ptr<DStorageAppendReceipt> receipt;
    };
    luisa::vector<GrowthEntry> _pending_growth;
    /// Logical/physical capacity already prepared by the metadata step.
    size_t _prepared_physical_size{0u};
    /// Highest contiguous frontier the coordinator already published, so the
    /// value handed to `DStorageFileControl::commit()` is exactly the new
    /// watermark.
    size_t _committed_frontier{0u};
    /// Highest reservation frontier ever recorded, retained even after a failure
    /// clears the pending sequence list so route diagnostics cannot shrink it.
    size_t _reserved_frontier{0u};
    /// True once a growing/append write of this handle failed (`GrowthFailed`
    /// poisons further growth).
    bool _growth_failed{false};
    /// True when the file was opened in *streaming* mode: nothing is mapped and
    /// nothing is registered with CUDA, every request is served by a positional
    /// read into pinned scratch plus a `cuMemcpyHtoDAsync`.  A whole-file
    /// `cuMemHostRegister` of a multi-gigabyte mapping is what used to exhaust
    /// the driver's host-registration budget, so the streaming mode kicks in
    /// above `kMaxFullPinBytes` (or as soon as `cuMemHostRegister` fails).
    bool _streaming{false};
    /// `kMaxFullPinBytes`: files larger than this are streamed unless the caller
    /// explicitly allowed a whole-file mapping.
    static constexpr size_t kMaxFullPinBytes = 256ull * 1024ull * 1024ull;
    /// Intrusive reference count.  The frontend `DStorageFile` owns one reference
    /// (given up by `CUDADStorageState::close_file_handle`), and every submission
    /// that reads the mapping retains one more until the stream event that retires
    /// its copies has fired (see `CUDADStorageSourceRecycler`).  The mapping and
    /// the `cuMemHostRegister` registration are released with the last reference,
    /// so closing a file is non-blocking *and* never races an in-flight copy.
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    CUDAMappedFile(CUdevice device, luisa::string_view path) noexcept;
    CUDAMappedFile(CUdevice device, luisa::string_view path,
                   const DStorageFileOpenOption &option) noexcept;
    /// Create (or truncate) `path` to exactly `initial_size_bytes` and open it
    /// writable.  Nothing is mapped: a created output is never pinned as a whole
    /// file, so the first download writes into a positional handle.
    CUDAMappedFile(CUdevice device, luisa::string_view path,
                   size_t initial_size_bytes,
                   const DStorageFileCreateOption &option) noexcept;
    ~CUDAMappedFile() noexcept;
    CUDAMappedFile(CUDAMappedFile &&) noexcept = delete;
    CUDAMappedFile(const CUDAMappedFile &) noexcept = delete;
    CUDAMappedFile &operator=(CUDAMappedFile &&) noexcept = delete;
    CUDAMappedFile &operator=(const CUDAMappedFile &) noexcept = delete;
    [[nodiscard]] auto mapped_pointer() const noexcept { return _mapped_pointer; }
    [[nodiscard]] auto device_address() const noexcept { return _device_address; }
    [[nodiscard]] auto size_bytes() const noexcept {
        return _size_bytes.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool is_valid() const noexcept { return _file_handle != nullptr; }
    [[nodiscard]] auto access() const noexcept { return _access; }
    [[nodiscard]] bool writable() const noexcept { return dstorage_file_access_writable(_access); }
    [[nodiscard]] bool readable() const noexcept { return dstorage_file_access_readable(_access); }
    /// True when the file is served by positional reads into scratch memory
    /// instead of a registered mapping (see `_streaming`).
    [[nodiscard]] bool is_streaming() const noexcept { return _streaming; }
    /// True when this handle owns a file mapping (i.e. a legacy read-only view).
    [[nodiscard]] bool has_mapping() const noexcept { return _mapped_pointer != nullptr; }
    /// Actual OS-level result of one positional write (or zero fill), so the stream's
    /// counters can describe the syscalls that really happened instead of one
    /// "request": a `WriteFile`/`pwrite` helper loops until the range is complete,
    /// so one call can issue several syscalls and can fail in the middle.
    struct IOStats {
        /// Syscalls issued (`WriteFile`/`pwrite` calls, one per slice).
        uint64_t calls{0u};
        /// Syscalls that reported success.
        uint64_t completed{0u};
        /// Bytes those successful calls moved.
        uint64_t bytes{0u};
    };
    /// Capacity result of `prepare_capacity()`.
    struct CapacityStats {
        /// True when the OS size metadata call (`SetEndOfFile`/`ftruncate`) was
        /// really issued; false for a no-op preparation (the file was already large
        /// enough), which is why `metadata_operations` scales with growth quanta and
        /// not with the appended request count.
        bool resized{false};
        /// True when that call succeeded and the file really became larger.
        bool grew{false};
    };
    /// Positional read of `size` bytes at `offset` into `dst`.  Returns false
    /// without touching `dst` when the range is out of bounds or the read fails.
    [[nodiscard]] bool read(uint64_t offset, size_t size, void *dst) noexcept;
    /// Positional write of `size` bytes at `offset`.  Never extends the file: the
    /// caller prepares capacity first (`set_size`), so a short write is an error.
    /// `stats` (optional) receives the actual syscall/byte accounting.
    [[nodiscard]] bool write(uint64_t offset, size_t size, const void *src,
                             IOStats *stats = nullptr) noexcept;
    /// Write `size` zero bytes at `offset` (the growth gap of a reservation).  The
    /// gap is written from one shared 64 KiB zero page, so this issues
    /// `ceil(size / 64 KiB)` OS writes; `stats` reports exactly that.
    [[nodiscard]] bool zero_range(uint64_t offset, size_t size,
                                  IOStats *stats = nullptr) noexcept;
    /// Ensure the OS file can hold `size_bytes` (grow only, never shrinks).
    [[nodiscard]] bool set_size(size_t size_bytes) noexcept;
    /// Ask the OS to flush this file's data *and* its size metadata.
    [[nodiscard]] bool flush() noexcept;
    /// Ensure physical/logical capacity for `frontier_bytes` (grow only).  This build
    /// prepares *exactly* the requested frontier and never rounds it up to
    /// `growth_quantum_bytes`: `SetEndOfFile`/`ftruncate` extend the on-disk EOF
    /// immediately, so bytes past the frontier would become readable before they were
    /// committed.  The quantum is therefore only a hint the handle records (see
    /// `DStorageFileOpenOption`/`DStorageFileCreateOption::growth_quantum_bytes`),
    /// never a size this call prepares.
    /// `stats` (optional) reports whether a metadata syscall was issued and whether
    /// it really grew the file.
    [[nodiscard]] bool prepare_capacity(size_t frontier_bytes,
                                        CapacityStats *stats = nullptr) noexcept;
    /// Record one growing/append request; returns its growth sequence, or
    /// `invalid_growth_sequence` when this handle is already poisoned for growth
    /// (a previous growing write failed).  The caller must then fail its own
    /// receipt/control instead of queueing stages, so a poisoned coordinator can
    /// never leave a receipt `Reserved` forever or leak a `GrowthEntry`.
    ///
    /// The reservation's frontend control block and (for an append) its receipt are
    /// retained with the entry, because only the *contiguous* prefix may publish
    /// them.
    static constexpr uint64_t invalid_growth_sequence = ~uint64_t{0u};
    [[nodiscard]] uint64_t begin_growth(
        size_t frontier_bytes,
        luisa::shared_ptr<DStorageFileControl> control = nullptr,
        luisa::shared_ptr<DStorageAppendReceipt> receipt = nullptr) noexcept;
    /// Mark growth sequence `sequence` complete.  Every sequence that now forms a
    /// contiguous completed prefix publishes its frontier through
    /// `DStorageFileControl::commit()` and completes its append receipt, in
    /// reservation order.  A later sequence that finished early therefore never
    /// exposes EOF, or `Complete`, past an unfinished predecessor.  An unknown or
    /// already-failed sequence is reported instead of being dropped silently.
    void complete_growth(uint64_t sequence) noexcept;
    /// Poison further growth of this handle (a failed growing write) and fail
    /// every reservation still waiting for its commit.
    void report_growth_failure() noexcept;
    /// Diagnostic snapshot of the growth coordinator: the committed watermark,
    /// the reserved (frontier) size and the poison flag.  Reported by
    /// `query_file_info_handle()` so a caller sees the actual growth watermarks.
    void growth_snapshot(size_t &committed_size_bytes, size_t &reserved_size_bytes,
                         bool &failed) noexcept;
    /// Whether a growing operation has already poisoned this handle.
    [[nodiscard]] bool growth_failed() const noexcept;
    /// Take one more reference (a submitted copy now reads the mapping).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Give one reference back; the last one unmaps the file, unregisters it and
    /// closes its OS handle (the caller must hold the CUDA context).
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            luisa::delete_with_allocator(const_cast<CUDAMappedFile *>(this));
        }
    }
    [[nodiscard]] auto references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }
};

class CUDAPinnedMemory {

private:
    void *_host_pointer;
    CUdeviceptr _device_address;
    size_t _size_bytes;
    /// True when the range was allocated by this object
    /// (`allocate_host_memory()`), i.e. destruction has to `cuMemFreeHost` it
    /// instead of `cuMemHostUnregister`ing a caller-owned pointer.
    bool _owned{false};
    /// Role of the range: only `Download`/`Bidirectional` memory is a legal write
    /// destination, so the backend repeats that check at dispatch.
    DStorageHostMemoryUsage _usage{DStorageHostMemoryUsage::Upload};
    /// Intrusive reference count, same contract as `CUDAMappedFile`: the frontend
    /// handle owns one reference, every in-flight copy one more.  Unpinning (or
    /// freeing a backend allocation) therefore never has to wait for the GPU.
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    /// Register a caller-owned host range (`pin_host_memory`).
    CUDAPinnedMemory(CUdevice device, void *p, size_t size,
                     DStorageHostMemoryUsage usage = DStorageHostMemoryUsage::Upload) noexcept;
    /// Allocate a backend-owned range (`allocate_host_memory`).
    CUDAPinnedMemory(CUdevice device, size_t size,
                     const DStorageHostMemoryOption &option) noexcept;
    ~CUDAPinnedMemory() noexcept;
    CUDAPinnedMemory(CUDAPinnedMemory &&) noexcept = delete;
    CUDAPinnedMemory(const CUDAPinnedMemory &) noexcept = delete;
    CUDAPinnedMemory &operator=(CUDAPinnedMemory &&) noexcept = delete;
    CUDAPinnedMemory &operator=(const CUDAPinnedMemory &) noexcept = delete;
    [[nodiscard]] auto host_pointer() const noexcept { return _host_pointer; }
    [[nodiscard]] auto device_address() const noexcept { return _device_address; }
    [[nodiscard]] auto size_bytes() const noexcept { return _size_bytes; }
    [[nodiscard]] auto usage() const noexcept { return _usage; }
    /// Whether the driver pinned this range and gave it a device address.  A
    /// caller-owned range whose `cuMemHostRegister` was refused is *pageable*, so
    /// a download into it must go through the bounded ring plus a deferred host
    /// copy instead of a direct "async" D2H (which the driver would silently
    /// serialize).
    [[nodiscard]] bool registered() const noexcept { return _device_address != 0u; }
    /// Whether the range may be a download destination.
    [[nodiscard]] bool writable() const noexcept {
        return dstorage_host_memory_is_cpu_readable(_usage);
    }
    /// Take one more reference (a submitted copy now reads this range).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Give one reference back; the last one unregisters (or frees) the range.
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            luisa::delete_with_allocator(const_cast<CUDAPinnedMemory *>(this));
        }
    }
    [[nodiscard]] auto references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }
};

/// `DStorageCompression::None`: a plain copy.  Always available, so
/// `create_compressor(None)` never returns null.
class CUDACopyDStorageCompressor final : public DStorageCompressor {
public:
    [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept {
        return input_size_bytes;
    }
    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept {
        if (dst == nullptr || (src == nullptr && src_bytes != 0u) ||
            src_bytes > dst_capacity) {
            return 0u;
        }
        if (src_bytes != 0u) { std::memmove(dst, src, src_bytes); }
        return src_bytes;
    }
};

class CUDADStorageState final {

private:
    CUDADevice *_device;
    /// Values latched by `configure()` (see `DStorageConfig`).  The CUDA path has
    /// no process-global native configuration, so a re-configuration simply
    /// updates them and only affects what is created afterwards.
    bool _configured{false};
    size_t _staging_buffer_size{DStorageStreamOption::default_staging_buffer_size};
    uint32_t _io_threads{0u};
    bool _disable_gpu_decompression{false};
    /// Latched copy of `DStorageConfig::native_io`.  This build has no native
    /// (cuFile) engine, so the values are recorded for diagnostics only and
    /// `cufile::apply_config()` reports that they could not be applied.
    DStorageNativeIOConfig _native_io;

public:
    using Compression = DStorageCompression;
    using CompressionQuality = DStorageCompressionQuality;
    using FileCreationInfo = DStorageFileCreationInfo;
    using PinnedMemoryInfo = DStoragePinnedMemoryInfo;
    using HostMemoryInfo = DStorageHostMemoryInfo;

    explicit CUDADStorageState(CUDADevice *device) noexcept
        : _device{device} {}

public:
    void compress(const void *data,
                  size_t size_bytes,
                  Compression algorithm,
                  CompressionQuality quality,
                  vector<std::byte> &result) noexcept;
    [[nodiscard]] bool supports_compression(Compression algorithm) const noexcept {
        if (algorithm == Compression::None) { return true; }
#ifdef LUISA_COMPUTE_ENABLE_NVCOMP
        switch (algorithm) {
            case Compression::GDeflate:
            case Compression::Cascaded:
            case Compression::LZ4:
            case Compression::Snappy:
            case Compression::Bitcomp:
            case Compression::ANS: return true;
            default: break;
        }
#endif
        return false;
    }

public:
    [[nodiscard]] DeviceInterface *device() const noexcept { return _device; }
    [[nodiscard]] bool configure(const DStorageConfig &config) noexcept;
    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept;
    [[nodiscard]] ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path) noexcept;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path,
                                                    const DStorageFileOpenOption &option) noexcept;
    [[nodiscard]] FileCreationInfo create_file_handle(
        luisa::string_view path, size_t initial_size_bytes,
        const DStorageFileCreateOption &option) noexcept;
    void close_file_handle(uint64_t handle) noexcept;
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept;
    /// Usage-aware pin: a mutable (`Bidirectional`) range is a legal download
    /// destination, a `Upload` one is not.
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(
        void *ptr, size_t size_bytes,
        DStorageHostMemoryUsage usage) noexcept;
    void unpin_host_memory(uint64_t handle) noexcept;
    [[nodiscard]] HostMemoryInfo allocate_host_memory_handle(size_t size_bytes,
                                                             const DStorageHostMemoryOption &option) noexcept;
    void free_host_memory_handle(uint64_t handle) noexcept;
    // ---- Phase 3: error reporting & flow control -----------------------
    // The handle of a DStorage stream is its `CUDADStorageStream` (see
    // `create_stream_handle`), so every one of these is one cast plus a
    // forward.
    void set_stream_error_callback(uint64_t stream_handle,
                                   DStorageErrorCallback callback) noexcept;
    [[nodiscard]] DStorageErrorRecord poll_stream_last_error(
        uint64_t stream_handle) noexcept;
    void cancel_stream_requests(uint64_t stream_handle,
                                uint64_t mask, uint64_t value) noexcept;
    [[nodiscard]] DStorageQueueStatus query_stream_queue_status(
        uint64_t stream_handle) const noexcept;
    /// Route of one direct-storage stream: direction plus the effective
    /// download ring geometry.  Native registration is reported honestly
    /// (`false`) because this build has no cuFile engine.
    [[nodiscard]] DStorageStreamInfo query_stream_info_handle(
        uint64_t stream_handle) const noexcept;
    /// Route of one file handle: selected per-direction file I/O mode,
    /// hardware-direct proof (never claimed) and alignments.
    [[nodiscard]] DStorageFileInfo query_file_info_handle(
        uint64_t file_handle) const noexcept;

public:
    /// `None` gets a zero-allocation copy compressor.  Every other format is an
    /// nvCOMP codec whose manager needs a live CUDA context and a per-instance
    /// working set; `compress()` remains the single implementation for those
    /// (it is the nvCOMP stream path), so they fall back to the forwarding
    /// compressor instead of duplicating it here.
    [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_compressor(
        Compression algorithm,
        CompressionQuality quality = CompressionQuality::Default,
        uint32_t threads = 0u) noexcept {
        (void)threads;
        if (algorithm == Compression::None) {
            return luisa::make_unique<CUDACopyDStorageCompressor>();
        }
        auto index = luisa::to_underlying(algorithm);
        if (index >= 32u ||
            (query_capabilities().supported_compressions & (1u << index)) == 0u) {
            return nullptr;
        }
        // nvCOMP is the only native codec here and `compress()` is its single
        // implementation, so every advertised non-copy algorithm uses the
        // allocating default. Unsupported codecs must return null, not a wrapper
        // that fails only when first used.
        return luisa::make_unique<DefaultDStorageCompressor>(_device, algorithm, quality);
    }
};

}// namespace luisa::compute::cuda
