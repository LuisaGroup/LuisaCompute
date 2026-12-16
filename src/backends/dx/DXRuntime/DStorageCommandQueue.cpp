#include "DStorageCommandQueue.h"
#include <DXApi/LCEvent.h>
#include <DXApi/ext.h>
#include <DXRuntime/DxDownloadEngine.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/dstorage.h>
#include <Resource/SparseTexture.h>
#include <Resource/Buffer.h>
#include <Resource/TextureBase.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>
namespace lc::dx {

// ---------------------------------------------------------------------------
// DStorageFileImpl: shared Win32/growth control block of one file handle
// ---------------------------------------------------------------------------

namespace {
[[nodiscard]] OVERLAPPED dstorage_overlapped(size_t offset) noexcept {
    OVERLAPPED ov{};
    auto value = static_cast<ULONGLONG>(offset);
    ov.Offset = static_cast<DWORD>(value & 0xffffffffull);
    ov.OffsetHigh = static_cast<DWORD>(value >> 32u);
    return ov;
}

/// Whether two ordered file jobs of one handle touch a common byte range.  A
/// job without a range (a metadata/flush/commit barrier) is never compared here:
/// barriers are handled by the ordering rule itself.
[[nodiscard]] bool dstorage_job_ranges_overlap(DxFileJob const &a,
                                               DxFileJob const &b) noexcept {
    if (!a.range() || !b.range()) { return true; }
    if (a.bytes == 0u || b.bytes == 0u) { return false; }
    auto a_end = a.offset + a.bytes;
    auto b_end = b.offset + b.bytes;
    return a.offset < b_end && b.offset < a_end;
}

/// Synchronous completion record of `DStorageFileImpl::overlapped_sync_io`.
struct SyncIoWait {
    DxFileIoRecord record{};
    HANDLE event{nullptr};
    bool ok{false};
    size_t bytes{0u};
    uint32_t error{0u};
};

void dstorage_sync_io_complete(DxFileIoRecord *record, bool ok, size_t bytes,
                               uint32_t error) noexcept {
    auto *wait = static_cast<SyncIoWait *>(record->owner);
    wait->ok = ok;
    wait->bytes = bytes;
    wait->error = error;
    ::SetEvent(wait->event);
}

/// Apply the test-only injected stage delay of one job
/// (`LUISA_DX_DSTORAGE_DELAY_US`, armed by the download engine).
///
/// *Caller contract*: this runs on a `DxFileIoService` worker thread, at a point
/// where that worker is about to block on (or has just been handed) the real OS
/// call of the stage -- never in the file scheduler, whose drain loop may run on
/// the submitting/coordinator thread.  The stream counters are updated with the
/// measured span only *after* the sleep returned, so arming a delay (a job that is
/// skipped, rejected, or never dispatched) is never counted as a worker stall.
void dstorage_run_injected_delay(DxFileJob &job) noexcept {
    if (job.delay_us == 0u) { return; }
    auto begin = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::microseconds{job.delay_us});
    if (job.delay_counter == nullptr) { return; }
    auto held = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - begin)
                    .count();
    job.delay_counter->injections.fetch_add(1u, std::memory_order_relaxed);
    job.delay_counter->microseconds.fetch_add(static_cast<uint64_t>(held),
                                              std::memory_order_relaxed);
}

}// namespace

DStorageFileImpl::DStorageFileImpl(HANDLE os, size_t size, size_t initial_size,
                                   DStorageFileAccess a, luisa::wstring path,
                                   size_t quantum, bool created) noexcept
    : os_handle{os}, size_bytes{size}, access{a},
      wide_path{std::move(path)}, growth_quantum_bytes{quantum},
      created_file{created}, initial_size_bytes{initial_size} {
    committed_frontier.store(size, std::memory_order_release);
    reserved_frontier = size;
}

DStorageFileImpl::~DStorageFileImpl() noexcept {
    // The last reference is dropped only after every submission that
    // read/wrote this handle published its completion, so closing here never
    // races an in-flight DMA or a positional write.  Windows also keeps the
    // name alive until this point, which is what the "synchronize before
    // deleting a file" note of the handle contract relies on.
    if (concurrent_reader != nullptr) {
        luisa::platform::concurrent_file_reader_destroy(concurrent_reader);
        concurrent_reader = nullptr;
    }
    // The section has to be unmapped *before* the OS handle is closed: a mapped view
    // keeps the file object (and its name) alive, and the frontend deletes the file
    // right after the last reference is dropped.
    if (mapped_view != nullptr) {
        ::UnmapViewOfFile(const_cast<std::byte *>(mapped_view));
        mapped_view = nullptr;
    }
    if (file_mapping != nullptr) {
        ::CloseHandle(file_mapping);
        file_mapping = nullptr;
    }
    if (os_handle != INVALID_HANDLE_VALUE) {
        // The association must always be dropped *before* the handle is closed
        // (the service keys its bookkeeping by the handle value, which the OS may
        // reuse immediately).  The local copy keeps the service alive even when
        // the extension already dropped its own reference.
        auto service = io_service;
        if (service != nullptr) { service->dissociate(os_handle); }
        io_service.reset();
        ::CloseHandle(os_handle);
        os_handle = INVALID_HANDLE_VALUE;
    }
}

void DStorageFileImpl::configure_io_hooks(uint32_t ordinal) noexcept {
    io_ordinal = ordinal;
    // Test-only delayed-I/O hook: `LUISA_DX_DSTORAGE_IO_DELAY_MS` delays every
    // write completion of a writable file created *while it is set*, so a test
    // can arm exactly one file without depending on a process-wide ordinal.
    // `LUISA_DX_DSTORAGE_IO_DELAY_FILE=<ordinal>` restricts the hook to one
    // deterministic creation ordinal instead.
    auto *delay = std::getenv("LUISA_DX_DSTORAGE_IO_DELAY_MS");
    if (delay == nullptr) { return; }
    auto delay_ms = std::strtoul(delay, nullptr, 10);
    if (delay_ms == 0ul || delay_ms > 60000ul) { return; }
    if (auto *file_env = std::getenv("LUISA_DX_DSTORAGE_IO_DELAY_FILE");
        file_env != nullptr) {
        auto target = std::strtoul(file_env, nullptr, 10);
        if (target != 0ul && target != static_cast<uint64_t>(ordinal)) { return; }
    }
    io_delay_ms = static_cast<uint32_t>(delay_ms);
    LUISA_WARNING("DirectX download: file #{} delays every write completion by "
                  "{} ms (LUISA_DX_DSTORAGE_IO_DELAY_MS, test only).",
                  ordinal, io_delay_ms);
}

bool DStorageFileImpl::ensure_io_association() noexcept {
    if (os_handle == INVALID_HANDLE_VALUE) { return false; }
    std::lock_guard lck{assoc_mtx};
    if (io_service != nullptr) { return true; }
    if (!overlapped_handle || owner == nullptr) { return false; }
    auto service = owner->ensure_io_service();
    if (service == nullptr) { return false; }
    if (!service->associate(os_handle)) {
        LUISA_WARNING("DirectX download: cannot associate a file handle with the "
                      "completion port (GetLastError = {}).",
                      static_cast<uint32_t>(::GetLastError()));
        return false;
    }
    io_service = std::move(service);
    return true;
}

bool DStorageFileImpl::overlapped_sync_io(bool write, size_t offset, void *dst,
                                          const void *src, size_t size) noexcept {
    if (!ensure_io_association()) { return false; }
    auto service = io_service;
    if (service == nullptr) { return false; }
    SyncIoWait wait{};
    wait.event = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (wait.event == nullptr) {
        last_error.store(static_cast<uint32_t>(::GetLastError()),
                         std::memory_order_release);
        return false;
    }
    wait.record.owner = &wait;
    wait.record.complete = &dstorage_sync_io_complete;
    auto fail = [this, &wait](uint32_t error) noexcept {
        ::CloseHandle(wait.event);
        last_error.store(error, std::memory_order_release);
        return false;
    };
    if (size == 0u) {
        ::CloseHandle(wait.event);
        return true;
    }
    if (!service->issue_transfer(os_handle, &wait.record, write, dst, src, size, offset)) {
        // No completion packet will arrive: the record was never counted.
        return fail(static_cast<uint32_t>(::GetLastError()));
    }
    // A synchronous, positional wait on the caller's own record.  The wait is
    // deliberately unbounded (a local file operation cannot be "slow" into
    // correctness): a hard failure is the only way out.
    for (;;) {
        auto wait_result = ::WaitForSingleObject(wait.event, 1000u);
        if (wait_result == WAIT_OBJECT_0) { break; }
        if (wait_result != WAIT_TIMEOUT) {
            auto error = static_cast<uint32_t>(::GetLastError());
            ::CloseHandle(wait.event);
            last_error.store(error, std::memory_order_release);
            return false;
        }
    }
    auto ok = wait.ok && wait.bytes == size;
    auto short_bytes = ok ? 0u : wait.bytes;
    ::CloseHandle(wait.event);
    if (!ok) {
        auto short_err = write ? static_cast<uint32_t>(ERROR_WRITE_FAULT)
                               : static_cast<uint32_t>(ERROR_HANDLE_EOF);
        last_error.store(wait.ok ? short_err : wait.error,
                         std::memory_order_release);
        if (write) {
            short_write_bytes.store(short_bytes, std::memory_order_release);
        }
        return false;
    }
    return true;
}

bool DStorageFileImpl::read_at(size_t offset, void *dst, size_t size) noexcept {
    if (os_handle == INVALID_HANDLE_VALUE) {
        last_error.store(static_cast<uint32_t>(ERROR_INVALID_HANDLE),
                         std::memory_order_release);
        return false;
    }
    // A write-only handle has no upload side, and a read may only address the
    // *committed* frontier (a reserved-but-uncommitted growth tail is not
    // readable yet).
    if (!readable()) {
        last_error.store(static_cast<uint32_t>(ERROR_ACCESS_DENIED),
                         std::memory_order_release);
        return false;
    }
    auto limit = writable() ? committed_frontier.load(std::memory_order_acquire)
                            : size_bytes;
    if (offset > limit || size > limit - offset) {
        last_error.store(static_cast<uint32_t>(ERROR_HANDLE_EOF),
                         std::memory_order_release);
        return false;
    }
    if (mapped_view != nullptr) {
        // Read-only memory mapping: no syscall, no `io_mtx` and no page-fault storm
        // on the caller's thread, exactly like the Vulkan and CUDA read paths.
        std::memcpy(dst, mapped_view + offset, size);
        return true;
    }
    if (concurrent_reader != nullptr) {
        uint32_t err = 0u;
        if (!luisa::platform::concurrent_file_reader_read(
                concurrent_reader, static_cast<uint64_t>(offset), dst, size, &err)) {
            last_error.store(err, std::memory_order_release);
            return false;
        }
        return true;
    }
    std::lock_guard lck{io_mtx};
    if (overlapped_handle) {
        // A `FILE_FLAG_OVERLAPPED` handle turns `ReadFile` into an asynchronous
        // operation even when the caller only wants a blocking positional read,
        // so the read goes through the completion service and waits on its own
        // record (never on the OS file pointer, which an append never touches).
        auto *cursor = static_cast<std::byte *>(dst);
        size_t consumed = 0u;
        while (consumed < size) {
            auto chunk = std::min<size_t>(size - consumed,
                                          DxFileIoService::max_io_bytes);
            if (!overlapped_sync_io(false, offset + consumed, cursor + consumed,
                                    nullptr, chunk)) {
                return false;
            }
            consumed += chunk;
        }
        return true;
    }
    auto *cursor = static_cast<std::byte *>(dst);
    size_t consumed = 0u;
    while (consumed < size) {
        auto chunk = static_cast<DWORD>(
            std::min<size_t>(size - consumed, size_t{1u} << 30u));
        auto ov = dstorage_overlapped(offset + consumed);
        DWORD read = 0u;
        BOOL ok = ::ReadFile(os_handle, cursor + consumed, chunk, &read, &ov);
        if (!ok) {
            last_error.store(static_cast<uint32_t>(::GetLastError()),
                             std::memory_order_release);
            return false;
        }
        if (read != chunk) {
            last_error.store(static_cast<uint32_t>(ERROR_HANDLE_EOF),
                             std::memory_order_release);
            return false;
        }
        consumed += chunk;
    }
    return true;
}

bool DStorageFileImpl::write_at(size_t offset, const void *src, size_t size) noexcept {
    if (os_handle == INVALID_HANDLE_VALUE) { return false; }
    std::lock_guard lck{io_mtx};
    if (overlapped_handle) {
        auto const *cursor = static_cast<std::byte const *>(src);
        size_t consumed = 0u;
        while (consumed < size) {
            auto chunk = std::min<size_t>(size - consumed,
                                          DxFileIoService::max_io_bytes);
            if (!overlapped_sync_io(true, offset + consumed, nullptr,
                                    cursor + consumed, chunk)) {
                return false;
            }
            consumed += chunk;
        }
        return true;
    }
    auto const *cursor = static_cast<std::byte const *>(src);
    size_t consumed = 0u;
    while (consumed < size) {
        auto chunk = static_cast<DWORD>(
            std::min<size_t>(size - consumed, size_t{1u} << 30u));
        auto ov = dstorage_overlapped(offset + consumed);
        DWORD written = 0u;
        if (!::WriteFile(os_handle, cursor + consumed, chunk, &written, &ov) ||
            written != chunk) {
            // Short writes and errors both land here: record the native code and
            // report failure, so the operation is failed closed instead of
            // publishing a hole.
            last_error.store(static_cast<uint32_t>(::GetLastError()),
                             std::memory_order_release);
            short_write_bytes.store(written, std::memory_order_release);
            return false;
        }
        consumed += chunk;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Ordered asynchronous file jobs
// ---------------------------------------------------------------------------

bool DStorageFileImpl::submit_job(DxFileJob *job) noexcept {
    if (job == nullptr || os_handle == INVALID_HANDLE_VALUE) { return false; }
    job->file = this;
    job->barrier = !job->range();
    {
        std::lock_guard lck{job_mtx};
        job->sequence = ++next_job_sequence;
        jobs.emplace_back(job);
    }
    advance_jobs();
    return true;
}

void DStorageFileImpl::collect_startable_locked(luisa::vector<DxFileJob *> &out) noexcept {
    // `job_mtx` held.  A barrier waits for *every* earlier job; a range job waits
    // only for an earlier unfinished job that overlaps it.  This keeps a
    // reservation's prepare/zero-fill/write/commit ordered while letting disjoint
    // chunks of the same file (and of several streams) run concurrently.
    bool blocked_by_barrier = false;
    for (size_t i = 0u; i < jobs.size(); ++i) {
        auto *job = jobs[i];
        if (job->finished) { continue; }
        if (job->barrier) {
            if (!blocked_by_barrier) {
                auto earlier_unfinished = false;
                for (size_t k = 0u; k < i; ++k) {
                    if (!jobs[k]->finished) {
                        earlier_unfinished = true;
                        break;
                    }
                }
                if (!earlier_unfinished && !job->started) { out.emplace_back(job); }
            }
            blocked_by_barrier = true;
            continue;
        }
        if (blocked_by_barrier || job->started) { continue; }
        auto blocked = false;
        for (size_t k = 0u; k < i; ++k) {
            auto *earlier = jobs[k];
            if (earlier->finished) { continue; }
            if (earlier->barrier || dstorage_job_ranges_overlap(*earlier, *job)) {
                blocked = true;
                break;
            }
        }
        if (!blocked) { out.emplace_back(job); }
    }
}

void DStorageFileImpl::advance_jobs() noexcept {
    // Exactly one thread drains the queue at a time; a concurrent submitter (or a
    // completion of another job of this handle) only asks the drainer to look
    // again, so no wakeup is lost and no lock is held while an OS call is issued.
    {
        std::lock_guard lck{advance_mtx};
        if (advancing) {
            advance_again = true;
            return;
        }
        advancing = true;
        advance_again = false;
    }
    for (;;) {
        luisa::vector<DxFileJob *> ready;
        {
            std::lock_guard lck{job_mtx};
            while (!jobs.empty() && jobs.front()->finished) { jobs.pop_front(); }
            collect_startable_locked(ready);
            for (auto *job : ready) { job->started = true; }
        }
        if (!ready.empty()) {
            luisa::vector<JobReport> reports;
            for (auto *job : ready) {
                uint32_t error = 0u;
                size_t short_bytes = 0u;
                auto outcome = start_job(job, error, short_bytes);
                if (outcome == JobStart::Started) { continue; }
                {
                    std::lock_guard lck{job_mtx};
                    job->finished = true;
                }
                switch (outcome) {
                    case JobStart::CompletedShort:
                        // A short completion is a failure: the owner reports it
                        // exactly like an OS short write, with the actual byte
                        // count, so the destination never looks published.
                        reports.emplace_back(JobReport{job,
                                                       DxFileJob::Status::Failed,
                                                       short_bytes,
                                                       static_cast<uint32_t>(
                                                           ERROR_WRITE_FAULT)});
                        break;
                    case JobStart::Skipped:
                        reports.emplace_back(JobReport{job, DxFileJob::Status::Skipped,
                                                       0u, 0u});
                        break;
                    case JobStart::Failed:
                    default:
                        reports.emplace_back(JobReport{job, DxFileJob::Status::Failed,
                                                       0u, error});
                        break;
                }
            }
            // Reports run outside every file lock: the owner may submit further
            // jobs of this handle (and then re-enter `advance_jobs`).
            for (auto &&report : reports) {
                finish_job(report.job, report.status, report.bytes, report.error);
            }
        }
        {
            std::lock_guard lck{advance_mtx};
            if (!advance_again) {
                advancing = false;
                return;
            }
            // Still the drainer: re-scan for jobs a concurrent submit appended.
            advance_again = false;
        }
    }
}

DStorageFileImpl::JobStart DStorageFileImpl::start_job(DxFileJob *job, uint32_t &error,
                                                       size_t &short_bytes) noexcept {
    error = 0u;
    short_bytes = 0u;
    if (job->abort != nullptr && job->abort->load(std::memory_order_acquire)) {
        return JobStart::Skipped;
    }
    if (job->force_fail) {
        error = static_cast<uint32_t>(ERROR_WRITE_FAULT);
        last_error.store(error, std::memory_order_release);
        return JobStart::Failed;
    }
    if (job->delay_ms != 0u) {
        // Test-only slow-host-stage hook (`LUISA_DX_DSTORAGE_HOST_DELAY_MS`): it
        // deliberately stalls the stage *before* the OS call so the destination
        // provably does not contain the bytes yet (`io_delay_ms` above is the
        // separate, completion-side delayed-I/O hook).  Never set in production.
        std::this_thread::sleep_for(std::chrono::milliseconds{job->delay_ms});
        if (job->abort != nullptr && job->abort->load(std::memory_order_acquire)) {
            return JobStart::Skipped;
        }
    }
    // `delay_us` is deliberately *not* applied here: this drain loop runs on
    // whichever thread entered the file scheduler (in practice the submitting or
    // coordinator thread, because `submit_job` drains inline), so a sleep here
    // would stall the submitter instead of an I/O worker.  The worker-only
    // injection points are `job_record_work` (metadata, before the OS call) and
    // `job_record_complete` (range stages, at the completion dequeue).
    if (job->force_short) {
        short_bytes = job->bytes / 2u;
        short_write_bytes.store(short_bytes, std::memory_order_release);
        return JobStart::CompletedShort;
    }
    if (!ensure_io_association()) {
        error = static_cast<uint32_t>(ERROR_INVALID_HANDLE);
        last_error.store(error, std::memory_order_release);
        return JobStart::Failed;
    }
    auto service = io_service;
    if (service == nullptr) {
        error = static_cast<uint32_t>(ERROR_INVALID_HANDLE);
        last_error.store(error, std::memory_order_release);
        return JobStart::Failed;
    }
    job->record.owner = job;
    job->record.complete = &DStorageFileImpl::job_record_complete;
    job->record.work = nullptr;
    switch (job->kind) {
        case DxFileJob::Kind::Write: {
            if (job->src == nullptr || job->bytes == 0u ||
                job->bytes > DxFileIoService::max_io_bytes) {
                error = static_cast<uint32_t>(ERROR_INVALID_PARAMETER);
                last_error.store(error, std::memory_order_release);
                return JobStart::Failed;
            }
            if (!service->issue_write(os_handle, &job->record, job->src, job->bytes,
                                      job->offset)) {
                error = static_cast<uint32_t>(::GetLastError());
                last_error.store(error, std::memory_order_release);
                return JobStart::Failed;
            }
            return JobStart::Started;
        }
        case DxFileJob::Kind::ZeroFill: {
            job->remaining = job->bytes;
            if (job->remaining == 0u) { return JobStart::CompletedShort; }
            if (!issue_zero_chunk(job)) {
                error = static_cast<uint32_t>(::GetLastError());
                last_error.store(error, std::memory_order_release);
                return JobStart::Failed;
            }
            return JobStart::Started;
        }
        case DxFileJob::Kind::PrepareCapacity:
        case DxFileJob::Kind::Flush:
        case DxFileJob::Kind::CommitGrowth: {
            job->record.work = &DStorageFileImpl::job_record_work;
            if (!service->post_work(&job->record)) {
                error = static_cast<uint32_t>(::GetLastError());
                last_error.store(error, std::memory_order_release);
                return JobStart::Failed;
            }
            return JobStart::Started;
        }
    }
    error = static_cast<uint32_t>(ERROR_INVALID_PARAMETER);
    return JobStart::Failed;
}

bool DStorageFileImpl::issue_zero_chunk(DxFileJob *job) noexcept {
    auto service = io_service;
    size_t block_bytes = 0u;
    auto const *zeros = service != nullptr ? service->zero_block(block_bytes)
                                           : nullptr;
    if (zeros == nullptr || block_bytes == 0u || job->remaining == 0u) { return false; }
    auto consumed = job->bytes - job->remaining;
    auto chunk = std::min(job->remaining, block_bytes);
    // `remaining` is only decremented by the completion, which is what makes a
    // short fill chunk detectable.
    return service->issue_write(os_handle, &job->record, zeros, chunk,
                                job->offset + consumed);
}

void DStorageFileImpl::finish_job(DxFileJob *job, DxFileJob::Status status,
                                  size_t bytes, uint32_t error) noexcept {
    if (job == nullptr) { return; }
    {
        // Marked finished *and removed from the ordered queue* before the owner is
        // told: `done` is the owner's last chance to keep the job alive (a
        // publication frees its jobs as soon as its last one retired), so the
        // scheduler must not dereference the pointer afterwards.
        std::lock_guard lck{job_mtx};
        job->finished = true;
        for (auto iter = jobs.begin(); iter != jobs.end(); ++iter) {
            if (*iter == job) {
                jobs.erase(iter);
                break;
            }
        }
    }
    if (job->done != nullptr) { job->done(job, status, bytes, error); }
    // Started *after* the owner was told: a failure sets the operation-wide abort
    // flag, so later stages of the same request are skipped instead of writing
    // bytes of a failed operation.
    advance_jobs();
}

void DStorageFileImpl::job_record_complete(DxFileIoRecord *record, bool ok,
                                          size_t bytes, uint32_t error) noexcept {
    auto *job = static_cast<DxFileJob *>(record->owner);
    if (job == nullptr) { return; }
    auto *file = job->file;
    if (file == nullptr) { return; }
    if (job->kind == DxFileJob::Kind::Write ||
        job->kind == DxFileJob::Kind::ZeroFill) {
        // Test-only stage delay (`LUISA_DX_DSTORAGE_DELAY_US`) of a *range* stage.
        // Its `WriteFile` is issued by the file scheduler inside `start_job`, which
        // may run on the submitting/coordinator thread, so no worker-only point can
        // sit in front of that OS call.  The genuine worker point of such a stage is
        // this completion, dequeued by the I/O pool: the injection blocks that
        // worker (and, through it, the ordered job queue of this handle) and must be
        // read as "a completion worker was busy", not as "the write started late".
        // Metadata stages are delayed in `job_record_work` instead, which runs
        // before their OS call.
        dstorage_run_injected_delay(*job);
    }
    // Test-only delayed-I/O hook (`LUISA_DX_DSTORAGE_IO_DELAY_MS`): the
    // *completion* of every write of this file is held back, so the publication
    // stays pending while the bytes are already on their way.  The gate is held
    // across the sleep, i.e. completions are delayed one after another: skipping a
    // completion whose predecessor already sleeps would publish those bytes early
    // and make the injected window depend on scheduling.
    if (file->io_delay_ms != 0u) {
        std::unique_lock delay_lock{file->io_delay_mtx};
        std::this_thread::sleep_for(std::chrono::milliseconds{file->io_delay_ms});
    }
    if (job->kind == DxFileJob::Kind::PrepareCapacity ||
        job->kind == DxFileJob::Kind::Flush ||
        job->kind == DxFileJob::Kind::CommitGrowth) {
        // The worker body already ran; its outcome is in `work_ok`.
        ok = job->work_ok;
        error = job->work_error;
        bytes = 0u;
    } else if (job->kind == DxFileJob::Kind::ZeroFill) {
        size_t block_bytes = 0u;
        (void)(file->io_service != nullptr ? file->io_service->zero_block(block_bytes)
                                           : nullptr);
        auto expected = block_bytes == 0u ? job->remaining
                                          : std::min(job->remaining, block_bytes);
        if (ok && bytes != expected) {
            // A short zero-fill chunk would leave a hole in the reserved gap.
            file->short_write_bytes.store(bytes, std::memory_order_release);
            ok = false;
            error = static_cast<uint32_t>(ERROR_WRITE_FAULT);
        }
        if (ok) {
            job->remaining -= expected;
            if (job->remaining != 0u) {
                if (file->issue_zero_chunk(job)) { return; }
                error = static_cast<uint32_t>(::GetLastError());
                ok = false;
            }
        }
    } else if (ok && bytes != job->bytes) {
        // A short write is a failure, never a successful publication of a hole.
        file->short_write_bytes.store(bytes, std::memory_order_release);
        ok = false;
        error = static_cast<uint32_t>(ERROR_WRITE_FAULT);
    }
    file->finish_job(job, ok ? DxFileJob::Status::Ok : DxFileJob::Status::Failed,
                     bytes, ok ? 0u : error);
}

void DStorageFileImpl::job_record_work(DxFileIoRecord *record) noexcept {
    auto *job = static_cast<DxFileJob *>(record->owner);
    if (job == nullptr || job->file == nullptr) { return; }
    auto *file = job->file;
    // Test-only stage delay (`LUISA_DX_DSTORAGE_DELAY_US`): this body only ever
    // runs on a `DxFileIoService` worker, and the OS metadata calls below
    // (`SetFileInformationByHandle`/`SetEndOfFile`/`FlushFileBuffers`) are the
    // actual wait point of the stage, so the injection provably blocks a worker
    // there -- never the coordinator or a submitter.
    dstorage_run_injected_delay(*job);
    switch (job->kind) {
        case DxFileJob::Kind::PrepareCapacity:
            job->work_ok = file->prepare_capacity(job->frontier);
            break;
        case DxFileJob::Kind::Flush:
            job->work_ok = file->flush();
            break;
        case DxFileJob::Kind::CommitGrowth:
            file->complete_growth(job->growth_sequence);
            job->work_ok = true;
            break;
        default:
            job->work_ok = false;
            break;
    }
    job->work_error = job->work_ok
                          ? 0u
                          : file->last_error.load(std::memory_order_acquire);
}

bool DStorageFileImpl::prepare_capacity(size_t frontier_bytes) noexcept {
    if (os_handle == INVALID_HANDLE_VALUE) { return false; }
    if (frontier_bytes <= committed_frontier.load(std::memory_order_acquire)) {
        return true;
    }
    // `growth_quantum_bytes` lookahead: round the *physical* preparation up so a
    // stream of small appends does not pay one metadata operation each.
    auto quantum = growth_quantum_bytes != 0u ? growth_quantum_bytes : size_t{1u} << 20u;
    size_t target = frontier_bytes;
    if (quantum != 0u && frontier_bytes <= std::numeric_limits<size_t>::max() - (quantum - 1u)) {
        target = ((frontier_bytes + (quantum - 1u)) / quantum) * quantum;
    }
    if (target < frontier_bytes) { target = frontier_bytes; }
    {
        std::lock_guard lck{io_mtx};
        // A file handle may be shared by several Download streams (independent
        // streams writing one file is supported), so preparation is monotone:
        // the OS size is only ever raised to `max(current, frontier)` and never
        // lowered to this request's frontier.  Truncating here would destroy
        // bytes a stream with a larger frontier already prepared and wrote,
        // while `committed_frontier`/receipts still report them committed.
        LARGE_INTEGER current_size_info{};
        if (!::GetFileSizeEx(os_handle, &current_size_info) ||
            current_size_info.QuadPart < 0) {
            last_error.store(static_cast<uint32_t>(::GetLastError()),
                             std::memory_order_release);
            return false;
        }
        auto current_size = static_cast<size_t>(current_size_info.QuadPart);
        auto desired_logical = std::max(frontier_bytes, current_size);
        auto desired_physical = std::max(target, desired_logical);
        if (desired_physical > prepared_physical_size) {
            FILE_ALLOCATION_INFO info{};
            info.AllocationSize.QuadPart = static_cast<LONGLONG>(desired_physical);
            if (::SetFileInformationByHandle(os_handle, FileAllocationInfo,
                                             &info, sizeof(info))) {
                prepared_physical_size = desired_physical;
                physical_preallocation_done.store(true, std::memory_order_release);
            }
        }
        // Logical growth last: `[0, frontier)` must be addressable before the
        // first write of the reserved range.  A preallocation failure is not a
        // write failure (the zero-filled growth below still makes it legal), but
        // it is never reported as completed.
        if (desired_logical > current_size) {
            LARGE_INTEGER position{};
            position.QuadPart = static_cast<LONGLONG>(desired_logical);
            if (!::SetFilePointerEx(os_handle, position, nullptr, FILE_BEGIN) ||
                !::SetEndOfFile(os_handle)) {
                last_error.store(static_cast<uint32_t>(::GetLastError()),
                                 std::memory_order_release);
                return false;
            }
        }
    }
    {
        std::lock_guard lck{growth_mtx};
        if (frontier_bytes > committed_frontier.load(std::memory_order_relaxed)) {
            // The logical size may be ahead of the committed watermark (a later
            // reservation was prepared early); `size_bytes` is the OS-visible
            // size, the watermark is what the frontend may expose.
            size_bytes = frontier_bytes;
        }
        if (reserved_frontier < frontier_bytes) { reserved_frontier = frontier_bytes; }
    }
    return true;
}

bool DStorageFileImpl::zero_range(size_t offset, size_t size) noexcept {
    if (size == 0u) { return true; }
    if (os_handle == INVALID_HANDLE_VALUE) { return false; }
    constexpr size_t chunk = 64u * 1024u;
    luisa::vector<std::byte> zeros(chunk, std::byte{0});
    size_t consumed = 0u;
    while (consumed < size) {
        auto bytes = std::min(size - consumed, chunk);
        if (!write_at(offset + consumed, zeros.data(), bytes)) { return false; }
        consumed += bytes;
    }
    return true;
}

bool DStorageFileImpl::flush() noexcept {
    if (os_handle == INVALID_HANDLE_VALUE) { return false; }
    std::lock_guard lck{io_mtx};
    // `FlushFileBuffers` covers the data *and* the size metadata of the handle,
    // which is what `DStorageWriteFlags::FlushOnCompletion` promises.
    if (!::FlushFileBuffers(os_handle)) {
        last_error.store(static_cast<uint32_t>(::GetLastError()),
                         std::memory_order_release);
        return false;
    }
    return true;
}

uint64_t DStorageFileImpl::begin_growth(
    size_t frontier_bytes, luisa::shared_ptr<DStorageFileControl> control,
    luisa::shared_ptr<DStorageAppendReceipt> receipt,
    luisa::shared_ptr<std::atomic_bool> accounting_retired) noexcept {
    std::lock_guard lck{growth_mtx};
    if (growth_failed.load(std::memory_order_acquire)) {
        return invalid_growth_sequence;
    }
    auto sequence = next_growth_sequence++;
    if (frontier_bytes > reserved_frontier) { reserved_frontier = frontier_bytes; }
    pending_growth.emplace_back(GrowthEntry{
        .sequence = sequence,
        .frontier = frontier_bytes,
            .done = false,
            .control = std::move(control),
            .receipt = std::move(receipt),
            .accounting_retired = std::move(accounting_retired)});
    return sequence;
}

void DStorageFileImpl::complete_growth(uint64_t sequence) noexcept {
    {
        std::lock_guard lck{growth_mtx};
        bool found = false;
        for (auto &entry : pending_growth) {
            if (entry.sequence == sequence) {
                entry.done = true;
                found = true;
                break;
            }
        }
        if (!found) {
            LUISA_WARNING("DirectX DirectStorage growth sequence {} is not pending; "
                          "the commit is ignored.",
                          sequence);
            return;
        }
        // Publish the contiguous completed prefix only: a later sequence that
        // finished early can never expose EOF past an unfinished predecessor.
        while (!pending_growth.empty()) {
            auto &front = pending_growth.front();
            if (front.sequence != next_commit_sequence || !front.done) { break; }
            if (front.frontier > committed_frontier.load(std::memory_order_relaxed)) {
                committed_frontier.store(front.frontier, std::memory_order_release);
                if (front.frontier > size_bytes) { size_bytes = front.frontier; }
            }
            // The committed watermark and the frontend control block advance here
            // (a reader of `size_bytes()`/`control->committed_size()` must see them
            // immediately); only the *receipt* publication is deferred, because it
            // is the request's completion token and has to be observable at the same
            // time as the retired queue accounting.
            if (front.control != nullptr) { (void)front.control->commit(front.frontier); }
            if (front.receipt != nullptr) { ready_receipts.emplace_back(std::move(front)); }
            pending_growth.erase(pending_growth.begin());
            ++next_commit_sequence;
        }
    }
    // A publication whose accounting already retired may have been waiting for a
    // predecessor on another stream. This commit can be its last readiness edge;
    // no second finalize call will arrive to publish it.
    publish_ready_receipts();
}

void DStorageFileImpl::publish_ready_receipts() noexcept {
    luisa::vector<GrowthEntry> ready;
    {
        std::lock_guard lck{growth_mtx};
        for (auto iter = ready_receipts.begin(); iter != ready_receipts.end();) {
            auto const &retired = iter->accounting_retired;
            if (retired == nullptr ||
                !retired->load(std::memory_order_acquire)) {
                ++iter;
                continue;
            }
            ready.emplace_back(std::move(*iter));
            iter = ready_receipts.erase(iter);
        }
    }
    // Outside the lock: `set_completed` publishes to a caller that may immediately
    // submit more work on this file. Entries belonging to other publications stay
    // queued until their own accounting has retired.
    for (auto &entry : ready) {
        (void)entry.receipt->set_completed(entry.frontier);
    }
}

void DStorageFileImpl::report_growth_failure() noexcept {
    luisa::vector<GrowthEntry> failed;
    {
        std::lock_guard lck{growth_mtx};
        growth_failed.store(true, std::memory_order_release);
        failed = std::move(pending_growth);
        pending_growth.clear();
    }
    // Every reservation still waiting for its commit is failed rather than left
    // `Reserved` forever: a receipt that never publishes would deadlock a caller
    // that waits for it.
    for (auto &entry : failed) {
        if (entry.control != nullptr) { entry.control->report_growth_failure(); }
        if (entry.receipt != nullptr) { (void)entry.receipt->set_failed(); }
    }
}

void DStorageFileImpl::growth_snapshot(size_t &committed_size_bytes,
                                       size_t &reserved_size_bytes,
                                       bool &failed) noexcept {
    std::lock_guard lck{growth_mtx};
    committed_size_bytes = committed_frontier.load(std::memory_order_acquire);
    reserved_size_bytes = reserved_frontier;
    failed = growth_failed.load(std::memory_order_acquire);
}

void dstorage_split_texture_region(
    luisa::compute::PixelStorage storage,
    uint32_t const *offset, uint32_t const *size,
    size_t staging_buffer_size,
    luisa::DefaultBlob<alignof(DStorageTextureSubRegion)> &result) noexcept {
    result.clear();
    if (size[0] == 0u || size[1] == 0u || size[2] == 0u) { return; }
    // Block-compressed formats address whole blocks: the source holds one row
    // per *block* row, so the split has to be done in block rows as well (a
    // split in the middle of a block row would misalign every following
    // `D3D12_BOX`).
    auto block_size = luisa::compute::dstorage_texture_block_size(storage);
    auto block_w = block_size.x;
    auto block_h = block_size.y;
    if (block_w > 1u || block_h > 1u) {
        LUISA_ASSERT(offset[0] % block_w == 0u && offset[1] % block_h == 0u,
                     "A block-compressed DirectStorage texture region must start on a "
                     "block boundary: offset ({}, {}) is not a multiple of the "
                     "{}x{} block size.",
                     offset[0], offset[1], block_w, block_h);
    }
    auto pitch = luisa::compute::dstorage_texture_row_pitch(storage, size[0]);
    // Number of source rows (spanning whole planes when possible) that fit into
    // one staging buffer.  `staging_buffer_size == 0` means "do not split".
    auto max_rows = (staging_buffer_size == 0u || pitch == 0u)
                        ? std::numeric_limits<size_t>::max()
                        : std::max<size_t>(1u, staging_buffer_size / pitch);
    // Source rows of a plane: one per texel, or one per block row for BC/ASTC.
    auto plane_rows = luisa::compute::dstorage_texture_row_count(storage, size[1]);
    size_t y_block = 0u;
    for (uint32_t z = 0u; z < size[2];) {
        if (plane_rows <= max_rows) {
            // Take as many whole planes as fit.
            auto planes = std::max<size_t>(1u, max_rows / std::max<size_t>(1u, plane_rows));
            auto take = static_cast<uint32_t>(
                std::min<size_t>(planes, static_cast<size_t>(size[2] - z)));
            DStorageTextureSubRegion r{};
            r.offset[0] = offset[0];
            r.offset[1] = offset[1];
            r.offset[2] = offset[2] + z;
            r.size[0] = size[0];
            r.size[1] = size[1];
            r.size[2] = take;
            r.source_bytes = pitch * plane_rows * take;
            result.append(&r, sizeof(r));
            z += take;
            y_block = 0u;
        } else {
            // Split the current plane by (block) rows, then convert back to
            // texel coordinates for `D3D12_BOX`.
            auto take_blocks = std::min<size_t>(max_rows, plane_rows - y_block);
            DStorageTextureSubRegion r{};
            r.offset[0] = offset[0];
            r.offset[1] = offset[1] + static_cast<uint32_t>(y_block * block_h);
            r.offset[2] = offset[2] + z;
            r.size[0] = size[0];
            r.size[1] = std::min<uint32_t>(
                size[1] - static_cast<uint32_t>(y_block * block_h),
                static_cast<uint32_t>(take_blocks * block_h));
            r.size[2] = 1u;
            r.source_bytes = pitch * take_blocks;
            result.append(&r, sizeof(r));
            y_block += take_blocks;
            if (y_block == plane_rows) {
                y_block = 0u;
                ++z;
            }
        }
    }
}

DStorageErrorCode dstorage_classify_native_error(int64_t native_code) noexcept {
    switch (static_cast<uint32_t>(native_code)) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND:
        case ERROR_INVALID_NAME:
        case ERROR_BAD_PATHNAME:
            return DStorageErrorCode::FileNotFound;
        case ERROR_HANDLE_EOF:
        case ERROR_INVALID_PARAMETER:
        case ERROR_INVALID_ADDRESS:
            return DStorageErrorCode::OutOfRange;
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION:
        case ERROR_LOCK_VIOLATION:
        case ERROR_HANDLE_DISK_FULL:
        case ERROR_DISK_FULL:
            return DStorageErrorCode::IoError;
        case ERROR_OPERATION_ABORTED:
            return DStorageErrorCode::Cancelled;
        case ERROR_NOT_SUPPORTED:
        case ERROR_CALL_NOT_IMPLEMENTED:
            return DStorageErrorCode::Unsupported;
        case ERROR_OUTOFMEMORY:
            return DStorageErrorCode::DeviceError;
        default: break;
    }
    switch (static_cast<uint32_t>(native_code)) {
        case static_cast<uint32_t>(DXGI_ERROR_DEVICE_REMOVED):
        case static_cast<uint32_t>(DXGI_ERROR_DEVICE_RESET):
        case static_cast<uint32_t>(DXGI_ERROR_DEVICE_HUNG):
        case static_cast<uint32_t>(E_OUTOFMEMORY):
        case static_cast<uint32_t>(E_NOTIMPL):
            return static_cast<uint32_t>(native_code) == static_cast<uint32_t>(E_NOTIMPL)
                       ? DStorageErrorCode::Unsupported
                       : DStorageErrorCode::DeviceError;
        default: break;
    }
    // Any other Win32 error is an I/O failure of the positional read/write path.
    return native_code == 0 ? DStorageErrorCode::Ok : DStorageErrorCode::IoError;
}

void DStorageCommandQueue::report_error(DStorageErrorCode code, int64_t native_code,
                                        uint64_t tag, luisa::string message,
                                        uint32_t failure_count) noexcept {
    auto const count = std::max<uint32_t>(1u, failure_count);
    DStorageErrorRecord record;
    record.code = code;
    record.failure_count = count;
    record.native_error_code = native_code;
    record.cancellation_tag = tag;
    record.message = std::move(message);
    luisa::shared_ptr<DStorageErrorCallback> callback;
    {
        std::lock_guard error_lock{_error_mtx};
        if (_last_record.code == DStorageErrorCode::Ok) {
            // The first failure is the classification `poll_last_error()` reports; a
            // later one only accumulates the count, like `FirstFailure` does.
            _last_record = record;
        } else {
            _last_record.failure_count += count;
        }
        if (_has_error_handler.load(std::memory_order_acquire) && _error_callback) {
            callback = _error_callback;
        }
    }
    if (callback && *callback) {
        // Invoked outside `_error_mtx` so a handler may call `poll_last_error()`
        // or `set_error_callback()` without deadlocking.
        (*callback)(record);
    }
}

void DStorageCommandQueue::set_error_callback(DStorageErrorCallback callback) noexcept {
    if (_download_engine) {
        _download_engine->set_error_callback(std::move(callback));
        return;
    }
    auto installed = static_cast<bool>(callback);
    auto holder = installed
                      ? luisa::make_shared<DStorageErrorCallback>(std::move(callback))
                      : luisa::shared_ptr<DStorageErrorCallback>{};
    std::lock_guard error_lock{_error_mtx};
    _has_error_handler.store(installed, std::memory_order_release);
    _error_callback = std::move(holder);
}

DStorageErrorRecord DStorageCommandQueue::poll_last_error() noexcept {
    if (_download_engine) { return _download_engine->poll_last_error(); }
    // A failed request of the software uploader is reported (and stored) when the
    // dispatch observes it, so polling only pops the accumulated record.
    std::lock_guard error_lock{_error_mtx};
    auto record = std::move(_last_record);
    _last_record = DStorageErrorRecord{};
    return record;
}

void DStorageCommandQueue::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    if (_download_engine) {
        _download_engine->cancel_requests(mask, value);
        return;
    }
    if (_upload_engine) { _upload_engine->cancel_requests(mask, value); }
}

DStorageQueueStatus DStorageCommandQueue::query_status() const noexcept {
    if (_download_engine) { return _download_engine->status(); }
    if (_upload_engine) { return _upload_engine->status(); }
    return DStorageQueueStatus{};
}

// ---------------------------------------------------------------------------
// DStorageCommandQueue: stream facade
// ---------------------------------------------------------------------------
DStorageCommandQueue::DStorageCommandQueue(
    DxDStorageState *ext, Device *device,
    const DStorageStreamOption &option,
    const DStorageConfig &config) noexcept
    : CmdQueueBase{device, CmdQueueTag::DStorage},
      _ext{ext}, _source_hint{option.source} {
    if (option.type == DStorageStreamType::Download) {
        // A download stream is a D3D12 COPY queue plus Win32 output; it needs no
        // upload route and no host staging arena.
        auto error = dx_download_option_error(option, config);
        if (!error.empty()) {
            LUISA_WARNING_WITH_LOCATION(
                "DirectStorage download stream rejected: {}.", error);
            return;
        }
        _download_engine = luisa::make_unique<DxDownloadEngine>(
            device, this, ext, option, config);
        if (!_download_engine->valid()) {
            LUISA_WARNING_WITH_LOCATION(
                "DirectStorage download stream failed to create its readback engine.");
            _download_engine.reset();
            return;
        }
        staging_buffer_size = ext != nullptr
                                  ? ext->config_snapshot().staging_buffer_size
                                  : option.staging_buffer_size;
        return;
    }
    // ---- Upload / AnySource: the software host-staged uploader ------------
    if (auto error = dx_upload_option_error(option, config); !error.empty()) {
        LUISA_WARNING_WITH_LOCATION(
            "DirectStorage upload stream rejected: {}.", error);
        return;
    }
    _upload_engine = luisa::make_unique<DxUploadEngine>(device, this, ext, option, config);
    if (!_upload_engine->valid()) {
        LUISA_WARNING_WITH_LOCATION(
            "DirectStorage upload stream failed to create its staging engine.");
        _upload_engine.reset();
        return;
    }
    staging_buffer_size = _upload_engine->geometry().arena_bytes;
    if (option.source == DStorageStreamSource::AnySource) {
        LUISA_VERBOSE("DirectStorage upload stream created with AnySource: one COPY "
                      "queue serves both file and memory sources.");
    }
}

DStorageCommandQueue::~DStorageCommandQueue() noexcept {
    // Drain before the engines (and therefore the command allocators, fences and
    // staging slots) are released.  Uploads drain their retire thread inside the
    // engine; a download stream drains its publication coordinator the same way.
    if (_upload_engine != nullptr) { _upload_engine->complete(); }
    if (_download_engine != nullptr) { _download_engine->complete(_download_engine->last_frame()); }
    _upload_engine.reset();
    _download_engine.reset();
}

void DStorageCommandQueue::AddEvent(LCEvent const *evt, uint64_t fenceIdx) {
    if (_download_engine != nullptr) {
        // The publication coordinator owns the deferred signal: an event value
        // may only publish after the host stage of every preceding download
        // completed, so the GPU copy fence alone is not a completion proof.  The
        // value goes to the event's *completion mirror* and is ordered against
        // the largest value recorded before it (see `LCEvent`).
        auto plan = evt->record_host_publication(fenceIdx);
        DxDownloadEventPublication publication{};
        publication.event = evt;
        publication.mirror_fence = plan.mirror_fence;
        publication.value = plan.value;
        publication.predecessor = plan.predecessor;
        _download_engine->publish_event(publication);
        return;
    }
    if (_upload_engine == nullptr) { return; }
    // An upload signal is a real GPU publication on the upload COPY queue, so the
    // event retires on the engine's frame timeline.
    _upload_engine->add_event(evt, fenceIdx);
}

void DStorageCommandQueue::Signal(ID3D12Fence *fence, UINT64 value) {
    if (_upload_engine != nullptr) {
        _upload_engine->signal(fence, value);
        return;
    }
    if (_download_engine != nullptr) {
        _download_engine->signal(fence, value);
    }
}

void DStorageCommandQueue::SignalAfterWait(
    ID3D12Fence *fence, UINT64 value,
    ID3D12Fence *wait_fence, UINT64 wait_value,
    ID3D12Fence *mirror_fence, UINT64 mirror_value) {
    if (_upload_engine != nullptr) {
        // The predecessor wait, the public signal and the completion mirror are
        // recorded on the *same* COPY queue that carries the copies, so the
        // mirror proves exactly the work the public fence proves.  An idle signal
        // still honours every recorded wait.
        _upload_engine->signal_after_wait(fence, value, wait_fence, wait_value,
                                          mirror_fence, mirror_value);
        return;
    }
    if (_download_engine != nullptr) {
        if (wait_fence != nullptr && wait_value != 0u) {
            _download_engine->wait(wait_fence, wait_value);
        }
        _download_engine->signal(fence, value);
    }
}

void DStorageCommandQueue::Wait(ID3D12Fence *fence, UINT64 value) {
    if (_upload_engine != nullptr) {
        _upload_engine->wait(fence, value);
        return;
    }
    if (_download_engine != nullptr) {
        _download_engine->wait(fence, value);
    }
}

uint64_t DStorageCommandQueue::Execute(
    const luisa::vector<luisa::compute::DStorageCommand> &commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs) {
    if (_download_engine != nullptr) {
        auto frame = _download_engine->execute(commands, std::move(funcs));
        lastFrame.store(frame, std::memory_order_release);
        return frame;
    }
    if (_upload_engine == nullptr) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "Cannot dispatch a DirectStorage command on a stream that has no engine "
            "(the stream failed to create).");
    }
    auto frame = _upload_engine->execute(commands, std::move(funcs));
    lastFrame.store(frame, std::memory_order_release);
    return frame;
}

void DStorageCommandQueue::Complete(uint64_t fence) {
    if (_download_engine != nullptr) {
        _download_engine->complete(fence);
        return;
    }
    if (_upload_engine != nullptr) { _upload_engine->complete(fence); }
}

void DStorageCommandQueue::Complete() {
    if (_download_engine != nullptr) {
        _download_engine->complete(_download_engine->last_frame());
        return;
    }
    if (_upload_engine != nullptr) { _upload_engine->complete(); }
}

}// namespace lc::dx