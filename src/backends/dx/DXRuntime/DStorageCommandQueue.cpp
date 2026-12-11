#include "DStorageCommandQueue.h"
#include <DXApi/LCEvent.h>
#include <DXApi/ext.h>
#include <DXRuntime/DxDownloadEngine.h>
#include <luisa/core/logging.h>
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


namespace {

/// Positional read from a DirectStorage file through its UTF-16 name.  Only the
/// host-side texture repack path needs it (see
/// `DStorageCommandQueue::RetiredRepack`): a `Tight` / `Custom` source whose row
/// pitch is not the 256-byte D3D12 alignment has to be expanded on the CPU, and
/// `ReadFile` positions independently of the DirectStorage queue.
[[nodiscard]] bool dstorage_read_file_range(luisa::wstring const &path, size_t offset,
                                            void *dst, size_t size) noexcept {
    if (path.empty() || dst == nullptr || size == 0u) { return false; }
    auto handle = ::CreateFileW(path.c_str(), GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) { return false; }
    LARGE_INTEGER distance{};
    distance.QuadPart = static_cast<LONGLONG>(offset);
    auto ok = ::SetFilePointerEx(handle, distance, nullptr, FILE_BEGIN) != 0;
    auto *cursor = static_cast<std::byte *>(dst);
    auto remaining = size;
    while (ok && remaining != 0u) {
        auto chunk = static_cast<DWORD>(std::min<size_t>(remaining, size_t{1u} << 30u));
        DWORD read = 0u;
        ok = ::ReadFile(handle, cursor, chunk, &read, nullptr) != 0 && read == chunk;
        cursor += read;
        remaining -= read;
    }
    ::CloseHandle(handle);
    return ok;
}

/// Dimensions of mip `level` of a `base`-sized image (each axis is at least 1).
[[nodiscard]] luisa::uint3 dstorage_mip_size(luisa::uint3 base, uint32_t level) noexcept {
    auto shift = level >= 32u ? 31u : level;
    auto shrink = [shift](uint32_t v) noexcept {
        return std::max<uint32_t>(v >> shift, 1u);
    };
    return luisa::make_uint3(shrink(base.x), shrink(base.y), shrink(base.z));
}

}// namespace
namespace {
namespace DStorageCommandQueue_detail {
/// Whether `cmd` is a direct-storage read command, in either the single-read or
/// the batched form.
[[nodiscard]] bool dstorage_is_read_command(luisa::compute::DStorageCommand const &cmd) noexcept {
    return luisa::compute::dstorage_command_is_read(cmd);
}
/// Whether `cmd` is a direct-storage *write* command, in either form.  This
/// DirectX backend has no download engine yet, so a write is rejected with a
/// diagnostic that names it instead of the generic "not a DStorage command".
[[nodiscard]] bool dstorage_is_write_command(luisa::compute::DStorageCommand const &cmd) noexcept {
    return !luisa::compute::dstorage_command_is_read(cmd);
}
/// Publish `value` into `target` if it is larger (monotonic "last frame"
/// bookkeeping shared between the submitting thread and the callback thread).
/// Returns whether `target` actually changed.
bool dstorage_publish_max(std::atomic_uint64_t &target, uint64_t value) noexcept {
    auto prev = target.load(std::memory_order_relaxed);
    while (prev < value) {
        if (target.compare_exchange_weak(prev, value,
                                         std::memory_order_release,
                                         std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}
/// Whether `next` starts exactly where `base + offset` ends.
[[nodiscard]] bool dstorage_is_adjacent(void const *base, size_t offset, void const *next) noexcept {
    return reinterpret_cast<uintptr_t>(base) + offset == reinterpret_cast<uintptr_t>(next);
}
/// Chunk size used for *uncompressed* requests: a quarter of the staging ring
/// so DirectStorage can keep several staging entries in flight instead of
/// stop-and-go serializing one ring-sized request.  Clamped to [1 MiB, 16 MiB]
/// and never larger than the staging buffer itself (so a small staging buffer
/// is never split further than before).  `0` means "do not split".
[[nodiscard]] size_t dstorage_pipeline_chunk_size(size_t staging_bytes) noexcept {
    if (staging_bytes == 0u) { return 0u; }
    // 1 MiB keeps a 1 MiB staging buffer unsplit; 16 MiB pipelines a 64 MiB ring 4x.
    constexpr size_t kMinPipelineChunk = 1ull << 20;
    constexpr size_t kMaxPipelineChunk = 16ull << 20;
    auto quarter = staging_bytes / 4u;
    auto clamped = std::clamp(quarter, kMinPipelineChunk, kMaxPipelineChunk);
    return std::min(clamped, staging_bytes);
}
}  // namespace DStorageCommandQueue_detail
}// namespace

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

DStorageFileImpl::DStorageFileImpl(ComPtr<IDStorageFile> &&f, size_t size,
                                   luisa::wstring path) noexcept
    : file{std::move(f)}, size_bytes{size},
      wide_path{std::move(path)} {
    committed_frontier.store(size, std::memory_order_release);
    reserved_frontier = size;
}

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
        if (target != 0ul && target != static_cast<unsigned long>(ordinal)) { return; }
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
        last_error.store(wait.ok ? static_cast<uint32_t>(ERROR_WRITE_FAULT) : wait.error,
                         std::memory_order_release);
        short_write_bytes.store(short_bytes, std::memory_order_release);
        return false;
    }
    return true;
}

IDStorageFile *DStorageFileImpl::ensure_dstorage_file() noexcept {
    if (file) { return file.Get(); }
    if (dstorage_file_attempted) { return nullptr; }
    dstorage_file_attempted = true;
    if (owner == nullptr || !owner->ensure_dstorage_factory()) { return nullptr; }
    if (wide_path.empty()) { return nullptr; }
    ComPtr<IDStorageFile> opened;
    auto *factory = owner->dstorage_factory();
    if (factory == nullptr) { return nullptr; }
    if (FAILED(factory->OpenFile(
            wide_path.c_str(), IID_PPV_ARGS(opened.GetAddressOf())))) {
        return nullptr;
    }
    file = std::move(opened);
    return file.Get();
}

bool DStorageFileImpl::read_at(size_t offset, void *dst, size_t size) noexcept {
    if (os_handle == INVALID_HANDLE_VALUE) { return false; }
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
        if (!::ReadFile(os_handle, cursor + consumed, chunk, &read, &ov) ||
            read != chunk) {
            last_error.store(static_cast<uint32_t>(::GetLastError()),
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
            if (front.control != nullptr) { front.control->commit(front.frontier); }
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

namespace DStorageErrorDetail {

/// Classify one DirectStorage failure HRESULT into the portable
/// `DStorageErrorCode` a caller sees through `poll_last_error()` / the error
/// callback.  The `E_DSTORAGE_*` constants come from `dstorageerr.h` (included by
/// `dstorage.h`), the rest are the Win32 statuses DirectStorage forwards.
[[nodiscard]] luisa::compute::DStorageErrorCode dstorage_error_code_from_hresult(
    HRESULT hr) noexcept {
    using luisa::compute::DStorageErrorCode;
    switch (static_cast<uint32_t>(hr)) {
        case static_cast<uint32_t>(E_DSTORAGE_DECOMPRESSION_ERROR):
            return DStorageErrorCode::DecompressionError;
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)):
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_PATH_NOT_FOUND)):
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_INVALID_NAME)):
            return DStorageErrorCode::FileNotFound;
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_ACCESS_DENIED)):
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_SHARING_VIOLATION)):
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_LOCK_VIOLATION)):
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_HANDLE_DISK_FULL)):
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_DISK_FULL)):
            return DStorageErrorCode::IoError;
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)):
        case static_cast<uint32_t>(E_DSTORAGE_END_OF_FILE):
        case static_cast<uint32_t>(E_DSTORAGE_REQUEST_TOO_LARGE):
        case static_cast<uint32_t>(E_DSTORAGE_INVALID_DESTINATION_SIZE):
        case static_cast<uint32_t>(E_DSTORAGE_INDEX_BOUND):
        case static_cast<uint32_t>(E_DSTORAGE_ACCESS_VIOLATION):
        case static_cast<uint32_t>(E_INVALIDARG):
            return DStorageErrorCode::OutOfRange;
        case static_cast<uint32_t>(E_ABORT):
        case static_cast<uint32_t>(E_DSTORAGE_QUEUE_CLOSED):
        // `IDStorageQueue::CancelRequestsWithTag` completes the requests it
        // dropped with `ERROR_OPERATION_ABORTED`, which is what the error record
        // of a cancelled submission carries.
        case static_cast<uint32_t>(HRESULT_FROM_WIN32(ERROR_OPERATION_ABORTED)):
            return DStorageErrorCode::Cancelled;
        case static_cast<uint32_t>(E_DSTORAGE_UNSUPPORTED_FILE):
        case static_cast<uint32_t>(E_DSTORAGE_UNSUPPORTED_VOLUME):
        case static_cast<uint32_t>(E_DSTORAGE_XVD_DEVICE_NOT_SUPPORTED):
        case static_cast<uint32_t>(E_DSTORAGE_INVALID_BCPACK_MODE):
        case static_cast<uint32_t>(E_DSTORAGE_INVALID_SWIZZLE_MODE):
        case static_cast<uint32_t>(E_NOTIMPL):
            return DStorageErrorCode::Unsupported;
        case static_cast<uint32_t>(E_OUTOFMEMORY):
        case static_cast<uint32_t>(DXGI_ERROR_DEVICE_REMOVED):
        case static_cast<uint32_t>(DXGI_ERROR_DEVICE_RESET):
        case static_cast<uint32_t>(DXGI_ERROR_DEVICE_HUNG):
            return DStorageErrorCode::DeviceError;
        default: break;
    }
    // A `0x8924xxxx` code is a DirectStorage-specific failure that is not in the
    // table above: report it as an I/O error rather than a device failure.
    if (static_cast<uint32_t>(hr) >> 16u == 0x8924u) { return DStorageErrorCode::IoError; }
    return SUCCEEDED(hr) ? DStorageErrorCode::Ok : DStorageErrorCode::IoError;
}

}// namespace DStorageErrorDetail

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
    std::lock_guard error_lock{_error_mtx};
    if (_last_record.code == DStorageErrorCode::Ok) {
        // The first failure is the classification `poll_last_error()` reports; a
        // later one only accumulates the count, like `FirstFailure` does.
        _last_record = record;
    } else {
        _last_record.failure_count += count;
    }
    if (_has_error_handler.load(std::memory_order_acquire) && _error_callback) {
        // The handler is invoked with `_error_mtx` held (never with `exec_mtx`):
        // it must not call back into `set_error_callback` / `poll_last_error` of
        // this *same* stream, but may post work to any other stream.
        _error_callback(record);
    }
}

void DStorageCommandQueue::set_error_callback(DStorageErrorCallback callback) noexcept {
    if (_download_engine) {
        _download_engine->set_error_callback(std::move(callback));
        return;
    }
    std::lock_guard error_lock{_error_mtx};
    _has_error_handler.store(static_cast<bool>(callback), std::memory_order_release);
    _error_callback = std::move(callback);
}

DStorageErrorRecord DStorageCommandQueue::poll_last_error() noexcept {
    if (_download_engine) { return _download_engine->poll_last_error(); }
    // Poll the native queues first, so an error that only the queue knows about
    // (its event was signaled but nobody called `Complete()`) still lands in the
    // record that is about to be popped.  Snapshot the queue pointers under
    // `exec_mtx` because `_memory_queue` can be lazily created during `Execute()`,
    // then release `exec_mtx` before `_check_queue_errors()` (which may invoke
    // the user error callback).
    ComPtr<IDStorageQueue2> file_q;
    ComPtr<IDStorageQueue2> memory_q;
    HANDLE file_ev = nullptr;
    HANDLE memory_ev = nullptr;
    {
        std::lock_guard lck{exec_mtx};
        file_q = _file_queue;
        memory_q = _memory_queue;
        file_ev = _file_error_event;
        memory_ev = _memory_error_event;
    }
    _check_queue_errors(file_q.Get(), file_ev, "file");
    _check_queue_errors(memory_q.Get(), memory_ev, "memory");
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
    std::lock_guard lck{exec_mtx};
    if (_file_queue) { _file_queue->CancelRequestsWithTag(mask, value); }
    if (_memory_queue) { _memory_queue->CancelRequestsWithTag(mask, value); }
}

DStorageQueueStatus DStorageCommandQueue::query_status() const noexcept {
    if (_download_engine) { return _download_engine->status(); }
    DStorageQueueStatus status{};
    // `available_slots` is the *smallest* free depth of the active native queues
    // and `pending_requests` the number of entries they hold (capacity - 1 - free,
    // because DirectStorage reserves one slot).
    auto accumulate = [&](IDStorageQueue2 *queue) noexcept {
        if (queue == nullptr) { return; }
        DSTORAGE_QUEUE_INFO info{};
        queue->Query(&info);
        auto capacity = static_cast<uint32_t>(info.Desc.Capacity);
        auto free_slots = static_cast<uint32_t>(info.EmptySlotCount);
        auto pending = capacity > free_slots + 1u ? capacity - 1u - free_slots : 0u;
        status.pending_requests += pending;
        status.available_slots = std::min(status.available_slots, free_slots);
    };
    {
        std::lock_guard lck{exec_mtx};
        accumulate(_file_queue.Get());
        accumulate(_memory_queue.Get());
    }
    status.pending_bytes = _pending_bytes.load(std::memory_order_relaxed);
    return status;
}

void DStorageCommandQueue::_check_queue_errors(IDStorageQueue2 *queue,
                                               HANDLE error_event,
                                               char const *name) noexcept {
    if (queue == nullptr || error_event == nullptr) { return; }
    if (WaitForSingleObject(error_event, 0u) != WAIT_OBJECT_0) { return; }
    // The record can only be retrieved while the event is signaled, and doing so
    // resets the queue's failure count (see `RetrieveErrorRecord`).
    DSTORAGE_ERROR_RECORD record{};
    queue->RetrieveErrorRecord(&record);
    if (record.FailureCount == 0u) { return; }
    auto hresult = record.FirstFailure.HResult;
    auto code = DStorageErrorDetail::dstorage_error_code_from_hresult(hresult);
    auto tag = record.FirstFailure.CommandType == DSTORAGE_COMMAND_TYPE_REQUEST
                   ? record.FirstFailure.Request.Request.CancellationTag
                   : 0u;
    auto message = luisa::format(
        "DirectStorage {} queue reported {} failed request(s); the first failure "
        "was command type {} with HRESULT 0x{:08x}.",
        name, record.FailureCount,
        static_cast<int>(record.FirstFailure.CommandType),
        static_cast<uint32_t>(hresult));
    if (code == DStorageErrorCode::Cancelled) {
        // A caller-requested cancellation (`cancel_requests()`) is reported through
        // the very same error record, with `ERROR_OPERATION_ABORTED`.  It is not a
        // failure of the stream, so it is only *recorded* (a handler, if installed,
        // sees it through `report_error`) and never abort the process.
        report_error(code, static_cast<int64_t>(static_cast<int32_t>(hresult)), tag,
                     std::move(message), record.FailureCount);
        return;
    }
    if (_has_error_handler.load(std::memory_order_acquire)) {
        // A registered handler makes the failure *recoverable*: classify it, keep
        // it in the stream's last-error slot and let the caller decide what to do.
        report_error(code, static_cast<int64_t>(static_cast<int32_t>(hresult)), tag,
                     std::move(message), record.FailureCount);
        return;
    }
    // No handler: keep the historical fail-closed diagnostic (the `--negative`
    // child-process test relies on it).
    LUISA_ERROR_WITH_LOCATION(
        "DirectStorage {} queue reported {} failed request(s); the first failure "
        "was command type {} with HRESULT 0x{:08x}.",
        name, record.FailureCount,
        static_cast<int>(record.FirstFailure.CommandType),
        static_cast<uint32_t>(hresult));
}

void DStorageCommandQueue::ExecuteThread() {
    auto PublishCompletion = [this](uint64_t frame) {
        bool changed = false;
        {
            // Publish under the mutex so a concurrent `Complete()` cannot miss
            // the wake-up (checked-then-wait pattern).
            std::lock_guard lck{_cb_mtx};
            changed = DStorageCommandQueue_detail::dstorage_publish_max(
                _executed_callback_frame, frame);
        }
        if (changed) { _cb_done_cv.notify_all(); }
    };
    auto ExecuteCallbacks = [&](CallbackWork &work) {
        // Wait for *this* submission's work on every native queue it used.
        if (work.file_fence > 0u && _file_fence) {
            device->wait_fence(_file_fence.Get(), work.file_fence);
        }
        if (work.memory_fence > 0u && _memory_fence) {
            device->wait_fence(_memory_fence.Get(), work.memory_fence);
        }
        // A failed request leaves its destination untouched (or partially
        // written), so report it before the user callbacks observe the data.
        _check_queue_errors(_file_queue.Get(), _file_error_event, "file");
        _check_queue_errors(_memory_queue.Get(), _memory_error_event, "memory");
        for (auto &&f : work.funcs) {
            f();
        }
    };
    auto ExecuteEvent = [&](LCEvent const *evt, uint64_t value) {
        // The GPU signal that published `value` is observable on the public fence
        // only; the event then advances its completion watermark (never lowering
        // it) and wakes every waiter.
        device->wait_fence(evt->fence(), value);
        evt->publish_finished(value);
        // Last touch of `evt`: give back the reference `AddEvent` took. It may
        // destroy the event, which is the retirement the frontend relies on.
        evt->release();
    };
    for (;;) {
        vstd::optional<CallbackEvent> work;
        {
            std::unique_lock lck{_cb_mtx};
            // Sleep instead of spinning: the submitting thread notifies us.
            _cb_cv.wait(lck, [this] {
                return !enabled.load(std::memory_order_acquire) ||
                       executedAllocators.length() != 0u;
            });
            work = executedAllocators.dequeue();
        }
        if (!work) {
            if (!enabled.load(std::memory_order_acquire)) { return; }
            continue;
        }
        auto frame = work->frame;
        auto value = work->value;
        work->evt.multi_visit(
            ExecuteCallbacks,
            [&](LCEvent const *evt) { ExecuteEvent(evt, value); });
        PublishCompletion(frame);
    }
}
void DStorageCommandQueue::AddEvent(LCEvent const *evt, uint64_t fenceIdx) {
    if (_download_engine) {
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
    auto curFrame = ++lastFrame;
    // Hold the event until this callback has published into it: the frontend may
    // destroy the event right after queuing the signal (see `LCEvent::_ref_count`).
    evt->retain();
    {
        std::lock_guard lck{_cb_mtx};
        DStorageCommandQueue_detail::dstorage_publish_max(_last_callback_frame, curFrame);
        executedAllocators.enqueue(evt, curFrame, fenceIdx);
    }
    _cb_cv.notify_one();
}
uint64_t DStorageCommandQueue::Execute(
    const luisa::vector<luisa::compute::DStorageCommand> &commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs) {
    if (_download_engine) {
        auto frame = _download_engine->execute(commands, std::move(funcs));
        lastFrame.store(frame, std::memory_order_release);
        return frame;
    }
    uint64_t curFrame = 0u;
    uint64_t wait_file_fence = 0u;
    uint64_t wait_memory_fence = 0u;
    {
        std::lock_guard lck{exec_mtx};
        _prune_completed_waits_locked();
        _reap_retired_repacks();
        _reap_retired_sources();
        auto resolved_wait = _resolve_wait_fence_locked();
        ID3D12Fence *wait_fence = resolved_wait.first;
        UINT64 wait_value = resolved_wait.second;
        // `IDStorageQueue3` (GPU-side fence wait) is optional: without it every
        // pending wait has to be satisfied by stalling the host before the first
        // request is enqueued.
        auto apply_host_wait_fallback = [&]() {
            if (wait_fence == nullptr ||
                !((_file_queue && !_file_queue3) || (_memory_queue && !_memory_queue3))) {
                return;
            }
            if (!_queue3_wait_warned) {
                _queue3_wait_warned = true;
                LUISA_WARNING(
                    "DirectStorage runtime does not expose IDStorageQueue3; "
                    "falling back to host fence wait for DirectStorage wait_event.");
            }
            device->wait_fence(wait_fence, wait_value);
            _pending_waits.clear();
            _wait_uncovered = false;
            wait_fence = nullptr;
            wait_value = 0u;
        };
        apply_host_wait_fallback();
        bool used_file = false;
        bool used_memory = false;
        // When a device-side fence wait is active, collect requests per native
        // queue and submit them via `IDStorageQueue3::EnqueueRequests` so the
        // GPU waits on the fence without stalling the host.  Chunk at half the
        // queue capacity so a large batch never fills the queue in one call.
        constexpr size_t kMaxEnqueueBatch = DSTORAGE_MAX_QUEUE_CAPACITY / 2u;
        vstd::vector<DSTORAGE_REQUEST> file_wait_reqs;
        vstd::vector<DSTORAGE_REQUEST> memory_wait_reqs;
        vstd::vector<luisa::vector<std::byte>> pending_repacks;
        // Sources this submission reads, retained so the caller may destroy its
        // `DStorageFile` / `DStorageHostMemory` before `synchronize()` (see
        // `RetiredFile` / `RetiredHostAlloc`).  Consecutive duplicates are
        // collapsed, so 4096 fragments of one buffer retain it exactly once.
        vstd::vector<DStorageFileImpl *> pending_files;
        vstd::vector<uint64_t> pending_host_allocs;
        auto retire_pending_repacks = [&](uint64_t fence_frame) noexcept {
            if (pending_repacks.empty()) { return; }
            std::lock_guard lck{_repack_mtx};
            for (auto &&buf : pending_repacks) {
                _retired_repacks.emplace_back(RetiredRepack{fence_frame, std::move(buf)});
            }
            pending_repacks.clear();
        };
        auto flush_wait_reqs = [&](ComPtr<IDStorageQueue3> &queue3,
                                   vstd::vector<DSTORAGE_REQUEST> &reqs) {
            if (reqs.empty()) { return; }
            // Wait before reading the source / claiming the process-global staging
            // buffer: otherwise a later-fenced request on another queue (e.g. a
            // fast memory queue) could occupy the shared staging buffer while
            // waiting on a fence that an earlier-fenced file queue must unblock.
            queue3->EnqueueRequests(
                reqs.data(),
                static_cast<UINT>(reqs.size()),
                wait_fence,
                wait_value,
                DSTORAGE_ENQUEUE_REQUEST_FLAG_FENCE_WAIT_BEFORE_SOURCE_ACCESS);
            reqs.clear();
        };
        auto enqueue_request = [&](DSTORAGE_REQUEST &request) {
            // Backlog accounting (`query_queue_status`).
            _pending_bytes.fetch_add(
                request.Options.SourceType == DSTORAGE_REQUEST_SOURCE_FILE
                    ? static_cast<uint64_t>(request.Source.File.Size)
                    : static_cast<uint64_t>(request.Source.Memory.Size),
                std::memory_order_relaxed);
            if (request.Options.SourceType == DSTORAGE_REQUEST_SOURCE_FILE) {
                if (!_file_queue) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "A file-sourced DirectStorage request was dispatched on a "
                        "memory-only stream. Create the stream with "
                        "DStorageStreamSource::FileSource or AnySource.");
                }
                used_file = true;
                _file_pending = true;
                _last_active_source = ActiveSource::File;
                if (wait_fence != nullptr) {
                    file_wait_reqs.emplace_back(request);
                    if (file_wait_reqs.size() >= kMaxEnqueueBatch) {
                        flush_wait_reqs(_file_queue3, file_wait_reqs);
                    }
                } else {
                    _file_queue->EnqueueRequest(&request);
                }
            } else {
                if (!_memory_queue) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "A memory-sourced DirectStorage request was dispatched on a "
                        "file-only stream. Create the stream with "
                        "DStorageStreamSource::MemorySource or AnySource.");
                }
                used_memory = true;
                _memory_pending = true;
                _last_active_source = ActiveSource::Memory;
                if (wait_fence != nullptr) {
                    memory_wait_reqs.emplace_back(request);
                    if (memory_wait_reqs.size() >= kMaxEnqueueBatch) {
                        flush_wait_reqs(_memory_queue3, memory_wait_reqs);
                    }
                } else {
                    _memory_queue->EnqueueRequest(&request);
                }
            }
        };
        auto check_staging = [&](size_t bytes, char const *what) {
            if (staging_buffer_size != 0u && bytes > staging_buffer_size) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION(
                    "DirectStorage request {} ({} byte(s)) exceeds the process-global "
                    "staging buffer size ({} byte(s)). Create the first DirectStorage "
                    "stream with a larger DStorageStreamOption::staging_buffer_size.",
                    what, bytes, staging_buffer_size);
            }
        };
        // Uncompressed buffer/memory copies are first *coalesced* into one
        // contiguous run and only then split into pipelined chunks.  Without
        // this, 1024 adjacent 4 KiB requests would become 1024 tiny native
        // requests (queue/notification overhead per request) instead of a
        // handful of 1..16 MiB ones.
        struct PendingRun {
            bool active{false};
            bool from_file{false};
            bool dst_is_buffer{true};
            IDStorageFile *file{nullptr};
            std::byte const *memory_base{nullptr};// base + src_offset of the run start
            size_t src_offset{0u};                // offset from the file start
            ID3D12Resource *dst_resource{nullptr};
            size_t dst_offset{0u};
            std::byte *dst_memory{nullptr};
            size_t total_bytes{0u};
            /// `DStorageReadBatchCommand::cancellation_tag()` of the descriptor
            /// that started this run (0 for the single-read form).  A run that
            /// coalesces several descriptors keeps the tag of its first one.
            uint64_t cancellation_tag{0u};
        };
        PendingRun pending{};
        // Quarter-of-staging chunks keep several staging entries in flight.
        auto pipeline_chunk = DStorageCommandQueue_detail::dstorage_pipeline_chunk_size(staging_buffer_size);
        auto chunk_limit = pipeline_chunk == 0u ? std::numeric_limits<size_t>::max() : pipeline_chunk;
        auto flush_pending = [&]() {
            if (!pending.active || pending.total_bytes == 0u) {
                pending = PendingRun{};
                return;
            }
            // DirectStorage treats `UncompressedSize == 0` as "source size" for
            // uncompressed requests, which is exactly what we want here.
            DSTORAGE_REQUEST request{};
            // Attached to every native request of the run, including the chunked
            // ones below (the struct is reused for all of them).
            request.CancellationTag = pending.cancellation_tag;
            if (pending.from_file) {
                request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                request.Source.File.Source = pending.file;
            } else {
                request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY;
            }
            if (pending.dst_is_buffer) {
                request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                request.Destination.Buffer.Resource = pending.dst_resource;
            } else {
                request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
            }
            size_t consumed = 0u;
            while (consumed < pending.total_bytes) {
                auto chunk = std::min(pending.total_bytes - consumed, chunk_limit);
                if (pending.from_file) {
                    request.Source.File.Offset = pending.src_offset + consumed;
                    request.Source.File.Size = chunk;
                } else {
                    request.Source.Memory.Source = pending.memory_base + consumed;
                    request.Source.Memory.Size = chunk;
                }
                if (pending.dst_is_buffer) {
                    request.Destination.Buffer.Offset = pending.dst_offset + consumed;
                    request.Destination.Buffer.Size = chunk;
                } else {
                    request.Destination.Memory.Buffer = pending.dst_memory + consumed;
                    request.Destination.Memory.Size = chunk;
                }
                enqueue_request(request);
                consumed += chunk;
            }
            pending = PendingRun{};
        };
        // ---- `AnySource` cross-queue ordering -------------------------------
        // `AnySource` maps onto two independent native queues, so a source switch
        // is a real WAW/RAW hazard: the memory queue may overtake the file queue
        // (or vice versa) even though both requests came from one stream in one
        // order.  Bridge the switch on the GPU with the previous queue's
        // persistent fence and make it the wait of the incoming queue; only a
        // real switch pays for it, a homogeneous stream is unaffected.
        auto bridge_source_switch = [&](bool from_file) {
            auto next = from_file ? ActiveSource::File : ActiveSource::Memory;
            // The previous command's transfer may still be coalesced in `pending`
            // (nothing has been enqueued for it yet), so the active source has to
            // account for it -- otherwise the very first switch of a submission is
            // missed and both queues end up racing without a fence.
            auto current = pending.active
                               ? (pending.from_file ? ActiveSource::File
                                                    : ActiveSource::Memory)
                               : _last_active_source;
            if (current == ActiveSource::None || current == next) {
                return;
            }
            // Everything still coalesced belongs to the previous source, and every
            // collected request has to be enqueued with the `wait_fence` that was
            // in effect when it was collected -- i.e. before it is replaced below.
            flush_pending();
            auto previous_is_file = current == ActiveSource::File;
            auto previous_pending = previous_is_file ? _file_pending : _memory_pending;
            if (!previous_pending) {
                _last_active_source = next;
                return;
            }
            auto *previous_fence = (previous_is_file ? _file_fence : _memory_fence).Get();
            auto &previous_reqs = previous_is_file ? file_wait_reqs : memory_wait_reqs;
            auto previous_used = previous_is_file ? used_file : used_memory;
            uint64_t previous_value = 0u;
            if (previous_used) {
                // The previous queue received requests in *this* `Execute()`:
                // submit them now with a fresh frame and let the incoming queue
                // wait on that frame.
                if (!previous_reqs.empty()) {
                    auto &previous_queue3 = previous_is_file ? _file_queue3 : _memory_queue3;
                    LUISA_ASSERT(previous_queue3 != nullptr,
                                 "A fence-covered DirectStorage request was collected "
                                 "without an IDStorageQueue3 to submit it.");
                    flush_wait_reqs(previous_queue3, previous_reqs);
                }
                auto bridge = ++lastFrame;
                auto &previous_queue = previous_is_file ? _file_queue : _memory_queue;
                previous_queue->EnqueueSignal(previous_fence, bridge);
                previous_queue->Submit();
                (previous_is_file ? _last_file_submitted : _last_memory_submitted)
                    .store(bridge, std::memory_order_release);
                if (previous_is_file) {
                    // The file queue has just taken this submission: its sources
                    // stay alive until `bridge` retires it.
                    _retire_file_sources(pending_files.data(), pending_files.size(), bridge);
                    pending_files.clear();
                } else {
                    _retire_host_allocs(pending_host_allocs.data(), pending_host_allocs.size(), bridge);
                    pending_host_allocs.clear();
                    retire_pending_repacks(bridge);
                }
                (previous_is_file ? used_file : used_memory) = false;
                previous_value = bridge;
            } else {
                // Already submitted by an earlier `Execute()`: wait on the frame
                // that submission signalled.
                previous_value = (previous_is_file ? _last_file_submitted : _last_memory_submitted)
                                     .load(std::memory_order_acquire);
            }
            if (previous_value != 0u) {
                if (previous_used) {
                    // The previous queue's requests were just flushed with the
                    // current `wait_fence`, and its signal can only fire after
                    // them, so `{previous_fence, bridge}` transitively covers every
                    // pending wait.  Replacing them (instead of stacking a join
                    // per switch) keeps a heavily interleaved stream cheap.
                    _pending_waits.clear();
                    _pending_waits.emplace_back(PendingWait{previous_fence, previous_value});
                } else {
                    // Already submitted by an earlier `Execute()`: keep the waits
                    // that were recorded since (an external `Wait()` or a previous
                    // bridge) and add this one, de-duplicating per fence.
                    auto existing = std::find_if(
                        _pending_waits.begin(), _pending_waits.end(),
                        [previous_fence](PendingWait const &w) noexcept {
                            return w.fence.Get() == previous_fence;
                        });
                    if (existing != _pending_waits.end()) {
                        existing->value = std::max(existing->value, previous_value);
                    } else {
                        _pending_waits.emplace_back(PendingWait{previous_fence, previous_value});
                    }
                }
                auto resolved = _resolve_wait_fence_locked();
                wait_fence = resolved.first;
                wait_value = resolved.second;
                // The wait is only attached to a native submission if the incoming
                // queue actually receives a request below; until then it counts as
                // uncovered so a `Signal()` cannot overtake it.
                if (wait_fence != nullptr) { _wait_uncovered = true; }
                apply_host_wait_fallback();
            }
            _last_active_source = next;
        };
        auto transfer_uncompressed = [&](bool dst_is_buffer,
                                         ID3D12Resource *dst_resource,
                                         size_t dst_offset,
                                         std::byte *dst_memory,
                                         size_t bytes,
                                         bool from_file,
                                         IDStorageFile *src_file,
                                         std::byte const *memory_base,
                                         size_t src_offset,
                                         uint64_t cancellation_tag) {
            if (bytes == 0u) { return; }
            auto can_extend = pending.active &&
                              pending.from_file == from_file &&
                              pending.dst_is_buffer == dst_is_buffer &&
                              pending.cancellation_tag == cancellation_tag;
            if (can_extend) {
                if (from_file) {
                    can_extend = pending.file == src_file &&
                                 pending.src_offset + pending.total_bytes == src_offset;
                } else {
                    can_extend = DStorageCommandQueue_detail::dstorage_is_adjacent(
                        pending.memory_base, pending.total_bytes, memory_base);
                }
            }
            if (can_extend) {
                if (dst_is_buffer) {
                    can_extend = pending.dst_resource == dst_resource &&
                                 pending.dst_offset + pending.total_bytes == dst_offset;
                } else {
                    can_extend = DStorageCommandQueue_detail::dstorage_is_adjacent(
                        pending.dst_memory, pending.total_bytes, dst_memory);
                }
            }
            if (can_extend) {
                pending.total_bytes += bytes;
                return;
            }
            flush_pending();
            pending.active = true;
            pending.from_file = from_file;
            pending.dst_is_buffer = dst_is_buffer;
            pending.file = src_file;
            pending.memory_base = memory_base;
            pending.src_offset = src_offset;
            pending.dst_resource = dst_resource;
            pending.dst_offset = dst_offset;
            pending.dst_memory = dst_memory;
            pending.total_bytes = bytes;
            pending.cancellation_tag = cancellation_tag;
        };
        // Memory sources usually come from one pinned range: cache the lookup so
        // a batch of requests does not take the extension lock 1024 times.
        constexpr uint64_t kNoPinnedHandle = std::numeric_limits<uint64_t>::max();
        auto pinned_cache_handle = kNoPinnedHandle;
        size_t pinned_cache_size = 0u;
        // ---- per-descriptor emission -------------------------------------
        // The body below is shared by the single-read form and by every entry of
        // a `DStorageReadBatchCommand`, so both emit exactly the same native
        // requests (coalescing, staging-size splitting and decompression
        // included).
        struct DescView {
            luisa::compute::DStorageReadCommand::Source const *source;
            luisa::compute::DStorageReadCommand::Request const *request;
            bool compressed;
            size_t transfer;
            size_t required;
            uint64_t cancellation_tag;
        };
        auto process_desc = [&](DescView const &desc) {
            auto compressed = desc.compressed;
            auto transfer = desc.transfer;
            // ---- bind the source -------------------------------------------
            size_t src_offset = 0u;
            size_t src_size = 0u;
            bool from_file = false;
            /// Opaque handle of a `MemorySource` (the host pointer on this
            /// backend), 0 for a file source.
            uint64_t memory_handle = 0u;
            std::byte const *memory_base = nullptr;
                IDStorageFile *src_file = nullptr;
                /// Set for a file source; only the repack path dereferences it.
                DStorageFileImpl *src_file_impl = nullptr;
            luisa::visit(
                [&]<typename T>(T const &s) {
                    src_offset = s.offset_bytes;
                    src_size = s.size_bytes;
                    if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::FileSource>) {
                        from_file = true;
                        if (s.handle == luisa::compute::invalid_resource_handle) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "DStorage file source is invalid (the file failed to open).");
                        }
                        auto file = reinterpret_cast<DStorageFileImpl *>(s.handle);
                        // Per-request bounds check against the real file size
                        // (mirrors the reference implementation).
                        LUISA_ASSERT(src_offset <= file->size_bytes &&
                                         src_size <= file->size_bytes - src_offset,
                                     "DStorage file source out of range: offset {} + size {} "
                                     "exceeds file size {}.",
                                     src_offset, src_size, file->size_bytes);
                          // A writable handle has no DirectStorage read handle
                          // until its upload side is actually used; open it now
                          // (this is the only point where a download-created
                          // file may initialise DirectStorage).
                          src_file = file->ensure_dstorage_file();
                          if (src_file == nullptr) [[unlikely]] {
                              LUISA_ERROR_WITH_LOCATION(
                                  "DStorage file is not readable through the "
                                  "DirectStorage path (a WriteOnly handle or a "
                                  "missing DirectStorage runtime); open it "
                                  "ReadOnly/ReadWrite to upload from it.");
                          }
                          src_file_impl = file;
                    } else {
                        memory_handle = s.handle;
                        auto base = reinterpret_cast<std::byte const *>(s.handle);
                        if (base == nullptr) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "DStorage memory source is null (the pinned-memory handle "
                                "is invalid).");
                        }
                        if (_ext != nullptr) {
                            size_t pinned = 0u;
                            if (pinned_cache_handle == s.handle) {
                                pinned = pinned_cache_size;
                            } else {
                                pinned = _ext->pinned_memory_size(s.handle);
                                pinned_cache_handle = s.handle;
                                pinned_cache_size = pinned;
                            }
                            if (pinned != 0u) {
                                LUISA_ASSERT(src_offset <= pinned &&
                                                 src_size <= pinned - src_offset,
                                             "DStorage memory source out of range: offset {} + "
                                             "size {} exceeds the pinned range {}.",
                                             src_offset, src_size, pinned);
                            }
                        }
                        memory_base = base + src_offset;
                    }
                },
                *desc.source);
            // Retain the object this request reads.  For a file that keeps the
            // `IDStorageFile` (i.e. the Windows handle) open until the submission
            // retires; for a backend-owned host range it keeps the bytes alive
            // past `free_host_memory_handle`.  A caller-pinned range
            // (`pin_memory`) is *not* retained: the caller owns those bytes.
            if (from_file) {
                if (src_file_impl != nullptr &&
                    (pending_files.empty() || pending_files.back() != src_file_impl)) {
                    src_file_impl->retain();
                    pending_files.emplace_back(src_file_impl);
                }
            } else if (memory_handle != 0u && _ext != nullptr &&
                       (pending_host_allocs.empty() ||
                        pending_host_allocs.back() != memory_handle)) {
                if (_ext->retain_host_alloc(memory_handle)) {
                    pending_host_allocs.emplace_back(memory_handle);
                }
            }
            auto init_request = [&]() {
                DSTORAGE_REQUEST req{};
                req.CancellationTag = desc.cancellation_tag;
                if (compressed) {
                    req.Options.CompressionFormat =
                        DSTORAGE_COMPRESSION_FORMAT::DSTORAGE_COMPRESSION_FORMAT_GDEFLATE;
                }
                if (from_file) {
                    req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                    req.Source.File.Source = src_file;
                } else {
                    req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY;
                    req.Source.Memory.Source = memory_base;
                }
                return req;
            };
            auto set_source_chunk = [&](DSTORAGE_REQUEST &req, size_t consumed, size_t bytes) {
                if (from_file) {
                    req.Source.File.Offset = src_offset + consumed;
                    req.Source.File.Size = bytes;
                } else {
                    req.Source.Memory.Source = memory_base + consumed;
                    req.Source.Memory.Size = bytes;
                }
            };
            // Keep the stream's order when this command switches source type on
            // an `AnySource` stream (no-op for a homogeneous stream).
            bridge_source_switch(from_file);

            // ---- host-repacked texture sources -------------------------------
            // `DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION` only accepts the D3D12
            // copyable footprint, i.e. rows aligned to
            // `dstorage_texture_row_pitch()`.  A `Tight` / `Custom` source whose
            // pitch differs is expanded into a 256B-padded staging buffer, which is
            // then submitted as a *memory* source (creating the memory queue on
            // demand for a file-only stream) and retired with the submission.
            auto emit_texture_mip = [&](TextureBase *tex, uint32_t level,
                                        luisa::compute::PixelStorage storage,
                                        uint32_t const *box_offset, uint32_t const *box_size,
                                        luisa::compute::DStorageTextureLayout layout,
                                        uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes,
                                        size_t &consumed) {
                using namespace luisa::compute;
                auto region = luisa::make_uint3(box_size[0], box_size[1], box_size[2]);
                auto dx_pitch = dstorage_texture_row_pitch(storage, region.x);
                auto block_rows = dstorage_texture_row_count(storage, region.y);
                auto eff_pitch = dstorage_texture_effective_row_pitch(
                    storage, region.x, layout, row_pitch_bytes);
                auto eff_slice = dstorage_texture_effective_slice_pitch(
                    storage, region.xy(), layout, row_pitch_bytes, slice_pitch_bytes);
                auto needed = dstorage_texture_source_size(
                    storage, region, layout, row_pitch_bytes, slice_pitch_bytes);
                if (consumed > src_size || needed > src_size - consumed) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "DStorage texture source is too small: {} byte(s) available, but the "
                        "layout {} description of a {}x{}x{} region needs {} byte(s) starting at "
                        "offset {}. Lay out texture sources with dstorage_texture_source_size(), "
                        "or use a buffer destination.",
                        src_size, luisa::to_underlying(layout), region.x, region.y, region.z,
                        needed, consumed);
                }
                auto make_box = [&](uint32_t top, uint32_t bottom,
                                    uint32_t front, uint32_t back) noexcept {
                    D3D12_BOX box{};
                    box.left = box_offset[0];
                    box.top = top;
                    box.front = front;
                    box.right = box_offset[0] + box_size[0];
                    box.bottom = bottom;
                    box.back = back;
                    return box;
                };
                if (eff_pitch == dx_pitch && eff_slice == dx_pitch * block_rows) {
                    // Zero-copy: the source already is the D3D12 copyable footprint.
                    // A region larger than the staging buffer is split below (one
                    // native request per staging-sized run of block rows), so only
                    // the sub-regions have to fit.
                    flush_pending();
                    auto request = init_request();
                    request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION;
                    request.Destination.Texture.Resource = tex->GetResource();
                    request.Destination.Texture.SubresourceIndex = level;
                    dstorage_split_texture_region(
                        storage, box_offset, box_size, staging_buffer_size, _texture_sub_regions);
                    for (auto const &sub : _texture_sub_regions.as_span<DStorageTextureSubRegion>()) {
                        request.Destination.Texture.Region = make_box(
                            sub.offset[1], sub.offset[1] + sub.size[1],
                            sub.offset[2], sub.offset[2] + sub.size[2]);
                        set_source_chunk(request, consumed, sub.source_bytes);
                        enqueue_request(request);
                        consumed += sub.source_bytes;
                    }
                    return;
                }
                // Slow path: read the source rows and re-pitch them to 256 bytes.
                flush_pending();
                auto tight_row = dstorage_texture_tight_row_pitch(storage, region.x);
                auto slice_bytes = dx_pitch * block_rows;
                luisa::vector<std::byte> tight;
                luisa::vector_resize(tight, needed);
                if (from_file) {
                    if (src_file_impl == nullptr ||
                        !dstorage_read_file_range(src_file_impl->wide_path,
                                                  src_offset + consumed,
                                                  tight.data(), needed)) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "Failed to read {} byte(s) at offset {} of the DirectStorage file for "
                            "a host-side texture repack (a Tight/Custom source whose rows are not "
                            "256-byte aligned cannot be handed to DirectStorage directly).",
                            needed, src_offset + consumed);
                    }
                } else if (needed != 0u) {
                    std::memcpy(tight.data(), memory_base + consumed, needed);
                }
                luisa::vector<std::byte> repacked;
                luisa::vector_resize(repacked, slice_bytes * region.z);
                std::memset(repacked.data(), 0, repacked.size());
                for (auto z = 0u; z < region.z; z++) {
                    auto *src_slice = tight.data() + static_cast<size_t>(z) * eff_slice;
                    auto *dst_slice = repacked.data() + static_cast<size_t>(z) * slice_bytes;
                    for (auto y = 0u; y < block_rows; y++) {
                        std::memcpy(dst_slice + y * dx_pitch,
                                    src_slice + static_cast<size_t>(y) * eff_pitch,
                                    tight_row);
                    }
                }
                if (!_memory_queue && !_ensure_memory_queue_locked()) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "Cannot create the DirectStorage memory queue required to upload a "
                        "host-repacked texture source (Tight/Custom layout).");
                }
                // The repack is memory sourced, so it has to be ordered after the
                // work already in flight on the file queue.
                bridge_source_switch(false);
                // One request per (slice, run of block rows), so every request's
                // source stays below the staging buffer size.
                auto rows_per_request = block_rows;
                if (staging_buffer_size != 0u && dx_pitch != 0u) {
                    rows_per_request = std::max<size_t>(1u, staging_buffer_size / dx_pitch);
                    rows_per_request = std::min(rows_per_request, block_rows);
                }
                auto block_height = luisa::compute::dstorage_texture_block_size(storage).y;
                auto memory_request = DSTORAGE_REQUEST{};
                memory_request.CancellationTag = desc.cancellation_tag;
                memory_request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY;
                memory_request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION;
                memory_request.Destination.Texture.Resource = tex->GetResource();
                memory_request.Destination.Texture.SubresourceIndex = level;
                auto *repacked_base = repacked.data();
                for (auto z = 0u; z < region.z; z++) {
                    for (auto y = 0u; y < block_rows; y += rows_per_request) {
                        auto rows = std::min<size_t>(rows_per_request, block_rows - y);
                        auto top = box_offset[1] + static_cast<uint32_t>(y) * block_height;
                        auto bottom = std::min(
                            box_offset[1] + box_size[1],
                            box_offset[1] + static_cast<uint32_t>(y + rows) * block_height);
                        memory_request.Destination.Texture.Region = make_box(
                            top, bottom, box_offset[2] + z, box_offset[2] + z + 1u);
                        memory_request.Source.Memory.Source =
                            repacked_base + static_cast<size_t>(z) * slice_bytes + y * dx_pitch;
                        memory_request.Source.Memory.Size = rows * dx_pitch;
                        enqueue_request(memory_request);
                    }
                }
                // The GPU reads this buffer asynchronously: keep it alive until the
                // memory queue's fence covers the exact frame signalled for this
                // submission (either a mid-Execute bridge or curFrame at submit).
                pending_repacks.emplace_back(std::move(repacked));
                consumed += needed;
            };

            // ---- bind the destination and emit requests ---------------------
            luisa::visit(
                [&]<typename T>(T const &dst) {
                    if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::BufferRequest>) {
                        auto *buffer = reinterpret_cast<Buffer *>(dst.handle);
                        if (compressed) {
                            flush_pending();
                            auto request = init_request();
                            // Compressed requests are *not* byte-sliceable: the
                            // source is one contiguous compressed blob and the
                            // destination gets the whole decompressed payload.
                            // `UncompressedSize` is the number of bytes written,
                            // so `Destination.Buffer.Size` is that same value
                            // ("number of bytes to write to the destination").
                            auto uncompressed = dst.size_bytes;
                            check_staging(uncompressed, "uncompressed size");
                            check_staging(src_size, "source size");
                            request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                            request.Destination.Buffer.Resource = buffer->GetResource();
                            request.Destination.Buffer.Offset = dst.offset_bytes;
                            request.Destination.Buffer.Size = uncompressed;
                            request.UncompressedSize = static_cast<UINT32>(uncompressed);
                            set_source_chunk(request, 0u, src_size);
                            enqueue_request(request);
                        } else {
                            transfer_uncompressed(
                                true, buffer->GetResource(), dst.offset_bytes, nullptr,
                                transfer, from_file, src_file, memory_base, src_offset,
                                desc.cancellation_tag);
                        }
                    } else if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::TextureRequest>) {
                        flush_pending();
                        auto *tex = reinterpret_cast<TextureBase *>(dst.handle);
                        if (compressed) {
                            // A compressed source is one contiguous GDeflate blob whose
                            // decompressed layout is the D3D12 copyable footprint, so the
                            // hardware decompressor can only scatter the 256-byte pitch.
                            if (dst.layout != luisa::compute::DStorageTextureLayout::RowPitchAligned256) [[unlikely]] {
                                LUISA_ERROR_WITH_LOCATION(
                                    "A compressed DirectStorage texture request must use "
                                    "DStorageTextureLayout::RowPitchAligned256 (the only layout the "
                                    "hardware decompressor can scatter); got layout {}.",
                                    luisa::to_underlying(dst.layout));
                            }
                            auto region = luisa::make_uint3(dst.size[0], dst.size[1], dst.size[2]);
                            auto padded = luisa::compute::dstorage_texture_source_size(dst.storage, region);
                            check_staging(src_size, "compressed source size");
                            check_staging(padded, "uncompressed size");
                            auto request = init_request();
                            request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION;
                            request.Destination.Texture.Resource = tex->GetResource();
                            request.Destination.Texture.SubresourceIndex = dst.level;
                            request.Destination.Texture.Region = D3D12_BOX{
                                dst.offset[0], dst.offset[1], dst.offset[2],
                                dst.offset[0] + dst.size[0],
                                dst.offset[1] + dst.size[1],
                                dst.offset[2] + dst.size[2]};
                            request.UncompressedSize = static_cast<UINT32>(padded);
                            set_source_chunk(request, 0u, src_size);
                            enqueue_request(request);
                        } else {
                            size_t consumed = 0u;
                            emit_texture_mip(tex, dst.level, dst.storage,
                                             dst.offset, dst.size,
                                             dst.layout, dst.row_pitch_bytes,
                                             dst.slice_pitch_bytes, consumed);
                        }

                    } else if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::MultiSubresourceTextureRequest>) {
                        flush_pending();
                        auto *tex = reinterpret_cast<TextureBase *>(dst.handle);
                        if (compressed) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "The DX DirectStorage path cannot decompress a "
                                "MultiSubresourceTextureRequest: the hardware decompressor writes "
                                "one contiguous D3D12 footprint, not a packed mip chain. Issue one "
                                "compressed TextureRequest per mip level instead.");
                        }
                        auto base = luisa::make_uint3(dst.base_size[0], dst.base_size[1], dst.base_size[2]);
                        auto consumed = size_t{0u};
                        auto const end_level = dst.first_level + dst.level_count;
                        for (auto level = dst.first_level; level < end_level; level++) {
                            auto mip = dstorage_mip_size(base, level);
                            uint32_t mip_offset[3] = {0u, 0u, 0u};
                            uint32_t mip_extent[3] = {mip.x, mip.y, mip.z};
                            emit_texture_mip(tex, level, dst.storage, mip_offset, mip_extent,
                                             dst.layout, 0u, 0u, consumed);
                        }
                    } else if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::SparseTileRequest>) {
                        flush_pending();
                        if (compressed) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "The DX DirectStorage path cannot decompress into sparse tiles; "
                                "upload the tiles uncompressed.");
                        }
                        auto tiles = static_cast<size_t>(dst.tile_count[0]) *
                                     static_cast<size_t>(dst.tile_count[1]) *
                                     static_cast<size_t>(dst.tile_count[2]);
                        if (tiles == 0u) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "A DStorage SparseTileRequest must cover at least one tile.");
                        }
                        auto source_bytes = tiles * luisa::compute::dstorage_sparse_tile_size;
                        if (src_size < source_bytes) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "DStorage sparse tile source is too small: {} byte(s) available, "
                                "but {} 64 KiB tile(s) need {} byte(s).",
                                src_size, tiles, source_bytes);
                        }
                        check_staging(source_bytes, "sparse tile batch");
                        auto *tex = reinterpret_cast<TextureBase *>(dst.handle);
                        auto request = init_request();
                        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_TILES;
                        request.Destination.Tiles.Resource = tex->GetResource();
                        request.Destination.Tiles.TiledRegionStartCoordinate =
                            D3D12_TILED_RESOURCE_COORDINATE{
                                dst.tile_offset[0], dst.tile_offset[1], dst.tile_offset[2], dst.level};
                        D3D12_TILE_REGION_SIZE tile_region{};
                        tile_region.NumTiles = static_cast<UINT>(tiles);
                        tile_region.UseBox = TRUE;
                        tile_region.Width = dst.tile_count[0];
                        tile_region.Height = static_cast<UINT16>(dst.tile_count[1]);
                        tile_region.Depth = static_cast<UINT16>(dst.tile_count[2]);
                        request.Destination.Tiles.TileRegionSize = tile_region;
                        set_source_chunk(request, 0u, source_bytes);
                        enqueue_request(request);
                    } else {// MemoryRequest
                        auto *data = static_cast<std::byte *>(dst.data);
                        if (data == nullptr) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION("DStorage memory destination is null.");
                        }
                        if (compressed) {
                            flush_pending();
                            auto request = init_request();
                            auto uncompressed = dst.size_bytes;
                            request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
                            request.Destination.Memory.Buffer = data;
                            request.Destination.Memory.Size = uncompressed;
                            request.UncompressedSize = static_cast<UINT32>(uncompressed);
                            set_source_chunk(request, 0u, src_size);
                            enqueue_request(request);
                        } else {
                            transfer_uncompressed(
                                false, nullptr, 0u, data,
                                transfer, from_file, src_file, memory_base, src_offset,
                                desc.cancellation_tag);
                        }
                    }
                },
                *desc.request);
        };
        for (auto const &i : commands) {
            if (!DStorageCommandQueue_detail::dstorage_is_read_command(i)) [[unlikely]] {
                if (DStorageCommandQueue_detail::dstorage_is_write_command(i)) {
                    // Fail loudly: this backend has no download engine, and a write must
                    // never be reinterpreted as (or silently dropped like) a read.
                    LUISA_ERROR_WITH_LOCATION(
                        "DStorage write commands (DStorageWriteCommand / "
                        "DStorageWriteBatchCommand) are not supported by this DirectX "
                        "backend; only DStorageReadCommand / DStorageReadBatchCommand can "
                        "be submitted to a DirectStorage stream here.");
                }
                LUISA_ERROR_WITH_LOCATION("Only DStorage commands are allowed in this stream.");
            }
            if (luisa::compute::dstorage_command_kind(i) ==
                luisa::compute::DStorageCommandKind::Read) {
                auto cmd = &luisa::get<luisa::compute::DStorageReadCommand>(i);
                process_desc(DescView{
                    .source = &cmd->source(),
                    .request = &cmd->request(),
                    .compressed = cmd->is_compressed(),
                    .transfer = cmd->effective_transfer_size(),
                    .required = cmd->required_source_size_bytes(),
                    .cancellation_tag = cmd->cancellation_tag()});
            } else {
                auto cmd = &luisa::get<luisa::compute::DStorageReadBatchCommand>(i);
                auto requests = cmd->requests();
                auto tag = cmd->cancellation_tag();
                // `UnorderedDestinations` promises disjoint destinations, so a
                // homogeneous file -> buffer batch may be reordered by source
                // offset.  That is what lets `PendingRun` coalesce adjacent
                // reads of the same file even when the caller submitted them
                // shuffled (e.g. one fragment per 4 KiB page in reverse order),
                // turning thousands of tiny native requests into a handful of
                // sequential ones.  Any other batch keeps the caller's order.
                vstd::vector<size_t> order;
                bool reordered = false;
                if (cmd->unordered_destinations() && requests.size() > 1u) {
                    auto homogeneous = true;
                    for (auto &&desc : requests) {
                        if (desc.is_compressed() || desc.file_source() == nullptr ||
                            desc.buffer_request() == nullptr) {
                            homogeneous = false;
                            break;
                        }
                    }
                    if (homogeneous) {
                        order.resize(requests.size());
                        for (size_t k = 0u; k < requests.size(); k++) {
                            order[k] = k;
                        }
                        std::stable_sort(
                            order.begin(), order.end(),
                            [&requests](size_t a, size_t b) noexcept {
                                auto *fa = requests[a].file_source();
                                auto *fb = requests[b].file_source();
                                if (fa->handle != fb->handle) {
                                    return fa->handle < fb->handle;
                                }
                                return fa->offset_bytes < fb->offset_bytes;
                            });
                        reordered = true;
                    }
                }
                auto emit = [&](size_t k) {
                    auto &&desc = requests[k];
                    process_desc(DescView{
                        .source = &desc.source,
                        .request = &desc.request,
                        .compressed = desc.is_compressed(),
                        .transfer = desc.effective_transfer_size(),
                        .required = desc.required_source_size_bytes(),
                        .cancellation_tag = tag});
                };
                if (reordered) {
                    for (auto k : order) { emit(k); }
                } else {
                    for (size_t k = 0u; k < requests.size(); k++) { emit(k); }
                }
        }
          }
        flush_pending();
        if (wait_fence != nullptr) {
            flush_wait_reqs(_file_queue3, file_wait_reqs);
            flush_wait_reqs(_memory_queue3, memory_wait_reqs);
            if (used_file || used_memory) {
                _wait_uncovered = false;
            }
        }
        // Frames are assigned *before* signalling so the values written into the
        // D3D12 fences are strictly monotonic.
        curFrame = ++lastFrame;
        if (used_file) {
            _file_queue->EnqueueSignal(_file_fence.Get(), curFrame);
            _file_queue->Submit();
            _last_file_submitted.store(curFrame, std::memory_order_release);
            _retire_file_sources(pending_files.data(), pending_files.size(), curFrame);
            pending_files.clear();
        }
        if (used_memory) {
            _memory_queue->EnqueueSignal(_memory_fence.Get(), curFrame);
            _memory_queue->Submit();
            _last_memory_submitted.store(curFrame, std::memory_order_release);
            retire_pending_repacks(curFrame);
            _retire_host_allocs(pending_host_allocs.data(), pending_host_allocs.size(), curFrame);
            pending_host_allocs.clear();
        }
        // Defensive: a retained source that no submission carries can never
        // retire, so the reference is given back instead of leaking it.
        for (auto *file : pending_files) { file->release(); }
        pending_files.clear();
        for (auto handle : pending_host_allocs) { _ext->release_host_alloc(handle); }
        pending_host_allocs.clear();
        wait_file_fence = _last_file_submitted.load(std::memory_order_relaxed);
        wait_memory_fence = _last_memory_submitted.load(std::memory_order_relaxed);
    }
    // Fast path: nothing to run, so the callback thread is not involved at all.
    if (funcs.empty()) { return curFrame; }
    {
        CallbackWork work;
        work.file_fence = wait_file_fence;
        work.memory_fence = wait_memory_fence;
        work.funcs = std::move(funcs);
        std::lock_guard lck{_cb_mtx};
        DStorageCommandQueue_detail::dstorage_publish_max(_last_callback_frame, curFrame);
        executedAllocators.enqueue(std::move(work), curFrame, 0u);
    }
    _cb_cv.notify_one();
    return curFrame;
}
void DStorageCommandQueue::Complete(uint64_t fence) {
    if (_download_engine) {
        _download_engine->complete(fence);
        return;
    }
    // Wait for the native queues directly on their persistent fences: no Win32
    // event, no worker-thread hop.
    if (_file_fence) {
        auto f_submitted = _last_file_submitted.load(std::memory_order_acquire);
        auto f_target = std::min(fence, f_submitted);
        if (f_target > 0u) {
            device->wait_fence(_file_fence.Get(), f_target);
        }
        // A failed request leaves its destination untouched; report it instead of
        // letting the caller read uninitialized data.
        _check_queue_errors(_file_queue.Get(), _file_error_event, "file");
    }
    if (_memory_fence) {
        auto m_submitted = _last_memory_submitted.load(std::memory_order_acquire);
        auto m_target = std::min(fence, m_submitted);
        if (m_target > 0u) {
            device->wait_fence(_memory_fence.Get(), m_target);
        }
        _check_queue_errors(_memory_queue.Get(), _memory_error_event, "memory");
    }
    if (_join_fence) {
        auto j_submitted = _last_join_submitted.load(std::memory_order_acquire);
        if (j_submitted > 0u) {
            device->wait_fence(_join_fence.Get(), j_submitted);
        }
    }
    // Reap eagerly: after `stream << synchronize()` every retained file handle
    // and every retired host allocation is gone, so a temporary file can be
    // deleted from disk right away (Windows refuses to delete an open file).
    _reap_retired_sources();
    // ... and for the callbacks / timeline events queued up to `fence`.
    auto cb_target = std::min(fence, _last_callback_frame.load(std::memory_order_acquire));
    if (cb_target > 0u &&
        _executed_callback_frame.load(std::memory_order_acquire) < cb_target) {
        std::unique_lock lck{_cb_mtx};
        _cb_done_cv.wait(lck, [this, cb_target] {
            return _executed_callback_frame.load(std::memory_order_acquire) >= cb_target;
        });
    }
    if (fence >= lastFrame.load(std::memory_order_acquire)) {
        // Every submitted batch has completed, so no native queue holds
        // uncovered work any more (`Signal` uses these flags to decide which
        // queues a fence must be enqueued on).  Any dangling `Wait()` with no
        // following request is satisfied here so `synchronize()` observes it.
        vstd::vector<PendingWait> dangling_waits;
        {
            std::lock_guard lck{exec_mtx};
            if (fence >= lastFrame.load(std::memory_order_relaxed)) {
                _file_pending = false;
                _memory_pending = false;
                // Nothing is in flight any more.
                _pending_bytes.store(0u, std::memory_order_relaxed);
                // Nothing is in flight any more, so the next request starts a new
                // "active source" epoch and needs no cross-queue bridge.
                _last_active_source = ActiveSource::None;
                _prune_completed_waits_locked();
                _reap_retired_repacks();
                if (_wait_uncovered && !_pending_waits.empty()) {
                    dangling_waits = std::move(_pending_waits);
                    _pending_waits.clear();
                    _wait_uncovered = false;
                }
            }
        }
        for (auto const &w : dangling_waits) {
            device->wait_fence(w.fence.Get(), w.value);
        }
    }
}
void DStorageCommandQueue::Complete() {
    Complete(lastFrame);
}
void DStorageCommandQueue::_ensure_join_queue_locked() {
    if (_join_queue) { return; }
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
    desc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    desc.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
    ThrowIfFailed(device->device->CreateCommandQueue(
        &desc, IID_PPV_ARGS(_join_queue.GetAddressOf())));
    ThrowIfFailed(device->device->CreateFence(
        0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(_join_fence.GetAddressOf())));
}
void DStorageCommandQueue::_prune_completed_waits_locked() {
    for (size_t i = 0u; i < _pending_waits.size();) {
        auto completed = _pending_waits[i].fence->GetCompletedValue();
        if (completed != std::numeric_limits<UINT64>::max() &&
            completed >= _pending_waits[i].value) {
            _pending_waits[i] = std::move(_pending_waits.back());
            _pending_waits.pop_back();
        } else {
            ++i;
        }
    }
    if (_pending_waits.empty()) {
        _wait_uncovered = false;
    }
}
std::pair<ID3D12Fence *, UINT64> DStorageCommandQueue::_resolve_wait_fence_locked() {
    if (_pending_waits.empty()) {
        return {nullptr, 0u};
    }
    if (_pending_waits.size() == 1u) {
        return {_pending_waits[0].fence.Get(), _pending_waits[0].value};
    }
    _ensure_join_queue_locked();
    for (auto const &w : _pending_waits) {
        ThrowIfFailed(_join_queue->Wait(w.fence.Get(), w.value));
    }
    auto join_val = _last_join_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    ThrowIfFailed(_join_queue->Signal(_join_fence.Get(), join_val));
    _pending_waits.clear();
    _pending_waits.emplace_back(PendingWait{_join_fence, join_val});
    return {_join_fence.Get(), join_val};
}
DStorageCommandQueue::DStorageCommandQueue(DxDStorageState *ext,
                                           IDStorageFactory *factory,
                                           Device *device,
                                           luisa::compute::DStorageStreamSource source,
                                           size_t staging_buffer_size,
                                           luisa::compute::DStoragePriority priority,
                                           uint32_t queue_capacity)
    : CmdQueueBase(device, CmdQueueTag::DStorage),
      _ext{ext},
      _source_hint{source},
      thd([this] { ExecuteThread(); }) {
    this->staging_buffer_size = staging_buffer_size;
    // Kept so a host-repacked texture source (see `RetiredRepack`) can create the
    // memory queue on demand, even on a file-only stream.
    _factory = factory;
    // Map the portable priority onto the DirectStorage scale.
    auto native_priority = [priority]() noexcept {
        switch (priority) {
            case luisa::compute::DStoragePriority::Low: return DSTORAGE_PRIORITY_LOW;
            case luisa::compute::DStoragePriority::High: return DSTORAGE_PRIORITY_HIGH;
            case luisa::compute::DStoragePriority::Realtime: return DSTORAGE_PRIORITY_REALTIME;
            case luisa::compute::DStoragePriority::Normal:
            default: return DSTORAGE_PRIORITY_NORMAL;
        }
    }();
    // 0 means "backend default"; an explicit request is clamped into the range
    // DirectStorage accepts (a smaller/larger value would fail CreateQueue).
    auto native_capacity = [queue_capacity]() noexcept -> UINT16 {
        if (queue_capacity == 0u) { return DSTORAGE_MAX_QUEUE_CAPACITY; }
        // Clamp in 32 bits first so a huge request cannot wrap around, then
        // narrow (the value is inside the UINT16 range afterwards).
        auto clamped = std::clamp<UINT32>(queue_capacity,
                                          DSTORAGE_MIN_QUEUE_CAPACITY,
                                          DSTORAGE_MAX_QUEUE_CAPACITY);
        return static_cast<UINT16>(clamped);
    }();
    _native_priority = native_priority;
    _native_capacity = native_capacity;
    auto create_queue = [&](DSTORAGE_REQUEST_SOURCE_TYPE type,
                            ComPtr<IDStorageQueue2> &queue,
                            ComPtr<IDStorageQueue3> &queue3,
                            ComPtr<ID3D12Fence> &fence,
                            HANDLE &error_event) {
        DSTORAGE_QUEUE_DESC queue_desc{
            .SourceType = type,
            .Capacity = native_capacity,
            .Priority = native_priority,
            .Device = device->device.Get()};
        ThrowIfFailed(factory->CreateQueue(&queue_desc, IID_PPV_ARGS(queue.GetAddressOf())));
        (void)queue.As(&queue3);
        // One persistent fence per queue: `Execute` signals it with the
        // submission frame instead of creating a Win32 event per submit.
        ThrowIfFailed(device->device->CreateFence(
            0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(fence.GetAddressOf())));
        // Cache the queue's error event: the caller owns the returned handle
        // ("Call CloseHandle after the title no longer needs the event"), so it is
        // closed in the destructor.  Polling it costs one `WaitForSingleObject`
        // with a zero timeout instead of a per-submission API call.
        error_event = queue->GetErrorEvent();
    };
    switch (source) {
        case DStorageStreamSource::FileSource:
            create_queue(DSTORAGE_REQUEST_SOURCE_FILE, _file_queue, _file_queue3,
                         _file_fence, _file_error_event);
            break;
        case DStorageStreamSource::MemorySource:
            create_queue(DSTORAGE_REQUEST_SOURCE_MEMORY, _memory_queue, _memory_queue3,
                         _memory_fence, _memory_error_event);
            break;
        case DStorageStreamSource::AnySource:
            create_queue(DSTORAGE_REQUEST_SOURCE_FILE, _file_queue, _file_queue3,
                         _file_fence, _file_error_event);
            create_queue(DSTORAGE_REQUEST_SOURCE_MEMORY, _memory_queue, _memory_queue3,
                         _memory_fence, _memory_error_event);
            break;
        default:
            LUISA_ERROR("Unsupported DirectStorage source type.");
            break;
    }
}
DStorageCommandQueue::DStorageCommandQueue(
    DxDStorageState *ext, Device *device,
    const DStorageStreamOption &option,
    const DStorageConfig &config) noexcept
    : CmdQueueBase(device, CmdQueueTag::DStorage),
      _ext{ext},
      _source_hint{option.source},
      thd([this] { ExecuteThread(); }) {
    // No factory, no IDStorageQueue, no `_set_config`, no staging-buffer call:
    // a download stream is a D3D12 COPY queue plus Win32 output.
    staging_buffer_size = 0u;
    _download_engine = luisa::make_unique<DxDownloadEngine>(
        device, this, ext, option, config);
    if (!_download_engine->valid()) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to create the D3D12 readback engine of a DirectStorage "
            "download stream.");
        _download_engine.reset();
    }
}

void DStorageCommandQueue::_retire_file_sources(DStorageFileImpl *const *files,
                                                size_t count,
                                                uint64_t fence_frame) noexcept {
    if (count == 0u || fence_frame == 0u) { return; }
    std::lock_guard lck{_retire_mtx};
    for (auto i = size_t{0u}; i < count; i++) {
        _retired_files.emplace_back(RetiredFile{fence_frame, files[i]});
    }
}

void DStorageCommandQueue::_retire_host_allocs(const uint64_t *handles, size_t count,
                                               uint64_t fence_frame) noexcept {
    if (count == 0u || fence_frame == 0u) { return; }
    std::lock_guard lck{_retire_mtx};
    for (auto i = size_t{0u}; i < count; i++) {
        _retired_host_allocs.emplace_back(RetiredHostAlloc{fence_frame, handles[i]});
    }
}

void DStorageCommandQueue::_reap_retired_sources() noexcept {
    // `GetCompletedValue` reports UINT64_MAX when the device was removed; treating
    // that as "nothing retired" keeps the references until the destructor.
    constexpr auto kIncomplete = std::numeric_limits<UINT64>::max();
    auto completed_on = [](ID3D12Fence *fence) noexcept -> uint64_t {
        if (fence == nullptr) { return 0u; }
        auto value = fence->GetCompletedValue();
        return value == kIncomplete ? 0u : value;
    };
    vstd::vector<DStorageFileImpl *> files_to_release;
    vstd::vector<uint64_t> allocs_to_release;
    {
        std::lock_guard lck{_retire_mtx};
        if (_retired_files.empty() && _retired_host_allocs.empty()) { return; }
        auto const file_completed = _retired_files.empty() ? 0u : completed_on(_file_fence.Get());
        auto const memory_completed = _retired_host_allocs.empty() ? 0u : completed_on(_memory_fence.Get());
        for (auto i = _retired_files.size(); i-- > 0u;) {
            if (file_completed >= _retired_files[i].fence_frame) {
                files_to_release.emplace_back(_retired_files[i].file);
                _retired_files[i] = _retired_files.back();
                _retired_files.pop_back();
            }
        }
        for (auto i = _retired_host_allocs.size(); i-- > 0u;) {
            if (memory_completed >= _retired_host_allocs[i].fence_frame) {
                allocs_to_release.emplace_back(_retired_host_allocs[i].handle);
                _retired_host_allocs[i] = _retired_host_allocs.back();
                _retired_host_allocs.pop_back();
            }
        }
    }
    // Release outside `_retire_mtx` so closing Win32 handles or locking
    // `_ext->_pinned_mtx` never nests inside the graveyard lock.
    for (auto *file : files_to_release) {
        if (file != nullptr) { file->release(); }
    }
    if (_ext != nullptr) {
        for (auto handle : allocs_to_release) {
            _ext->release_host_alloc(handle);
        }
    }
}

void DStorageCommandQueue::_release_all_retired_sources() noexcept {
    vstd::vector<RetiredFile> files;
    vstd::vector<RetiredHostAlloc> allocs;
    {
        std::lock_guard lck{_retire_mtx};
        files = std::move(_retired_files);
        allocs = std::move(_retired_host_allocs);
        _retired_files.clear();
        _retired_host_allocs.clear();
    }
    for (auto const &entry : files) {
        if (entry.file != nullptr) { entry.file->release(); }
    }
    if (_ext != nullptr) {
        for (auto const &entry : allocs) {
            _ext->release_host_alloc(entry.handle);
        }
    }
}

void DStorageCommandQueue::_reap_retired_repacks() noexcept {
    // A repacked source may only be released once the memory queue finished the
    // submission it was enqueued with.
    auto completed = uint64_t{0u};
    if (auto *fence = _memory_fence.Get(); fence != nullptr) {
        completed = fence->GetCompletedValue();
    }
    if (completed == 0u || completed == std::numeric_limits<UINT64>::max()) { return; }
    std::lock_guard lck{_repack_mtx};
    for (auto i = _retired_repacks.size(); i-- > 0u;) {
        if (completed >= _retired_repacks[i].fence_frame) {
            _retired_repacks[i] = std::move(_retired_repacks.back());
            _retired_repacks.pop_back();
        }
    }
}

bool DStorageCommandQueue::_ensure_memory_queue_locked() {
    if (_memory_queue) { return true; }
    if (_factory == nullptr || device == nullptr || device->device == nullptr) {
        return false;
    }
    DSTORAGE_QUEUE_DESC queue_desc{
        .SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY,
        .Capacity = _native_capacity,
        .Priority = _native_priority,
        .Device = device->device.Get()};
    if (FAILED(_factory->CreateQueue(&queue_desc, IID_PPV_ARGS(_memory_queue.GetAddressOf())))) {
        _memory_queue.Reset();
        return false;
    }
    (void)_memory_queue.As(&_memory_queue3);
    if (FAILED(device->device->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                           IID_PPV_ARGS(_memory_fence.GetAddressOf())))) {
        _memory_queue.Reset();
        _memory_queue3.Reset();
        _memory_fence.Reset();
        return false;
    }
    _memory_error_event = _memory_queue->GetErrorEvent();
    return true;
}

void DStorageCommandQueue::_add_pending_wait_locked(ID3D12Fence *fence, UINT64 value) {
    if (fence == nullptr || value == 0u) { return; }
    for (auto &w : _pending_waits) {
        if (w.fence.Get() == fence) {
            if (value > w.value) { w.value = value; }
            _wait_uncovered = true;
            return;
        }
    }
    _pending_waits.emplace_back(PendingWait{fence, value});
    _wait_uncovered = true;
}
void DStorageCommandQueue::_signal_join_locked(ID3D12Fence *fence, UINT64 value) {
    _ensure_join_queue_locked();
    ThrowIfFailed(_join_queue->Signal(fence, value));
    auto join_val = _last_join_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    ThrowIfFailed(_join_queue->Signal(_join_fence.Get(), join_val));
}
void DStorageCommandQueue::SignalAfterWait(ID3D12Fence *fence, UINT64 value,
                                           ID3D12Fence *wait_fence, UINT64 wait_value,
                                           ID3D12Fence *mirror_fence,
                                           UINT64 mirror_value) {
    if (fence == nullptr) { return; }
    if (_download_engine) [[unlikely]] {
        // A download stream has no GPU timeline: a host publication goes through
        // `DxDownloadEngine::publish_event`, never through a queue signal.
        _download_engine->signal(fence, value);
        return;
    }
    std::lock_guard lck{exec_mtx};
    _prune_completed_waits_locked();
    if (wait_fence != nullptr && wait_value != 0u &&
        wait_fence->GetCompletedValue() < wait_value) {
        _add_pending_wait_locked(wait_fence, wait_value);
    }
    auto file = _file_pending;
    auto memory = _memory_pending;
    auto has_uncovered_wait = _wait_uncovered && !_pending_waits.empty();
    if (has_uncovered_wait) {
        // Join everything that has to precede this signal on the GPU: the native
        // queues that still hold work, every recorded wait (including the one added
        // above) and the fence of a join that already occurred.  Doing all of this
        // under one `exec_mtx` acquisition is what makes the wait belong to *this*
        // signal.
        _ensure_join_queue_locked();
        if (file && _file_fence) {
            auto f = _last_file_submitted.load(std::memory_order_acquire);
            if (f > 0u) { ThrowIfFailed(_join_queue->Wait(_file_fence.Get(), f)); }
        }
        if (memory && _memory_fence) {
            auto m = _last_memory_submitted.load(std::memory_order_acquire);
            if (m > 0u) { ThrowIfFailed(_join_queue->Wait(_memory_fence.Get(), m)); }
        }
        for (auto const &w : _pending_waits) {
            if (device->device_settings &&
                device->device_settings->WaitFence(_join_queue.Get(), w.fence.Get(),
                                                   w.value)) {
                continue;
            }
            ThrowIfFailed(_join_queue->Wait(w.fence.Get(), w.value));
        }
        _signal_join_locked(fence, value);
        if (mirror_fence != nullptr && mirror_value != 0u) {
            // The mirror proves the same submission (it is signalled on the join
            // queue right behind the public fence): a waiter of the mirror must not
            // be released by a queue that does not hold the work.
            ThrowIfFailed(_join_queue->Signal(mirror_fence, mirror_value));
        }
        _file_pending = false;
        _memory_pending = false;
        _wait_uncovered = false;
        return;
    }
    // No wait to honour: exactly the native-queue signal of `Signal()`.
    auto signal_queue = [&](ComPtr<IDStorageQueue2> &queue) {
        queue->EnqueueSignal(fence, value);
        if (mirror_fence != nullptr && mirror_value != 0u) {
            // The completion mirror has to be signalled by *every* native queue that
            // holds work of this submission: an AnySource stream owns two independent
            // queues, so signalling it on only one of them would release a mirror
            // waiter while the other queue's reads are still in flight.
            queue->EnqueueSignal(mirror_fence, mirror_value);
        }
        queue->Submit();
    };
    if (!file && !memory) {
        // Nothing outstanding: fire from the primary queue so waiters unblock.
        if (_file_queue) {
            signal_queue(_file_queue);
        } else if (_memory_queue) {
            signal_queue(_memory_queue);
        }
        return;
    }
    if (file && _file_queue) {
        signal_queue(_file_queue);
        _file_pending = false;
    }
    if (memory && _memory_queue) {
        signal_queue(_memory_queue);
        _memory_pending = false;
    }
}
void DStorageCommandQueue::Wait(ID3D12Fence *fence, UINT64 value) {
    if (fence == nullptr) { return; }
    if (_download_engine) {
        _download_engine->wait(fence, value);
        return;
    }
    auto completed = fence->GetCompletedValue();
    if (completed != std::numeric_limits<UINT64>::max() && completed >= value) {
        return;
    }
    std::lock_guard lck{exec_mtx};
    _prune_completed_waits_locked();
    _add_pending_wait_locked(fence, value);
}
void DStorageCommandQueue::Signal(ID3D12Fence *fence, UINT64 value) {
    if (_download_engine) {
        _download_engine->signal(fence, value);
        return;
    }
    std::lock_guard lck{exec_mtx};
    _prune_completed_waits_locked();
    // Signal only the queues that still hold uncovered work: an *empty* native
    // queue executes `EnqueueSignal` immediately, which would let a shared
    // fence reach `value` before the queue that actually has work is done.
    auto signal_queue = [&](ComPtr<IDStorageQueue2> &queue) {
        queue->EnqueueSignal(fence, value);
        queue->Submit();
    };
    auto file = _file_pending;
    auto memory = _memory_pending;
    auto has_uncovered_wait = _wait_uncovered && !_pending_waits.empty();
    if (has_uncovered_wait || (file && memory)) {
        // Join outstanding native queue(s) and/or pending fence waits purely on
        // the GPU via the lightweight copy queue, with no host wait.
        _ensure_join_queue_locked();
        if (file && _file_fence) {
            auto f = _last_file_submitted.load(std::memory_order_acquire);
            if (f > 0u) {
                ThrowIfFailed(_join_queue->Wait(_file_fence.Get(), f));
            }
        }
        if (memory && _memory_fence) {
            auto m = _last_memory_submitted.load(std::memory_order_acquire);
            if (m > 0u) {
                ThrowIfFailed(_join_queue->Wait(_memory_fence.Get(), m));
            }
        }
        if (has_uncovered_wait) {
            for (auto const &w : _pending_waits) {
                ThrowIfFailed(_join_queue->Wait(w.fence.Get(), w.value));
            }
        }
        ThrowIfFailed(_join_queue->Signal(fence, value));
        auto join_val = _last_join_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        ThrowIfFailed(_join_queue->Signal(_join_fence.Get(), join_val));
        _file_pending = false;
        _memory_pending = false;
        _wait_uncovered = false;
        return;
    }
    if (!file && !memory) {
        // Nothing outstanding: fire from the primary queue so waiters unblock.
        if (_file_queue) {
            signal_queue(_file_queue);
        } else if (_memory_queue) {
            signal_queue(_memory_queue);
        }
        return;
    }
    if (file && _file_queue) {
        signal_queue(_file_queue);
        _file_pending = false;
    }
    if (memory && _memory_queue) {
        signal_queue(_memory_queue);
        _memory_pending = false;
    }
}
DStorageCommandQueue::~DStorageCommandQueue() {
    if (_join_fence) {
        auto j_submitted = _last_join_submitted.load(std::memory_order_acquire);
        if (j_submitted > 0u) {
            device->wait_fence(_join_fence.Get(), j_submitted);
        }
    }
    {
        std::lock_guard lck{_cb_mtx};
        enabled = false;
    }
    _cb_cv.notify_all();
    thd.join();
    // Nothing is in flight any more, so every repacked texture source can go.
    if (_memory_fence) {
        auto submitted = _last_memory_submitted.load(std::memory_order_acquire);
        if (submitted > 0u) { device->wait_fence(_memory_fence.Get(), submitted); }
    }
    // Same for the retained file sources and host allocations: the device
    // is drained, so every remaining reference can be released here.
    if (_file_fence) {
        auto submitted = _last_file_submitted.load(std::memory_order_acquire);
        if (submitted > 0u) { device->wait_fence(_file_fence.Get(), submitted); }
    }
    _release_all_retired_sources();
    {
        std::lock_guard lck{_repack_mtx};
        _retired_repacks.clear();
    }
    // The callback thread is gone, so no one polls the error events any more; the
    // handles are owned by us (see `create_queue`).
    if (_file_error_event != nullptr) {
        CloseHandle(_file_error_event);
        _file_error_event = nullptr;
    }
    if (_memory_error_event != nullptr) {
        CloseHandle(_memory_error_event);
        _memory_error_event = nullptr;
    }
    // Callbacks queued but never executed still hold the reference `AddEvent` took.
    for (;;) {
        vstd::optional<CallbackEvent> pending;
        {
            std::lock_guard lck{_cb_mtx};
            pending = executedAllocators.dequeue();
        }
        if (!pending) { break; }
        pending->evt.multi_visit(
            [](CallbackWork &) {},
            [](LCEvent const *evt) { evt->release(); });
    }
}
}// namespace lc::dx
