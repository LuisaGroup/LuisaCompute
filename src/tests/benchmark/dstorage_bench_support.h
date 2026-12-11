// Harness-owned helpers for `benchmark_dstorage.cpp` (phase 07).
//
// Nothing in this header is part of the public DStorage contract: it only holds
// the measurement plumbing the benchmark needs and that must stay out of the
// extension header (which this file must never modify).
//
//   * `ScopedEnvVar` arms a *backend diagnostic* environment variable exactly
//     around one `Device::create_dstorage_stream()` call and restores the previous
//     value afterwards.  The plan's `--schedule serial` and `--delay-io-us`
//     controls are backend latches sampled at stream creation, so the harness may
//     only set the variable there - never for the whole process lifetime and
//     never as a substitute for a real backend hook.
//
//   * `latency_percentiles` reports a median for every nonempty sample set and
//     requires 20 / 100 samples for p95 / p99.  An unsupported tail percentile is
//     reported as `-1` together with an explicit `..._supported == false` flag, so
//     a low round count can never be misread as a reliable tail measurement.
//
// * `PositionalFileWriter` is the *reference implementation's own* OS file
// writer (plan section 7 / "compare each against two fixed, archived
// references").  It opens its own handle and never touches a backend-owned
// handle: a DirectX `DStorageFile` of a writable file is a
// `FILE_FLAG_OVERLAPPED` HANDLE already associated with the download
// engine's I/O completion port, so issuing our own overlapped I/O on it would
// deliver completion packets into the engine's workers.  The reference writes
// are therefore always issued on a private handle opened here.
//
//   The writer is a *ring participant*: `wait_below(k)` is the slot credit
//   (at most `k - 1` writes are still outstanding) and
//   `wait_tag_completed(tag, n)` is an explicit **completed-write target** for
//   one tag - the reference ring submits every write with its slot index as the
//   tag, so "the write that read slot 3 has retired" is a countable event even
//   when the callbacks of different slots submit out of order (a plain FIFO
//   completion count would not be enough).  `create()`/`open()` start a fresh
//   session - failure state, byte count, completion counter and peak all reset -
//   and `submit()` refuses to work once the writer failed, so a stale failure can
//   never be inherited by the next round of a reused writer.
//
//   A queued job also owns a `shared_ptr` to the block it reads (`submit()`,
//   `owner`).  That is what keeps the reference ring sound in its *failure* path:
//   when a bounded wait (`wait_tag_completed`, `RefRingCredits::wait_done`) gives up,
//   the round returns and the ring is destroyed while a GPU callback or a worker
//   thread may still hold the slot.  The callback keeps the slot alive through its
//   own capture and the job keeps it alive until the write retired - freeing the
//   ring on timeout can therefore never turn the reported failure into a
//   use-after-free.
//
// * `AlignedHostBytes` is page-aligned host scratch, because a mutable
//     `pin_memory(void *, size)` range only takes the zero-copy import path when
//     the pointer honours the device's minimum imported host-pointer alignment.
//
// * `PinnedAccount` is the harness's own pinned-memory accounting.  The resource
//   budget of this benchmark separates the two pinned semantics: the backend's
//   `peak_pinned_bytes` counter stays *descriptive* (it means different things in
//   different backends), while the pinned memory the harness/reference itself asked
//   for is accounted and enforced against the declared pinned budget.
//
//   What it accounts, and what it deliberately does *not*:
//     * the **actual** size of every harness-requested block - the `size_bytes()`
//       the backend reports for an `allocate_host_memory()` slot (which may round
//       the request up) and the byte count handed to `pin_memory()`;
//     * **not** a backend-internal fallback the harness cannot see: if a pinned
//       range is not aligned well enough for the zero-copy import path, a backend may
//       allocate an untracked staging copy of its own, and `pin_memory()` only says
//       how many bytes the caller asked to pin.  The account is therefore a lower
//       bound of the *host memory the process really pinned*, never an upper one;
//     * **not** a row-local peak: `bytes()` is the run-lifetime high-water mark of the
//       sum of live scopes, so it can name an earlier row's fixture.  The CSV cell
//       `budget_harness_pinned_peak_bytes` is scoped accordingly and must not be read
//       as "pinned bytes of this row" nor as an exact full-process pinned bound.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace dstorage_bench {

/// Set a process environment variable for the lifetime of one object and restore
/// the previous state (value or absence) afterwards.
class ScopedEnvVar {

private:
    std::string _name;
    std::string _saved;
    bool _had_value{false};

public:
    ScopedEnvVar(std::string name, std::string value) noexcept
        : _name{std::move(name)} {
        if (auto *previous = std::getenv(_name.c_str())) {
            _had_value = true;
            _saved = previous;
        }
#if defined(_WIN32)
        _putenv_s(_name.c_str(), value.c_str());
#else
        ::setenv(_name.c_str(), value.c_str(), 1);
#endif
    }
    ~ScopedEnvVar() noexcept {
#if defined(_WIN32)
        _putenv_s(_name.c_str(), _had_value ? _saved.c_str() : "");
#else
        if (_had_value) {
            ::setenv(_name.c_str(), _saved.c_str(), 1);
        } else {
            ::unsetenv(_name.c_str());
        }
#endif
    }
    ScopedEnvVar(ScopedEnvVar const &) = delete;
    ScopedEnvVar &operator=(ScopedEnvVar const &) = delete;
    ScopedEnvVar(ScopedEnvVar &&) = delete;
    ScopedEnvVar &operator=(ScopedEnvVar &&) = delete;
};

/// A median is defined for every nonempty sample set.  Tail percentiles need
/// enough observations to be meaningful; unsupported values stay `-1` and the
/// CSV's sample-count/basis fields make that limitation explicit.
inline constexpr size_t kMinSamplesForP50 = 1u;
inline constexpr size_t kMinSamplesForP95 = 20u;
inline constexpr size_t kMinSamplesForP99 = 100u;

/// Percentiles of one latency sample set.
struct LatencyPercentiles {
    size_t samples{0u};
    /// `-1` when the percentile is not supported for this sample count.
    double p50{-1.0};
    double p95{-1.0};
    double p99{-1.0};
    bool p50_supported{false};
    bool p95_supported{false};
    bool p99_supported{false};
};

/// Nearest-rank percentile of an already ascending range (`q` in `[0, 1]`).
///
/// The nearest-rank definition is `rank = ceil(q * N)` in 1-based terms, i.e.
/// `index = ceil(q * N) - 1` zero-based (clamped into `[0, N - 1]`).  Using
/// `int(q * N)` as the 0-based index is one rank *above* the definition (p95 of 20
/// samples would return the maximum); the formula below is the stated percentile.
[[nodiscard]] inline double nearest_rank_percentile(
    std::vector<double> const &ascending, double q) noexcept {
    if (ascending.empty()) { return -1.0; }
    auto const count = static_cast<double>(ascending.size());
    auto rank = static_cast<size_t>(std::ceil(q * count));// 1-based nearest rank
    rank = rank == 0u ? 0u : rank - 1u;// -> 0-based index
    if (rank >= ascending.size()) { rank = ascending.size() - 1u; }
    return ascending[rank];
}

/// p50/p95/p99 of `samples` (`-1` when the sample count cannot support it).
///
/// `samples` is taken by value: the sort is the harness's own copy, so a caller
/// keeps its measurement order (the trace uses it).
[[nodiscard]] inline LatencyPercentiles latency_percentiles(std::vector<double> samples) noexcept {
    LatencyPercentiles result;
    result.samples = samples.size();
    if (samples.empty()) { return result; }
    std::sort(samples.begin(), samples.end());
    if (samples.size() >= kMinSamplesForP50) {
        result.p50 = nearest_rank_percentile(samples, 0.50);
        result.p50_supported = true;
    }
    if (samples.size() >= kMinSamplesForP95) {
        result.p95 = nearest_rank_percentile(samples, 0.95);
        result.p95_supported = true;
    }
    if (samples.size() >= kMinSamplesForP99) {
        result.p99 = nearest_rank_percentile(samples, 0.99);
        result.p99_supported = true;
    }
    return result;
}

/// Page-aligned host scratch (`pin_memory()` needs it for the imported path).
class AlignedHostBytes {

private:
    void *_data{nullptr};
    size_t _size{0u};

public:
    explicit AlignedHostBytes(size_t size, size_t alignment = 4096u) noexcept
        : _size{size} {
        if (size == 0u) { return; }
#if defined(_WIN32)
        _data = _aligned_malloc(size, alignment);
#else
        if (::posix_memalign(&_data, alignment, size) != 0) { _data = nullptr; }
#endif
    }
    ~AlignedHostBytes() noexcept {
        if (_data != nullptr) {
#if defined(_WIN32)
            _aligned_free(_data);
#else
            std::free(_data);
#endif
        }
    }
    AlignedHostBytes(AlignedHostBytes const &) = delete;
    AlignedHostBytes &operator=(AlignedHostBytes const &) = delete;
    AlignedHostBytes(AlignedHostBytes &&) = delete;
    AlignedHostBytes &operator=(AlignedHostBytes &&) = delete;

    [[nodiscard]] uint8_t *data() noexcept { return static_cast<uint8_t *>(_data); }
    [[nodiscard]] uint8_t *data() const noexcept {
        return static_cast<uint8_t *>(_data);
    }
    [[nodiscard]] size_t size() const noexcept { return _size; }
    [[nodiscard]] bool valid() const noexcept { return _data != nullptr; }
};

/// Accounting of the **harness/reference-owned** pinned host memory of one run.
///
/// The backend's own `DStorageStreamCounters::peak_pinned_bytes` counter is
/// deliberately *not* used as the observation of a pinned budget: its semantics
/// differ per backend (DX reports the auxiliary CPU-writable bounce plus the GPU
/// zero-source staging *next to* the readback ring, CUDA reports its pinned staging,
/// VK reports its publication buffers), so comparing it against a harness-derived
/// "pinned budget" would compare two different quantities and invent a bound nobody
/// measured.  What the harness *can* bound is the pinned memory it caused to be
/// allocated itself (`Device::pin_dstorage_memory()` ranges and
/// `Device::allocate_dstorage_host_memory()` blocks) - that is what this account tracks.
///
/// Two things this is **not**:
///   * an upper bound of the pinned memory the process really uses.  A backend may
///     take an internal fallback (e.g. a staging copy for a host range that is not
///     aligned for the zero-copy import path) that the harness never sees, so the
///     account is a *lower* bound of "pinned because of this run";
///   * a row-local value.  `bytes()` is the high-water mark of the sum of *live*
///     scopes over the whole run, so the row that reports it may be naming an earlier
///     fixture or destination.
///
/// Allocations are tracked in disjoint lifetime scopes.  `add()` accumulates the
/// members of a persistent fixture/ring, while `set()` replaces a per-round
/// destination's previous allocation.  The reported value is the high-water mark
/// of the sum of *currently live* scopes, not the lifetime sum of every round.
class PinnedAccount {

public:
    enum class Scope : uint8_t {
        UploadFixtures = 0,
        DownloadOwned = 1,
        DownloadPinned = 2,
        ReferenceRing = 3,
        D2hRing = 4,
        Count = 5,
    };

private:
    std::array<size_t, static_cast<size_t>(Scope::Count)> _current{};
    size_t _peak{0u};

    void _update_peak() noexcept {
        size_t total = 0u;
        for (auto bytes : _current) { total += bytes; }
        _peak = std::max(_peak, total);
    }

public:
    void add(Scope scope, size_t bytes) noexcept {
        _current[static_cast<size_t>(scope)] += bytes;
        _update_peak();
    }
    void set(Scope scope, size_t bytes) noexcept {
        _current[static_cast<size_t>(scope)] = bytes;
        _update_peak();
    }
    void clear(Scope scope) noexcept { set(scope, 0u); }
    [[nodiscard]] size_t bytes() const noexcept { return _peak; }
    /// True when the account was actually observed *and* is over `maximum`
    /// (`maximum == 0` means "no maximum declared", which is never a violation).
    [[nodiscard]] bool exceeds(size_t maximum) const noexcept {
        return maximum != 0u && _peak > maximum;
    }
};

/// Harness-owned positional file writer used by the frozen phase-07 references.
///
/// Writes are issued either synchronously on the calling thread (`write_at`) or
/// through one bounded worker (`submit` + `wait_all`).  The worker makes the
/// reference's CPU->file stage genuinely asynchronous with respect to the
/// caller, so a slot ring can overlap later readback with an earlier write.
/// Every write is positional (`OVERLAPPED.Offset` / `pwrite`), so the bytes of two
/// in-flight jobs can never interleave.
class PositionalFileWriter {

private:
    /// Highest tag `wait_tag_completed()` can address (the reference ring uses its
    /// slot index, and `--reference-slots` is clamped to 64).
    static constexpr size_t kMaxTags = 64u;

    struct Job {
        size_t offset;
        const uint8_t *data;
        size_t size;
        uint32_t tag;
        /// Keeps the block `data` points into alive until this job retired.
        ///
        /// A reference-ring callback hands the slot of a GPU completion to this
        /// writer; the callback's own reference may be gone (a bounded wait failed,
        /// the row was abandoned, the ring was destroyed) while the worker still has
        /// to read those bytes.  The job therefore owns what it reads - never a raw
        /// pointer into somebody else's allocation.
        std::shared_ptr<void> owner;
    };

    mutable std::mutex _mutex;
    std::condition_variable _work_cv;
    std::condition_variable _done_cv;
    std::deque<Job> _jobs;
    size_t _queued{0u};
    size_t _in_flight{0u};
    uint64_t _completed{0u};
    /// Per-tag completed-write counters, so a ring slot can wait for *its* write
    /// instead of trusting a FIFO position (callbacks of different slots submit out
    /// of order).
    uint64_t _tag_completed[kMaxTags]{};
    uint64_t _peak_outstanding{0u};
    bool _stop{false};
    std::thread _worker;
    bool _failed{false};
    std::string _error;
    uint64_t _bytes_written{0u};

#if defined(_WIN32)
    HANDLE _handle{INVALID_HANDLE_VALUE};
#else
    int _fd{-1};
#endif

private:
    void _fail(std::string message) noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        if (!_failed) {
            _failed = true;
            _error = std::move(message);
        }
    }

    /// Start a fresh session on a newly opened handle: a writer that saw one
    /// failing write must not stay failed forever, and the byte/completion/peak
    /// bookkeeping of the previous file must never leak into the next one.
    void _reset_session() noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        _jobs.clear();
        _queued = 0u;
        _in_flight = 0u;
        _stop = false;
        _failed = false;
        _error.clear();
        _bytes_written = 0u;
        _completed = 0u;
        for (auto &done : _tag_completed) { done = 0u; }
        _peak_outstanding = 0u;
    }

    /// True when the writer already failed; `submit()`/`write_at()` refuse to
    /// queue more work on a failed writer instead of silently dropping it.
    [[nodiscard]] bool _failed_now() noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        return _failed;
    }

    /// One positioned write on the calling thread.  Never called concurrently for
    /// overlapping ranges.
    [[nodiscard]] bool _write_once(size_t offset, const uint8_t *data, size_t size) noexcept {
#if defined(_WIN32)
        while (size != 0u) {
            auto piece = static_cast<DWORD>(size > 0x40000000ull ? 0x40000000ull : size);
            OVERLAPPED overlapped{};
            overlapped.Offset = static_cast<DWORD>(offset & 0xffffffffull);
            overlapped.OffsetHigh = static_cast<DWORD>((offset >> 32u) & 0xffffffffull);
            DWORD written = 0u;
            if (::WriteFile(_handle, data, piece, &written, &overlapped) == FALSE) {
                _fail("WriteFile failed with " + std::to_string(::GetLastError()));
                return false;
            }
            if (written != piece) {
                _fail("short WriteFile: " + std::to_string(written) + " of " +
                      std::to_string(piece) + " byte(s)");
                return false;
            }
            offset += piece;
            data += piece;
            size -= piece;
        }
#else
        while (size != 0u) {
            auto written = ::pwrite(_fd, data, size, static_cast<off_t>(offset));
            if (written < 0) {
                _fail(std::string{"pwrite failed: "} + std::strerror(errno));
                return false;
            }
            if (written == 0) {
                _fail("pwrite wrote 0 byte(s)");
                return false;
            }
            auto step = static_cast<size_t>(written);
            offset += step;
            data += step;
            size -= step;
        }
#endif
        return true;// the caller counts the bytes it successfully wrote
    }

    void _run_worker() noexcept {
        for (;;) {
            Job job{};
            {
                std::unique_lock<std::mutex> lock{_mutex};
                _work_cv.wait(lock, [this] { return _stop || !_jobs.empty(); });
                if (_jobs.empty()) {
                    if (_stop) { return; }
                    continue;
                }
                job = _jobs.front();
                _jobs.pop_front();
                _queued--;
                _in_flight++;
                auto outstanding = _queued + _in_flight;
                _peak_outstanding = std::max(_peak_outstanding, static_cast<uint64_t>(outstanding));
            }
            auto ok = _write_once(job.offset, job.data, job.size);
            {
                std::lock_guard<std::mutex> lock{_mutex};
                if (ok) {
                    _bytes_written += job.size;
                    if (job.tag < kMaxTags) { _tag_completed[job.tag]++; }
                }
                _in_flight--;
                _completed++;
            }
            _done_cv.notify_all();
        }
    }

public:
    PositionalFileWriter() noexcept = default;
    ~PositionalFileWriter() noexcept { close(); }
    PositionalFileWriter(PositionalFileWriter const &) = delete;
    PositionalFileWriter &operator=(PositionalFileWriter const &) = delete;

    /// Create (or truncate) `path` and open the private handle.
    [[nodiscard]] bool create(std::filesystem::path const &path) noexcept {
        close();
#if defined(_WIN32)
        _handle = ::CreateFileW(path.c_str(), GENERIC_WRITE | GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (_handle == INVALID_HANDLE_VALUE) {
            _fail("CreateFileW(" + path.string() + ") failed with " +
                  std::to_string(::GetLastError()));
            return false;
        }
#else
        _fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (_fd < 0) {
            _fail("open(" + path.string() + ") failed: " + std::strerror(errno));
            return false;
        }
#endif
        _start_worker();
        _reset_session();
        return true;
    }

    /// Open an existing file without truncating it.
    [[nodiscard]] bool open(std::filesystem::path const &path) noexcept {
        close();
#if defined(_WIN32)
        _handle = ::CreateFileW(path.c_str(), GENERIC_WRITE | GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (_handle == INVALID_HANDLE_VALUE) {
            _fail("CreateFileW(" + path.string() + ") failed with " +
                  std::to_string(::GetLastError()));
            return false;
        }
#else
        _fd = ::open(path.c_str(), O_RDWR, 0644);
        if (_fd < 0) {
            _fail("open(" + path.string() + ") failed: " + std::strerror(errno));
            return false;
        }
#endif
        _start_worker();
        _reset_session();
        return true;
    }

    void close() noexcept {
        if (_worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock{_mutex};
                _stop = true;
            }
            _work_cv.notify_all();
            _worker.join();
        }
#if defined(_WIN32)
        if (_handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(_handle);
            _handle = INVALID_HANDLE_VALUE;
        }
#else
        if (_fd >= 0) {
            ::close(_fd);
            _fd = -1;
        }
#endif
        std::lock_guard<std::mutex> lock{_mutex};
        _jobs.clear();
        _queued = 0u;
        _in_flight = 0u;
        _stop = false;
    }

    [[nodiscard]] bool valid() const noexcept {
#if defined(_WIN32)
        return _handle != INVALID_HANDLE_VALUE;
#else
        return _fd >= 0;
#endif
    }

    /// Synchronous positioned write on the calling thread.
    [[nodiscard]] bool write_at(size_t offset, const void *data, size_t size) noexcept {
        if (!valid() || _failed_now()) { return false; }
        if (size == 0u) { return true; }
        if (!_write_once(offset, static_cast<const uint8_t *>(data), size)) { return false; }
        std::lock_guard<std::mutex> lock{_mutex};
        _bytes_written += size;
        return true;
    }

    /// Queue one asynchronous positioned write.  `data` must stay alive and
    /// unchanged until `wait_all()` returns; pass `owner` to make the job itself
    /// keep the source block alive (the only sound option when the producer is a
    /// GPU-completion callback that may outlive the caller's own reference).
    [[nodiscard]] bool submit(size_t offset, const void *data, size_t size,
                              uint32_t tag = 0u,
                              std::shared_ptr<void> owner = nullptr) noexcept {
        if (!valid() || _failed_now() || tag >= kMaxTags) { return false; }
        if (size == 0u) { return true; }
        {
            std::lock_guard<std::mutex> lock{_mutex};
            _jobs.push_back(Job{offset, static_cast<const uint8_t *>(data), size, tag,
                                std::move(owner)});
            _queued++;
            auto outstanding = _queued + _in_flight;
            _peak_outstanding = std::max(_peak_outstanding, static_cast<uint64_t>(outstanding));
        }
        _work_cv.notify_one();
        return true;
    }

    /// Block until every submitted write finished.  Returns false on the first
    /// write error.
    [[nodiscard]] bool wait_all() noexcept {
        std::unique_lock<std::mutex> lock{_mutex};
        _done_cv.wait(lock, [this] { return _queued == 0u && _in_flight == 0u; });
        return !_failed;
    }

    /// Block until at most `slots - 1` writes are outstanding, i.e. one slot is
    /// free for reuse.
    [[nodiscard]] bool wait_below(size_t slots) noexcept {
        if (slots == 0u) { return wait_all(); }
        std::unique_lock<std::mutex> lock{_mutex};
        _done_cv.wait(lock, [this, slots] {
            return _failed || _queued + _in_flight < slots;
        });
        return !_failed;
    }

    /// Block until `target` writes carrying `tag` completed, i.e. the explicit
    /// completed-write target of the `target`-th write of that tag.  Returns false
    /// once the writer failed.
    [[nodiscard]] bool wait_tag_completed(uint32_t tag, uint64_t target) noexcept {
        if (tag >= kMaxTags) { return false; }
        if (target == 0u) { return !failed(); }
        std::unique_lock<std::mutex> lock{_mutex};
        // Bounded: a write that can never retire (a submission that was refused, or a
        // worker that never ran) has to fail the row instead of hanging the benchmark.
        _done_cv.wait_for(lock, std::chrono::seconds{120}, [this, tag, target] {
            return _failed || _tag_completed[tag] >= target;
        });
        return !_failed && _tag_completed[tag] >= target;
    }

    /// Drain every write, then flush the file's own data/metadata
    /// (`FlushFileBuffers` / `fsync`).  Only the `--flush` policy calls this.
    [[nodiscard]] bool flush() noexcept {
        if (!wait_all()) { return false; }
#if defined(_WIN32)
        if (::FlushFileBuffers(_handle) == FALSE) {
            _fail("FlushFileBuffers failed with " + std::to_string(::GetLastError()));
            return false;
        }
#else
        if (::fsync(_fd) != 0) {
            _fail(std::string{"fsync failed: "} + std::strerror(errno));
            return false;
        }
#endif
        return true;
    }

    [[nodiscard]] size_t outstanding() const noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        return _queued + _in_flight;
    }
    [[nodiscard]] uint64_t peak_outstanding() const noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        return _peak_outstanding;
    }
    [[nodiscard]] uint64_t completed_writes() const noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        return _completed;
    }
    [[nodiscard]] uint64_t bytes_written() const noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        return _bytes_written;
    }
    [[nodiscard]] bool failed() const noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        return _failed;
    }
    [[nodiscard]] std::string error() const noexcept {
        std::lock_guard<std::mutex> lock{_mutex};
        return _error;
    }

private:
    void _start_worker() noexcept {
        _worker = std::thread{[this] { _run_worker(); }};
    }
};

}// namespace dstorage_bench