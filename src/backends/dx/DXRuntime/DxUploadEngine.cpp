// Software host-staged upload engine of the DirectX backend.
//
// One `Upload` (or `AnySource`) DirectStorage stream owns exactly one of these.
// It replaces the Microsoft DirectStorage upload path with a backend-owned
// implementation: a decoupled ring of CPU-writable staging slots (an
// L3-resident CPU-cached write-back heap when the device allows it, otherwise a
// write-combined UPLOAD heap) filled from positional `DStorageFileImpl` reads,
// memory-mapped read-only files or the caller's pinned memory, a small ring of
// D3D12 COPY command allocators/lists that runs the recorded copies, and the
// engine-frame/native-frame bookkeeping that publishes events, runs callbacks and
// releases sources only after the exact submission using them retired.
//
// The staging ring is deliberately *decoupled* from the command ring: a staging
// slot is reusable as soon as the DMA that read it retired (proved by the GPU
// host-completion marker when the device supports `WriteBufferImmediate`), while
// a command allocator may only be reset once the D3D12 fence proves the runtime
// retired it.  Keeping the two independent is what lets one 4 MiB staging slot
// feed several partial submissions (see `flush_unit`) while a 16-deep command ring
// keeps the queue busy.
//
// No Microsoft DirectStorage type, constant, module or factory pointer appears in
// this file.
#include <DXRuntime/DxUploadEngine.h>

#include <DXRuntime/Device.h>
#include <DXRuntime/DStorageCommandQueue.h>
#include <DXApi/ext.h>
#include <DXApi/LCEvent.h>
#include <Resource/Buffer.h>
#include <Resource/TextureBase.h>

#include <luisa/core/intrin.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/rhi/dstorage_write_plan.h>
#include <luisa/vstl/common.h>
#include <luisa/vstl/functional.h>

#include "../common/dstorage_gdeflate_cpu.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

namespace lc::dx {
namespace {

/// Alignment of a *placed texture* footprint inside a staging slot.  A placed
/// `D3D12_TEXTURE_COPY_LOCATION` needs `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`
/// (512) inside the buffer, and a buffer copy needs only 1, so the two cases keep
/// their own alignment (`dx_upload_detail::buffer_staging_alignment`).
constexpr size_t staging_alignment = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;

[[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1u) / alignment * alignment;
}

[[nodiscard]] bool is_device_removed_hr(HRESULT hr) noexcept {
    return hr == DXGI_ERROR_DEVICE_REMOVED ||
           hr == DXGI_ERROR_DEVICE_RESET ||
           hr == DXGI_ERROR_DEVICE_HUNG;
}

/// Whether a resource in `state` needs an explicit transition barrier.
///
/// D3D12 forbids a transition barrier whose `StateBefore`/`StateAfter` is
/// `D3D12_RESOURCE_STATE_COMMON`: such a resource is implicitly promoted by the
/// first use in a command list and decays back to COMMON afterwards.  Every
/// Luisa `Buffer` is created in COMMON, so it is a real case, not a corner one.
[[nodiscard]] constexpr bool needs_explicit_transition(D3D12_RESOURCE_STATES state) noexcept {
    return state != D3D12_RESOURCE_STATE_COMMON;
}

[[nodiscard]] D3D12_COMMAND_QUEUE_PRIORITY upload_queue_priority(
    luisa::compute::DStoragePriority priority) noexcept {
    switch (priority) {
        case DStoragePriority::Low:
        case DStoragePriority::Normal:
        default: return D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        case DStoragePriority::High: return D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
        case DStoragePriority::Realtime: return D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME;
    }
}

/// Dimensions of mip `level` of a `base`-sized image (each axis is at least 1).
[[nodiscard]] luisa::uint3 upload_mip_size(luisa::uint3 base, uint32_t level) noexcept {
    auto shift = level >= 32u ? 31u : level;
    auto shrink = [shift](uint32_t v) noexcept {
        return std::max<uint32_t>(v >> shift, 1u);
    };
    return luisa::make_uint3(shrink(base.x), shrink(base.y), shrink(base.z));
}

[[nodiscard]] const char *error_code_name(luisa::compute::DStorageErrorCode code) noexcept {
    switch (code) {
        case luisa::compute::DStorageErrorCode::Ok: return "Ok";
        case luisa::compute::DStorageErrorCode::FileNotFound: return "FileNotFound";
        case luisa::compute::DStorageErrorCode::OutOfRange: return "OutOfRange";
        case luisa::compute::DStorageErrorCode::IoError: return "IoError";
        case luisa::compute::DStorageErrorCode::DecompressionError: return "DecompressionError";
        case luisa::compute::DStorageErrorCode::QueueOverflow: return "QueueOverflow";
        case luisa::compute::DStorageErrorCode::Cancelled: return "Cancelled";
        case luisa::compute::DStorageErrorCode::Unsupported: return "Unsupported";
        case luisa::compute::DStorageErrorCode::DeviceError: return "DeviceError";
    }
    return "Unknown";
}

/// One normalized descriptor view of the dispatch walk: the single-read form and
/// every entry of a read batch produce exactly the same view.
struct UploadDescView {
    luisa::compute::DStorageReadCommand::Source const *source{nullptr};
    luisa::compute::DStorageReadCommand::Request const *request{nullptr};
    luisa::compute::DStorageCompression compression{luisa::compute::DStorageCompression::None};
    size_t transfer{0u};
    size_t required{0u};
    size_t source_size{0u};
    uint64_t tag{0u};
    [[nodiscard]] bool compressed() const noexcept {
        return compression != luisa::compute::DStorageCompression::None;
    }
};

[[nodiscard]] bool is_known_layout(luisa::compute::DStorageTextureLayout layout) noexcept {
    switch (layout) {
        case luisa::compute::DStorageTextureLayout::RowPitchAligned256:
        case luisa::compute::DStorageTextureLayout::Tight:
        case luisa::compute::DStorageTextureLayout::Custom: return true;
    }
    return false;
}

}// namespace

/// Internals of the upload engine that are not tied to one stream: the tuning
/// knobs, the parallel host-copy worker pool and the deferred copy task.
///
/// Everything lives in this file-unique namespace because the DX backend is built
/// with unity (jumbo) batches: a free name at namespace scope in this file can
/// collide with a sibling `.cpp` of the same batch.
namespace dx_upload_detail {

/// Staging memory kind of a slot.
enum class StagingMem : uint8_t {
    /// `D3D12_HEAP_TYPE_CUSTOM` + `WRITE_BACK` + `MEMORY_POOL_L0`: CPU-cached, so
    /// the PCIe DMA of the COPY queue snoops the CPU cache and one byte of upload
    /// costs one DRAM round trip instead of the three of write-combined memory.
    Cached = 0,
    /// `D3D12_HEAP_TYPE_UPLOAD`: write-combined, the always-available fallback.
    WriteCombined = 1,
};

/// Alignment of one buffer chunk inside a staging slot.  `CopyBufferRegion` is
/// byte-granular, so the 512-byte padding of a placed texture footprint would be
/// pure waste here; 16 bytes keeps the staged copy vectorizable and accumulates no
/// meaningful padding.
constexpr size_t buffer_staging_alignment = 16u;
/// Hard cap of the CPU-cached staging ring: the active bytes have to stay inside
/// the CPU L3 or the write-back heap degrades into a DRAM round trip while paying
/// the read-for-ownership of every partial cache line.
constexpr size_t kMaxCachedRingBytes = 16ull << 20;
/// Slots of the CPU-cached ring (4 x 4 MiB = 16 MiB, see `kMaxCachedRingBytes`).
constexpr uint32_t kCachedRingSlots = 4u;
/// Command allocator/list ring depth, independent of the staging ring (a command
/// allocator is only reusable once the *fence* proves the runtime retired it).
constexpr uint32_t kCmdRingSize = 16u;
/// Upper bound of `LUISA_DX_DSTORAGE_COPY_THREADS`.
constexpr uint32_t kMaxCopyThreads = 16u;
/// Default thread count cap of the copy pool (the caller already copies one share).
constexpr uint32_t kDefaultCopyThreads = 8u;
/// Default of `LUISA_DX_DSTORAGE_PARALLEL_KB`: the whole-dispatch staged bytes at
/// which host copies are deferred to the worker pool (0 disables the pool).
constexpr size_t kDefaultParallelKb = 1024u;
/// Smallest adaptive flush unit (one submission) of a dispatch.
constexpr size_t kMinAdaptiveFlushBytes = 256ull << 10;
/// Default of `LUISA_DX_DSTORAGE_SPIN_US`: bounded PAUSE spin before blocking.
constexpr uint32_t kDefaultSpinUs = 500u;
/// Default staging slot size (`LUISA_DX_DSTORAGE_SLOT_KB`, 4 MiB).
constexpr size_t kDefaultSlotKb = 4096u;
/// A worker spins this long for the next job before blocking on the condition
/// variable (two milliseconds covers the gap between two slots of a burst many
/// times over and costs nothing once the burst ends).
constexpr auto kWorkerIdleSpinMs = std::chrono::milliseconds{2};
/// PAUSE slots between two generation polls of a spinning worker.
constexpr uint32_t kPollPauses = 8u;
/// Polls between two `steady_clock::now()` calls (a QPC on Windows).
constexpr uint32_t kPollsPerClockCheck = 64u;

[[nodiscard]] size_t parse_env_size(char const *name, size_t fallback,
                                    size_t min_value, size_t max_value) noexcept {
    auto const *env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') { return fallback; }
    auto const *begin = env;
    char *end = nullptr;
    auto const value = std::strtoull(begin, &end, 10);
    if (end == begin || *end != '\0') {
        LUISA_WARNING("Ignoring {}=\"{}\" (not a number); keeping {}.",
                      name, luisa::string_view{begin}, fallback);
        return fallback;
    }
    return std::clamp(static_cast<size_t>(value), min_value, max_value);
}

/// Threads one job of the copy pool uses, including the caller.
[[nodiscard]] uint32_t default_copy_threads() noexcept {
    auto const hw = std::thread::hardware_concurrency();
    if (hw == 0u) { return 1u; }
    return std::clamp(hw / 2u, 1u, kDefaultCopyThreads);
}

[[nodiscard]] uint32_t copy_threads_from_env() noexcept {
    return static_cast<uint32_t>(parse_env_size(
        "LUISA_DX_DSTORAGE_COPY_THREADS", default_copy_threads(), 1u, kMaxCopyThreads));
}

[[nodiscard]] size_t parallel_kb_from_env() noexcept {
    return parse_env_size("LUISA_DX_DSTORAGE_PARALLEL_KB", kDefaultParallelKb,
                          0u, size_t{1u} << 20u);
}

[[nodiscard]] uint32_t spin_us_from_env() noexcept {
    return static_cast<uint32_t>(parse_env_size(
        "LUISA_DX_DSTORAGE_SPIN_US", kDefaultSpinUs, 0u, 100'000u));
}

[[nodiscard]] size_t slot_kb_from_env() noexcept {
    return parse_env_size("LUISA_DX_DSTORAGE_SLOT_KB", 0u, 0u, 16384u);
}

[[nodiscard]] size_t ring_slots_from_env() noexcept {
    return parse_env_size("LUISA_DX_DSTORAGE_RING_SLOTS", 0u, 0u, 16u);
}

[[nodiscard]] bool host_marker_from_env() noexcept {
    return parse_env_size("LUISA_DX_DSTORAGE_HOST_MARKER", 1u, 0u, 1u) != 0u;
}

/// `LUISA_DX_DSTORAGE_STAGING_MEM=auto|cached|wc`.  Returns 0 for `auto`.
[[nodiscard]] uint32_t staging_mem_from_env() noexcept {
    auto const *env = std::getenv("LUISA_DX_DSTORAGE_STAGING_MEM");
    if (env == nullptr || env[0] == '\0') { return 0u; }
    luisa::string_view const value{env};
    if (value == "cached") { return 1u; }
    if (value == "wc" || value == "write-combined") { return 2u; }
    if (value != "auto") {
        LUISA_WARNING("Ignoring LUISA_DX_DSTORAGE_STAGING_MEM=\"{}\" "
                      "(expected auto, cached or wc); keeping auto.",
                      value);
    }
    return 0u;
}

/// One host-side copy of the dispatch: `size` bytes from `src` (memory) or
/// from `file` at `file_offset` into `dst_off` of the staging slot being filled.
struct StagingCopyTask {
    std::byte const *src{nullptr};
    DStorageFileImpl *file{nullptr};
    uint64_t file_offset{0u};
    uint64_t tag{0u};
    size_t dst_off{0u};
    size_t size{0u};
};

/// `[begin, end)` index range of the task array one thread copies.
struct WorkerSlice {
    size_t begin{0u};
    size_t end{0u};
};

/// Lightweight atomic failure capture of one `CopyWorkerPool` run.
struct CopyErrorState {
    std::atomic<bool> failed{false};
    std::atomic<size_t> first_task{std::numeric_limits<size_t>::max()};
    std::atomic<uint32_t> native_error{0u};
};

/// The single definition of "how a slice is copied", so the inline caller and the
/// background workers cannot diverge.
inline void copy_slice(std::byte *base, StagingCopyTask const *tasks,
                       WorkerSlice slice, CopyErrorState *error_state = nullptr) noexcept {
    for (auto i = slice.begin; i < slice.end; ++i) {
        if (error_state != nullptr &&
            error_state->failed.load(std::memory_order_relaxed)) {
            return;
        }
        auto const &task = tasks[i];
        if (task.src != nullptr) {
            std::memcpy(base + task.dst_off, task.src, task.size);
        } else if (task.file == nullptr ||
                   !task.file->read_at(static_cast<size_t>(task.file_offset),
                                       base + task.dst_off, task.size)) {
            if (error_state != nullptr) {
                bool expected = false;
                if (error_state->failed.compare_exchange_strong(
                        expected, true, std::memory_order_acq_rel)) {
                    error_state->first_task.store(i, std::memory_order_release);
                    auto const err = task.file != nullptr
                                         ? task.file->last_error.load(std::memory_order_acquire)
                                         : 0u;
                    error_state->native_error.store(err, std::memory_order_release);
                }
            }
            return;
        }
    }
}

/// Low-latency fan-out of the host staging copies of one submission.
///
/// The caller publishes a job, immediately copies slice 0 itself and then waits
/// for the workers, so the fill of one staging slot runs on every core at once.
/// A background worker that has no job spins for `kWorkerIdleSpinMs` and then
/// blocks on a condition variable, so an idle pool burns no CPU at all.
class CopyWorkerPool {
private:
    /// Threads of one job, including the caller.
    uint32_t _thread_count{1u};
    /// The background workers (`_thread_count - 1` of them, started on demand).
    luisa::vector<std::thread> _threads;
    std::atomic<uint32_t> _started{0u};
    /// Serialises whole jobs.
    std::mutex _run_mtx;
    // ---- published job, valid between the generation bump and `_remaining == 0` --
    std::byte *_job_base{nullptr};
    StagingCopyTask const *_job_tasks{nullptr};
    CopyErrorState *_job_error{nullptr};
    WorkerSlice _job_slices[kMaxCopyThreads]{};
    // ---- wake-up protocol ------------------------------------------------------
    std::mutex _mtx;
    std::condition_variable _cv;
    /// Bumped once per job; a worker that observed `g` waits for anything but `g`.
    std::atomic<uint64_t> _generation{0u};
    /// Background workers that have not finished the current job yet.
    std::atomic<uint32_t> _remaining{0u};
    /// Workers currently blocked on `_cv` (0 while a burst is running).
    std::atomic<uint32_t> _sleeping{0u};
    std::atomic<bool> _stop{false};

    void _ensure_workers() noexcept;
    void _worker_main(uint32_t index) noexcept;

public:
    explicit CopyWorkerPool(uint32_t thread_count) noexcept
        : _thread_count{std::clamp(thread_count, 1u, kMaxCopyThreads)} {}
    ~CopyWorkerPool() noexcept;
    CopyWorkerPool(CopyWorkerPool const &) noexcept = delete;
    CopyWorkerPool(CopyWorkerPool &&) noexcept = delete;
    CopyWorkerPool &operator=(CopyWorkerPool const &) noexcept = delete;
    CopyWorkerPool &operator=(CopyWorkerPool &&) noexcept = delete;
    [[nodiscard]] uint32_t thread_count() const noexcept { return _thread_count; }
    /// Runs `slices[0]` on the calling thread and the rest on the workers, and
    /// returns once every slice has been copied.  `slices` must hold exactly
    /// `thread_count()` entries.
    void run(std::byte *base, StagingCopyTask const *tasks,
             WorkerSlice const *slices, CopyErrorState *error_state = nullptr) noexcept;
};

void CopyWorkerPool::_ensure_workers() noexcept {
    auto const want = _thread_count - 1u;
    if (_started.load(std::memory_order_acquire) == want) { return; }
    _threads.reserve(want);
    for (auto i = uint32_t{0u}; i < want; ++i) {
        _threads.emplace_back([this, i] { _worker_main(i + 1u); });
    }
    // Every worker publishes itself only after it latched the current generation,
    // so by the time this returns no worker can miss the very first job.
    while (_started.load(std::memory_order_acquire) != want) { LUISA_INTRIN_PAUSE(); }
}

void CopyWorkerPool::_worker_main(uint32_t index) noexcept {
    auto seen = _generation.load(std::memory_order_seq_cst);
    _started.fetch_add(1u, std::memory_order_release);
    while (true) {
        bool have_job = false;
        {
            auto const deadline = std::chrono::steady_clock::now() + kWorkerIdleSpinMs;
            for (auto poll = uint32_t{0u};; ++poll) {
                // `seq_cst` pairs with the destructor's `seq_cst` store *before* its
                // generation bump: a worker that observes the new generation can then
                // never go on to copy a job published by an already-dead pool.
                if (_stop.load(std::memory_order_seq_cst)) { return; }
                auto const generation = _generation.load(std::memory_order_seq_cst);
                if (generation != seen) {
                    seen = generation;
                    have_job = true;
                    break;
                }
                for (auto k = uint32_t{0u}; k < kPollPauses; ++k) { LUISA_INTRIN_PAUSE(); }
                if (poll % kPollsPerClockCheck == kPollsPerClockCheck - 1u &&
                    std::chrono::steady_clock::now() >= deadline) {
                    break;
                }
            }
            if (!have_job) {
                std::unique_lock lck{_mtx};
                // `seq_cst` here is the Dekker counterpart of `run()`'s `seq_cst`
                // generation bump followed by its `seq_cst` `_sleeping` load.
                _sleeping.fetch_add(1u, std::memory_order_seq_cst);
                _cv.wait(lck, [this, seen]() noexcept {
                    return _stop.load(std::memory_order_relaxed) ||
                           _generation.load(std::memory_order_seq_cst) != seen;
                });
                _sleeping.fetch_sub(1u, std::memory_order_seq_cst);
                if (_stop.load(std::memory_order_relaxed)) { return; }
                seen = _generation.load(std::memory_order_seq_cst);
            }
        }
        if (_stop.load(std::memory_order_seq_cst)) { return; }
        if (index < kMaxCopyThreads) {
            copy_slice(_job_base, _job_tasks, _job_slices[index], _job_error);
        }
        _remaining.fetch_sub(1u, std::memory_order_release);
    }
}

void CopyWorkerPool::run(std::byte *base, StagingCopyTask const *tasks,
                         WorkerSlice const *slices, CopyErrorState *error_state) noexcept {
    if (_thread_count <= 1u) {
        copy_slice(base, tasks, slices[0], error_state);
        return;
    }
    std::lock_guard run_lock{_run_mtx};
    _job_base = base;
    _job_tasks = tasks;
    _job_error = error_state;
    for (auto i = uint32_t{0u}; i < _thread_count; ++i) { _job_slices[i] = slices[i]; }
    _remaining.store(_thread_count - 1u, std::memory_order_relaxed);
    _ensure_workers();
    // `seq_cst` on this bump *and* on the `_sleeping` load below closes the Dekker
    // store-load window: with release/acquire, x86-64 could reorder the store of
    // `generation + 1` after the load of `_sleeping` while a worker reorders its
    // store of `_sleeping = 1` before its load of the generation, and both sides
    // would then believe the other one saw the update.
    _generation.fetch_add(1u, std::memory_order_seq_cst);
    if (_sleeping.load(std::memory_order_seq_cst) != 0u) {
        {
            std::lock_guard wake_lock{_mtx};
        }
        _cv.notify_all();
    }
    // Slice 0 runs on *this* thread only after the job is published, i.e. genuinely
    // in parallel with workers 1..N-1.
    copy_slice(base, tasks, slices[0], error_state);
    while (_remaining.load(std::memory_order_acquire) != 0u) { LUISA_INTRIN_PAUSE(); }
    _job_error = nullptr;
}

CopyWorkerPool::~CopyWorkerPool() noexcept {
    if (_threads.empty()) { return; }
    // Both operations are `seq_cst`: the stop store has to be ordered *before* the
    // generation bump so a worker woken by the bump cannot mistake it for a job.
    _stop.store(true, std::memory_order_seq_cst);
    _generation.fetch_add(1u, std::memory_order_seq_cst);
    {
        std::lock_guard wake_lock{_mtx};
    }
    _cv.notify_all();
    for (auto &thread : _threads) {
        if (thread.joinable()) { thread.join(); }
    }
    _threads.clear();
}

/// Run `body(i)` for every `i` in `[0, count)` on up to `threads` OS threads (the
/// calling thread participates).
///
/// Used by the GDeflate tile fan-out: decoding one tile is pure CPU work on a
/// private output range, so per-call threads are the right granularity (a
/// compressed request is a rare, large transfer, not a per-fragment one).
void parallel_for_tiles(uint32_t count, uint32_t threads,
                        std::function<void(uint32_t)> const &body) noexcept {
    if (count <= 1u || threads <= 1u) {
        for (auto i = uint32_t{0u}; i < count; i++) { body(i); }
        return;
    }
    auto workers = std::min<uint32_t>(threads, count) - 1u;
    std::atomic<uint32_t> next{0u};
    auto run = [&]() noexcept {
        for (;;) {
            auto i = next.fetch_add(1u, std::memory_order_relaxed);
            if (i >= count) { return; }
            body(i);
        }
    };
    luisa::vector<std::thread> pool;
    pool.reserve(workers);
    for (auto i = uint32_t{0u}; i < workers; i++) { pool.emplace_back(run); }
    run();
    for (auto &thread : pool) { thread.join(); }
}

}// namespace dx_upload_detail

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------
DxUploadGeometry dx_upload_resolve_geometry(
    const DStorageStreamOption &option, const DStorageConfig &config) noexcept {
    DxUploadGeometry geometry{};
    // Precedence: an explicit per-stream value wins, a defaulted option follows
    // `configure()`, and only then the documented default applies.
    auto requested = option.staging_buffer_size;
    if (requested == DStorageStreamOption::default_staging_buffer_size &&
        config.staging_buffer_size != 0u) {
        requested = config.staging_buffer_size;
    }
    if (requested == 0u) { requested = dx_upload_default_budget; }
    // A non-zero explicit budget below the documented minimum is rejected instead
    // of being rounded into a different request.
    if (requested < dx_upload_min_budget) { return {}; }
    auto budget = std::min(requested, dx_upload_max_budget);
    budget = (budget / dx_upload_min_slot) * dx_upload_min_slot;
    if (budget < dx_upload_min_budget) { return {}; }
    // Slot geometry: the preferred slot size (4 MiB, `LUISA_DX_DSTORAGE_SLOT_KB`)
    // clamped to a quarter of the budget, so a small budget keeps at least four
    // slots and a 64 KiB budget still resolves to 4 x 16 KiB.  The slot count is
    // then bounded by the budget, the documented ring cap and (for a CPU-cached
    // ring) the L3 footprint cap applied by the engine once it knows the device.
    auto preferred = dx_upload_detail::slot_kb_from_env();
    if (preferred == 0u) { preferred = dx_upload_detail::kDefaultSlotKb; }
    preferred = std::clamp<size_t>(preferred * 1024u, dx_upload_min_slot, dx_upload_max_slot);
    auto slot_size = std::min(preferred, std::max(dx_upload_min_slot, budget / 4u));
    slot_size = std::max(dx_upload_min_slot, (slot_size / dx_upload_min_slot) * dx_upload_min_slot);
    size_t slot_count = std::clamp<size_t>(budget / slot_size, 2u,
                                           dx_upload_detail::kCmdRingSize);
    while (slot_count > 2u && slot_size / dx_upload_min_slot * slot_count >
                                  budget / dx_upload_min_slot) {
        slot_size = std::max(dx_upload_min_slot, slot_size - dx_upload_min_slot);
    }
    auto requested_slots = dx_upload_detail::ring_slots_from_env();
    if (requested_slots != 0u) {
        slot_count = std::clamp<size_t>(requested_slots, 2u,
                                        std::min<size_t>(dx_upload_detail::kCmdRingSize,
                                                         budget / slot_size));
    }
    size_t arena = 0u;
    if (!dstorage_checked_mul(slot_size, slot_count, arena) ||
        arena == 0u || arena > budget) {
        return {};
    }
    geometry.budget_bytes = budget;
    geometry.slot_size = slot_size;
    geometry.slot_count = static_cast<uint32_t>(slot_count);
    geometry.arena_bytes = arena;
    geometry.io_threads = config.io_threads;
    return geometry;
}

luisa::string_view dx_upload_option_error(
    const DStorageStreamOption &option, const DStorageConfig &config) noexcept {
    if (option.type != DStorageStreamType::Upload) {
        return "not an upload stream option";
    }
    switch (option.upload_file_io_mode) {
        case DStorageUploadFileIOMode::Auto:
        case DStorageUploadFileIOMode::HostStaged: break;
        case DStorageUploadFileIOMode::Native:
            return "upload Native file I/O is not available on DirectX "
                   "(the uploader is host staged)";
        default: return "unknown upload file I/O mode";
    }
    if (option.require_hardware_direct_io) {
        return "require_hardware_direct_io is not available on DirectX uploads "
               "(positional reads into a host staging ring)";
    }
    if (!dx_upload_resolve_geometry(option, config).valid()) {
        return "invalid upload staging geometry (budget/slot size)";
    }
    return {};
}

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------
struct DxUploadEngine::Impl {
    Device *device{nullptr};
    DStorageCommandQueue *queue{nullptr};
    DxDStorageState *ext{nullptr};
    DxUploadGeometry geometry{};
    bool valid{false};
    DStoragePriority priority{DStoragePriority::Normal};

    ComPtr<ID3D12CommandQueue> copy_queue;
    ComPtr<ID3D12Fence> copy_fence;
    std::atomic_uint64_t copy_submitted{0u};
    /// Highest COPY-fence value a wait has already observed, so an
    /// already-retired submission costs one relaxed load.
    std::atomic_uint64_t observed_copy_completed{0u};

    // ---- resolved tuning (read once, inert unless the env var is set) ------
    bool staging_cached{false};
    uint32_t copy_threads{1u};
    size_t parallel_threshold{0u};
    uint32_t spin_us{dx_upload_detail::kDefaultSpinUs};
    bool use_host_marker{false};
    /// Staged bytes of one submission of the current dispatch (`flush_unit` ==
    /// `slot_size` for a dispatch that does not need partial flushes).
    size_t flush_unit{0u};
    /// Start of the current flush-unit window inside the staging slot.
    size_t unit_start{0u};

    static constexpr size_t no_slot = std::numeric_limits<size_t>::max();

    /// One persistent host staging slot.  It owns no command object: a slot is
    /// reusable as soon as the DMA that read it retired.
    struct StagingSlot {
        ComPtr<ID3D12Resource> resource;
        std::byte *mapped{nullptr};
        size_t capacity{0u};
        /// Highest submitted COPY-fence value that read from this slot (0 => free).
        uint64_t busy_fence{0u};
        /// Host completion marker sequence of that submission (0 => none).
        uint32_t busy_marker{0u};
    };
    luisa::vector<StagingSlot> staging;
    size_t next_staging{0u};
    size_t current_staging{no_slot};
    size_t current_offset{0u};

    /// One command allocator/list pair.  Reusing it requires the *fence* (never the
    /// host marker) to prove the D3D12 runtime retired the list.
    struct CmdSlot {
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        /// The same list as `ID3D12GraphicsCommandList2`, when the device supports
        /// `WriteBufferImmediate` on COPY queues (null otherwise).
        ComPtr<ID3D12GraphicsCommandList2> list2;
        uint64_t busy_fence{0u};
    };
    luisa::vector<CmdSlot> cmds;
    size_t next_cmd{0u};

    /// One destination-resource state transition of the current submission.
    struct Transition {
        ID3D12Resource *resource{nullptr};
        uint32_t subresource{UINT32_MAX};
        D3D12_RESOURCE_STATES before{D3D12_RESOURCE_STATE_COMMON};
    };
    /// One coalesced buffer copy: `size` bytes from `src_offset` of the staging slot
    /// into `dst_offset` of `dst_resource`.
    struct PendingCopy {
        ID3D12Resource *dst_resource{nullptr};
        size_t dst_offset{0u};
        size_t src_offset{0u};
        size_t size{0u};
    };
    /// One placed-texture copy.
    struct PendingTextureCopy {
        ID3D12Resource *dst{nullptr};
        uint32_t subresource{0u};
        uint32_t x{0u};
        uint32_t y{0u};
        uint32_t z{0u};
        D3D12_TEXTURE_COPY_LOCATION source{};
    };
    luisa::vector<PendingCopy> pending_copies;
    luisa::vector<PendingTextureCopy> pending_textures;
    luisa::vector<Transition> transitions;
    /// Host copies of the current staging slot, materialized right before the
    /// submission (possibly in parallel, see `materialize_deferred`).
    luisa::vector<dx_upload_detail::StagingCopyTask> deferred_tasks;
    luisa::vector<dx_upload_detail::StagingCopyTask> split_tasks;
    luisa::vector<dx_upload_detail::WorkerSlice> slices;
    bool defer_copies{false};
    luisa::shared_ptr<dx_upload_detail::CopyWorkerPool> copy_pool;

    // ---- GPU host completion marker -------------------------------------
    ComPtr<ID3D12Resource> marker_resource;
    D3D12_GPU_VIRTUAL_ADDRESS marker_gpu_va{0u};
    std::atomic<uint32_t> *marker_ptr{nullptr};
    uint32_t marker_seq{0u};

    // ---- waiting ----------------------------------------------------------
    /// Reusable Win32 event of the calling thread's blocking fence wait.
    HANDLE fence_event{nullptr};
    std::mutex wait_event_mtx;
    /// Retire-thread private events: the fence completion it waits for and the
    /// wake-up a new publication (or `stopping`) sends.
    HANDLE retire_fence_event{nullptr};
    HANDLE retire_wake_event{nullptr};

    /// Pending GPU waits (`wait()`), applied to the next submission.
    luisa::vector<std::pair<ComPtr<ID3D12Fence>, uint64_t>> pending_waits;
    std::atomic_bool has_pending_waits{false};
    std::mutex wait_mtx;

    /// Cancellation rules `(mask, value)`: a descriptor whose tag satisfies
    /// `(tag & mask) == value` is skipped and reported as `Cancelled`.
    luisa::vector<std::pair<uint64_t, uint64_t>> cancel_rules;
    std::atomic_bool has_cancel_rules{false};
    std::mutex cancel_mtx;

    /// One engine frame whose retention/callbacks retire with `native_frame`.
    struct FrameRecord {
        uint64_t frame{0u};
        /// Highest submitted COPY-fence value of this frame (0 => host-only).
        uint64_t native_frame{0u};
        /// Host completion marker of that submission (0 => fence-only wait).
        uint32_t marker_seq{0u};
        luisa::vector<uint64_t> host_allocs;
        luisa::vector<ComPtr<ID3D12Resource>> resources;
        luisa::vector<vstd::function<void()>> callbacks;
        luisa::vector<LCEvent const *> events;
        luisa::vector<uint64_t> event_values;
        uint32_t requests{0u};
        uint64_t bytes{0u};
        bool failed{false};
    };
    /// Resources / owned host allocations whose frame retired via the GPU host
    /// completion marker before the WDDM fence caught up; released once
    /// `copy_fence->GetCompletedValue() >= native_frame` (or in `~Impl()`).
    struct RetiredResourceBatch {
        uint64_t native_frame{0u};
        luisa::vector<uint64_t> host_allocs;
        luisa::vector<ComPtr<ID3D12Resource>> resources;
    };
    std::mutex frame_mtx;
    std::condition_variable frame_cv;
    /// Frames with a native submission, ascending; the front is the oldest.
    std::deque<FrameRecord> frames;
    /// `signal`/`add_event` publication records (not part of an engine frame).
    std::deque<FrameRecord> publications;
    /// Retained D3D12 resources / owned host allocs waiting for strict fence retirement.
    std::deque<RetiredResourceBatch> retired_resources;
    /// Highest frame number that carries callbacks, events, or failure requiring the
    /// background retire thread (0 when no async frame has ever been published).
    std::atomic_uint64_t async_tail_frame{0u};
    std::atomic_uint64_t completed_frame{0u};
    std::atomic_uint64_t last_frame{0u};

    std::atomic_uint32_t pending_requests{0u};
    std::atomic_uint64_t pending_bytes{0u};

    /// Serialises recording; one stream records one dispatch at a time.
    std::mutex encode_mtx;
    /// Highest value submitted by the current `execute()` (guarded by `encode_mtx`).
    uint64_t submission_max{0u};
    /// True when GPU waits have been queued on `copy_queue` since the last fence
    /// signal, so a host-only copy knows it must synchronize the queue first.
    bool has_unflushed_gpu_waits{false};
    /// True when the immediately preceding `signal_after_wait()` failed so the
    /// paired `add_event()` poisons the event instead of hanging on a missing fence.
    bool last_signal_failed{false};
    /// Retention collected by the recording dispatch.
    FrameRecord *recording{nullptr};
    /// O(1) duplicate check of `retain_resource()` (a dispatch repeats the same
    /// destination resource once per fragment).
    ID3D12Resource *last_retained_resource{nullptr};
    /// One-entry cache of the pinned upload range of the dispatch: 1024 fragments
    /// of one memory source must not take the pin lock 1024 times.
    struct PinnedCache {
        uint64_t handle{0u};
        std::byte const *base{nullptr};
        size_t size{0u};
        bool valid{false};
    } pinned_cache;

    std::thread retire_thread;
    std::condition_variable retire_cv;
    std::atomic_bool stopping{false};
    std::atomic_bool device_lost{false};
    /// Set while the retire thread is delivering user callbacks/events: those
    /// must never wait for retirement (they run on the thread that advances it).
    static inline thread_local bool inside_callback = false;

    /// Reusable host scratch: compressed source bytes, decoded bytes, file read
    /// buffer and re-pitched texture staging.
    luisa::vector<std::byte> compressed_scratch;
    luisa::vector<std::byte> decode_scratch;
    luisa::vector<std::byte> file_scratch;
    luisa::vector<std::byte> repitch_scratch;

    Impl(Device *dev, DStorageCommandQueue *q, DxDStorageState *e,
         const DStorageStreamOption &option, const DStorageConfig &config) noexcept;
    ~Impl() noexcept;

    [[nodiscard]] bool create_resources() noexcept;

    // ---- waiting ---------------------------------------------------------
    void mark_device_lost(uint64_t completed, uint64_t value) noexcept;
    void note_completed(uint64_t completed) noexcept;
    [[nodiscard]] bool wait_fence_fast(uint64_t value, bool allow_spin = true,
                                       bool ignore_stopping = false) noexcept;
    [[nodiscard]] bool wait_marker_or_fence(uint64_t value, uint32_t seq) noexcept;
    [[nodiscard]] uint32_t next_marker_seq() noexcept;

    // ---- staging ---------------------------------------------------------
    [[nodiscard]] bool acquire_staging() noexcept;
    void release_staging() noexcept;
    [[nodiscard]] bool stage_space(size_t want, size_t alignment,
                                   size_t &take, size_t &offset) noexcept;
    [[nodiscard]] bool reserve_exact(size_t bytes, size_t alignment,
                                     size_t &offset) noexcept;
    [[nodiscard]] bool materialize_deferred() noexcept;
    [[nodiscard]] bool acquire_cmd(size_t &index) noexcept;
    [[nodiscard]] bool require_copy_dest(ID3D12Resource *resource, uint32_t subresource,
                                         D3D12_RESOURCE_STATES init_state) noexcept;
    /// Submit everything staged in the current slot (and its command slot).
    [[nodiscard]] bool flush_staged(bool release) noexcept;
    void abort_staged() noexcept;
    /// Submit the pending GPU waits on the COPY queue.  Returns false on failure.
    [[nodiscard]] bool apply_pending_waits() noexcept;
    /// Signal `fences` on the COPY queue ordered behind prior submissions.
    [[nodiscard]] uint64_t submit_signals(luisa::span<ID3D12Fence *const> fences,
                                          luisa::span<const uint64_t> values) noexcept;

    void retain_resource(ID3D12Resource *resource) noexcept;
    void release_record(FrameRecord &record) noexcept;
    void poison_and_release_record(FrameRecord &record) noexcept;
    void reap_retired_resources_locked(uint64_t completed_fence) noexcept;
    void reap_completed_frames_nonblocking() noexcept;
    void retire_loop() noexcept;
    void publish_frame(FrameRecord &&record) noexcept;

    [[nodiscard]] bool has_error_handler() noexcept;
    void report(DStorageErrorCode code, int64_t native_code, uint64_t tag,
                luisa::string message) noexcept;
    /// Report a failed request.  With an error handler the request is skipped and
    /// the stream stays usable; without one the failure is fatal (fail loud).
    void fail_request(DStorageErrorCode code, int64_t native_code, uint64_t tag,
                      luisa::string message) noexcept;
    [[nodiscard]] bool is_cancelled(uint64_t tag) noexcept;

    // ---- lowering -------------------------------------------------------
    /// One descriptor's source range.  Every offset handed to the helpers below
    /// is *relative* to the request start, so the same lowering code serves a file
    /// and a memory source.
    struct SourceRef {
        bool from_file{false};
        DStorageFileImpl *file{nullptr};
        /// Byte 0 of the request inside a memory source (null for a file source).
        std::byte const *memory{nullptr};
        /// Byte 0 of the request when the bytes are directly addressable from the
        /// host (a read-only memory-mapped file or a pinned memory range).  The
        /// deferred/parallel staging copy path needs exactly this: a plain
        /// `memcpy` source instead of a syscall.
        std::byte const *direct{nullptr};
        /// Absolute file offset of byte 0 of the request.
        size_t file_offset{0u};
    };

    [[nodiscard]] bool read_source(SourceRef const &src, size_t offset,
                                   std::byte *dst, size_t bytes) noexcept;
    [[nodiscard]] bool emit_buffer(SourceRef const &src, Buffer *dst,
                                   size_t dst_offset, size_t bytes,
                                   uint64_t tag) noexcept;
    [[nodiscard]] bool load_decoded(SourceRef const &src, size_t src_offset, size_t src_size,
                                    size_t expected_uncompressed, bool exact_size,
                                    size_t &decoded_bytes, std::byte *&decoded,
                                    DStorageErrorCode &err_code, int64_t &native_err) noexcept;
    [[nodiscard]] bool emit_texture_region(SourceRef const &src, size_t &consumed,
                                           size_t src_size, TextureBase *tex, uint32_t level,
                                           uint32_t const *box_offset, uint32_t const *box_size,
                                           PixelStorage storage,
                                           DStorageTextureLayout layout,
                                           uint32_t row_pitch_bytes,
                                           uint32_t slice_pitch_bytes,
                                           uint64_t tag) noexcept;
    [[nodiscard]] bool emit_host_memory(SourceRef const &src, size_t src_size,
                                        std::byte *dst, size_t dst_capacity,
                                        bool compressed, uint64_t tag) noexcept;
    [[nodiscard]] bool emit_descriptor(UploadDescView const &desc) noexcept;
    void record_success(size_t bytes) noexcept;

    // ---- dispatch / event protocol ---------------------------------------
    uint64_t execute(const luisa::vector<luisa::compute::DStorageCommand> &commands,
                     luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept;
    void complete(uint64_t frame) noexcept;
    void complete() noexcept;
    void wait(ID3D12Fence *fence, uint64_t value) noexcept;
    void signal(ID3D12Fence *fence, uint64_t value) noexcept;
    void signal_after_wait(ID3D12Fence *fence, uint64_t value,
                           ID3D12Fence *wait_fence, uint64_t wait_value,
                           ID3D12Fence *mirror_fence, uint64_t mirror_value) noexcept;
    void add_event(LCEvent const *evt, uint64_t value) noexcept;
    void cancel_requests(uint64_t mask, uint64_t value) noexcept;
    [[nodiscard]] luisa::compute::DStorageQueueStatus status() const noexcept;
    [[nodiscard]] luisa::compute::DStorageStreamInfo info() const noexcept;
};

DxUploadEngine::Impl::Impl(Device *dev, DStorageCommandQueue *q, DxDStorageState *e,
                           const DStorageStreamOption &option,
                           const DStorageConfig &config) noexcept
    : device{dev}, queue{q}, ext{e} {
    geometry = dx_upload_resolve_geometry(option, config);
    priority = option.priority;
    if (!geometry.valid()) { return; }
    if (option.staging_buffer_size != DStorageStreamOption::default_staging_buffer_size &&
        option.staging_buffer_size > dx_upload_max_budget) {
        LUISA_WARNING("DirectX upload: the requested staging budget {} byte(s) is "
                      "clamped to the documented maximum of {} byte(s).",
                      option.staging_buffer_size, dx_upload_max_budget);
    }
    copy_threads = dx_upload_detail::copy_threads_from_env();
    parallel_threshold = dx_upload_detail::parallel_kb_from_env() * 1024u;
    spin_us = dx_upload_detail::spin_us_from_env();
    use_host_marker = dx_upload_detail::host_marker_from_env();
    flush_unit = geometry.slot_size;
    if (!create_resources()) { return; }
    valid = true;
    retire_thread = std::thread{[this] { retire_loop(); }};
}

DxUploadEngine::Impl::~Impl() noexcept {
    {
        std::lock_guard lck{frame_mtx};
        stopping.store(true, std::memory_order_release);
    }
    retire_cv.notify_all();
    if (retire_wake_event != nullptr) { ::SetEvent(retire_wake_event); }
    if (retire_thread.joinable()) { retire_thread.join(); }
    // Drain every GPU submission before the slots, allocators, lists and native
    // resources are released.  `ignore_stopping = true` ensures we still wait for
    // in-flight GPU work even though `stopping` is already set.
    if (copy_fence != nullptr) {
        auto target = copy_submitted.load(std::memory_order_acquire);
        if (target != 0u) {
            (void)wait_fence_fast(target, /*allow_spin=*/false, /*ignore_stopping=*/true);
        }
    }
    {
        std::lock_guard lck{frame_mtx};
        for (auto &record : frames) { poison_and_release_record(record); }
        frames.clear();
        for (auto &record : publications) { poison_and_release_record(record); }
        publications.clear();
        reap_retired_resources_locked(std::numeric_limits<uint64_t>::max());
    }
    for (auto &slot : staging) {
        if (slot.mapped != nullptr && slot.resource != nullptr) {
            slot.resource->Unmap(0u, nullptr);
            slot.mapped = nullptr;
        }
    }
    staging.clear();
    if (marker_ptr != nullptr && marker_resource != nullptr) {
        marker_resource->Unmap(0u, nullptr);
        marker_ptr = nullptr;
    }
    marker_resource.Reset();
    cmds.clear();
    copy_pool.reset();
    for (auto *event : {&fence_event, &retire_fence_event, &retire_wake_event}) {
        if (*event != nullptr) {
            ::CloseHandle(*event);
            *event = nullptr;
        }
    }
    copy_fence.Reset();
    copy_queue.Reset();
}

bool DxUploadEngine::Impl::create_resources() noexcept {
    if (device->device_settings != nullptr) {
        if (auto *configured = device->device_settings->CreateQueue(
                D3D12_COMMAND_LIST_TYPE_COPY)) {
            copy_queue.Attach(configured);
        }
    }
    if (copy_queue == nullptr) {
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
        queue_desc.Priority = upload_queue_priority(priority);
        queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
        if (FAILED(device->device->CreateCommandQueue(
                &queue_desc, IID_PPV_ARGS(copy_queue.GetAddressOf())))) {
            LUISA_WARNING("DirectX upload: cannot create the D3D12 COPY queue.");
            return false;
        }
    }
    if (FAILED(device->device->CreateFence(0u, D3D12_FENCE_FLAG_NONE,
                                           IID_PPV_ARGS(copy_fence.GetAddressOf())))) {
        LUISA_WARNING("DirectX upload: cannot create the staging fence.");
        return false;
    }
    // ---- waiting primitives: no `sleep_for` anywhere on the hot path ------
    fence_event = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    retire_fence_event = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    retire_wake_event = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (fence_event == nullptr || retire_fence_event == nullptr ||
        retire_wake_event == nullptr) {
        LUISA_WARNING("DirectX upload: cannot create the fence wait events.");
        return false;
    }
    // ---- staging memory kind ---------------------------------------------
    auto const requested_mem = dx_upload_detail::staging_mem_from_env();
    auto coherent_write_back = true;
    if (device->device != nullptr) {
        D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
        if (SUCCEEDED(device->device->CheckFeatureSupport(
                D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)))) {
            // A non-coherent UMA part pays a cache flush per slot; the write-combined
            // heap is the safe default there.
            coherent_write_back = !arch.UMA || arch.CacheCoherentUMA;
        }
    }
    if (requested_mem != 0u) {
        staging_cached = requested_mem == 1u;
        if (staging_cached && !coherent_write_back) {
            LUISA_WARNING("DirectX upload: LUISA_DX_DSTORAGE_STAGING_MEM=cached was "
                          "requested on a non-coherent UMA device; the uploader keeps "
                          "the CPU-cached ring anyway (it falls back to UPLOAD if the "
                          "heap is rejected).");
        }
    } else {
        // `auto`: the CPU-cached write-back heap only wins when at least two host
        // threads fill the ring (single-threaded read-for-ownership stores into
        // cached memory lose to write-combining).
        staging_cached = coherent_write_back && copy_threads >= 2u;
    }
    // A CPU-cached ring has to stay inside the CPU L3, so it keeps at most
    // `kCachedRingSlots` slots of at most `kMaxCachedRingBytes` in total.  An
    // explicit `LUISA_DX_DSTORAGE_RING_SLOTS`/`SLOT_KB` request wins over the cap:
    // it exists precisely so a host with a different L3 size can be swept.
    auto const explicit_ring = dx_upload_detail::ring_slots_from_env() != 0u;
    if (staging_cached && !explicit_ring &&
        geometry.slot_count > dx_upload_detail::kCachedRingSlots) {
        geometry.slot_count = dx_upload_detail::kCachedRingSlots;
        geometry.arena_bytes = geometry.slot_size * geometry.slot_count;
    }
    while (staging_cached && !explicit_ring && geometry.slot_count > 2u &&
           geometry.arena_bytes > dx_upload_detail::kMaxCachedRingBytes) {
        geometry.slot_count--;
        geometry.arena_bytes = geometry.slot_size * geometry.slot_count;
    }
    if (geometry.arena_bytes > geometry.budget_bytes) {
        LUISA_WARNING("DirectX upload: cannot fit {} slot(s) of {} byte(s) into the "
                      "{} byte staging budget.",
                      geometry.slot_count, geometry.slot_size, geometry.budget_bytes);
        return false;
    }
    // ---- staging ring ------------------------------------------------------
    staging.resize(geometry.slot_count);
    auto desc = CD3DX12_RESOURCE_DESC::Buffer(geometry.slot_size);
    for (size_t i = 0u; i < staging.size(); ++i) {
        auto &slot = staging[i];
        bool slot_is_cached = false;
        if (staging_cached) {
            D3D12_HEAP_PROPERTIES write_back{
                D3D12_HEAP_TYPE_CUSTOM,
                D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                D3D12_MEMORY_POOL_L0,
                0u,
                0u};
            auto hr = device->device->CreateCommittedResource(
                &write_back, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                IID_PPV_ARGS(slot.resource.GetAddressOf()));
            if (SUCCEEDED(hr)) {
                slot_is_cached = true;
            } else {
                LUISA_WARNING("DirectX upload: the CPU-cached write-back staging heap "
                              "was rejected on slot {} (hr = {:#x}); falling back to the "
                              "write-combined UPLOAD heap.",
                              i, static_cast<uint32_t>(hr));
                staging_cached = false;
                // Release any earlier cached slots and recreate them as UPLOAD so the
                // ring stays uniform.
                for (size_t j = 0u; j < i; ++j) {
                    if (staging[j].mapped != nullptr && staging[j].resource != nullptr) {
                        staging[j].resource->Unmap(0u, nullptr);
                        staging[j].mapped = nullptr;
                    }
                    staging[j].resource.Reset();
                }
                i = static_cast<size_t>(-1);
                continue;
            }
        }
        if (slot.resource == nullptr) {
            auto prop = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
            if (FAILED(device->device->CreateCommittedResource(
                    &prop, D3D12_HEAP_FLAG_NONE, &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                    IID_PPV_ARGS(slot.resource.GetAddressOf())))) {
                LUISA_WARNING("DirectX upload: cannot allocate a {} byte staging slot.",
                              geometry.slot_size);
                return false;
            }
        }
        void *mapped = nullptr;
        D3D12_RANGE empty_read{0u, 0u};
        auto map_hr = slot_is_cached
                          ? slot.resource->Map(0u, nullptr, &mapped)
                          : slot.resource->Map(0u, &empty_read, &mapped);
        if (FAILED(map_hr) || mapped == nullptr) {
            LUISA_WARNING("DirectX upload: cannot map a staging slot.");
            return false;
        }
        slot.mapped = static_cast<std::byte *>(mapped);
        slot.capacity = geometry.slot_size;
    }
    geometry.arena_bytes = geometry.slot_size * geometry.slot_count;
    // ---- command ring ------------------------------------------------------
    cmds.resize(dx_upload_detail::kCmdRingSize);
    for (auto &cmd : cmds) {
        if (FAILED(device->device->CreateCommandAllocator(
                D3D12_COMMAND_LIST_TYPE_COPY,
                IID_PPV_ARGS(cmd.allocator.GetAddressOf())))) {
            LUISA_WARNING("DirectX upload: cannot create a COPY command allocator.");
            return false;
        }
        if (FAILED(device->device->CreateCommandList(
                0u, D3D12_COMMAND_LIST_TYPE_COPY, cmd.allocator.Get(),
                nullptr, IID_PPV_ARGS(cmd.list.GetAddressOf())))) {
            LUISA_WARNING("DirectX upload: cannot create a COPY command list.");
            return false;
        }
        // A fresh list is created open; close it so `acquire_cmd()` always resets a
        // closed list.
        (void)cmd.list->Close();
    }
    // ---- GPU host completion marker --------------------------------------
    if (use_host_marker) {
        bool supported = false;
        D3D12_FEATURE_DATA_D3D12_OPTIONS3 options3{};
        if (SUCCEEDED(device->device->CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS3, &options3, sizeof(options3)))) {
            supported = (options3.WriteBufferImmediateSupportFlags &
                         D3D12_COMMAND_LIST_SUPPORT_FLAG_COPY) != 0;
        }
        if (supported) {
            for (auto &cmd : cmds) {
                if (FAILED(cmd.list.As(&cmd.list2))) {
                    supported = false;
                    break;
                }
            }
        }
        if (supported) {
            auto marker_desc = CD3DX12_RESOURCE_DESC::Buffer(64u);
            auto readback = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
            // A `WriteBufferImmediate` destination has to be in COPY_DEST and never
            // leaves it: the copy queue writes it and the CPU only reads the mapping.
            if (FAILED(device->device->CreateCommittedResource(
                    &readback, D3D12_HEAP_FLAG_NONE, &marker_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                    IID_PPV_ARGS(marker_resource.GetAddressOf())))) {
                supported = false;
            }
        }
        if (supported) {
            void *mapped = nullptr;
            D3D12_RANGE read_range{0u, sizeof(uint32_t)};
            if (FAILED(marker_resource->Map(0u, &read_range, &mapped)) ||
                mapped == nullptr) {
                supported = false;
            } else {
                std::memset(mapped, 0, sizeof(uint32_t));
                marker_ptr = reinterpret_cast<std::atomic<uint32_t> *>(mapped);
                marker_gpu_va = marker_resource->GetGPUVirtualAddress();
            }
        }
        if (!supported) {
            marker_resource.Reset();
            marker_ptr = nullptr;
            marker_gpu_va = 0u;
            for (auto &cmd : cmds) { cmd.list2.Reset(); }
            LUISA_VERBOSE("DirectX upload: the device does not support the COPY-queue "
                          "host completion marker; the uploader waits on the fence.");
        }
        use_host_marker = supported;
    }
    if (!use_host_marker) {
        for (auto &cmd : cmds) { cmd.list2.Reset(); }
    }
    LUISA_VERBOSE("DirectX upload stream: {} slot(s) of {} byte(s) ({} arena, {} "
                  "staging), {} command slot(s), {} copy thread(s), spin {} us, "
                  "host marker {}.",
                  geometry.slot_count, geometry.slot_size, geometry.arena_bytes,
                  staging_cached ? "cpu-cached write-back" : "write-combined",
                  cmds.size(), copy_threads, spin_us,
                  use_host_marker ? "on" : "off");
    return true;
}

void DxUploadEngine::Impl::mark_device_lost(uint64_t completed, uint64_t value) noexcept {
    device_lost.store(true, std::memory_order_release);
    retire_cv.notify_all();
    if (retire_wake_event != nullptr) { ::SetEvent(retire_wake_event); }
    LUISA_WARNING("DirectX upload: the staging fence reported device removal "
                  "(completed = {:#x}, want {}, device reason {:#x}); the stream "
                  "fails closed.",
                  completed, value,
                  static_cast<uint32_t>(device->device->GetDeviceRemovedReason()));
}

void DxUploadEngine::Impl::note_completed(uint64_t completed) noexcept {
    auto previous = observed_copy_completed.load(std::memory_order_relaxed);
    while (previous < completed) {
        if (observed_copy_completed.compare_exchange_weak(previous, completed,
                                                          std::memory_order_release,
                                                          std::memory_order_relaxed)) {
            return;
        }
    }
}

bool DxUploadEngine::Impl::wait_fence_fast(uint64_t value, bool allow_spin,
                                           bool ignore_stopping) noexcept {
    if (value == 0u) { return true; }
    auto *fence = copy_fence.Get();
    if (fence == nullptr) { return false; }
    auto completed = fence->GetCompletedValue();
    if (completed == std::numeric_limits<uint64_t>::max()) {
        mark_device_lost(completed, value);
        return false;
    }
    if (completed >= value) {
        note_completed(completed);
        return true;
    }
    if (!ignore_stopping && stopping.load(std::memory_order_acquire)) { return false; }
    if (allow_spin && spin_us != 0u) {
        // Bounded spin: the GPU is usually a few microseconds behind (the host is
        // filling the next staging window while this submission runs), and a
        // blocking wait there would cost a kernel block plus a wake-up.  64 pauses
        // between two queries keeps the driver call rate low while staying far
        // below a microsecond of latency; the clock is only read every 8th poll.
        auto const deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds{spin_us};
        uint32_t polls = 0u;
        for (;;) {
            for (auto k = uint32_t{0u}; k < 64u; ++k) { LUISA_INTRIN_PAUSE(); }
            completed = fence->GetCompletedValue();
            if (completed == std::numeric_limits<uint64_t>::max()) {
                mark_device_lost(completed, value);
                return false;
            }
            if (completed >= value) {
                note_completed(completed);
                return true;
            }
            if ((++polls & 7u) == 0u && std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            if (!ignore_stopping && stopping.load(std::memory_order_acquire)) {
                return false;
            }
        }
    }
    if (device->device_settings != nullptr &&
        device->device_settings->SyncFence(fence, value)) {
        // A configuration that implements the synchronous wait owns the device-lost
        // policy; re-check the sentinel so it can never be read as "ready".
        completed = fence->GetCompletedValue();
        if (completed == std::numeric_limits<uint64_t>::max()) {
            mark_device_lost(completed, value);
            return false;
        }
        note_completed(completed);
        return true;
    }
    // Blocking fallback: one reusable Win32 event registered on the fence.  The wait
    // is deliberately unbounded (the queue is created with DISABLE_GPU_TIMEOUT, so a
    // slow copy is legal); a removed device is the only failure.
    std::lock_guard event_lock{wait_event_mtx};
    for (;;) {
        ::ResetEvent(fence_event);
        auto hr = fence->SetEventOnCompletion(value, fence_event);
        if (FAILED(hr)) {
            LUISA_WARNING("DirectX upload: cannot register the staging fence "
                          "completion (hr = {:#x}).",
                          static_cast<uint32_t>(hr));
            return false;
        }
        // The runtime signals immediately when the value already retired, so the
        // re-check below cannot miss a completion.
        for (;;) {
            auto wait = ::WaitForSingleObject(fence_event, 1000u);
            completed = fence->GetCompletedValue();
            if (completed == std::numeric_limits<uint64_t>::max()) {
                mark_device_lost(completed, value);
                return false;
            }
            if (completed >= value) {
                note_completed(completed);
                return true;
            }
            if (!ignore_stopping && stopping.load(std::memory_order_acquire)) {
                return false;
            }
            if (wait == WAIT_OBJECT_0) {
                // Signalled but not complete: re-register and wait again.
                break;
            }
            if (wait != WAIT_TIMEOUT) {
                LUISA_WARNING("DirectX upload: waiting for fence value {} failed "
                              "(GetLastError = {}).",
                              value, static_cast<uint32_t>(::GetLastError()));
                return false;
            }
        }
    }
}

uint32_t DxUploadEngine::Impl::next_marker_seq() noexcept {
    if (++marker_seq == 0u) { ++marker_seq; }
    return marker_seq;
}

bool DxUploadEngine::Impl::wait_marker_or_fence(uint64_t value, uint32_t seq) noexcept {
    if (value == 0u) { return true; }
    if (observed_copy_completed.load(std::memory_order_acquire) >= value) { return true; }
    if (marker_ptr != nullptr && seq != 0u) {
        // The marker is written at the tail of the same command list, after every
        // copy it carried, so its sequence reaching `seq` proves the transfer
        // complete without the KMD fence-propagation latency of a fence query.  The
        // subtraction is wrap-safe because the sequence never takes the value 0.
        if (static_cast<int32_t>(marker_ptr->load(std::memory_order_acquire) - seq) >= 0) {
            return true;
        }
        if (spin_us != 0u) {
            auto const deadline = std::chrono::steady_clock::now() +
                                  std::chrono::microseconds{spin_us};
            uint32_t polls = 0u;
            for (;;) {
                LUISA_INTRIN_PAUSE();
                if (static_cast<int32_t>(marker_ptr->load(std::memory_order_acquire) -
                                         seq) >= 0) {
                    return true;
                }
                if ((++polls & 63u) == 0u &&
                    std::chrono::steady_clock::now() >= deadline) {
                    break;
                }
                if (device_lost.load(std::memory_order_acquire)) { break; }
            }
        }
        // The spin above already burned the budget: block straight away.
        return wait_fence_fast(value, /*allow_spin=*/false);
    }
    return wait_fence_fast(value, /*allow_spin=*/true);
}

// ---------------------------------------------------------------------------
// Staging ring, command ring and submission
// ---------------------------------------------------------------------------
void DxUploadEngine::Impl::release_staging() noexcept {
    current_staging = no_slot;
    current_offset = 0u;
    unit_start = 0u;
}

bool DxUploadEngine::Impl::acquire_staging() noexcept {
    release_staging();
    if (device_lost.load(std::memory_order_acquire)) { return false; }
    if (staging.empty()) { return false; }
    auto index = no_slot;
    for (size_t attempt = 0u; attempt < staging.size(); attempt++) {
        auto candidate = (next_staging + attempt) % staging.size();
        auto &slot = staging[candidate];
        if (slot.busy_fence == 0u) {
            index = candidate;
            break;
        }
        // A staging slot is reusable as soon as the DMA that read it retired, which
        // the host completion marker proves on the host without a fence query.  It
        // must never gate a command allocator reset (that needs the strict fence).
        if (wait_marker_or_fence(slot.busy_fence, slot.busy_marker)) {
            slot.busy_fence = 0u;
            slot.busy_marker = 0u;
            index = candidate;
            break;
        }
    }
    if (index == no_slot) {
        LUISA_WARNING("DirectX upload: no staging slot retired in time.");
        return false;
    }
    next_staging = (index + 1u) % staging.size();
    current_staging = index;
    current_offset = 0u;
    unit_start = 0u;
    return true;
}

bool DxUploadEngine::Impl::stage_space(size_t want, size_t alignment,
                                       size_t &take, size_t &offset) noexcept {
    if (want == 0u) { return false; }
    for (;;) {
        if (current_staging == no_slot && !acquire_staging()) { return false; }
        auto &slot = staging[current_staging];
        auto start = align_up(current_offset, alignment);
        if (start >= slot.capacity) {
            // The alignment padding no longer fits: submit what is staged and take a
            // fresh slot (never leave staged bytes behind).
            if (!flush_staged(/*release=*/true)) { return false; }
            continue;
        }
        auto limit = (flush_unit == 0u || flush_unit >= slot.capacity)
                         ? slot.capacity
                         : std::min(slot.capacity, unit_start + flush_unit);
        if (start >= limit) {
            // The current flush unit is full: submit it so the DMA of this unit
            // overlaps the host fill of the next one, then keep filling this slot.
            if (!flush_staged(/*release=*/false)) { return false; }
            continue;
        }
        auto room = limit - start;
        take = std::min(want, room);
        if (take == 0u) { return false; }
        offset = start;
        current_offset = start + take;
        return true;
    }
}

bool DxUploadEngine::Impl::reserve_exact(size_t bytes, size_t alignment,
                                         size_t &offset) noexcept {
    if (bytes == 0u || bytes > geometry.slot_size) { return false; }
    for (;;) {
        if (current_staging == no_slot && !acquire_staging()) { return false; }
        auto &slot = staging[current_staging];
        auto start = align_up(current_offset, alignment);
        if (start <= slot.capacity && bytes <= slot.capacity - start) {
            offset = start;
            current_offset = start + bytes;
            return true;
        }
        // A placed footprint has to stay contiguous inside one staging slot, so the
        // remainder of this slot is submitted and a whole slot is taken instead of
        // splitting the run.
        if (!flush_staged(/*release=*/true)) { return false; }
    }
}

bool DxUploadEngine::Impl::acquire_cmd(size_t &index) noexcept {
    if (device_lost.load(std::memory_order_acquire)) { return false; }
    if (cmds.empty()) { return false; }
    index = next_cmd % cmds.size();
    auto &cmd = cmds[index];
    if (cmd.busy_fence != 0u) {
        // Resetting an allocator is only legal once the D3D12 runtime retired the
        // list, and only the fence proves that - never the host marker.
        if (!wait_fence_fast(cmd.busy_fence, /*allow_spin=*/true)) { return false; }
        cmd.busy_fence = 0u;
    }
    if (FAILED(cmd.allocator->Reset()) ||
        FAILED(cmd.list->Reset(cmd.allocator.Get(), nullptr))) {
        LUISA_WARNING("DirectX upload: cannot reset a COPY command allocator/list.");
        return false;
    }
    next_cmd = (index + 1u) % cmds.size();
    return true;
}

bool DxUploadEngine::Impl::require_copy_dest(ID3D12Resource *resource, uint32_t subresource,
                                             D3D12_RESOURCE_STATES init_state) noexcept {
    if (resource == nullptr) { return false; }
    if (!needs_explicit_transition(init_state)) { return true; }
    for (auto const &entry : transitions) {
        if (entry.resource == resource && entry.subresource == subresource) { return true; }
    }
    transitions.emplace_back(Transition{resource, subresource, init_state});
    return true;
}

bool DxUploadEngine::Impl::materialize_deferred() noexcept {
    if (deferred_tasks.empty()) { return true; }
    if (current_staging == no_slot) {
        deferred_tasks.clear();
        return true;
    }
    auto *base = staging[current_staging].mapped;
    if (copy_pool == nullptr && copy_threads > 1u) {
        copy_pool = luisa::make_shared<dx_upload_detail::CopyWorkerPool>(copy_threads);
    }
    constexpr size_t kMinFileReadSplitBytes = 64ull * 1024ull;
    dx_upload_detail::CopyErrorState error_state{};
    bool used_split = false;
    if (copy_pool != nullptr && copy_pool->thread_count() > 1u) {
        used_split = true;
        // Split every task that is larger than one share into 64-byte pieces so even
        // a single 4 MiB copy is spread over all cores, then hand one contiguous
        // index range to each thread. File reads use a 64 KiB (4 KiB aligned)
        // floor so a fragmented request is never sub-split into tiny syscalls.
        auto const threads = copy_pool->thread_count();
        size_t total = 0u;
        for (auto const &task : deferred_tasks) { total += task.size; }
        auto const share = std::max<size_t>(64u, align_up((total + 2u * threads - 1u) / (2u * threads), 64u));
        auto const file_share = std::max<size_t>(kMinFileReadSplitBytes, align_up(share, 4096u));
        split_tasks.clear();
        for (auto const &task : deferred_tasks) {
            auto done = size_t{0u};
            if (task.src != nullptr) {
                while (done < task.size) {
                    auto piece = std::min(share, task.size - done);
                    split_tasks.emplace_back(dx_upload_detail::StagingCopyTask{
                        task.src + done, nullptr, 0u, task.tag, task.dst_off + done, piece});
                    done += piece;
                }
            } else {
                while (done < task.size) {
                    auto piece = std::min(file_share, task.size - done);
                    split_tasks.emplace_back(dx_upload_detail::StagingCopyTask{
                        nullptr, task.file, task.file_offset + done, task.tag,
                        task.dst_off + done, piece});
                    done += piece;
                }
            }
        }
        auto const count = split_tasks.size();
        auto const per = (count + threads - 1u) / threads;
        luisa::vector_resize(slices, threads);
        for (auto i = uint32_t{0u}; i < threads; i++) {
            auto begin = std::min<size_t>(i * per, count);
            auto end = std::min<size_t>(begin + per, count);
            slices[i] = dx_upload_detail::WorkerSlice{begin, end};
        }
        copy_pool->run(base, split_tasks.data(), slices.data(), &error_state);
    } else {
        copy_slice(base, deferred_tasks.data(),
                   dx_upload_detail::WorkerSlice{0u, deferred_tasks.size()}, &error_state);
    }
    if (error_state.failed.load(std::memory_order_acquire)) {
        auto const index = error_state.first_task.load(std::memory_order_acquire);
        auto const &tasks = used_split ? split_tasks : deferred_tasks;
        auto const native_err = static_cast<int64_t>(
            error_state.native_error.load(std::memory_order_acquire));
        if (index < tasks.size()) {
            auto const &t = tasks[index];
            auto const code = native_err != 0
                                  ? dstorage_classify_native_error(native_err)
                                  : DStorageErrorCode::IoError;
            fail_request(code, native_err, t.tag,
                         luisa::format("cannot read {} byte(s) at source offset {}",
                                       t.size, t.file_offset));
        } else {
            auto const code = native_err != 0
                                  ? dstorage_classify_native_error(native_err)
                                  : DStorageErrorCode::IoError;
            fail_request(code, native_err, 0u,
                         "the host staging copy of an upload submission failed");
        }
        deferred_tasks.clear();
        return false;
    }
    deferred_tasks.clear();
    return true;
}

bool DxUploadEngine::Impl::flush_staged(bool release) noexcept {
    if (current_staging == no_slot) { return true; }
    auto &slot = staging[current_staging];
    if (pending_copies.empty() && pending_textures.empty()) {
        // Nothing staged for the GPU: no submission is needed, only the slot release.
        if (release) { release_staging(); }
        return true;
    }
    if (!materialize_deferred()) {
        // `materialize_deferred` already reported the failing request.
        abort_staged();
        return false;
    }
    size_t cmd_index = 0u;
    if (!acquire_cmd(cmd_index)) {
        fail_request(DStorageErrorCode::DeviceError, 0, 0u,
                     "no D3D12 COPY command allocator retired in time");
        abort_staged();
        return false;
    }
    auto &cmd = cmds[cmd_index];
    // Destinations that need an explicit transition are moved to COPY_DEST up
    // front; a COMMON resource is implicitly promoted by its first copy.
    for (auto const &entry : transitions) {
        if (!needs_explicit_transition(entry.before)) { continue; }
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.Transition.pResource = entry.resource;
        barrier.Transition.Subresource = entry.subresource;
        barrier.Transition.StateBefore = entry.before;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        cmd.list->ResourceBarrier(1u, &barrier);
    }
    // One `CopyBufferRegion` per coalesced run instead of one per fragment: a
    // contiguous destination range is a single command even when it arrived as
    // hundreds of requests.
    for (auto const &copy : pending_copies) {
        cmd.list->CopyBufferRegion(copy.dst_resource, copy.dst_offset,
                                   slot.resource.Get(), copy.src_offset, copy.size);
    }
    for (auto const &copy : pending_textures) {
        // The placed footprint of the source is bound to the staging slot that holds
        // the bytes *now* (the copy was recorded while that slot was being filled).
        auto source = copy.source;
        source.pResource = slot.resource.Get();
        D3D12_TEXTURE_COPY_LOCATION dest{};
        dest.pResource = copy.dst;
        dest.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dest.SubresourceIndex = copy.subresource;
        cmd.list->CopyTextureRegion(&dest, copy.x, copy.y, copy.z, &source, nullptr);
    }
    // Restore every destination to the canonical state an ordinary stream leaves
    // behind, in reverse order of the transitions recorded above.
    for (auto i = transitions.size(); i > 0u; i--) {
        auto const &entry = transitions[i - 1u];
        if (!needs_explicit_transition(entry.before)) { continue; }
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.Transition.pResource = entry.resource;
        barrier.Transition.Subresource = entry.subresource;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.StateAfter = entry.before;
        cmd.list->ResourceBarrier(1u, &barrier);
    }
    // The marker is the last command of the list, so it can only retire after every
    // copy above it.
    uint32_t seq = 0u;
    if (use_host_marker && marker_ptr != nullptr && cmd.list2 != nullptr) {
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER parameter{};
        parameter.Dest = marker_gpu_va;
        parameter.Value = seq = next_marker_seq();
        // `MARKER_OUT` keeps the value out of the profiler's marker range while the
        // write itself stays a normal, ordered 32-bit store into the readback buffer.
        D3D12_WRITEBUFFERIMMEDIATE_MODE mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
        cmd.list2->WriteBufferImmediate(1u, &parameter, &mode);
    }
    auto value = copy_submitted.load(std::memory_order_relaxed) + 1u;
    auto close_hr = cmd.list->Close();
    if (FAILED(close_hr)) {
        if (is_device_removed_hr(close_hr)) {
            device_lost.store(true, std::memory_order_release);
        }
        fail_request(dstorage_classify_native_error(static_cast<int64_t>(close_hr)),
                     static_cast<int64_t>(close_hr), 0u,
                     "the D3D12 COPY command list of an upload could not be closed");
        abort_staged();
        return false;
    }
    // `ExecuteCommandLists` reports no HRESULT; a failed submission is observed
    // through the fence below and through the device-removal probe of the waits.
    ID3D12CommandList *lists[] = {cmd.list.Get()};
    copy_queue->ExecuteCommandLists(1u, lists);
    auto signal_result = copy_queue->Signal(copy_fence.Get(), value);
    if (FAILED(signal_result)) {
        if (is_device_removed_hr(signal_result)) {
            device_lost.store(true, std::memory_order_release);
        }
        fail_request(dstorage_classify_native_error(static_cast<int64_t>(signal_result)),
                     static_cast<int64_t>(signal_result), 0u,
                     "the D3D12 COPY submission of an upload failed");
        abort_staged();
        return false;
    }
    cmd.busy_fence = value;
    slot.busy_fence = value;
    slot.busy_marker = seq;
    copy_submitted.store(value, std::memory_order_release);
    has_unflushed_gpu_waits = false;
    submission_max = std::max(submission_max, value);
    if (recording != nullptr) {
        recording->native_frame = std::max(recording->native_frame, value);
        if (seq != 0u) { recording->marker_seq = seq; }
    }
    pending_copies.clear();
    pending_textures.clear();
    transitions.clear();
    if (release) {
        release_staging();
    } else {
        unit_start = current_offset;
    }
    return true;
}

void DxUploadEngine::Impl::abort_staged() noexcept {
    pending_copies.clear();
    pending_textures.clear();
    transitions.clear();
    deferred_tasks.clear();
    release_staging();
}

bool DxUploadEngine::Impl::apply_pending_waits() noexcept {
    luisa::vector<std::pair<ComPtr<ID3D12Fence>, uint64_t>> waits;
    if (!has_pending_waits.load(std::memory_order_acquire)) { return true; }
    {
        std::lock_guard lck{wait_mtx};
        waits.swap(pending_waits);
        has_pending_waits.store(false, std::memory_order_release);
    }
    if (waits.empty()) { return true; }
    // A completed wait is dropped; a failed one fails the stream closed.
    for (auto const &wait : waits) {
        auto *fence = wait.first.Get();
        if (fence == nullptr || wait.second == 0u) { continue; }
        auto completed = fence->GetCompletedValue();
        if (completed == std::numeric_limits<uint64_t>::max()) {
            device_lost.store(true, std::memory_order_release);
            return false;
        }
        if (completed >= wait.second) { continue; }
        if (device->device_settings != nullptr &&
            device->device_settings->WaitFence(copy_queue.Get(), fence, wait.second)) {
            has_unflushed_gpu_waits = true;
            continue;
        }
        auto wait_hr = copy_queue->Wait(fence, wait.second);
        if (FAILED(wait_hr)) {
            if (is_device_removed_hr(wait_hr)) {
                device_lost.store(true, std::memory_order_release);
            }
            fail_request(dstorage_classify_native_error(static_cast<int64_t>(wait_hr)),
                         static_cast<int64_t>(wait_hr), 0u,
                         "a D3D12 COPY queue fence wait failed");
            return false;
        }
        has_unflushed_gpu_waits = true;
    }
    return true;
}

uint64_t DxUploadEngine::Impl::submit_signals(luisa::span<ID3D12Fence *const> fences,
                                              luisa::span<const uint64_t> values) noexcept {
    if (fences.size() != values.size() || fences.empty()) { return 0u; }
    if (device_lost.load(std::memory_order_acquire)) { return 0u; }
    // Queue-level signals are strictly ordered behind every ExecuteCommandLists
    // and Wait already queued on `copy_queue`; no dummy command list is needed.
    auto value = copy_submitted.load(std::memory_order_relaxed) + 1u;
    for (auto i = 0u; i < fences.size(); i++) {
        if (fences[i] == nullptr || values[i] == 0u) { continue; }
        auto hr = copy_queue->Signal(fences[i], values[i]);
        if (FAILED(hr)) {
            if (is_device_removed_hr(hr)) {
                device_lost.store(true, std::memory_order_release);
            }
            LUISA_WARNING("DirectX upload: cannot record a fence signal (hr = {:#x}).",
                          static_cast<uint32_t>(hr));
            return 0u;
        }
    }
    // The staging fence still has to advance so the publication can retire.
    auto hr = copy_queue->Signal(copy_fence.Get(), value);
    if (FAILED(hr)) {
        if (is_device_removed_hr(hr)) {
            device_lost.store(true, std::memory_order_release);
        }
        LUISA_WARNING("DirectX upload: cannot signal the staging fence (hr = {:#x}).",
                      static_cast<uint32_t>(hr));
        return 0u;
    }
    copy_submitted.store(value, std::memory_order_release);
    has_unflushed_gpu_waits = false;
    submission_max = std::max(submission_max, value);
    return value;
}

void DxUploadEngine::Impl::retain_resource(ID3D12Resource *resource) noexcept {
    if (resource == nullptr || recording == nullptr) { return; }
    // A dispatch repeats the same destination buffer once per fragment, so the last
    // retained pointer answers almost every call in O(1).
    if (last_retained_resource == resource) { return; }
    for (auto const &retained : recording->resources) {
        if (retained.Get() == resource) { return; }
    }
    recording->resources.emplace_back(resource);
    last_retained_resource = resource;
}

void DxUploadEngine::Impl::release_record(FrameRecord &record) noexcept {
    if (ext != nullptr) {
        for (auto handle : record.host_allocs) { ext->release_host_alloc(handle); }
    }
    record.host_allocs.clear();
    record.resources.clear();
    record.callbacks.clear();
    record.events.clear();
    record.event_values.clear();
}

void DxUploadEngine::Impl::poison_and_release_record(FrameRecord &record) noexcept {
    for (auto *evt : record.events) {
        if (evt != nullptr) {
            evt->poison();
            evt->release();
        }
    }
    record.events.clear();
    record.event_values.clear();
    release_record(record);
}

void DxUploadEngine::Impl::reap_retired_resources_locked(uint64_t completed_fence) noexcept {
    while (!retired_resources.empty() &&
           retired_resources.front().native_frame <= completed_fence) {
        auto batch = std::move(retired_resources.front());
        retired_resources.pop_front();
        if (ext != nullptr) {
            for (auto handle : batch.host_allocs) { ext->release_host_alloc(handle); }
        }
    }
}

void DxUploadEngine::Impl::reap_completed_frames_nonblocking() noexcept {
    if (copy_fence == nullptr) { return; }
    auto const completed = copy_fence->GetCompletedValue();
    if (completed == std::numeric_limits<uint64_t>::max()) { return; }
    note_completed(completed);
    auto const observed_marker = marker_ptr != nullptr
                                     ? marker_ptr->load(std::memory_order_acquire)
                                     : 0u;
    bool drained = false;
    {
        std::lock_guard lck{frame_mtx};
        reap_retired_resources_locked(completed);
        while (!frames.empty() &&
               frames.front().callbacks.empty() &&
               frames.front().events.empty() &&
               !frames.front().failed) {
            auto const &front = frames.front();
            bool ready = front.native_frame <= completed;
            if (!ready && marker_ptr != nullptr && front.marker_seq != 0u) {
                ready = static_cast<int32_t>(observed_marker - front.marker_seq) >= 0;
            }
            if (!ready) { break; }
            auto rec = std::move(frames.front());
            frames.pop_front();
            if (rec.native_frame <= completed) {
                release_record(rec);
            } else if (!rec.resources.empty() || !rec.host_allocs.empty()) {
                RetiredResourceBatch batch{};
                batch.native_frame = rec.native_frame;
                batch.host_allocs = std::move(rec.host_allocs);
                batch.resources = std::move(rec.resources);
                retired_resources.emplace_back(std::move(batch));
            }
            if (rec.requests != 0u) {
                pending_requests.fetch_sub(rec.requests, std::memory_order_acq_rel);
                pending_bytes.fetch_sub(rec.bytes, std::memory_order_acq_rel);
            }
            auto prev = completed_frame.load(std::memory_order_relaxed);
            while (prev < rec.frame) {
                if (completed_frame.compare_exchange_weak(prev, rec.frame,
                                                          std::memory_order_release,
                                                          std::memory_order_relaxed)) {
                    break;
                }
            }
            drained = true;
        }
    }
    if (drained) { frame_cv.notify_all(); }
}

// ---------------------------------------------------------------------------
// Retirement
// ---------------------------------------------------------------------------
void DxUploadEngine::Impl::retire_loop() noexcept {
    for (;;) {
        if (stopping.load(std::memory_order_acquire)) { return; }
        FrameRecord work{};
        bool has_work = false;
        bool is_frame = false;
        bool lost = false;
        std::deque<FrameRecord> lost_frames;
        std::deque<FrameRecord> lost_publications;
        uint64_t needed = 0u;
        {
            std::unique_lock lck{frame_mtx};
            if (stopping.load(std::memory_order_acquire)) { return; }
            // Sleep completely idle when no async work (callbacks, events, failed
            // frames, or event publications) is pending: callback-free frames retire
            // directly on the calling thread with zero retire-thread contention.
            auto const has_async =
                !publications.empty() ||
                async_tail_frame.load(std::memory_order_acquire) >
                    completed_frame.load(std::memory_order_acquire);
            if (!has_async && !device_lost.load(std::memory_order_acquire)) {
                retire_cv.wait(lck);
                continue;
            }
            auto probe_completed = [this]() noexcept -> uint64_t {
                return copy_fence != nullptr
                           ? copy_fence->GetCompletedValue()
                           : std::numeric_limits<uint64_t>::max();
            };
            auto completed = probe_completed();
            if (completed == std::numeric_limits<uint64_t>::max() ||
                device_lost.load(std::memory_order_acquire)) {
                device_lost.store(true, std::memory_order_release);
                if (!frames.empty() || !publications.empty()) {
                    lost_frames.swap(frames);
                    lost_publications.swap(publications);
                    lost = true;
                }
            } else {
                reap_retired_resources_locked(completed);
                if (!frames.empty() && frames.front().native_frame <= completed) {
                    work = std::move(frames.front());
                    frames.pop_front();
                    is_frame = true;
                    has_work = true;
                } else if (!publications.empty() &&
                           publications.front().native_frame <= completed &&
                           (frames.empty() ||
                            publications.front().native_frame < frames.front().native_frame)) {
                    work = std::move(publications.front());
                    publications.pop_front();
                    has_work = true;
                } else {
                    auto next_native = [this]() noexcept -> uint64_t {
                        auto value = std::numeric_limits<uint64_t>::max();
                        if (!frames.empty()) { value = std::min(value, frames.front().native_frame); }
                        if (!publications.empty()) {
                            value = std::min(value, publications.front().native_frame);
                        }
                        return value == std::numeric_limits<uint64_t>::max() ? 0u : value;
                    };
                    needed = next_native();
                    if (needed == 0u) {
                        retire_cv.wait(lck);
                        continue;
                    }
                }
            }
        }
        if (lost) {
            // Device removed: poison every pending event (never report success on
            // UINT64_MAX!) and release all retained sources.
            inside_callback = true;
            for (auto &rec : lost_frames) {
                if (rec.requests != 0u) {
                    pending_requests.fetch_sub(rec.requests, std::memory_order_acq_rel);
                    pending_bytes.fetch_sub(rec.bytes, std::memory_order_acq_rel);
                }
                poison_and_release_record(rec);
            }
            for (auto &rec : lost_publications) { poison_and_release_record(rec); }
            inside_callback = false;
            frame_cv.notify_all();
            continue;
        }
        if (!has_work) {
            if (needed != 0u && copy_fence != nullptr) {
                // Register and wait *outside* `frame_mtx` so publishers and `complete()`
                // are never blocked on the kernel fence wait.
                HANDLE handles[2] = {retire_fence_event, retire_wake_event};
                ::ResetEvent(retire_fence_event);
                if (SUCCEEDED(copy_fence->SetEventOnCompletion(needed, retire_fence_event))) {
                    if (copy_fence->GetCompletedValue() < needed &&
                        !stopping.load(std::memory_order_acquire)) {
                        ::WaitForMultipleObjects(2u, handles, FALSE, 1000u);
                    }
                    continue;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            continue;
        }
        inside_callback = true;
        if (work.failed) {
            // A failed frame never publishes a success event or callback.
            for (auto i = 0u; i < work.events.size(); i++) {
                if (work.events[i] != nullptr) {
                    work.events[i]->poison();
                    work.events[i]->release();
                }
            }
        } else {
            for (auto i = 0u; i < work.events.size(); i++) {
                auto *evt = work.events[i];
                if (evt == nullptr) { continue; }
                if (!evt->poisoned() && evt->fence() != nullptr) {
                    if (device_lost.load(std::memory_order_acquire) ||
                        evt->fence()->GetCompletedValue() == std::numeric_limits<uint64_t>::max()) {
                        device_lost.store(true, std::memory_order_release);
                        evt->poison();
                    } else {
                        device->wait_fence(evt->fence(), work.event_values[i]);
                        evt->publish_finished(work.event_values[i]);
                    }
                }
                evt->release();
            }
            for (auto &callback : work.callbacks) {
                if (callback) { callback(); }
            }
        }
        work.events.clear();
        work.callbacks.clear();
        inside_callback = false;
        {
            std::lock_guard lck{frame_mtx};
            release_record(work);
            if (work.requests != 0u) {
                pending_requests.fetch_sub(work.requests, std::memory_order_acq_rel);
                pending_bytes.fetch_sub(work.bytes, std::memory_order_acq_rel);
            }
            if (is_frame) {
                auto frame = work.frame;
                auto prev = completed_frame.load(std::memory_order_relaxed);
                while (prev < frame) {
                    if (completed_frame.compare_exchange_weak(prev, frame,
                                                              std::memory_order_release,
                                                              std::memory_order_relaxed)) {
                        break;
                    }
                }
            }
        }
        frame_cv.notify_all();
    }
}

void DxUploadEngine::Impl::publish_frame(FrameRecord &&record) noexcept {
    bool const needs_retire = !record.callbacks.empty() || !record.events.empty() || record.failed;
    auto const frame = record.frame;
    bool should_reap = false;
    {
        std::lock_guard lck{frame_mtx};
        frames.emplace_back(std::move(record));
        should_reap = frames.size() > 32u || retired_resources.size() > 32u;
        if (needs_retire) {
            auto prev = async_tail_frame.load(std::memory_order_relaxed);
            while (prev < frame) {
                if (async_tail_frame.compare_exchange_weak(prev, frame,
                                                           std::memory_order_release,
                                                           std::memory_order_relaxed)) {
                    break;
                }
            }
        }
    }
    if (needs_retire) {
        retire_cv.notify_all();
        if (retire_wake_event != nullptr) { ::SetEvent(retire_wake_event); }
    } else if (should_reap) {
        reap_completed_frames_nonblocking();
    }
}

bool DxUploadEngine::Impl::has_error_handler() noexcept {
    return queue != nullptr && queue->has_error_handler();
}

void DxUploadEngine::Impl::report(DStorageErrorCode code, int64_t native_code,
                                  uint64_t tag, luisa::string message) noexcept {
    if (queue != nullptr) {
        queue->report_engine_error(code, native_code, tag, std::move(message));
    }
}

void DxUploadEngine::Impl::fail_request(DStorageErrorCode code, int64_t native_code,
                                        uint64_t tag, luisa::string message) noexcept {
    if (has_error_handler()) {
        // Recoverable: report and skip the bad request, the stream stays usable.
        report(code, native_code, tag, std::move(message));
        return;
    }
    LUISA_ERROR_WITH_LOCATION("DirectStorage upload failed ({}): {}",
                              error_code_name(code), message);
}

bool DxUploadEngine::Impl::is_cancelled(uint64_t tag) noexcept {
    if (!has_cancel_rules.load(std::memory_order_acquire)) { return false; }
    std::lock_guard lck{cancel_mtx};
    for (auto const &rule : cancel_rules) {
        if ((tag & rule.first) == rule.second) { return true; }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Source access and lowering
// ---------------------------------------------------------------------------
bool DxUploadEngine::Impl::read_source(SourceRef const &src, size_t offset,
                                       std::byte *dst, size_t bytes) noexcept {
    if (bytes == 0u) { return true; }
    if (src.direct != nullptr) {
        // A memory-mapped read-only file or a pinned memory range: one `memcpy`, no
        // syscall, no lock and no page-fault storm on the caller's thread.
        std::memcpy(dst, src.direct + offset, bytes);
        return true;
    }
    if (src.from_file) {
        if (src.file == nullptr) { return false; }
        size_t absolute = 0u;
        if (!dstorage_checked_add(src.file_offset, offset, absolute)) { return false; }
        return src.file->read_at(absolute, dst, bytes);
    }
    if (src.memory == nullptr) { return false; }
    std::memcpy(dst, src.memory + offset, bytes);
    return true;
}

bool DxUploadEngine::Impl::load_decoded(SourceRef const &src, size_t src_offset,
                                        size_t src_size, size_t expected_uncompressed,
                                        bool exact_size, size_t &decoded_bytes,
                                        std::byte *&decoded, DStorageErrorCode &err_code,
                                        int64_t &native_err) noexcept {
    decoded_bytes = 0u;
    decoded = nullptr;
    err_code = DStorageErrorCode::Ok;
    native_err = 0;
    compressed_scratch.clear();
    luisa::vector_resize(compressed_scratch, src_size);
    if (!read_source(src, src_offset, compressed_scratch.data(), src_size)) {
        native_err = src.from_file && src.file != nullptr
                         ? static_cast<int64_t>(src.file->last_error.load(std::memory_order_acquire))
                         : 0;
        err_code = native_err != 0 ? dstorage_classify_native_error(native_err)
                                   : DStorageErrorCode::IoError;
        return false;
    }
    size_t uncompressed = 0u;
    uint32_t tiles = 0u;
    if (!dstorage_gdeflate::gdeflate_inspect(compressed_scratch.data(), src_size,
                                             uncompressed, tiles)) {
        err_code = DStorageErrorCode::DecompressionError;
        return false;
    }
    if (exact_size ? (uncompressed != expected_uncompressed)
                   : (uncompressed > expected_uncompressed)) {
        err_code = DStorageErrorCode::DecompressionError;
        return false;
    }
    decode_scratch.clear();
    luisa::vector_resize(decode_scratch, uncompressed);
    // GDeflate tiles are fully independent, so a multi-tile page set decodes on all
    // copy threads at once (the single-threaded codec was a real bottleneck for a
    // compressed 256 MiB request).
    dstorage_gdeflate::GDeflateParallelFor parallel_for;
    dstorage_gdeflate::GDeflateParallelFor const *parallel_for_ptr = nullptr;
    if (tiles > 1u && copy_threads > 1u) {
        parallel_for = [threads = copy_threads](uint32_t count,
                                                std::function<void(uint32_t)> const &body) noexcept {
            dx_upload_detail::parallel_for_tiles(count, threads, body);
        };
        parallel_for_ptr = &parallel_for;
    }
    size_t written = 0u;
    if (!dstorage_gdeflate::gdeflate_decompress(compressed_scratch.data(), src_size,
                                                decode_scratch.data(), uncompressed,
                                                written, parallel_for_ptr) ||
        written != uncompressed) {
        err_code = DStorageErrorCode::DecompressionError;
        return false;
    }
    decoded_bytes = written;
    decoded = decode_scratch.data();
    return true;
}

bool DxUploadEngine::Impl::emit_buffer(SourceRef const &src, Buffer *dst,
                                       size_t dst_offset, size_t bytes,
                                       uint64_t tag) noexcept {
    if (bytes == 0u) { return true; }
    if (dst == nullptr) { return false; }
    auto *resource = dst->GetResource();
    if (resource == nullptr) { return false; }
    size_t end = 0u;
    auto resource_bytes = dst->GetByteSize();
    if (!dstorage_checked_add(dst_offset, bytes, end) || end > resource_bytes) {
        fail_request(DStorageErrorCode::OutOfRange, 0, tag,
                     luisa::format("the buffer upload destination range (offset {}, "
                                   "size {}) exceeds the {} byte(s) of the buffer",
                                   dst_offset, bytes, resource_bytes));
        return false;
    }
    auto init_state = dst->GetInitState();
    retain_resource(resource);
    // D3D12 `CopyBufferRegion` is byte-granular (1-byte alignment on source
    // offset, destination offset and byte count), so every view is copied
    // directly with no read-modify-write round trip and no 512-byte padding.
    auto const *direct = src.direct;
    auto const can_defer_file =
        src.from_file && src.file != nullptr && src.file->concurrent_reader != nullptr;
    auto const can_defer = defer_copies && (direct != nullptr || can_defer_file);
    size_t consumed = 0u;
    while (consumed < bytes) {
        auto remaining = bytes - consumed;
        auto want = std::min(remaining, geometry.slot_size);
        // A contiguous destination range whose previous chunk already lives at the
        // end of the staging region is merged into that copy: the staged bytes stay
        // adjacent, so one `CopyBufferRegion` covers hundreds of fragments.
        auto contiguous_dst = !pending_copies.empty() &&
                              pending_copies.back().dst_resource == resource &&
                              pending_copies.back().dst_offset + pending_copies.back().size ==
                                  dst_offset + consumed;
        size_t take = 0u;
        size_t offset = 0u;
        if (!stage_space(want, contiguous_dst ? 1u : dx_upload_detail::buffer_staging_alignment,
                         take, offset)) {
            fail_request(DStorageErrorCode::DeviceError, 0, tag,
                         "cannot reserve staging space for a buffer upload");
            return false;
        }
        if (can_defer) {
            if (direct != nullptr) {
                deferred_tasks.emplace_back(dx_upload_detail::StagingCopyTask{
                    direct + consumed, nullptr, 0u, tag, offset, take});
            } else {
                size_t absolute = 0u;
                if (!dstorage_checked_add(src.file_offset, consumed, absolute)) {
                    fail_request(DStorageErrorCode::OutOfRange, 0, tag,
                                 "the buffer upload source offset overflows");
                    return false;
                }
                deferred_tasks.emplace_back(dx_upload_detail::StagingCopyTask{
                    nullptr, src.file, static_cast<uint64_t>(absolute), tag, offset, take});
            }
        } else if (!read_source(src, consumed, staging[current_staging].mapped + offset, take)) {
            auto native_err =
                src.from_file && src.file != nullptr
                    ? static_cast<int64_t>(src.file->last_error.load(std::memory_order_acquire))
                    : 0;
            auto code = native_err != 0 ? dstorage_classify_native_error(native_err)
                                        : DStorageErrorCode::IoError;
            fail_request(code, native_err, tag,
                         luisa::format("cannot read {} byte(s) at source offset {}",
                                       take, consumed));
            return false;
        }
        if (!require_copy_dest(resource, UINT32_MAX, init_state)) {
            fail_request(DStorageErrorCode::DeviceError, 0, tag,
                         "cannot record the destination copy-barrier");
            return false;
        }
        // The reservation above may have submitted (and therefore cleared) the
        // pending copies, so the merge decision has to be re-evaluated *after* it:
        // merging into a copy that no longer exists would drop this chunk.
        auto merge = !pending_copies.empty() &&
                     pending_copies.back().dst_resource == resource &&
                     pending_copies.back().dst_offset + pending_copies.back().size ==
                         dst_offset + consumed &&
                     pending_copies.back().src_offset + pending_copies.back().size == offset;
        if (merge) {
            pending_copies.back().size += take;
        } else {
            pending_copies.emplace_back(PendingCopy{resource, dst_offset + consumed,
                                                    offset, take});
        }
        consumed += take;
    }
    return true;
}

bool DxUploadEngine::Impl::emit_host_memory(SourceRef const &src, size_t src_size,
                                            std::byte *dst, size_t dst_capacity,
                                            bool compressed, uint64_t tag) noexcept {
    if (dst == nullptr) {
        fail_request(DStorageErrorCode::Unsupported, 0, tag,
                     "a raw host-memory destination is null");
        return false;
    }
    // A raw host destination writes directly on the CPU, so any pending GPU
    // waits (and any prior GPU work queued ahead of this command) must be
    // satisfied on the host before writing the bytes.
    if (!apply_pending_waits()) {
        fail_request(DStorageErrorCode::DeviceError, 0, tag,
                     "a pending fence wait failed before a host-memory upload");
        return false;
    }
    // Submit whatever is staged: the host write below must not overtake the GPU
    // copies that were recorded before it.
    if (!flush_staged(/*release=*/true)) { return false; }
    if (has_unflushed_gpu_waits) {
        auto fence_val = copy_submitted.load(std::memory_order_relaxed) + 1u;
        auto hr = copy_queue->Signal(copy_fence.Get(), fence_val);
        if (FAILED(hr)) {
            if (is_device_removed_hr(hr)) {
                device_lost.store(true, std::memory_order_release);
            }
            fail_request(dstorage_classify_native_error(static_cast<int64_t>(hr)),
                         static_cast<int64_t>(hr), tag,
                         "cannot signal COPY queue fence for host-memory wait sync");
            return false;
        }
        copy_submitted.store(fence_val, std::memory_order_release);
        has_unflushed_gpu_waits = false;
        submission_max = std::max(submission_max, fence_val);
        if (!wait_fence_fast(fence_val)) {
            fail_request(DStorageErrorCode::DeviceError, 0, tag,
                         "pending GPU waits did not retire before a host-memory upload");
            return false;
        }
    }
    if (!compressed) {
        auto bytes = std::min(src_size, dst_capacity);
        if (bytes == 0u) { return true; }
        if (!read_source(src, 0u, dst, bytes)) {
            auto native_err =
                src.from_file && src.file != nullptr
                    ? static_cast<int64_t>(src.file->last_error.load(std::memory_order_acquire))
                    : 0;
            auto code = native_err != 0 ? dstorage_classify_native_error(native_err)
                                        : DStorageErrorCode::IoError;
            fail_request(code, native_err, tag,
                         luisa::format("cannot read {} byte(s) for a host-memory upload", bytes));
            return false;
        }
        return true;
    }
    // A compressed payload is inspected and fully decoded *before* a single
    // destination byte is written, so a failure never exposes a partial decode.
    size_t decoded_bytes = 0u;
    std::byte *decoded = nullptr;
    DStorageErrorCode err_code = DStorageErrorCode::Ok;
    int64_t native_err = 0;
    if (!load_decoded(src, 0u, src_size, dst_capacity, /*exact_size=*/false,
                      decoded_bytes, decoded, err_code, native_err)) {
        fail_request(err_code, native_err, tag,
                     luisa::format("the GDeflate payload of a host-memory upload is "
                                   "malformed, unreadable, or exceeds the {} byte(s) "
                                   "the destination holds",
                                   dst_capacity));
        return false;
    }
    if (decoded_bytes != 0u) { std::memcpy(dst, decoded, decoded_bytes); }
    return true;
}

bool DxUploadEngine::Impl::emit_texture_region(
    SourceRef const &src, size_t &consumed, size_t src_size, TextureBase *tex,
    uint32_t level, uint32_t const *box_offset, uint32_t const *box_size,
    PixelStorage storage, DStorageTextureLayout layout, uint32_t row_pitch_bytes,
    uint32_t slice_pitch_bytes, uint64_t tag) noexcept {
    if (tex == nullptr) { return false; }
    if (!is_known_layout(layout)) {
        fail_request(DStorageErrorCode::Unsupported, 0, tag,
                     "unknown texture source layout");
        return false;
    }
    auto region = luisa::make_uint3(box_size[0], box_size[1], box_size[2]);
    if (region.x == 0u || region.y == 0u || region.z == 0u) { return true; }
    auto mip_dims = upload_mip_size(
        luisa::make_uint3(tex->Width(), tex->Height(), std::max<uint32_t>(tex->Depth(), 1u)),
        level);
    if (box_offset[0] > mip_dims.x || region.x > mip_dims.x - box_offset[0] ||
        box_offset[1] > mip_dims.y || region.y > mip_dims.y - box_offset[1] ||
        box_offset[2] > mip_dims.z || region.z > mip_dims.z - box_offset[2]) {
        fail_request(DStorageErrorCode::OutOfRange, 0, tag,
                     luisa::format("texture upload region ({},{},{})+({},{},{}) exceeds "
                                   "mip {} extent ({},{},{})",
                                   box_offset[0], box_offset[1], box_offset[2],
                                   region.x, region.y, region.z, level,
                                   mip_dims.x, mip_dims.y, mip_dims.z));
        return false;
    }
    auto dx_pitch = dstorage_texture_row_pitch(storage, region.x);
    auto block_rows = dstorage_texture_row_count(storage, region.y);
    auto tight_row = dstorage_texture_tight_row_pitch(storage, region.x);
    auto eff_pitch = dstorage_texture_effective_row_pitch(storage, region.x, layout, row_pitch_bytes);
    auto eff_slice = dstorage_texture_effective_slice_pitch(
        storage, region.xy(), layout, row_pitch_bytes, slice_pitch_bytes);
    auto needed = dstorage_texture_source_size(
        storage, region, layout, row_pitch_bytes, slice_pitch_bytes);
    if (needed == 0u || dx_pitch == 0u || tight_row > dx_pitch ||
        eff_pitch < tight_row || eff_slice < eff_pitch * block_rows) {
        fail_request(DStorageErrorCode::Unsupported, 0, tag,
                     "the requested texture source layout cannot be represented");
        return false;
    }
    if (consumed > src_size || needed > src_size - consumed) {
        fail_request(DStorageErrorCode::OutOfRange, 0, tag,
                     luisa::format("the texture source is too small: {} byte(s) "
                                   "available, the {}x{}x{} region needs {} byte(s) "
                                   "at offset {}",
                                   src_size, region.x, region.y, region.z,
                                   needed, consumed));
        return false;
    }
    // A placed block row that cannot fit one slot is rejected explicitly instead
    // of emitting a subregion larger than the slot or splitting inside a block.
    if (dx_pitch > geometry.slot_size) {
        fail_request(DStorageErrorCode::Unsupported, 0, tag,
                     luisa::format("one placed block row ({} byte(s)) does not fit "
                                   "the {} byte staging slot",
                                   dx_pitch, geometry.slot_size));
        return false;
    }
    // Either the source already matches the D3D12 256-byte placed footprint
    // (stream directly into the staging slot with no extra host buffer), or
    // repack each block row into reusable `repitch_scratch`.
    std::byte const *aligned_base = nullptr;
    size_t aligned_pitch = dx_pitch;
    size_t aligned_slice = dx_pitch * block_rows;
    bool stream_direct_from_file = false;
    if (eff_pitch == dx_pitch && eff_slice == aligned_slice) {
        if (src.direct != nullptr || !src.from_file) {
            aligned_base = (src.direct != nullptr ? src.direct : src.memory) + consumed;
        } else {
            stream_direct_from_file = true;
        }
    } else {
        // Repack each block row to the 256-byte placed pitch; the padding stays
        // zero so a partially covered block row never leaks stale bytes.
        repitch_scratch.clear();
        luisa::vector_resize(repitch_scratch, aligned_slice * region.z);
        std::memset(repitch_scratch.data(), 0, repitch_scratch.size());
        std::byte const *unpacked_base = nullptr;
        if (src.direct != nullptr || !src.from_file) {
            unpacked_base = (src.direct != nullptr ? src.direct : src.memory) + consumed;
        } else {
            file_scratch.clear();
            luisa::vector_resize(file_scratch, needed);
            if (!read_source(src, consumed, file_scratch.data(), needed)) {
                auto native_err =
                    src.file != nullptr
                        ? static_cast<int64_t>(src.file->last_error.load(std::memory_order_acquire))
                        : 0;
                auto code = native_err != 0 ? dstorage_classify_native_error(native_err)
                                            : DStorageErrorCode::IoError;
                fail_request(code, native_err, tag,
                             luisa::format("cannot read {} byte(s) at source offset {} "
                                           "for a host-side texture repack",
                                           needed, consumed));
                return false;
            }
            unpacked_base = file_scratch.data();
        }
        for (auto z = 0u; z < region.z; z++) {
            auto const *src_slice = unpacked_base + static_cast<size_t>(z) * eff_slice;
            auto *dst_slice = repitch_scratch.data() + static_cast<size_t>(z) * aligned_slice;
            for (auto y = 0u; y < block_rows; y++) {
                std::memcpy(dst_slice + static_cast<size_t>(y) * aligned_pitch,
                            src_slice + static_cast<size_t>(y) * eff_pitch,
                            tight_row);
            }
        }
        aligned_base = repitch_scratch.data();
    }
    auto *resource = tex->GetResource();
    if (resource == nullptr) { return false; }
    auto init_state = tex->GetInitState();
    retain_resource(resource);
    auto is_bc = Resource::IsBCtex(tex->Format());
    auto copy_w = is_bc ? ((region.x + 3u) & ~3u) : region.x;
    auto block_height = dstorage_texture_block_size(storage).y;
    auto rows_per_run = std::max<size_t>(1u, geometry.slot_size / dx_pitch);
    rows_per_run = std::min(rows_per_run, block_rows);
    auto dxgi_format = static_cast<DXGI_FORMAT>(tex->Format());
    for (auto z = 0u; z < region.z; z++) {
        for (auto y = 0u; y < block_rows; y += rows_per_run) {
            auto rows = std::min<size_t>(rows_per_run, block_rows - y);
            auto run_bytes = rows * dx_pitch;
            size_t slot_offset = 0u;
            if (!reserve_exact(run_bytes, staging_alignment, slot_offset)) {
                fail_request(DStorageErrorCode::DeviceError, 0, tag,
                             "cannot reserve staging space for a texture upload");
                return false;
            }
            auto run_rel = static_cast<size_t>(z) * aligned_slice +
                           static_cast<size_t>(y) * aligned_pitch;
            if (stream_direct_from_file) {
                auto *staging_bytes = staging[current_staging].mapped + slot_offset;
                if (!read_source(src, consumed + run_rel, staging_bytes, run_bytes)) {
                    auto native_err =
                        src.file != nullptr
                            ? static_cast<int64_t>(src.file->last_error.load(std::memory_order_acquire))
                            : 0;
                    auto code = native_err != 0 ? dstorage_classify_native_error(native_err)
                                                : DStorageErrorCode::IoError;
                    fail_request(code, native_err, tag,
                                 luisa::format("cannot read {} byte(s) at source offset {} "
                                               "for a texture upload",
                                               run_bytes, consumed + run_rel));
                    return false;
                }
            } else {
                std::memcpy(staging[current_staging].mapped + slot_offset,
                            aligned_base + run_rel, run_bytes);
            }
            // Acquire the destination transition AFTER the reservation so a slot
            // flush in the middle of a multi-slot texture re-transitions the
            // destination to `COPY_DEST` on the new command list.
            if (!require_copy_dest(resource, level, init_state)) {
                fail_request(DStorageErrorCode::DeviceError, 0, tag,
                             "cannot record the texture copy-barrier");
                return false;
            }
            auto run_top = static_cast<size_t>(y) * block_height;
            auto run_texels = std::min<size_t>(
                static_cast<size_t>(block_height) * rows,
                static_cast<size_t>(region.y) - run_top);
            // For block-compressed formats D3D12 requires `PlacedFootprint.Height`
            // (and `Width`) to be a multiple of the block dimensions even on 1x1 or
            // 2x2 tail mips.
            auto footprint_h = is_bc
                                   ? static_cast<UINT>(static_cast<size_t>(block_height) * rows)
                                   : static_cast<UINT>(run_texels);
            PendingTextureCopy copy{};
            copy.dst = resource;
            copy.subresource = level;
            copy.x = box_offset[0];
            copy.y = box_offset[1] + static_cast<UINT>(run_top);
            copy.z = box_offset[2] + z;
            copy.source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            copy.source.PlacedFootprint.Offset = slot_offset;
            copy.source.PlacedFootprint.Footprint.Format = dxgi_format;
            copy.source.PlacedFootprint.Footprint.Width = copy_w;
            copy.source.PlacedFootprint.Footprint.Height = footprint_h;
            copy.source.PlacedFootprint.Footprint.Depth = 1u;
            copy.source.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(dx_pitch);
            pending_textures.emplace_back(copy);
        }
    }
    consumed += needed;
    return true;
}

bool DxUploadEngine::Impl::emit_descriptor(UploadDescView const &desc) noexcept {
    // Cancellation first: a skipped descriptor adds no pending accounting and
    // writes nothing.
    if (is_cancelled(desc.tag)) {
        if (has_error_handler()) {
            report(DStorageErrorCode::Cancelled, 0, desc.tag,
                   "the upload descriptor matched a cancellation rule and was skipped");
        }
        return false;
    }
    // Reject unsupported compression formats explicitly before touching the source.
    if (desc.compression != luisa::compute::DStorageCompression::None &&
        desc.compression != luisa::compute::DStorageCompression::GDeflate) {
        fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                     luisa::format("DirectX upload cannot decompress unsupported "
                                   "compression format {}; only None and GDeflate are "
                                   "implemented",
                                   luisa::to_underlying(desc.compression)));
        return false;
    }
    // ---- bind the source ------------------------------------------------
    SourceRef src{};
    size_t src_size = 0u;
    bool source_ok = true;
    luisa::visit(
        [&]<typename T>(T const &source) {
            src_size = source.size_bytes;
            if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::FileSource>) {
                src.from_file = true;
                if (source.handle == luisa::compute::invalid_resource_handle) {
                    fail_request(DStorageErrorCode::FileNotFound, 0, desc.tag,
                                 "the upload file handle is invalid (the file failed to open)");
                    source_ok = false;
                    return;
                }
                auto *file = reinterpret_cast<DStorageFileImpl *>(source.handle);
                if (!file->readable()) {
                    fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                                 "the file handle is not readable (a write-only handle "
                                 "cannot be an upload source)");
                    source_ok = false;
                    return;
                }
                auto readable_size = file->writable()
                                         ? file->committed_frontier.load(std::memory_order_acquire)
                                         : file->size_bytes;
                size_t end = 0u;
                if (!dstorage_checked_add(source.offset_bytes, source.size_bytes, end) ||
                    source.size_bytes > readable_size ||
                    source.offset_bytes > readable_size - source.size_bytes) {
                    fail_request(DStorageErrorCode::OutOfRange, 0, desc.tag,
                                 luisa::format("the file source range (offset {}, size "
                                               "{}) exceeds the {} readable byte(s) of the file",
                                               source.offset_bytes, source.size_bytes,
                                               readable_size));
                    source_ok = false;
                    return;
                }
                src.file = file;
                src.file_offset = source.offset_bytes;
                // A read-only memory-mapped file is a *direct* source: the bytes are
                // addressable with a plain `memcpy`, so it takes the same deferred
                // parallel staging path as a pinned memory range and never issues a
                // positional `ReadFile` per fragment.  The engine does not retain the
                // file: every staged read completes synchronously inside `execute()`,
                // so the GPU never touches a `DStorageFileImpl`.
                if (auto const *mapped = file->mapped_data(); mapped != nullptr) {
                    size_t mapped_end = 0u;
                    if (dstorage_checked_add(source.offset_bytes, source.size_bytes, mapped_end) &&
                        mapped_end <= readable_size) {
                        src.direct = mapped + source.offset_bytes;
                    }
                }
            } else {
                if (source.handle == 0u) {
                    fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                                 "the pinned-memory source handle is null");
                    source_ok = false;
                    return;
                }
                if (ext != nullptr) {
                    // 1024 fragments of one memory source must not take the pin lock
                    // and the handle hash lookup 1024 times: resolve once per dispatch
                    // and range-check the rest against the cached pinned size.
                    if (pinned_cache.valid && pinned_cache.handle == source.handle) {
                        size_t end = 0u;
                        if (!dstorage_checked_add(source.offset_bytes, source.size_bytes, end) ||
                            end > pinned_cache.size) {
                            fail_request(DStorageErrorCode::OutOfRange, 0, desc.tag,
                                         luisa::format("the memory source range (offset {}, "
                                                       "size {}) exceeds the pinned range "
                                                       "of {} byte(s)",
                                                       source.offset_bytes, source.size_bytes,
                                                       pinned_cache.size));
                            source_ok = false;
                            return;
                        }
                        src.memory = pinned_cache.base + source.offset_bytes;
                    } else {
                        DxDStorageState::UploadHostRange resolved{};
                        if (!ext->resolve_upload_host_range(
                                source.handle, source.offset_bytes, source.size_bytes, resolved)) {
                            auto pinned = ext->pinned_memory_size(source.handle);
                            if (pinned != 0u &&
                                (source.offset_bytes > pinned ||
                                 source.size_bytes > pinned - source.offset_bytes)) {
                                fail_request(DStorageErrorCode::OutOfRange, 0, desc.tag,
                                             luisa::format("the memory source range (offset {}, "
                                                           "size {}) exceeds the pinned range "
                                                           "of {} byte(s)",
                                                           source.offset_bytes, source.size_bytes,
                                                           pinned));
                            } else {
                                fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                                             "the memory source handle is unregistered or not "
                                             "an upload-capable host range");
                            }
                            source_ok = false;
                            return;
                        }
                        if (resolved.retained && recording != nullptr) {
                            // `resolve_upload_host_range` already incremented the owned
                            // allocation's refcount atomically under `_pinned_mtx`.
                            recording->host_allocs.emplace_back(resolved.handle);
                        }
                        src.memory = resolved.ptr;
                        auto pinned_size = ext->pinned_memory_size(source.handle);
                        if (pinned_size != 0u) {
                            pinned_cache.handle = source.handle;
                            pinned_cache.base = resolved.ptr - source.offset_bytes;
                            pinned_cache.size = pinned_size;
                            pinned_cache.valid = true;
                        }
                    }
                } else {
                    src.memory = reinterpret_cast<std::byte const *>(source.handle) +
                                 source.offset_bytes;
                }
                src.direct = src.memory;
            }
        },
        *desc.source);
    if (!source_ok) { return false; }
    // ---- destination lowering -------------------------------------------
    bool dst_ok = true;
    luisa::visit(
        [&]<typename T>(T const &dst) {
            if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::BufferRequest>) {
                auto *buffer = reinterpret_cast<Buffer *>(dst.handle);
                if (buffer == nullptr) {
                    fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                                 "the buffer upload destination is null");
                    dst_ok = false;
                    return;
                }
                if (desc.compressed()) {
                    size_t decoded_bytes = 0u;
                    std::byte *decoded = nullptr;
                    DStorageErrorCode err_code = DStorageErrorCode::Ok;
                    int64_t native_err = 0;
                    if (!load_decoded(src, 0u, src_size, dst.size_bytes, /*exact_size=*/false,
                                      decoded_bytes, decoded, err_code, native_err)) {
                        fail_request(err_code, native_err, desc.tag,
                                     luisa::format("the GDeflate payload could not be "
                                                   "decoded into the {} byte(s) the buffer "
                                                   "destination holds",
                                                   dst.size_bytes));
                        dst_ok = false;
                        return;
                    }
                    SourceRef staged{};
                    staged.memory = decoded;
                    if (!emit_buffer(staged, buffer, dst.offset_bytes, decoded_bytes, desc.tag)) {
                        dst_ok = false;
                        return;
                    }
                    record_success(decoded_bytes);
                } else {
                    if (!emit_buffer(src, buffer, dst.offset_bytes, desc.transfer, desc.tag)) {
                        dst_ok = false;
                        return;
                    }
                    record_success(desc.transfer);
                }
            } else if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::MemoryRequest>) {
                auto *data = static_cast<std::byte *>(dst.data);
                if (!emit_host_memory(src, src_size, data, dst.size_bytes,
                                      desc.compressed(), desc.tag)) {
                    dst_ok = false;
                    return;
                }
                record_success(desc.compressed() ? dst.size_bytes : desc.transfer);
            } else if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::TextureRequest>) {
                auto *tex = reinterpret_cast<TextureBase *>(dst.handle);
                if (tex == nullptr) {
                    fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                                 "the texture upload destination is null");
                    dst_ok = false;
                    return;
                }
                if (dst.level >= tex->Mip()) {
                    fail_request(DStorageErrorCode::OutOfRange, 0, desc.tag,
                                 luisa::format("texture upload mip {} is out of range "
                                               "(the texture has {} level(s))",
                                               dst.level, tex->Mip()));
                    dst_ok = false;
                    return;
                }
                if (desc.compressed()) {
                    auto region = luisa::make_uint3(dst.size[0], dst.size[1], dst.size[2]);
                    auto expected = dstorage_texture_source_size(
                        dst.storage, region, dst.layout,
                        dst.row_pitch_bytes, dst.slice_pitch_bytes);
                    size_t decoded_bytes = 0u;
                    std::byte *decoded = nullptr;
                    DStorageErrorCode err_code = DStorageErrorCode::Ok;
                    int64_t native_err = 0;
                    if (!load_decoded(src, 0u, src_size, expected, /*exact_size=*/true,
                                      decoded_bytes, decoded, err_code, native_err)) {
                        fail_request(err_code, native_err, desc.tag,
                                     luisa::format("the GDeflate payload does not decode to "
                                                   "the {} byte(s) the {}x{}x{} texture "
                                                   "region needs",
                                                   expected, region.x, region.y, region.z));
                        dst_ok = false;
                        return;
                    }
                    SourceRef staged{};
                    staged.memory = decoded;
                    size_t consumed = 0u;
                    if (!emit_texture_region(staged, consumed, decoded_bytes, tex, dst.level,
                                             dst.offset, dst.size, dst.storage, dst.layout,
                                             dst.row_pitch_bytes, dst.slice_pitch_bytes,
                                             desc.tag)) {
                        dst_ok = false;
                        return;
                    }
                    record_success(consumed);
                } else {
                    size_t consumed = 0u;
                    if (!emit_texture_region(src, consumed, src_size, tex, dst.level,
                                             dst.offset, dst.size, dst.storage, dst.layout,
                                             dst.row_pitch_bytes, dst.slice_pitch_bytes,
                                             desc.tag)) {
                        dst_ok = false;
                        return;
                    }
                    record_success(consumed);
                }
            } else if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::MultiSubresourceTextureRequest>) {
                auto *tex = reinterpret_cast<TextureBase *>(dst.handle);
                if (tex == nullptr) {
                    fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                                 "the multi-subresource texture destination is null");
                    dst_ok = false;
                    return;
                }
                if (dst.level_count == 0u || dst.first_level >= tex->Mip() ||
                    dst.level_count > tex->Mip() - dst.first_level) {
                    fail_request(DStorageErrorCode::OutOfRange, 0, desc.tag,
                                 luisa::format("the mip range {} + {} exceeds the {} "
                                               "level(s) of the texture",
                                               dst.first_level, dst.level_count, tex->Mip()));
                    dst_ok = false;
                    return;
                }
                auto base = luisa::make_uint3(dst.base_size[0], dst.base_size[1], dst.base_size[2]);
                SourceRef chain_src = src;
                size_t chain_size = src_size;
                if (desc.compressed()) {
                    auto expected = dstorage_multi_subresource_source_size(
                        dst.storage, base, dst.first_level, dst.level_count, dst.layout);
                    size_t decoded_bytes = 0u;
                    std::byte *decoded = nullptr;
                    DStorageErrorCode err_code = DStorageErrorCode::Ok;
                    int64_t native_err = 0;
                    if (!load_decoded(src, 0u, src_size, expected, /*exact_size=*/true,
                                      decoded_bytes, decoded, err_code, native_err)) {
                        fail_request(err_code, native_err, desc.tag,
                                     luisa::format("the GDeflate payload does not decode to "
                                                   "the {} byte(s) the multi-subresource "
                                                   "mip chain needs",
                                                   expected));
                        dst_ok = false;
                        return;
                    }
                    chain_src = SourceRef{};
                    chain_src.memory = decoded;
                    chain_size = decoded_bytes;
                }
                size_t consumed = 0u;
                for (auto i = 0u; i < dst.level_count; i++) {
                    auto level = dst.first_level + i;
                    auto mip = upload_mip_size(base, level);
                    uint32_t offset[3] = {0u, 0u, 0u};
                    uint32_t extent[3] = {mip.x, mip.y, mip.z};
                    if (!emit_texture_region(chain_src, consumed, chain_size, tex, level,
                                             offset, extent, dst.storage, dst.layout,
                                             0u, 0u, desc.tag)) {
                        dst_ok = false;
                        return;
                    }
                }
                record_success(consumed);
            } else {
                // Sparse tiles: the software uploader does not implement the tiled
                // copy route yet, so the request fails closed instead of reporting a
                // success that did not happen (`supports_sparse_texture` is false).
                fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                             "sparse-tile uploads are not implemented by the DirectX "
                             "software uploader (query_capabilities reports "
                             "supports_sparse_texture = false)");
                dst_ok = false;
            }
        },
        *desc.request);
    return dst_ok;
}
// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------
namespace {

/// Total staged bytes of the buffer destinations of a dispatch (used to decide the
/// deferred copy path and the adaptive flush unit).
[[nodiscard]] size_t upload_buffer_bytes(
    const luisa::vector<luisa::compute::DStorageCommand> &commands) noexcept {
    auto total = size_t{0u};
    auto add = [&total](UploadDescView const &desc) noexcept {
        luisa::visit(
            [&total, &desc]<typename T>(T const &dst) {
                if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::BufferRequest>) {
                    (void)dst;
                    total += desc.transfer;
                }
            },
            *desc.request);
    };
    for (auto const &command : commands) {
        if (!luisa::compute::dstorage_command_is_read(command)) { continue; }
        if (luisa::compute::dstorage_command_kind(command) ==
            luisa::compute::DStorageCommandKind::Read) {
            auto *cmd = &luisa::get<luisa::compute::DStorageReadCommand>(command);
            UploadDescView desc{
                .source = &cmd->source(),
                .request = &cmd->request(),
                .compression = cmd->compression(),
                .transfer = cmd->effective_transfer_size(),
                .required = cmd->required_source_size_bytes(),
                .source_size = cmd->source_size_bytes(),
                .tag = cmd->cancellation_tag()};
            add(desc);
        } else {
            auto *batch = &luisa::get<luisa::compute::DStorageReadBatchCommand>(command);
            for (auto const &entry : batch->requests()) {
                UploadDescView desc{
                    .source = &entry.source,
                    .request = &entry.request,
                    .compression = entry.compression,
                    .transfer = entry.effective_transfer_size(),
                    .required = entry.required_source_size_bytes(),
                    .source_size = entry.source_size_bytes(),
                    .tag = batch->cancellation_tag()};
                add(desc);
            }
        }
    }
    return total;
}

}// namespace

void DxUploadEngine::Impl::record_success(size_t bytes) noexcept {
    if (recording == nullptr) { return; }
    recording->requests++;
    recording->bytes += static_cast<uint64_t>(bytes);
}

uint64_t DxUploadEngine::Impl::execute(
    const luisa::vector<luisa::compute::DStorageCommand> &commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept {
    std::lock_guard lck{encode_mtx};
    auto frame = last_frame.load(std::memory_order_relaxed) + 1u;
    last_frame.store(frame, std::memory_order_release);
    FrameRecord record{};
    record.frame = frame;
    recording = &record;
    submission_max = 0u;
    last_retained_resource = nullptr;
    pinned_cache = PinnedCache{};
    pending_copies.clear();
    pending_textures.clear();
    transitions.clear();
    deferred_tasks.clear();
    // Pending GPU waits are ordered in front of everything this dispatch records.
    (void)apply_pending_waits();
    // ---- pass 1: how much this dispatch stages and how it should submit it ----
    auto const total_buffer_bytes = upload_buffer_bytes(commands);
    // Fan out host staging copies across the worker pool whenever the batch reaches
    // the parallel threshold (1 MiB by default).  With an L3-resident CPU-cached
    // write-back staging ring (4 x 4 MiB), multi-core fills populate L3 at 30+ GB/s
    // while PCIe DMA snoops L3 directly (1x DRAM traffic instead of 3x).
    defer_copies = copy_threads > 1u && parallel_threshold != 0u &&
                   total_buffer_bytes >= parallel_threshold;
    flush_unit = geometry.slot_size;
    if (total_buffer_bytes > dx_upload_detail::kMinAdaptiveFlushBytes &&
        total_buffer_bytes < geometry.slot_size * geometry.slot_count) {
        // A batch that fits the ring several times over is submitted in partial
        // slices, so the DMA of one slice overlaps the host fill of the next instead
        // of "fill a slot, then DMA it".
        auto share = (total_buffer_bytes + geometry.slot_count - 1u) / geometry.slot_count;
        flush_unit = std::clamp(align_up(share, 16u),
                                dx_upload_detail::kMinAdaptiveFlushBytes,
                                geometry.slot_size);
    }
    for (auto const &command : commands) {
        if (!luisa::compute::dstorage_command_is_read(command)) {
            // A write on an upload stream is a direction error: reject it here,
            // independently of the frontend/validation layer.
            fail_request(DStorageErrorCode::Unsupported, 0, 0u,
                         "a DStorage write command cannot be dispatched on an upload "
                         "stream: this is a Download stream operation");
            continue;
        }
        if (luisa::compute::dstorage_command_kind(command) ==
            luisa::compute::DStorageCommandKind::Read) {
            auto *cmd = &luisa::get<luisa::compute::DStorageReadCommand>(command);
            UploadDescView desc{
                .source = &cmd->source(),
                .request = &cmd->request(),
                .compression = cmd->compression(),
                .transfer = cmd->effective_transfer_size(),
                .required = cmd->required_source_size_bytes(),
                .source_size = cmd->source_size_bytes(),
                .tag = cmd->cancellation_tag()};
            (void)emit_descriptor(desc);
        } else {
            auto *batch = &luisa::get<luisa::compute::DStorageReadBatchCommand>(command);
            auto tag = batch->cancellation_tag();
            for (auto const &entry : batch->requests()) {
                UploadDescView desc{
                    .source = &entry.source,
                    .request = &entry.request,
                    .compression = entry.compression,
                    .transfer = entry.effective_transfer_size(),
                    .required = entry.required_source_size_bytes(),
                    .source_size = entry.source_size_bytes(),
                    .tag = tag};
                (void)emit_descriptor(desc);
            }
        }
    }
    if (!flush_staged(/*release=*/true)) { record.failed = true; }
    deferred_tasks.clear();
    pending_copies.clear();
    pending_textures.clear();
    transitions.clear();
    pinned_cache = PinnedCache{};
    last_retained_resource = nullptr;
    recording = nullptr;
    // Order this frame behind everything submitted up to now (including earlier
    // GPU frames when this dispatch was host-only), so callbacks and
    // `completed_frame` always retire in strict FIFO frame order.
    record.native_frame = std::max(
        submission_max, copy_submitted.load(std::memory_order_acquire));
    if (submission_max == 0u) {
        // A host-only dispatch submitted nothing, so no marker of this frame exists.
        record.marker_seq = 0u;
    }
    if (device_lost.load(std::memory_order_acquire)) {
        record.failed = true;
        fail_request(DStorageErrorCode::DeviceError, 0, 0u,
                     "the GPU device was removed during an upload dispatch");
    }
    if (!record.failed) {
        for (auto &func : funcs) { record.callbacks.emplace_back(std::move(func)); }
        funcs.clear();
    }
    if (record.requests != 0u) {
        pending_requests.fetch_add(record.requests, std::memory_order_acq_rel);
        pending_bytes.fetch_add(record.bytes, std::memory_order_acq_rel);
    }
    publish_frame(std::move(record));
    return frame;
}

void DxUploadEngine::Impl::complete(uint64_t frame) noexcept {
    if (frame == 0u) { return; }
    // A callback delivered by the retire thread cannot wait for its own
    // retirement; the submission it belongs to already retired when it runs.
    if (inside_callback) { return; }
    // ---- 1. wait for the GPU submission on the *calling* thread -------------
    // The retire thread would otherwise have to be scheduled in, notice the fence
    // and hand the frame back: on the strict pattern that round trip dominated the
    // per-request latency.
    if (completed_frame.load(std::memory_order_acquire) < frame) {
        uint64_t target_native = 0u;
        uint32_t target_marker = 0u;
        {
            std::lock_guard lck{frame_mtx};
            for (auto const &rec : frames) {
                if (rec.frame >= frame) {
                    target_native = rec.native_frame;
                    target_marker = rec.marker_seq;
                    break;
                }
            }
            if (target_native == 0u) {
                target_native = copy_submitted.load(std::memory_order_acquire);
                target_marker = 0u;
            }
        }
        if (target_native != 0u && !wait_marker_or_fence(target_native, target_marker)) {
            // Device removed: the retire thread poisons everything, nothing to add.
        }
    }
    // ---- 2. retire callback/event-free frames on this thread ---------------
    // The common case (no callback, no event) needs no other thread at all: once the
    // GPU host completion marker (or the COPY fence) proves the submission finished,
    // the frame's accounting retires right here.  Retained D3D12 resources are held
    // in `retired_resources` until the strict `copy_fence` catches up so D3D12 never
    // sees a resource released ahead of its fence.
    if (completed_frame.load(std::memory_order_acquire) < frame) {
        reap_completed_frames_nonblocking();
    }
    // ---- 3. let the retire thread publish callbacks/events and the accounting
    while (completed_frame.load(std::memory_order_acquire) < frame) {
        if (device_lost.load(std::memory_order_acquire)) { break; }
        if (stopping.load(std::memory_order_acquire)) { break; }
        reap_completed_frames_nonblocking();
        if (completed_frame.load(std::memory_order_acquire) >= frame) { break; }
        retire_cv.notify_all();
        if (retire_wake_event != nullptr) { ::SetEvent(retire_wake_event); }
        std::unique_lock lck{frame_mtx};
        if (completed_frame.load(std::memory_order_acquire) >= frame) { break; }
        frame_cv.wait_for(lck, std::chrono::milliseconds(2u));
    }
    // Cancellation filters only live until the stream is fully synchronized,
    // exactly like the Vulkan stream.
    if (frame >= last_frame.load(std::memory_order_acquire) &&
        has_cancel_rules.load(std::memory_order_acquire)) {
        std::lock_guard lck{cancel_mtx};
        cancel_rules.clear();
        has_cancel_rules.store(false, std::memory_order_release);
    }
}

void DxUploadEngine::Impl::complete() noexcept {
    complete(last_frame.load(std::memory_order_acquire));
}

void DxUploadEngine::Impl::wait(ID3D12Fence *fence, uint64_t value) noexcept {
    if (fence == nullptr || value == 0u) { return; }
    std::lock_guard lck{wait_mtx};
    for (auto &entry : pending_waits) {
        if (entry.first.Get() == fence) {
            entry.second = std::max(entry.second, value);
            has_pending_waits.store(true, std::memory_order_release);
            return;
        }
    }
    pending_waits.emplace_back(ComPtr<ID3D12Fence>{fence}, value);
    has_pending_waits.store(true, std::memory_order_release);
}

void DxUploadEngine::Impl::signal(ID3D12Fence *fence, uint64_t value) noexcept {
    signal_after_wait(fence, value, nullptr, 0u, nullptr, 0u);
}

void DxUploadEngine::Impl::signal_after_wait(ID3D12Fence *fence, uint64_t value,
                                             ID3D12Fence *wait_fence, uint64_t wait_value,
                                             ID3D12Fence *mirror_fence,
                                             uint64_t mirror_value) noexcept {
    if (fence == nullptr || value == 0u) { return; }
    std::lock_guard lck{encode_mtx};
    last_signal_failed = false;
    if (device_lost.load(std::memory_order_acquire)) {
        last_signal_failed = true;
        return;
    }
    if (wait_fence != nullptr && wait_value != 0u) {
        wait(wait_fence, wait_value);
    }
    if (!apply_pending_waits()) {
        last_signal_failed = true;
        fail_request(DStorageErrorCode::DeviceError, 0, 0u,
                     "a fence wait in front of an upload event signal failed");
        return;
    }
    // Anything staged must be submitted *before* the signal so the publication can
    // never be ordered in front of the copies it is supposed to cover.
    if (!flush_staged(/*release=*/true)) {
        last_signal_failed = true;
        return;
    }
    ID3D12Fence *fences[2] = {fence, mirror_fence};
    uint64_t values[2] = {value, mirror_value};
    auto count = mirror_fence != nullptr && mirror_value != 0u ? 2u : 1u;
    auto native_frame = submit_signals(luisa::span<ID3D12Fence *const>{fences, count},
                                       luisa::span<const uint64_t>{values, count});
    if (native_frame == 0u) {
        // A signal that could not be recorded must never leave a waiter hanging:
        // the paired `add_event()` reads `last_signal_failed` and poisons the event.
        last_signal_failed = true;
        fail_request(DStorageErrorCode::DeviceError, 0, 0u,
                     "cannot record the upload event signal");
        return;
    }
}

void DxUploadEngine::Impl::add_event(LCEvent const *evt, uint64_t value) noexcept {
    if (evt == nullptr || value == 0u) { return; }
    evt->retain();
    std::lock_guard lck{encode_mtx};
    if (device_lost.load(std::memory_order_acquire) || last_signal_failed) {
        // The paired GPU signal never landed: poison the timeline so no waiter
        // or destructor hangs forever.
        last_signal_failed = false;
        evt->poison();
        evt->release();
        return;
    }
    FrameRecord record{};
    // The signal of this value was recorded by `signal`/`signal_after_wait` right
    // before this call, so retiring behind the current queue tail covers it.
    record.native_frame = copy_submitted.load(std::memory_order_acquire);
    record.events.emplace_back(evt);
    record.event_values.emplace_back(value);
    {
        std::lock_guard frame_lock{frame_mtx};
        publications.emplace_back(std::move(record));
    }
    retire_cv.notify_all();
    if (retire_wake_event != nullptr) { ::SetEvent(retire_wake_event); }
}

void DxUploadEngine::Impl::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    if (mask == 0u) { return; }
    std::lock_guard lck{cancel_mtx};
    cancel_rules.emplace_back(mask, value);
    has_cancel_rules.store(true, std::memory_order_release);
}

luisa::compute::DStorageQueueStatus DxUploadEngine::Impl::status() const noexcept {
    // Reap any already-completed callback-free frames so polling `query_queue_status()`
    // without calling `synchronize()` observes accurate drained counters.
    const_cast<Impl *>(this)->reap_completed_frames_nonblocking();
    luisa::compute::DStorageQueueStatus status{};
    status.pending_requests = pending_requests.load(std::memory_order_acquire);
    status.pending_bytes = pending_bytes.load(std::memory_order_acquire);
    // There is no native request queue: the ring credits are an internal
    // backpressure mechanism and are never reported as native slots.
    status.available_slots = 0xffffffffu;
    return status;
}

luisa::compute::DStorageStreamInfo DxUploadEngine::Impl::info() const noexcept {
    luisa::compute::DStorageStreamInfo info{};
    info.type = DStorageStreamType::Upload;
    info.native_upload_stream_registered = false;
    info.native_download_stream_registered = false;
    // The arena this stream really allocated, not a native staging size.
    info.effective_staging_buffer_size = geometry.arena_bytes;
    // A download ring is not part of an upload stream.
    info.effective_download_staging_buffer_size = 0u;
    info.effective_download_queue_capacity = 0u;
    info.effective_download_chunk_size = 0u;
    info.effective_download_ring_slots = 0u;
    // Real shared worker count, 0 until the device-wide service exists.
    info.effective_io_threads = ext != nullptr ? ext->effective_io_threads() : 0u;
    info.counters_reported = false;
    info.schedule = copy_submitted.load(std::memory_order_acquire) != 0u
                        ? DStorageStreamSchedule::Pipelined
                        : DStorageStreamSchedule::NotReported;
    // The engine observes the COPY fence only; it never reads GPU timestamps.
    info.timestamp_source = DStorageTimestampSource::Fence;
    info.timestamp_valid_bits = 0u;
    info.counter_validity_mask = 0u;
    return info;
}

// ---------------------------------------------------------------------------
// Public forwarding
// ---------------------------------------------------------------------------
DxUploadEngine::DxUploadEngine(Device *device, DStorageCommandQueue *queue,
                               DxDStorageState *ext,
                               const DStorageStreamOption &option,
                               const DStorageConfig &config) noexcept
    : _impl{luisa::make_unique<Impl>(device, queue, ext, option, config)} {}

DxUploadEngine::~DxUploadEngine() noexcept = default;

bool DxUploadEngine::valid() const noexcept { return _impl->valid; }
const DxUploadGeometry &DxUploadEngine::geometry() const noexcept { return _impl->geometry; }
luisa::compute::DStorageStreamInfo DxUploadEngine::info() const noexcept { return _impl->info(); }
luisa::compute::DStorageQueueStatus DxUploadEngine::status() const noexcept { return _impl->status(); }
void DxUploadEngine::wait(ID3D12Fence *fence, uint64_t value) noexcept { _impl->wait(fence, value); }
void DxUploadEngine::signal(ID3D12Fence *fence, uint64_t value) noexcept { _impl->signal(fence, value); }
void DxUploadEngine::signal_after_wait(ID3D12Fence *fence, uint64_t value,
                                       ID3D12Fence *wait_fence, uint64_t wait_value,
                                       ID3D12Fence *mirror_fence,
                                       uint64_t mirror_value) noexcept {
    _impl->signal_after_wait(fence, value, wait_fence, wait_value, mirror_fence, mirror_value);
}
void DxUploadEngine::add_event(LCEvent const *evt, uint64_t value) noexcept { _impl->add_event(evt, value); }
uint64_t DxUploadEngine::execute(
    const luisa::vector<luisa::compute::DStorageCommand> &commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept {
    return _impl->execute(commands, std::move(funcs));
}
void DxUploadEngine::complete(uint64_t frame) noexcept { _impl->complete(frame); }
void DxUploadEngine::complete() noexcept { _impl->complete(); }
uint64_t DxUploadEngine::last_frame() const noexcept {
    return _impl->last_frame.load(std::memory_order_acquire);
}
void DxUploadEngine::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    _impl->cancel_requests(mask, value);
}

}// namespace lc::dx