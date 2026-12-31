#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>

#include <nvtx3/nvToolsExtCuda.h>

#include <luisa/core/logging.h>
#include <luisa/core/host_profiler.h>

#include "../common/texture_transfer.h"
#include "cuda_error.h"
#include "cuda_callback_context.h"
#include "cuda_command_encoder.h"
#include "cuda_device.h"
#include "cuda_stream.h"
#include "cuda_event.h"

namespace luisa::compute::cuda {

void flush_diagnostic_launch_trace(CUstream stream) noexcept;

class StreamCallbackSemaphoreUpdate final {

private:
    std::atomic_uint64_t *_semaphore{};
    uint64_t _value{};
    std::atomic_bool _published{};

private:
    [[nodiscard]] static auto _pool() noexcept {
        static Pool<StreamCallbackSemaphoreUpdate> pool;
        return &pool;
    }

public:
    [[nodiscard]] static auto create(std::atomic_uint64_t *sem, uint64_t value) noexcept {
        auto x = _pool()->create();
        x->_semaphore = sem;
        x->_value = value;
        return x;
    }
    void recycle() noexcept {
        _semaphore->store(_value, std::memory_order_release);
        // One submission owns exactly one of these nodes, so the flag is never
        // taken twice in normal operation. It exists for the one pathological
        // case in `launch_host_func` below: a driver that reports a validation
        // error *after* enqueueing the host function leaves two host functions
        // holding this node. Publishing the same value twice is harmless,
        // destroying the pool node twice is not.
        if (!_published.exchange(true, std::memory_order_acq_rel)) {
            _pool()->destroy(this);
        }
    }
};

namespace cuda_stream_detail {

/// Driver version that introduced `cuLaunchHostFunc_v2`, i.e. the CUDA version
/// the entry point is resolved for. `cuGetProcAddress` itself reports whether
/// the running driver knows it.
constexpr auto kSpinWaitHostFuncDriverVersion = 13020;

/// A driver that predates the 4-argument entry point answers the unversioned
/// name lookup with this version for every requested CUDA version, which is how
/// the resolution below tells the two ABIs apart.
constexpr auto kLegacyHostFuncDriverVersion = 12000;

/// `CU_HOST_TASK_SPINWAIT` of `CUhostTaskSyncMode`. The enumerator does not
/// exist in every toolkit this tree compiles against (12.9 headers have
/// neither the constant nor `cuLaunchHostFunc_v2`), so the value is spelled out
/// next to the entry point that consumes it.
constexpr auto kHostTaskSpinWait = 1u;

using LaunchHostFuncSpinWait = CUresult (*)(CUstream, CUhostFn, void *, unsigned int);

/// Resolve `(CUstream, CUhostFn, void *, syncMode)` once from the driver. A
/// compile-time `#if defined(cuLaunchHostFunc_v2)` would be dead code here: the
/// headers this tree is built against do not declare the symbol. Returning null
/// means "keep the blocking entry point".
[[nodiscard]] inline LaunchHostFuncSpinWait launch_host_func_spin_wait() noexcept {
#if CUDA_VERSION >= 12000
    static const auto entry = []() noexcept -> LaunchHostFuncSpinWait {
        // `cuda.h` remaps `cuGetProcAddress` onto the 5-argument `_v2` form.
        void *symbol = nullptr;
        auto symbol_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        auto error = cuGetProcAddress(
            "cuLaunchHostFunc_v2", &symbol, kSpinWaitHostFuncDriverVersion,
            CU_GET_PROC_ADDRESS_DEFAULT, &symbol_status);
        if (error == CUDA_SUCCESS && symbol_status == CU_GET_PROC_ADDRESS_SUCCESS &&
            symbol != nullptr) {
            LUISA_INFO("CUDA host callbacks: spin-wait mode (cuLaunchHostFunc_v2).");
            return reinterpret_cast<LaunchHostFuncSpinWait>(symbol);
        }
        // Not every driver exposes the versioned name to `cuGetProcAddress`
        // (13.2 does not), yet CUDA's API versioning still answers the
        // unversioned name with the 4-argument implementation once the requested
        // version is new enough. Ask for a pre-13.1 version as well and use the
        // result only when the two lookups disagree: a driver without the new
        // ABI returns one and the same 3-argument function for both, and then
        // the blocking entry point stays in charge.
        void *legacy = nullptr;
        auto legacy_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        auto legacy_error = cuGetProcAddress(
            "cuLaunchHostFunc", &legacy, kLegacyHostFuncDriverVersion,
            CU_GET_PROC_ADDRESS_DEFAULT, &legacy_status);
        void *versioned = nullptr;
        auto versioned_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        auto versioned_error = cuGetProcAddress(
            "cuLaunchHostFunc", &versioned, kSpinWaitHostFuncDriverVersion,
            CU_GET_PROC_ADDRESS_DEFAULT, &versioned_status);
        if (legacy_error == CUDA_SUCCESS && legacy_status == CU_GET_PROC_ADDRESS_SUCCESS &&
            versioned_error == CUDA_SUCCESS && versioned_status == CU_GET_PROC_ADDRESS_SUCCESS &&
            versioned != nullptr && versioned != legacy) {
            LUISA_INFO("CUDA host callbacks: spin-wait mode (cuLaunchHostFunc, versioned).");
            return reinterpret_cast<LaunchHostFuncSpinWait>(versioned);
        }
        LUISA_INFO("CUDA host callbacks: blocking mode (cuLaunchHostFunc).");
        return nullptr;
    }();
    return entry;
#else
    return nullptr;// no cuGetProcAddress in this toolkit
#endif
}

/// Enqueue a host callback ordered after prior work on `stream` (preferring
/// spin-wait mode when supported by the driver).
inline void launch_host_func_raw(CUstream stream, CUhostFn host_func, void *data) noexcept {
    if (auto launch_spin_wait = launch_host_func_spin_wait(); launch_spin_wait != nullptr) {
        auto error = launch_spin_wait(stream, host_func, data, kHostTaskSpinWait);
        if (error == CUDA_SUCCESS) { return; }
        // CUDA_ERROR_NOT_SUPPORTED is the documented "this driver will not
        // spin wait" answer, and an out-of-range sync mode is reported as
        // CUDA_ERROR_INVALID_VALUE. Both are reported before the host function is
        // enqueued, so re-issuing the identical submission through the blocking
        // entry point below is safe.
        if (error != CUDA_ERROR_NOT_SUPPORTED && error != CUDA_ERROR_INVALID_VALUE) {
            LUISA_CHECK_CUDA(error);
        }
    }
    LUISA_CHECK_CUDA(cuLaunchHostFunc(stream, host_func, data));
}

/// Enqueue the ticket publication of one `CUDAStream::callback()` submission.
inline void launch_host_func(CUstream stream, StreamCallbackSemaphoreUpdate *update) noexcept {
    auto host_func = [](void *data) noexcept {
        static_cast<StreamCallbackSemaphoreUpdate *>(data)->recycle();
    };
    launch_host_func_raw(stream, host_func, update);
}

class CUDADownloadCopyContext final {

private:
    luisa::vector<CUDAStream::DeferredDownloadCopy> _copies;
    std::atomic_bool _done{};

    [[nodiscard]] static auto &_object_pool() noexcept {
        static Pool<CUDADownloadCopyContext, true> pool;
        return pool;
    }

public:
    explicit CUDADownloadCopyContext(
        luisa::vector<CUDAStream::DeferredDownloadCopy> &&copies) noexcept
        : _copies{std::move(copies)} {}

    [[nodiscard]] static auto create(
        luisa::vector<CUDAStream::DeferredDownloadCopy> &&copies) noexcept {
        return _object_pool().create(std::move(copies));
    }

    void recycle() noexcept {
        if (!_done.exchange(true, std::memory_order_acq_rel)) {
            for (const auto &copy : _copies) {
                if (copy.size > 0u) {
                    std::memcpy(copy.dst, copy.staging->address(), copy.size);
                }
                copy.staging->recycle();
            }
            _object_pool().destroy(this);
        }
    }

    void discard_without_copy() noexcept {
        if (!_done.exchange(true, std::memory_order_acq_rel)) {
            for (const auto &copy : _copies) {
                copy.staging->recycle();
            }
            _object_pool().destroy(this);
        }
    }
};

inline CUresult try_launch_host_func_raw(CUstream stream, CUhostFn host_func, void *data) noexcept {
    if (auto launch_spin_wait = launch_host_func_spin_wait(); launch_spin_wait != nullptr) {
        auto error = launch_spin_wait(stream, host_func, data, kHostTaskSpinWait);
        if (error == CUDA_SUCCESS) { return CUDA_SUCCESS; }
        if (error != CUDA_ERROR_NOT_SUPPORTED && error != CUDA_ERROR_INVALID_VALUE) {
            return error;
        }
    }
    return cuLaunchHostFunc(stream, host_func, data);
}

}// namespace cuda_stream_detail

CUDAStream::CUDAStream(CUDADevice *device) noexcept
    : _device{device},
      _upload_pool{64_M, true},
      _download_pool{32_M, false} {

    // create the stream
    LUISA_CHECK_CUDA(cuStreamCreate(&_stream, CU_STREAM_DEFAULT));

    // create the callback thread
    _callback_thread = std::thread{[this] {
        for (;;) {
            auto package = [this] {
                std::unique_lock lock{_callback_mutex};
                _callback_cv.wait(lock, [this] { return !_callback_lists.empty(); });
                auto p = std::move(_callback_lists.front());
                _callback_lists.pop();
                if (p.ticket == stop_ticket && !_callback_lists.empty()) [[unlikely]] {
                    LUISA_WARNING_WITH_LOCATION(
                        "Stream callback queue is not empty "
                        "when stop ticket is received.");
                }
                return p;
            }();
            if (package.ticket == stop_ticket) { break; }
            // wait for the commands to finish
            [ticket = package.ticket, this] {
                static constexpr auto spins_before_yield = 1024u;
                for (;;) {
                    for (auto i = 0u; i < spins_before_yield; i++) {
                        if (_callback_semaphore.load(std::memory_order_acquire) >= ticket) { return; }
                    }
                    std::this_thread::yield();
                }
            }();
            for (auto &&callback : package.callbacks) { callback->recycle(); }
            // signal the event that the callbacks have finished
            _finished_ticket.store(package.ticket, std::memory_order_release);
        }
    }};
}

CUDAStream::~CUDAStream() noexcept {
    // notify the callback thread to stop
    {
        CallbackPackage p{.ticket = stop_ticket};
        std::scoped_lock lock{_callback_mutex};
        _callback_lists.emplace(std::move(p));
    }
    _callback_cv.notify_one();
    // wait for the stream to finish
    LUISA_CHECK_CUDA(cuStreamSynchronize(_stream));
    flush_diagnostic_launch_trace(_stream);
    _reclaim_staging(true);
    _drain_deferred_downloads_after_sync(std::numeric_limits<uint64_t>::max());
    // wait for the callback thread to stop
    _callback_thread.join();
    // destroy the events before the stream they were recorded on
    for (auto event : _free_events) { LUISA_CHECK_CUDA(cuEventDestroy(event)); }
    _free_events.clear();
    // destroy the stream
    LUISA_CHECK_CUDA(cuStreamDestroy(_stream));
}

void CUDAStream::synchronize() noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.stream.synchronize");
    auto ticket = _current_ticket.load();
    auto dl_seq = _host_download_seq.load(std::memory_order_acquire);
    {
        auto _hp_sync = host_profiler::zone("luisa.cuda.stream.driver_sync");
        LUISA_CHECK_CUDA(cuStreamSynchronize(_stream));
    }
    flush_diagnostic_launch_trace(_stream);
    // A drained stream holds no predecessor at all: whatever the next launch
    // enters is not the kernel that just retired.
    clear_pdl_predecessor();
    // Only reclaim what the stream has provably passed: a concurrent dispatch() on
    // another thread may have recorded a fresh event between cuStreamSynchronize()
    // and this call, and forcing it would hand its block back to the pool while the
    // copies that use it are still queued.
    _reclaim_staging(false);
    _drain_deferred_downloads_after_sync(dl_seq);
    {
        // Extension host stages (direct-storage downloads) are part of "the stream
        // is complete": their bytes have to reach the file/host destination before
        // synchronize() returns.  The ring they run from is stream state that a
        // *concurrent* dispatch() mutates under the dispatch lock, so the drain is
        // taken under the same lock - a encode that is recording a chunk right now
        // either completed its `enqueue` (and is drained here) or has not started.
        // The lock is released before waiting for the user callbacks below.
        std::scoped_lock lock{_dispatch_mutex};
        drain_host_stages();
    }
    auto wait_iterations = 0u;
    constexpr auto max_wait_iterations_before_yield = 1024u;
    for (;;) {// TODO: is spinning good enough?
        if (_finished_ticket.load(std::memory_order_acquire) >= ticket) { break; }
        if (++wait_iterations >= max_wait_iterations_before_yield) {
            wait_iterations = 0u;
            std::this_thread::yield();
        }
    }
}

void CUDAStream::callback(CUDAStream::CallbackContainer &&callbacks) noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.stream.callback");
    if (!callbacks.empty()) {
        // Payload before completion: the host stages of already submitted
        // direct-storage downloads publish bytes that a user callback is allowed
        // to observe, so they have to be complete before the callback can run.
        // The host function below is launched after this drain, which makes the
        // callback ticket a full completion proof.  `callback()` runs with the
        // dispatch lock held, so this must not take it again.
        drain_host_stages();
        // signal that the stream has been dispatched
        auto ticket = 1u + _current_ticket.fetch_add(1u, std::memory_order_relaxed);
        // signal via a host function so the driver orders the host write after
        // the stream's prior DMAs (spin-wait mode where the driver has it)
        auto update = StreamCallbackSemaphoreUpdate::create(&_callback_semaphore, ticket);
        cuda_stream_detail::launch_host_func(_stream, update);
        // enqueue callbacks
        {
            CallbackPackage package{
                .ticket = ticket,
                .callbacks = std::move(callbacks)};
            std::scoped_lock lock{_callback_mutex};
            _callback_lists.emplace(std::move(package));
        }
        // notify the callback thread
        _callback_cv.notify_one();
        // A host function drains the stream, so it is never a kernel predecessor.
        note_pdl_predecessor(false);
    }
}

void CUDAStream::defer_recycle(luisa::vector<CUDACallbackContext *> &&contexts) noexcept {
    if (contexts.empty()) { return; }
    std::scoped_lock lock{_staging_mutex};
    auto event = [this] {
        if (!_free_events.empty()) {
            auto e = _free_events.back();
            _free_events.pop_back();
            return e;
        }
        CUevent e{};
        LUISA_CHECK_CUDA(cuEventCreate(&e, CU_EVENT_DISABLE_TIMING));
        return e;
    }();
    // Recorded after every command of this submission, so the block is only
    // reusable once the copies that read (upload) or wrote (download) it are
    // complete.  A stream event is a semaphore write, ~free next to the host
    // callback it replaces.
    LUISA_CHECK_CUDA(cuEventRecord(event, _stream));
    // An event record is an ordering operation, not a kernel: the next launch
    // must not be relaxed against it.
    note_pdl_predecessor(false);
    _pending_staging.emplace_back(StagingBatch{.event = event,
                                               .contexts = std::move(contexts)});
}

void CUDAStream::_reclaim_staging(bool all) noexcept {
    std::scoped_lock lock{_staging_mutex};
    if (_pending_staging.empty()) { return; }
    auto keep = size_t{0u};
    for (auto i = size_t{0u}; i < _pending_staging.size(); i++) {
        auto &batch = _pending_staging[i];
        auto done = all;
        if (!done) {
            auto result = cuEventQuery(batch.event);
            if (result == CUDA_SUCCESS) {
                done = true;
            } else if (result != CUDA_ERROR_NOT_READY) {
                LUISA_CHECK_CUDA(result);
            }
        }
        if (done) {
            for (auto &&context : batch.contexts) { context->recycle(); }
            _free_events.emplace_back(batch.event);
        } else {
            if (keep != i) { _pending_staging[keep] = std::move(batch); }
            keep++;
        }
    }
    _pending_staging.resize(keep);
}

void CUDAStream::_drain_deferred_downloads_after_sync(uint64_t max_seq) noexcept {
    luisa::vector<DeferredDownloadCopy> ready;
    {
        std::scoped_lock lock{_host_download_mutex};
        erase_host_transfer_if(_pending_host_downloads, [max_seq](const PendingHostDownload &entry) noexcept {
            return entry.seq <= max_seq;
        });
        if (!_deferred_downloads.empty()) {
            auto keep = size_t{0u};
            ready.reserve(_deferred_downloads.size());
            for (auto i = size_t{0u}; i < _deferred_downloads.size(); ++i) {
                auto &entry = _deferred_downloads[i];
                if (entry.seq <= max_seq) {
                    ready.emplace_back(entry);
                } else {
                    if (keep != i) { _deferred_downloads[keep] = entry; }
                    ++keep;
                }
            }
            _deferred_downloads.resize(keep);
        }
    }
    for (const auto &copy : ready) {
        if (copy.size > 0u) {
            std::memcpy(copy.dst, copy.staging->address(), copy.size);
        }
        copy.staging->recycle();
    }
}

size_t CUDAStream::deferred_download_count() noexcept {
    std::scoped_lock lock{_host_download_mutex};
    return _deferred_downloads.size();
}

void CUDAStream::record_deferred_host_download(
    void *dst, CUDAHostBufferPool::View *staging, size_t size_bytes) noexcept {
    auto range = make_host_byte_range(dst, size_bytes);
    auto seq = _host_download_seq.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    std::scoped_lock lock{_host_download_mutex};
    if (_pending_host_downloads.size() >= 64u &&
        _deferred_downloads.empty() &&
        !has_host_stages() &&
        cuStreamQuery(_stream) == CUDA_SUCCESS) {
        _pending_host_downloads.clear();
    }
    if (!range.empty()) {
        _pending_host_downloads.emplace_back(PendingHostDownload{range, seq});
    }
    _deferred_downloads.emplace_back(DeferredDownloadCopy{
        .dst = dst,
        .staging = staging,
        .size = size_bytes,
        .seq = seq});
}

void CUDAStream::flush_deferred_downloads_inline_locked() noexcept {
    luisa::vector<DeferredDownloadCopy> copies;
    {
        std::scoped_lock lock{_host_download_mutex};
        if (_deferred_downloads.empty()) { return; }
        copies = std::move(_deferred_downloads);
        _deferred_downloads.clear();
    }
    auto *ctx = cuda_stream_detail::CUDADownloadCopyContext::create(std::move(copies));
    auto host_func = [](void *data) noexcept {
        static_cast<cuda_stream_detail::CUDADownloadCopyContext *>(data)->recycle();
    };
    auto result = cuda_stream_detail::try_launch_host_func_raw(_stream, host_func, ctx);
    if (result != CUDA_SUCCESS) {
        ctx->discard_without_copy();
        LUISA_CHECK_CUDA(result);
    }
    note_pdl_predecessor(false);
}

void CUDAStream::record_pending_host_download(
    const void *data, size_t size_bytes) noexcept {
    auto range = make_host_byte_range(data, size_bytes);
    if (range.empty()) { return; }
    auto seq = _host_download_seq.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    std::scoped_lock lock{_host_download_mutex};
    if (_pending_host_downloads.size() >= 64u &&
        _deferred_downloads.empty() &&
        !has_host_stages() &&
        cuStreamQuery(_stream) == CUDA_SUCCESS) {
        _pending_host_downloads.clear();
    }
    _pending_host_downloads.emplace_back(PendingHostDownload{range, seq});
}

bool CUDAStream::sync_if_overlapping_host_download(
    const void *data, size_t size_bytes) noexcept {
    auto range = make_host_byte_range(data, size_bytes);
    if (range.empty()) { return false; }
    uint64_t target_seq = 0u;
    {
        std::scoped_lock lock{_host_download_mutex};
        for (const auto &entry : _pending_host_downloads) {
            if (entry.range.overlaps(range)) {
                target_seq = std::max(target_seq, entry.seq);
            }
        }
    }
    if (target_seq == 0u) { return false; }
    // Synchronize only the GPU stream so we do not block on unrelated streams or _callback_thread.
    LUISA_CHECK_CUDA(cuStreamSynchronize(_stream));
    clear_pdl_predecessor();
    _reclaim_staging(false);
    _drain_deferred_downloads_after_sync(target_seq);
    // A direct-storage download publishes its destination range from a *host*
    // stage that runs after the copy event, so the CUDA drain above is not enough
    // for a later reader of that memory: drain those stages now, before the
    // caller's encode-time host read.  This is called under the dispatch lock, so
    // `drain_host_stages()` must not take it again.
    drain_host_stages();
    return true;
}

void CUDAStream::signal(CUDAEvent *event, uint64_t value) noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.stream.event_signal");
    std::scoped_lock lock{_dispatch_mutex};
    // Payload before state: the host stages of already submitted downloads must be
    // complete before the event that covers their bytes may be signalled.  There
    // is therefore no host-deferred value pending when the native semaphore
    // signal runs, which is exactly the ordering contract of the shared
    // completion plan.
    drain_host_stages();
    flush_deferred_downloads_inline_locked();
    event->signal(_stream, value);
    // A semaphore write is not a kernel launch.
    note_pdl_predecessor(false);
}

void CUDAStream::wait(CUDAEvent *event, uint64_t value) noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.stream.event_wait");
    event->wait(_stream, value);
    // A semaphore wait is not a kernel launch, and the launch attribute is only
    // documented against the previous kernel of the stream.
    note_pdl_predecessor(false);
}

void CUDAStream::set_name(luisa::string &&name) noexcept {
    nvtxNameCuStreamA(_stream, name.c_str());
}

void CUDAStream::set_log_callback(LogCallback callback) noexcept {
    if (_log_callback) {
        LUISA_WARNING_WITH_LOCATION(
            "Setting CUDAStream::log_callback more than once. "
            "Please note this is not thread-safe. You may want to "
            "synchonize the stream before setting the callback.");
    }
    _log_callback = std::move(callback);
}

void CUDAStream::dispatch_dstorage(DStorageCommandList &&command_list) noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.stream.dispatch_dstorage");
    _reclaim_staging(false);
    CUDACommandEncoder encoder{this};
    auto commands = command_list.steal_commands();
    auto callbacks = command_list.steal_callbacks();
    {
        std::scoped_lock lock{_dispatch_mutex};
        {
            auto _hp_record = host_profiler::zone("luisa.cuda.stream.record");
            encoder.seed_pdl_predecessor(pdl_predecessor_is_kernel());
            for (auto &command : commands) { encoder.encode_dstorage(command); }
            note_pdl_predecessor(encoder.pdl_predecessor_is_kernel());
        }
        {
            auto _hp_commit = host_profiler::zone("luisa.cuda.stream.commit");
            encoder.commit(std::move(callbacks));
        }
    }
}

void CUDAStream::dispatch(CommandList &&command_list) noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.stream.dispatch");
    _reclaim_staging(false);
    CUDACommandEncoder encoder{this};
    auto commands = command_list.steal_commands();
    auto signals = transfer::take_signals(commands);
    auto callbacks = command_list.steal_callbacks();
    host_profiler::plot_int("luisa.cuda.batch_commands", static_cast<std::int64_t>(commands.size()));
    {
        std::scoped_lock lock{_dispatch_mutex};
        {
            auto _hp_record = host_profiler::zone("luisa.cuda.stream.record");
            // The launch policy of the first grid of this submission sees the state
            // the stream is in right now; every command then advances it.
            encoder.seed_pdl_predecessor(pdl_predecessor_is_kernel());
            for (auto &cmd : commands) { encoder.visit_command(cmd.get()); }
            // Stored *before* commit(): commit() may record a staging event or a host
            // callback, and both make the stream's last operation a non-kernel one.
            note_pdl_predecessor(encoder.pdl_predecessor_is_kernel());
        }
        {
            auto _hp_commit = host_profiler::zone("luisa.cuda.stream.commit");
            encoder.commit(std::move(callbacks));
        }
        if (!signals.empty()) {
            drain_host_stages();
            flush_deferred_downloads_inline_locked();
            for (auto [handle, value] : signals) {
                reinterpret_cast<CUDAEvent *>(handle)->signal(_stream, value);
            }
            note_pdl_predecessor(false);
        }
    }
}

}// namespace luisa::compute::cuda
