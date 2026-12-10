#include <DXApi/LCEvent.h>
#include <DXRuntime/CommandQueue.h>
#include <DXRuntime/DStorageCommandQueue.h>
#include <DXRuntime/DxDownloadEngine.h>
#include <luisa/core/intrin.h>
#include <luisa/core/logging.h>
#include <algorithm>
#include <limits>
namespace lc::dx {
namespace {
/// Enqueue a GPU wait through the configured `WaitFence` hook when the device
/// configuration implements it, so a vendor/interop configuration that owns the
/// queue also owns the wait of a *host-signalled* fence (it must not be bypassed
/// by a vendor shortcut on the public fence).
void dx_queue_wait(Device *device, ID3D12CommandQueue *queue,
                   ID3D12Fence *fence, uint64_t value) {
    if (queue == nullptr || fence == nullptr || value == 0u) { return; }
    if (device->device_settings != nullptr &&
        device->device_settings->WaitFence(queue, fence, value)) {
        return;
    }
    ThrowIfFailed(queue->Wait(fence, value));
}
/// Signal the completion mirror of `evt` on `queue`, right after the public
/// signal of the same value.  A failure is reported (a mirror that cannot be
/// signalled would hang every waiter of that value) and poisons the event so no
/// later publication can wait it forever.
void dx_signal_mirror(Device *device, ID3D12CommandQueue *queue, LCEvent const *evt,
                      uint64_t value) {
    if (queue == nullptr || evt == nullptr || value == 0u) { return; }
    auto *mirror = evt->mirror_fence();
    if (mirror == nullptr) { return; }
    if (SUCCEEDED(queue->Signal(mirror, value))) { return; }
    LUISA_WARNING("DirectX: cannot signal the completion mirror of an event with "
                  "value {}; the timeline is poisoned so no waiter hangs.",
                  value);
    evt->poison();
    (void)device;
}
/// The value a publication of `value` may depend on: the largest value recorded
/// before it, and *never* `value` itself.
/// @details `_last_recorded_value` is snapped *before* the new value is folded in,
/// so a duplicate publication of the same value (a re-signal, or a retry after a
/// failed one) used to plan a wait of the value it was about to publish -- a wait
/// only that very publication could satisfy.  Subtracting one makes the edge a
/// genuine predecessor; a value of 0 has no predecessor.
[[nodiscard]] uint64_t dx_predecessor_of(uint64_t value, uint64_t last_recorded) noexcept {
    if (value == 0u) { return 0u; }
    return std::min(value - 1u, last_recorded);
}
}// namespace

LCEvent::LCEvent(Device *device, bool shared)
    : Resource(device) {
    ThrowIfFailed(device->device->CreateFence(
        0,
        shared ? D3D12_FENCE_FLAG_SHARED : D3D12_FENCE_FLAG_NONE,
        IID_PPV_ARGS(&_fence)));
    // The mirror is created eagerly: a wait may be recorded for a *future* value
    // before any producer recorded it, and that wait has to name the fence the
    // value will land on.
    ThrowIfFailed(device->device->CreateFence(
        0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&_mirror)));
}

LCEvent::~LCEvent() {
    if (!_fence) return;
    if (_poisoned.load(std::memory_order_acquire)) {
        // A poisoned timeline will never publish again: waiting it would hang the
        // destructor forever.
        return;
    }
    uint64_t value = 0u;
    {
        std::lock_guard<luisa::spin_mutex> lck{event_mtx};
        value = _last_recorded_value;
    }
    // The mirror proves *every* producer of every recorded value (GPU signals and
    // host publications alike), so one wait covers the whole timeline.  It is not
    // taken under `event_mtx`.
    if (value != 0u && _mirror != nullptr &&
        _mirror->GetCompletedValue() != std::numeric_limits<uint64_t>::max() &&
        _mirror->GetCompletedValue() < value) {
        device->wait_fence(_mirror.Get(), value);
    }
}

LCEvent::GpuSignalPlan LCEvent::record_gpu_signal(uint64_t value) const {
    std::lock_guard<luisa::spin_mutex> lck{event_mtx};
    GpuSignalPlan plan;
    // A poisoned timeline will never publish a value again.  The signal is dropped
    // (there is nothing an ordering edge or a completion watermark could prove on a
    // dead timeline), which is what keeps a duplicate signal of a value whose first
    // publication failed from planning a wait only that failed publication could
    // satisfy -- i.e. from blocking the queue forever.
    if (_poisoned.load(std::memory_order_acquire)) {
        plan.aborted = true;
        return plan;
    }
    plan.predecessor = dx_predecessor_of(value, _last_recorded_value);
    plan.mirror_fence = plan.predecessor != 0u ? _mirror.Get() : nullptr;
    _last_recorded_value = std::max(_last_recorded_value, value);
    last_fence = std::max(last_fence, value);
    return plan;
}

LCEvent::HostPublicationPlan LCEvent::record_host_publication(uint64_t value) const {
    std::lock_guard<luisa::spin_mutex> lck{event_mtx};
    HostPublicationPlan plan;
    plan.mirror_fence = _mirror.Get();
    plan.value = value;
    // The predecessor is snapped under the lock, in record order: the publication
    // then waits it *outside* the lock (a fence wait under `event_mtx` would
    // deadlock against the publication worker).  A poisoned timeline publishes
    // nothing any more, so its publications do not wait an edge that cannot land:
    // the publication fails promptly in `DxDownloadEngine::publish_event_record`.
    if (_poisoned.load(std::memory_order_acquire)) {
        plan.aborted = true;
        return plan;
    }
    plan.predecessor = dx_predecessor_of(value, _last_recorded_value);
    _last_recorded_value = std::max(_last_recorded_value, value);
    last_fence = std::max(last_fence, value);
    return plan;
}

void LCEvent::record_external_publication(uint64_t value) const noexcept {
    if (value == 0u) { return; }
    std::lock_guard<luisa::spin_mutex> lck{event_mtx};
    if (_poisoned.load(std::memory_order_acquire)) { return; }
    _prune_external_values_locked();
    if (_is_external_locked(value)) { return; }
    // A native publication is deliberately *not* folded into
    // `_last_recorded_value`: the mirror (and therefore every ordering edge and the
    // teardown wait) must only ever name values the backend itself publishes.
    // Keep every unsettled external value. Evicting one would make a later wait
    // fall back to the mirror, which a native producer never signals. Entries are
    // removed only when both timelines have reached them and either route is safe.
    auto it = std::upper_bound(_external_values.begin(), _external_values.end(), value);
    _external_values.insert(it, value);
}

bool LCEvent::_is_external_locked(uint64_t value) const noexcept {
    if (_external_values.empty()) { return false; }
    auto it = std::lower_bound(_external_values.begin(), _external_values.end(), value);
    return it != _external_values.end() && *it == value;
}

void LCEvent::_prune_external_values_locked() const noexcept {
    if (_external_values.empty()) { return; }
    auto public_completed = _fence != nullptr
                                ? _fence->GetCompletedValue()
                                : std::numeric_limits<uint64_t>::max();
    auto mirror_completed = _mirror != nullptr
                                ? _mirror->GetCompletedValue()
                                : std::numeric_limits<uint64_t>::max();
    // A removed device reports the sentinel; it is never a readiness proof, so it
    // prunes nothing (every wait is then failed by its own device-lost check).
    if (public_completed == std::numeric_limits<uint64_t>::max() ||
        mirror_completed == std::numeric_limits<uint64_t>::max()) {
        return;
    }
    // Both timelines already reached an entry: a wait of it completes immediately on
    // either fence, so the routing of this value no longer matters.
    auto settled = std::min(public_completed, mirror_completed);
    auto end = std::lower_bound(_external_values.begin(), _external_values.end(),
                                settled + (settled != std::numeric_limits<uint64_t>::max() ? 1u : 0u));
    _external_values.erase(_external_values.begin(), end);
}

void LCEvent::publish_finished(uint64_t value) const noexcept {
    {
        std::lock_guard<luisa::spin_mutex> lck{event_mtx};
        const auto next = std::max<uint64_t>(
            value, finished_event.load(std::memory_order_relaxed));
        finished_event.store(next, std::memory_order_release);
    }
    finished_event.notify_all();
}

void LCEvent::poison() const noexcept {
    if (!_poisoned.exchange(true, std::memory_order_acq_rel)) {
        LUISA_WARNING("DirectX: an event timeline can no longer publish; every "
                      "wait of it now returns instead of hanging.");
    }
    finished_event.notify_all();
}

ID3D12Fence *LCEvent::_route_wait_locked(uint64_t value, bool &external) const noexcept {
    external = false;
    if (value == 0u) { return nullptr; }
    if (_poisoned.load(std::memory_order_acquire)) {
        // Nothing will ever be published on this timeline: a wait would hang the
        // consumer's queue forever, so it is dropped (fail closed).
        return nullptr;
    }
    _prune_external_values_locked();
    if (_is_external_locked(value)) {
        // A native producer (CUDA) publishes this value on the public fence only;
        // the mirror never receives it, so the wait has to observe the public fence.
        external = true;
        return _fence.Get();
    }
    // The mirror is a complete timeline of the *backend* producers -- it carries the
    // GPU values and the host-published ones -- so a wait routes here regardless of
    // whether the value was recorded yet (a *future* value works too).
    return _mirror.Get();
}

void LCEvent::sync(uint64_t fenceIdx) const {
    for (;;) {
        if (finished_event.load(std::memory_order_acquire) >= fenceIdx) {
            return;
        }
        if (_poisoned.load(std::memory_order_acquire)) {
            LUISA_WARNING("DirectX: an event timeline is poisoned; sync({}) "
                          "returns without the value being published.",
                          fenceIdx);
            return;
        }
        for (uint32_t spin = 0u; spin < 4096u; ++spin) {
            if (finished_event.load(std::memory_order_acquire) >= fenceIdx) {
                return;
            }
            if (_poisoned.load(std::memory_order_acquire)) { break; }
            LUISA_INTRIN_PAUSE();
        }
        const auto cur = finished_event.load(std::memory_order_acquire);
        if (cur >= fenceIdx) {
            return;
        }
        if (_poisoned.load(std::memory_order_acquire)) { continue; }
        finished_event.wait(cur, std::memory_order_acquire);
    }
}

void LCEvent::signal(CommandQueue *queue, uint64_t fenceIdx) const {
    // Bookkeeping first, queue operations second: `event_mtx` is never held
    // across a fence wait, a queue submission lock or a worker callback.
    auto plan = record_gpu_signal(fenceIdx);
    if (plan.aborted) { return; }
    if (plan.predecessor != 0u && plan.mirror_fence != nullptr &&
        plan.mirror_fence->GetCompletedValue() < plan.predecessor &&
        plan.mirror_fence->GetCompletedValue() !=
            std::numeric_limits<uint64_t>::max()) {
        // A later value may not overtake an earlier publication that is still
        // pending (the mirror is also host-signalled; the GPU cannot publish past
        // a value that has not landed yet).
        dx_queue_wait(device, queue->queue(), plan.mirror_fence,
                      plan.predecessor);
    }
    if (!device->device_settings || !device->device_settings->SignalFence(queue->queue(), _fence.Get(), fenceIdx))
        ThrowIfFailed(queue->queue()->Signal(_fence.Get(), fenceIdx));
    // The mirror signal proves the GPU work of this value: it is recorded on the
    // same queue, immediately behind the public signal.
    dx_signal_mirror(device, queue->queue(), this, fenceIdx);
    queue->add_event(this, fenceIdx);
}

void LCEvent::signal(DStorageCommandQueue *queue, uint64_t fenceIdx) const {
    if (queue->is_download()) {
        // A download stream has no GPU timeline of its own: its signal is a
        // *host* publication (the readback copy fence only proves the DMA, the
        // file write / flush / memcpy happens afterwards on the publication
        // worker).  Publishing it on the public fence would lower a completed GPU
        // value, so it goes to the event's completion mirror.
        auto plan = record_host_publication(fenceIdx);
        if (plan.aborted) { return; }
        DxDownloadEventPublication publication{};
        publication.event = this;
        publication.mirror_fence = plan.mirror_fence;
        publication.value = plan.value;
        publication.predecessor = plan.predecessor;
        queue->download_engine()->publish_event(publication);
        return;
    }
    // Legacy DirectStorage upload stream: a real GPU signal (`EnqueueSignal`).
    auto plan = record_gpu_signal(fenceIdx);
    if (plan.aborted) { return; }
    // One submission signals the public fence *and* the completion mirror of this
    // value on every native queue that holds its work, so the mirror proves exactly
    // the same work (an AnySource stream owns two independent queues).
    queue->SignalAfterWait(_fence.Get(), fenceIdx,
                           plan.mirror_fence, plan.predecessor,
                           _mirror.Get(), fenceIdx);
    queue->AddEvent(this, fenceIdx);
}

void LCEvent::wait_public(CommandQueue *queue, uint64_t fenceIdx) const {
    if (fenceIdx == 0u || _fence == nullptr) { return; }
    // The public fence is GPU-only: a host publication never touches it (a host
    // signal after a GPU signal of a higher value would lower the completed value).
    // It is the only timeline a *native* producer (CUDA) publishes on.
    dx_queue_wait(device, queue->queue(), _fence.Get(), fenceIdx);
}

void LCEvent::wait_public(DStorageCommandQueue *queue, uint64_t fenceIdx) const {
    if (fenceIdx == 0u || _fence == nullptr) { return; }
    queue->Wait(_fence.Get(), fenceIdx);
}

void LCEvent::wait(CommandQueue *queue, uint64_t fenceIdx) const {
    ID3D12Fence *target = nullptr;
    bool external = false;
    {
        std::lock_guard<luisa::spin_mutex> lck{event_mtx};
        target = _route_wait_locked(fenceIdx, external);
    }
    if (target == nullptr) { return; }
    if (external) {
        wait_public(queue, fenceIdx);
        return;
    }
    dx_queue_wait(device, queue->queue(), target, fenceIdx);
}

void LCEvent::wait(DStorageCommandQueue *queue, uint64_t fenceIdx) const {
    ID3D12Fence *target = nullptr;
    bool external = false;
    {
        std::lock_guard<luisa::spin_mutex> lck{event_mtx};
        target = _route_wait_locked(fenceIdx, external);
    }
    if (target == nullptr) { return; }
    if (external) {
        wait_public(queue, fenceIdx);
        return;
    }
    queue->Wait(target, fenceIdx);
}

bool LCEvent::is_complete(uint64_t fenceIdx) const {
    std::lock_guard<luisa::spin_mutex> lck{event_mtx};
    return finished_event >= fenceIdx;
}
}// namespace lc::dx