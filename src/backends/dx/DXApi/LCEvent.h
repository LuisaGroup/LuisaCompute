#pragma once
#include <DXRuntime/Device.h>
#include <Resource/Resource.h>
#include <luisa/core/stl/vector.h>
namespace lc::dx {
class CommandQueue;
class DStorageCommandQueue;
/// @brief A D3D12 timeline an application can signal and wait on.
/// @details A DirectX timeline has two kinds of *producers* that must never be
/// mixed on one `ID3D12Fence` without ordering:
///
///  - GPU queues (`CommandQueue`, the legacy DirectStorage upload queue) signal
///    `_fence` (the *public* fence).  It is never signalled by the host: a host
///    `Signal` after a GPU `Signal(2)` would lower the completed value back to
///    `1` and make the queue wait `(fence, 2)` hang.
///  - A download stream's event signal is a *host-deferred* publication: it only
///    becomes observable after the Win32 file write / flush / memcpy of the
///    request, which happens on the download publication coordinator, i.e.
///    outside any GPU queue.
///
/// The two producers are joined by an internal **completion mirror**
/// (`_mirror`), a second timeline of the same event:
///
///  - every GPU signal of value `v` waits the mirror up to the largest value
///    recorded before `v` (so a later GPU value can never overtake a pending host
///    publication), signals the public fence with `v`, and then signals the
///    mirror with `v` on the same queue (so the mirror proves the GPU work of `v`
///    really completed);
///  - every host publication of `v` waits the mirror up to the largest value
///    recorded before `v` and then host-signals the mirror with `v`.
///
/// Because *both* producers publish on the mirror in increasing value order, the
/// mirror is a complete timeline of the event.  Every public GPU wait is routed
/// to the mirror, so a wait for a value that was not recorded yet (a *future*
/// value) works regardless of which producer will publish it.  The public fence
/// stays GPU-only (it is what `native_handle` exposes for interop) and a host
/// signal never touches it.
///
/// There is one further producer kind: a *native* one.  A CUDA stream can signal
/// the shared timeline directly (`cuSignalExternalSemaphoresAsync` on the
/// semaphore imported from `fence()`), and such a value lands on the public fence
/// only -- the backend never sees it and cannot mirror it.  `record_external_publication`
/// registers exactly those values, and a wait of a registered value is routed to
/// the public fence (`wait_public`) instead of the mirror; every other value (a
/// host publication, a GPU signal, or a value nothing recorded yet) keeps the
/// mirror.  Registering a native value never participates in the ordering edges of
/// the mirror timeline: `_last_recorded_value` only counts the values the backend
/// itself publishes, so a native value can neither delay nor be delayed by the
/// host publications of this event.
///
/// `synchronize()`/`is_completed()` observe the `finished_event` watermark, which
/// is published by the backend producers only, so a natively signalled value is
/// *not* observable through them (that is pre-existing behaviour and deliberate:
/// advancing the watermark to a native value would report an earlier, still
/// pending host publication as complete).  Wait such a value on a queue
/// (`dx_wait`) or on the native fence itself.
///
/// `finished_event` is the single completion watermark the frontend polls
/// (`is_completed`, `synchronize`): it is advanced to `v` only *after* the work
/// of `v` and of every earlier value really completed, so a value is never
/// reported complete because of a later one.
class LCEvent : public Resource {
    /// @brief References held by the frontend handle (one) plus one per queued
    /// command-queue callback (see `CommandQueue::add_event`) and one per queued
    /// host publication (see `DxDownloadEngine::publish_event`).
    /// @details Destroying an event is allowed while the submissions that refer to
    /// its timeline are still in flight -- the frontend contract is that retiring an
    /// event retires those submissions -- and the queues publish their completion
    /// into this object from their own thread, so the object has to outlive every
    /// callback that still points at it. `LCDevice::destroy_event` therefore only
    /// drops the handle's own reference; the last callback deletes the event.
    mutable std::atomic_uint32_t _ref_count{1u};

    /// @brief Internal completion mirror of the timeline (see the class comment).
    /// @details Signalled by GPU queues (after the public signal of the same value)
    /// and by the download publication coordinator, always in increasing value
    /// order.  It is kept private so no user code can signal it, and it is *not*
    /// the fence `native_handle` exposes.
    mutable ComPtr<ID3D12Fence> _mirror;
    /// @brief Largest value recorded by any producer (guarded by `event_mtx`).
    mutable uint64_t _last_recorded_value = 0u;
    /// @brief Values published by a *native* producer (a CUDA stream) directly on
    /// the public fence (guarded by `event_mtx`).
    /// @details A wait of one of these values has to observe `_fence`: the native
    /// producer never signals the mirror, so a mirrored wait would never complete.
    /// Entries are pruned as soon as *both* timelines reached them (a wait is then
    /// satisfied on either fence, so the routing no longer matters).
    mutable luisa::vector<uint64_t> _external_values;
    /// @brief Set when the event can never publish again (a failed host
    /// publication / a removed device).
    /// @details A poisoned event makes `sync()`, every routed wait and the
    /// destructor return promptly instead of waiting a value that will never be
    /// signalled.  It is *not* a success watermark: `finished_event` is never
    /// advanced by the poison.
    mutable std::atomic_bool _poisoned{false};

public:
    /// Public GPU fence: signalled by GPU queues only, observed by native code.
    ComPtr<ID3D12Fence> _fence;
    /// Completion watermark: the largest value whose *actual* work completed and
    /// whose ordered predecessors were published.
    mutable std::atomic_uint64_t finished_event = 0;
    mutable luisa::spin_mutex event_mtx;
    /// Largest value recorded by any producer (kept for diagnostics/back-compat).
    mutable uint64_t last_fence = 0;
    Tag get_tag() const override { return Tag::Event; }
    ID3D12Fence *fence() const { return _fence.Get(); }
    /// The internal completion mirror (always present, never user-signalled).
    [[nodiscard]] ID3D12Fence *mirror_fence() const noexcept { return _mirror.Get(); }
    /// Take an extra reference (a queued command-queue callback / publication).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Drop a reference, deleting the event with the last one.
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            delete const_cast<LCEvent *>(this);
        }
    }

    /// @brief Ordering plan of one GPU queue signal.
    struct GpuSignalPlan {
        /// Fence (the mirror, or `nullptr` when nothing is pending) the GPU queue
        /// must reach first.
        ID3D12Fence *mirror_fence{nullptr};
        /// Mirror value the GPU queue must reach first (0 = nothing pending).
        /// Never the value being published itself (see `record_gpu_signal`).
        uint64_t predecessor{0u};
        /// The timeline is poisoned: the signal cannot be published any more and the
        /// caller drops it (no public/mirror signal, no completion callback, and above
        /// all no ordering edge that can block the queue).
        bool aborted{false};
    };
    /// @brief Ordering plan of one host publication.
    struct HostPublicationPlan {
        /// Completion mirror to signal with `value` (host signalled).
        ID3D12Fence *mirror_fence{nullptr};
        uint64_t value{0u};
        /// Largest value recorded before `value` (any backend producer); it has to
        /// land before `value` becomes observable.  Never `value` itself.
        uint64_t predecessor{0u};
        /// The timeline is poisoned: the caller drops the publication instead of
        /// queueing a record that can only fail (and would report an error per signal).
        bool aborted{false};
    };

    /// @brief Record a GPU queue signal of `value` and return what it must wait.
    /// @details Called *before* the queue records the signal; the returned plan
    /// tells the caller to insert `Wait(mirror, predecessor)` in front of it and to
    /// signal the mirror with `value` after the public signal.  Only bookkeeping
    /// happens under `event_mtx` -- never a fence wait, a queue submission lock or
    /// a worker callback.  A poisoned timeline has no ordering edge left to wait
    /// (`predecessor` is 0), so a duplicate/failed value cannot block the caller.
    [[nodiscard]] GpuSignalPlan record_gpu_signal(uint64_t value) const;
    /// @brief Record a host publication of `value` and return its ordering plan.
    [[nodiscard]] HostPublicationPlan record_host_publication(uint64_t value) const;
    /// @brief Record that `value` is (about to be) published by a *native* producer
    /// directly on the public fence -- a CUDA stream signalling the shared fence.
    /// @details After this call a wait of exactly `value` is routed to the public
    /// fence (`wait_public`), every other wait keeps the mirror.  The value is *not*
    /// inserted into the mirror timeline (see the class comment).  Idempotent, and a
    /// no-op on a poisoned timeline.
    void record_external_publication(uint64_t value) const noexcept;
    /// @brief Publish `value` as completed (monotonic `finished_event` + wakeup).
    void publish_finished(uint64_t value) const noexcept;
    /// @brief Mark the timeline as permanently unpublishable (failed publication,
    /// removed device).  Every later wait/destructor returns instead of hanging.
    void poison() const noexcept;
    [[nodiscard]] bool poisoned() const noexcept {
        return _poisoned.load(std::memory_order_acquire);
    }

    LCEvent(Device *device, bool shared = false);
    ~LCEvent();
    void sync(uint64_t fence) const;
    void signal(CommandQueue *queue, uint64_t fenceIdx) const;
    void signal(DStorageCommandQueue *queue, uint64_t fenceIdx) const;
    void wait(CommandQueue *queue, uint64_t fenceIdx) const;
    void wait(DStorageCommandQueue *queue, uint64_t fenceIdx) const;
    /// @brief Wait `value` of the *public* GPU fence on `queue`.
    /// @details The explicit public-fence entry point: it is what a wait of a value
    /// a native producer (CUDA) signals has to use, because that producer never
    /// signals the completion mirror.  The configured `WaitFence` hook is honoured
    /// exactly like on the mirrored path.  `wait(queue, value)` routes here by
    /// itself for a value registered through `record_external_publication`.
    void wait_public(CommandQueue *queue, uint64_t fenceIdx) const;
    void wait_public(DStorageCommandQueue *queue, uint64_t fenceIdx) const;
    bool is_complete(uint64_t fenceIdx) const;

private:
    /// Fence a wait for `value` has to observe, `event_mtx` held.  `external` is set
    /// when the value belongs to a native producer and the wait therefore has to
    /// observe the public fence.
    [[nodiscard]] ID3D12Fence *_route_wait_locked(uint64_t value,
                                                 bool &external) const noexcept;
    /// Whether `value` was registered by `record_external_publication`
    /// (`event_mtx` held).
    [[nodiscard]] bool _is_external_locked(uint64_t value) const noexcept;
    /// Drop every `_external_values` entry both timelines already reached
    /// (`event_mtx` held; the fences are only read).
    void _prune_external_values_locked() const noexcept;
};
}// namespace lc::dx