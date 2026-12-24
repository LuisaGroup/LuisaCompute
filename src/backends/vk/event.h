#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include <volk.h>
#include <luisa/core/spin_mutex.h>
#include "resource.h"

namespace lc::vk {

class Stream;
class Event;
class VkDStorageStream;

struct EventWaitToken {
    std::mutex mtx;
    Event *evt{nullptr};
};

struct EventWaitEntry {
    std::shared_ptr<EventWaitToken> token;
    uint64_t value{0u};
};

struct EventSignalEntry {
    Event *evt{nullptr};
    uint64_t value{0u};
};

class Event : public Resource {

    friend class Stream;
    // The Vulkan DirectStorage stream attaches one timeline wait straight to its
    // own transfer-queue submission (`VkDStorageStream::_flush_slot`), which needs
    // the same three pieces `Event::_signal_batch` uses for a stream submission:
    // the tracked-value check (`_host_wait` for the waits in front of the tail
    // one), a lifetime `VkFence` for the wait-only reference to this semaphore
    // (`_acquire_wait_fence_locked`) and the list that fence is retired from
    // (`_wait_fences`, guarded by `_submission_mtx`). Doing it here instead of
    // routing through a `Stream` is what keeps the buffer-copy hot path free of
    // command recording and of the retirement thread.
    friend class VkDStorageStream;
    VkSemaphore _semaphore{};
    mutable std::atomic_uint64_t _signaled_event = 0;
    mutable std::atomic_uint64_t _completed_gpu_event = 0;
    mutable std::atomic_uint64_t _finished_event = 0;
    mutable std::mutex _submission_mtx;
    mutable luisa::spin_mutex _event_mtx;
    mutable std::atomic_uint64_t _last_fence = 0;
    uint32_t _sync_spin_iterations{0u};
    uint64_t _wait_spin_us{0u};
    std::shared_ptr<EventWaitToken> _wait_token;
    /// \brief Fences of the wait-only submissions that still refer to the timeline.
    /// \details A submission that only *waits* on this timeline refers to the semaphore
    /// without signaling it, so neither a timeline value nor a later signal proves on the
    /// host that it has finished. Each such submission therefore carries a fence, which is
    /// retired before the semaphore is destroyed: Vulkan forbids destroying a semaphore
    /// while a submitted batch still refers to it
    /// (VUID-vkDestroySemaphore-semaphore-05149).
    static constexpr size_t kMaxPooledWaitFences = 16u;
    vstd::vector<VkFence> _wait_fences;
    vstd::vector<VkFence> _free_wait_fences;
    void _reap_wait_fences(bool wait_for_pending) noexcept;
    [[nodiscard]] VkFence _acquire_wait_fence_locked();
    void _update_fence(uint64_t value);
    void _signal(Stream &stream, uint64_t value, VkCommandBuffer *cmdbuffer = nullptr);
    void _signal_batch(
        Stream &stream,
        uint64_t value,
        VkCommandBuffer *cmdbuffer,
        vstd::span<const EventWaitEntry> waits,
        vstd::span<const EventSignalEntry> extra_signals);
    void _signal_sparse(
        uint64_t const *wait_value_ptr,
        uint64_t const *signal_value_ptr,
        VkBindSparseInfo *sparse_info,
        VkTimelineSemaphoreSubmitInfo *timeline_ptr);
    void _wait(Stream &stream, uint64_t value);
    void _host_wait(uint64_t value);
    void _notify(uint64_t value);
    void _mark_gpu_completion(uint64_t value) const noexcept;

public:
    static VkTimelineSemaphoreSubmitInfo get_timeline_submit(uint64_t const *value_ptr);
    [[nodiscard]] auto semaphore() const { return _semaphore; }
    [[nodiscard]] std::shared_ptr<EventWaitToken> const &wait_token() const noexcept { return _wait_token; }
    [[nodiscard]] auto last_fence() const noexcept {
        return _last_fence.load(std::memory_order_acquire);
    }
    [[nodiscard]] auto last_signaled_fence() const noexcept {
        return _signaled_event.load(std::memory_order_acquire);
    }
    [[nodiscard]] auto known_completed_gpu_fence() const noexcept {
        return _completed_gpu_event.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t current_gpu_value() const;
    // In-flight throttle support (plan P1.5): true when the GPU has provably
    // already completed `value`, i.e. this timeline value is retired on the
    // device. The cached GPU completion watermark is free to read; only when it
    // is behind is the driver asked through `current_gpu_value()` (one
    // vkGetSemaphoreCounterValue, never a blocking wait).
    //
    // "Retired on the GPU" is weaker than `sync(value)`, which also waits for the
    // stream's retirement thread to recycle the batch's command buffer and run
    // its callbacks. Only the in-flight throttle may use this predicate (see
    // Stream::_throttle_in_flight); public Event::sync and every host-wait path
    // keep waiting for the retirement thread.
    [[nodiscard]] bool gpu_completed(uint64_t value) const;
    [[nodiscard]] bool is_complete(uint64_t fence) const {
        std::lock_guard lck{_event_mtx};
        return _finished_event >= fence;
    }
    void mark_signal_fence(uint64_t fence);
    void sync(uint64_t value);
    Event(Device *device);
    ~Event();
};

}// namespace lc::vk
