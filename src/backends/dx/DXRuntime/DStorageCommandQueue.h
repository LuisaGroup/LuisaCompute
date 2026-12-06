#pragma once
#include <dstorage/dstorage.h>
#include <DXRuntime/Device.h>
#include <luisa/core/blob.h>
#include <luisa/vstl/lockfree_array_queue.h>
#include <DXRuntime/DxPtr.h>
#include <DXApi/CmdQueueBase.h>
#include <luisa/runtime/command_list.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <condition_variable>
#include <mutex>

namespace lc::dx {

class LCEvent;
class DStorageExtImpl;

class DStorageFileImpl : public vstd::IOperatorNewBase {
public:
    ComPtr<IDStorageFile> file;
    size_t size_bytes;
    DStorageFileImpl(ComPtr<IDStorageFile> &&file, size_t size_bytes) : file{std::move(file)}, size_bytes{size_bytes} {}
};

/// One GPU-side texture copy produced by splitting a DirectStorage texture
/// request so that its pitch-aligned source region fits into the staging
/// buffer.  `source_bytes` is the number of *padded* source bytes this
/// sub-request consumes (rows are aligned to
/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`).
struct DStorageTextureSubRegion {
    uint32_t offset[3];
    uint32_t size[3];
    size_t source_bytes;
};

/// Split a texture region into sub-regions whose pitch-aligned source size
/// (`dstorage_texture_row_pitch(storage, width) * rows`) never exceeds
/// `staging_buffer_size`.  Whole planes are taken when they fit; otherwise a
/// plane is split by rows.  Sub-regions come out in the source's row-major
/// (z, y, x) order so a caller may consume the padded source sequentially.
/// Pure function, unit-testable.
void dstorage_split_texture_region(
    luisa::compute::PixelStorage storage,
    uint32_t const *offset, uint32_t const *size,
    size_t staging_buffer_size,
    luisa::DefaultBlob<alignof(DStorageTextureSubRegion)> &result) noexcept;

class DStorageCommandQueue : public CmdQueueBase {
    /// Callback work item: wait for the native queues of this submission and
    /// then run the user callbacks.  `file_fence` / `memory_fence` are the
    /// persistent-fence values signalled by `Execute` (0 means "not used").
    struct CallbackWork {
        uint64_t file_fence{0u};
        uint64_t memory_fence{0u};
        vstd::vector<vstd::function<void()>> funcs;
    };
    struct CallbackEvent {
        using Variant = vstd::variant<
            CallbackWork,
            LCEvent const *>;
        Variant evt;
        /// Submission frame (`++lastFrame`) this item belongs to; published to
        /// `_executed_callback_frame` when the item has been processed so
        /// `Complete()` can wait for callbacks/events.
        uint64_t frame;
        /// Timeline value to wait for when `evt` is an `LCEvent` (unused for
        /// `CallbackWork`).
        uint64_t value;
        template<typename Arg>
            requires(luisa::is_constructible_v<Variant, Arg &&>)
        CallbackEvent(Arg &&arg,
                      uint64_t frame,
                      uint64_t value)
            : evt{std::forward<Arg>(arg)}, frame{frame}, value{value} {}
    };
    std::atomic_bool enabled = true;
    std::atomic_uint64_t lastFrame = 0;
    luisa::spin_mutex exec_mtx;
    // `option.source == AnySource` creates both queues; otherwise exactly one
    // of them is created and requests of the wrong source type are rejected.
    DStorageExtImpl *_ext{nullptr};
    ComPtr<IDStorageQueue2> _file_queue;
    ComPtr<IDStorageQueue2> _memory_queue;
    ComPtr<IDStorageQueue3> _file_queue3;
    ComPtr<IDStorageQueue3> _memory_queue3;
    luisa::compute::DStorageStreamSource _source_hint;
    // Persistent fences: one per native queue, signalled with the submission
    // frame of every `Execute` that used that queue.  Replaces the per-submit
    // Win32 event + worker-thread hop.
    ComPtr<ID3D12Fence> _file_fence;
    ComPtr<ID3D12Fence> _memory_fence;
    std::atomic_uint64_t _last_file_submitted{0u};
    std::atomic_uint64_t _last_memory_submitted{0u};
    std::atomic_uint64_t _last_callback_frame{0u};
    std::atomic_uint64_t _executed_callback_frame{0u};
    // Device-side fence waits queued through `Wait()` and attached to subsequent
    // DirectStorage submissions via `IDStorageQueue3::EnqueueRequests`.  When
    // multiple distinct fences must be joined, or a `Wait()` is followed by
    // `Signal()` with no intervening requests, or an AnySource `Signal()` must
    // join both native queues, `_join_queue` performs the join purely on the GPU.
    struct PendingWait {
        ComPtr<ID3D12Fence> fence;
        uint64_t value{0u};
    };
    vstd::vector<PendingWait> _pending_waits;
    bool _wait_uncovered{false};
    ComPtr<ID3D12CommandQueue> _join_queue;
    ComPtr<ID3D12Fence> _join_fence;
    std::atomic_uint64_t _last_join_submitted{0u};
    bool _queue3_wait_warned{false};
    // Whether a native queue holds work that no fence signal has covered yet.
    // `Signal` only signals queues that are actually in flight so an idle queue
    // (e.g. the memory queue of an AnySource stream serving a file read) cannot
    // advance the shared fence ahead of the real work.
    bool _file_pending{false};
    bool _memory_pending{false};
    vstd::SingleThreadArrayQueue<CallbackEvent> executedAllocators;
    // Guards the producer/consumer hand-off of `executedAllocators`, the
    // `_last/_executed_callback_frame` bookkeeping and the idle wait below.
    std::mutex _cb_mtx;
    std::condition_variable _cb_cv;
    std::condition_variable _cb_done_cv;
    // Sub-regions of the texture request currently being expanded into native
    // requests.  A blob instead of a fresh `vstd::vector` per request, so
    // growing it never zero-initializes entries that are overwritten right
    // away.  Guarded by `exec_mtx`.
    luisa::DefaultBlob<alignof(DStorageTextureSubRegion)> _texture_sub_regions;
    void _ensure_join_queue_locked();
    void _prune_completed_waits_locked();
    std::pair<ID3D12Fence *, UINT64> _resolve_wait_fence_locked();
    void ExecuteThread();

public:
    size_t staging_buffer_size = DSTORAGE_STAGING_BUFFER_SIZE_32MB;
    void Signal(ID3D12Fence *fence, UINT64 value);
    void Wait(ID3D12Fence *fence, UINT64 value);
    uint64_t LastFrame() const { return lastFrame; }
    DStorageCommandQueue(DStorageExtImpl *ext,
                         IDStorageFactory *factory,
                         Device *device,
                         luisa::compute::DStorageStreamSource source,
                         size_t staging_buffer_size);
    void AddEvent(LCEvent const *evt, uint64_t fenceIdx);
    uint64_t Execute(
        vstd::span<const luisa::unique_ptr<luisa::compute::Command>> commands,
        luisa::vector<luisa::move_only_function<void()>> &&funcs);
    void Complete(uint64_t fence);
    void Complete();
    KILL_MOVE_CONSTRUCT(DStorageCommandQueue)
    KILL_COPY_CONSTRUCT(DStorageCommandQueue)
    ~DStorageCommandQueue();
private:
    // make sure thread always construct after all members
    std::thread thd;
};
}// namespace lc::dx
