#pragma once
#include <DXRuntime/Device.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <atomic>
#include <cstdint>

namespace luisa::compute {
class Command;
}// namespace luisa::compute

namespace lc::dx {

class DStorageCommandQueue;
class DxDStorageState;
class LCEvent;

/// Resolved geometry of one `Upload` stream.
///
/// A software upload stream owns a bounded ring of CPU-writable staging slots, so
/// `slot_size`/`slot_count`/`arena_bytes` describe a real allocation (never a native
/// queue depth).  `budget_bytes` is the configuration this geometry was resolved
/// from (after clamping).
///
/// The ring is CPU-cached (`D3D12_HEAP_TYPE_CUSTOM` + `WRITE_BACK` + `MEMORY_POOL_L0`)
/// when the device allows it and at least two host copy threads exist, which keeps
/// the active ring inside the CPU L3 (hence `slot_count <= 4`, `arena_bytes <= 16
/// MiB`); otherwise it is a write-combined `UPLOAD` heap of up to 16 slots.  The
/// staged layout of one dispatch is independent of the ring depth: a submission
/// covers at most `slot_size` (`LUISA_DX_DSTORAGE_SLOT_KB`) bytes and, for a batch
/// that fits the ring, an adaptive fraction of it, so the DMA of one unit overlaps
/// the host fill of the next.
struct DxUploadGeometry {
    size_t budget_bytes{0u};
    size_t slot_size{0u};
    uint32_t slot_count{0u};
    size_t arena_bytes{0u};
    /// File-I/O workers the shared completion service really runs (resolved from
    /// `DStorageConfig::io_threads`; 0 until the stream resolved its service).
    uint32_t io_threads{0u};

    [[nodiscard]] bool valid() const noexcept {
        return slot_size != 0u && slot_count >= 2u && arena_bytes != 0u &&
               arena_bytes <= budget_bytes;
    }
};

/// Documented upload defaults/bounds (see `dx_upload_resolve_geometry`).
inline constexpr size_t dx_upload_default_budget = 64ull * 1024ull * 1024ull;
/// Hard cap of the staging arena: a hostile `SIZE_MAX` request is clamped here
/// instead of reserving an unbounded ring (the reported geometry is the real one).
inline constexpr size_t dx_upload_max_budget = 1024ull * 1024ull * 1024ull;
/// Smallest explicit (non-zero) budget: two 4 KiB slots.
inline constexpr size_t dx_upload_min_budget = 8ull * 1024ull;
inline constexpr size_t dx_upload_min_slot = 4ull * 1024ull;
inline constexpr size_t dx_upload_max_slot = 16ull * 1024ull * 1024ull;
/// Documented upper bound of `max_compressed_request_bytes`.
inline constexpr size_t dx_upload_max_compressed_request_bytes = 64ull * 1024ull * 65535ull;

/// Resolve the staging geometry of an `Upload` stream option.
///
/// `budget = option.staging_buffer_size` when non-zero, else the configured
/// budget, else `dx_upload_default_budget`; it is clamped to
/// [`dx_upload_min_budget`, `dx_upload_max_budget`] and the slot size to
/// [`dx_upload_min_slot`, `dx_upload_max_slot`].  A non-zero explicit budget below
/// `dx_upload_min_budget` is *rejected* (an all-zero geometry) instead of being
/// rounded into a different request.
[[nodiscard]] DxUploadGeometry dx_upload_resolve_geometry(
    const luisa::compute::DStorageStreamOption &option,
    const luisa::compute::DStorageConfig &config) noexcept;

/// Fail-closed backend check of an `Upload` stream option.  Returns an empty view
/// when the option can be honoured by the software uploader.
[[nodiscard]] luisa::string_view dx_upload_option_error(
    const luisa::compute::DStorageStreamOption &option,
    const luisa::compute::DStorageConfig &config) noexcept;

/// Software host-staged uploader of one `Upload` stream.
///
/// `DStorageCommandQueue` owns exactly one `DxUploadEngine` (upload/AnySource) or
/// one `DxDownloadEngine` (download) and forwards every direction-specific call.
/// The engine owns:
///
///  - one D3D12 **COPY** queue, used for every source type (so a file/memory
///    source switch can never overtake itself and no cross-queue bridge is
///    needed);
///  - a bounded ring of persistent staging slots (CPU-cached write-back when the
///    device allows it, write-combined `UPLOAD` otherwise) filled from positional
///    reads, read-only memory mappings or the caller's pinned memory, plus an
///    independent ring of COPY command allocators/lists, so a staging slot is
///    reusable as soon as the DMA that read it retired while an allocator reset
///    still waits for the strict fence;
///  - contiguous destination ranges coalesced into one `CopyBufferRegion` per
///    submission and an adaptive (partial-slot) submission cadence, so the DMA of
///    one unit overlaps the host fill of the next;
///  - a GPU host-completion marker (`WriteBufferImmediate`) with a bounded PAUSE
///    spin, so a staging slot or an `synchronize()` never sleeps on a timer;
///  - the per-submission destination state restore of every resource it copies
///    into (each destination is left in the same canonical
///    `Resource::GetInitState()` state an ordinary stream expects);
///  - the engine-frame -> native-frame history, source/retention bookkeeping and
///    the retire thread that publishes events, runs user callbacks and releases
///    sources once the exact submission fence retired.  A frame without callbacks
///    or events is retired by the waiting thread itself.
///
/// All implementation details live in `DxUploadEngine.cpp` (pimpl), so this header
/// stays free of D3D12 types except the fence handles the event protocol needs.
class DxUploadEngine {
public:
    DxUploadEngine(Device *device, DStorageCommandQueue *queue,
                   DxDStorageState *ext,
                   const luisa::compute::DStorageStreamOption &option,
                   const luisa::compute::DStorageConfig &config) noexcept;
    ~DxUploadEngine() noexcept;
    DxUploadEngine(DxUploadEngine const &) = delete;
    DxUploadEngine &operator=(DxUploadEngine const &) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] const DxUploadGeometry &geometry() const noexcept;
    /// Direction/geometry report of this stream.
    [[nodiscard]] luisa::compute::DStorageStreamInfo info() const noexcept;
    /// Backlog: outstanding requests/bytes of this stream.
    [[nodiscard]] luisa::compute::DStorageQueueStatus status() const noexcept;

    /// Record a GPU-side wait (applied before the next submission).
    void wait(ID3D12Fence *fence, uint64_t value) noexcept;
    /// GPU signal of `fence` on the upload queue, ordered behind all recorded work.
    void signal(ID3D12Fence *fence, uint64_t value) noexcept;
    /// GPU signal of `fence` that may not overtake `wait_fence`/`wait_value`.
    /// `mirror_fence` (optional) is signalled with `mirror_value` on the same
    /// submission, right behind the public signal.
    void signal_after_wait(ID3D12Fence *fence, uint64_t value,
                           ID3D12Fence *wait_fence, uint64_t wait_value,
                           ID3D12Fence *mirror_fence = nullptr,
                           uint64_t mirror_value = 0u) noexcept;
    /// Publish `evt` with `value` once the submission carrying its signal retired.
    void add_event(LCEvent const *evt, uint64_t value) noexcept;

    /// Encode and submit one dispatch; returns its stream frame.
    uint64_t execute(const luisa::vector<luisa::compute::DStorageCommand> &commands,
                     luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept;
    /// Wait for every copy, host stage, source release and callback up to `frame`.
    void complete(uint64_t frame) noexcept;
    void complete() noexcept;
    [[nodiscard]] uint64_t last_frame() const noexcept;

    void cancel_requests(uint64_t mask, uint64_t value) noexcept;

private:
    struct Impl;
    luisa::unique_ptr<Impl> _impl;
};

}// namespace lc::dx