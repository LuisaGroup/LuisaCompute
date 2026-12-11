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

/// Resolved geometry of one `Download` stream.
///
/// `budget` is the readback-ring memory budget, `chunk` the size of one ring
/// slot, `slots` the ring depth and `queue_capacity` the bound on outstanding
/// submissions.  The geometry is deliberately separate from the upload
/// `staging_buffer_size`: a download stream never sends it to
/// `IDStorageFactory::SetStagingBufferSize`.
struct DxDownloadGeometry {
    size_t budget_bytes{0u};
    size_t chunk_size{0u};
    uint32_t ring_slots{0u};
    uint32_t queue_capacity{0u};
    /// File-I/O workers the shared completion service really runs (resolved from
    /// `DStorageConfig::io_threads`; 0 until the stream resolved its service).
    uint32_t io_threads{0u};

    [[nodiscard]] bool valid() const noexcept {
        return budget_bytes != 0u && chunk_size != 0u &&
               ring_slots != 0u && queue_capacity != 0u;
    }
};

/// Default readback budget (64 MiB), slot size (4 MiB) and ring depth (16).
inline constexpr size_t dx_download_default_budget = 64ull * 1024ull * 1024ull;
/// Documented maximum ring-slot size (64 MiB).  A larger `download_chunk_size` is
/// clamped to it (the CUDA/VK resolvers clamp their hostile geometries the same
/// way), so a `SIZE_MAX` request still creates a bounded stream.
inline constexpr size_t dx_download_max_chunk_size = 64ull * 1024ull * 1024ull;
inline constexpr size_t dx_download_default_chunk = 4ull * 1024ull * 1024ull;
inline constexpr uint32_t dx_download_default_ring_slots = 16u;
inline constexpr uint32_t dx_download_default_queue_capacity = 16u;

/// Resolve the download geometry of `option` (with the process-wide
/// `DStorageConfig::io_threads` budget).
///
/// Returns an all-zero geometry when the requested fields are contradictory or
/// cannot form a bounded ring (a zero `budget` from a huge slot count is
/// rejected instead of being rounded to an unbounded ring).
[[nodiscard]] DxDownloadGeometry dx_download_resolve_geometry(
    const luisa::compute::DStorageStreamOption &option,
    const luisa::compute::DStorageConfig &config) noexcept;

/// Fail-closed backend check of a `Download` stream option: rejects `Native`
/// file I/O (this backend has no GPU-to-storage path), a hardware-direct
/// request, and an invalid geometry.  Returns an empty view when the option can
/// be honoured.
[[nodiscard]] luisa::string_view dx_download_option_error(
    const luisa::compute::DStorageStreamOption &option,
    const luisa::compute::DStorageConfig &config) noexcept;

/// One ordered host publication of an `LCEvent` value.
///
/// A download stream has no GPU timeline of its own: the readback COPY fence only
/// proves the DMA into the ring, while the file write / flush / memcpy that makes
/// the value observable happens asynchronously (overlapped `WriteFile` records on
/// the shared IOCP service).  Such a value is published on the event's internal
/// **completion mirror**, *never* on its public GPU fence (a host `Signal` after a
/// GPU `Signal(2)` would lower the completed value and hang every waiter).
///
/// `predecessor` is the ordering edge snapped under `LCEvent::event_mtx` when the
/// signal was recorded: the largest value recorded before `value` by *either*
/// producer (an earlier host publication of the same event -- possibly on another
/// download stream -- or an earlier GPU signal).  It has to land before `value`
/// becomes observable, so no later value can overtake an earlier one and
/// `finished_event` never advances past unfinished work.
struct DxDownloadEventPublication {
    LCEvent const *event{nullptr};
    /// Completion mirror of the event (the only fence this backend publishes a
    /// host-deferred value on).
    ID3D12Fence *mirror_fence{nullptr};
    uint64_t value{0u};
    uint64_t predecessor{0u};
};

/// D3D12 COPY-queue readback engine of one `Download` stream.
///
/// It owns the copy queue, the readback ring, the publication *coordinator* and
/// the deferred host stages (memcpy / positional `WriteFile` / growth metadata)
/// of the stream.  `DStorageCommandQueue` only forwards to it, so no native
/// DirectStorage upload state is interleaved with readback state.
///
/// The host side is a two-stage pipeline:
///
///  - the coordinator (one thread per stream) polls the readback fence of the
///    admitted records, dispatches their stages (bounded by a per-record window
///    and by the stream's outstanding-record budget) and finalizes the completed
///    records strictly in stream order, which is what publishes the host fence,
///    the event values, the callbacks and the queue accounting;
///  - the file stages are *ordered jobs of the target file*
///    (`DStorageFileImpl::submit_job`) that the shared
///    `DxFileIoService` executes: positional `WriteFile` on a
///    `FILE_FLAG_OVERLAPPED` handle whose completion is drained through a real
///    IOCP, and blocking metadata work (`SetEndOfFile`, allocation information,
///    `FlushFileBuffers`) posted as internal work items.  The coordinator never
///    performs a blocking file operation itself, so a slow write of one file
///    cannot stall later readback copies or unrelated host/file work.
///
/// All implementation details live in `DxDownloadEngine.cpp` (pimpl), so this
/// header stays free of D3D12/DirectStorage types.
class DxDownloadEngine {
public:
    DxDownloadEngine(Device *device, DStorageCommandQueue *queue,
                     DxDStorageState *ext,
                     const luisa::compute::DStorageStreamOption &option,
                     const luisa::compute::DStorageConfig &config) noexcept;
    ~DxDownloadEngine() noexcept;
    DxDownloadEngine(DxDownloadEngine const &) = delete;
    DxDownloadEngine &operator=(DxDownloadEngine const &) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] const DxDownloadGeometry &geometry() const noexcept;
    /// Direction/geometry report of this stream.
    [[nodiscard]] luisa::compute::DStorageStreamInfo info() const noexcept;
    /// Backlog: outstanding requests/bytes and free ring credits.
    [[nodiscard]] luisa::compute::DStorageQueueStatus status() const noexcept;
    /// True when a caller installed an error handler (recoverable failures).
    [[nodiscard]] bool has_error_handler() const noexcept;
    void set_error_callback(luisa::compute::DStorageErrorCallback callback) noexcept;
    [[nodiscard]] luisa::compute::DStorageErrorRecord poll_last_error() noexcept;
    void cancel_requests(uint64_t mask, uint64_t value) noexcept;

    /// Record a GPU-side wait (applied before the next submission).
    void wait(ID3D12Fence *fence, uint64_t value) noexcept;
    /// Queue a *host-only* fence signal in stream record order.  The signal
    /// publishes only after every host stage of the preceding submissions
    /// completed.  `fence` must not be signalled by a GPU queue (a host signal
    /// would lower its completed value); event values use `publish_event`.
    void signal(ID3D12Fence *fence, uint64_t value) noexcept;
    /// Queue the ordered host publication of `publication` (see
    /// `DxDownloadEventPublication`).  The event keeps a reference until the
    /// publication ran, so it may be destroyed right after this call.
    void publish_event(const DxDownloadEventPublication &publication) noexcept;

    /// Encode and submit one dispatch; returns its stream frame.
    uint64_t execute(const luisa::vector<luisa::compute::DStorageCommand> &commands,
                     luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept;
    /// Wait for every copy, host stage, file write, growth commit and callback of
    /// the submissions up to `frame`.
    void complete(uint64_t frame) noexcept;
    /// Frame of the last submission (same meaning as `DStorageCommandQueue::lastFrame`).
    [[nodiscard]] uint64_t last_frame() const noexcept;

private:
    struct Impl;
    luisa::unique_ptr<Impl> _impl;
};

}// namespace lc::dx