#include "DxDownloadEngine.h"
#include <DXApi/LCEvent.h>
#include <DXApi/ext.h>
#include <DXRuntime/DStorageCommandQueue.h>
#include <Resource/Buffer.h>
#include <Resource/TextureBase.h>
#include <Resource/SparseTexture.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/dstorage.h>
#include <luisa/runtime/rhi/dstorage_write_plan.h>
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

using namespace luisa::compute;

namespace {

constexpr size_t dxdl_no_slot = std::numeric_limits<size_t>::max();
constexpr uint64_t dxdl_no_sequence = std::numeric_limits<uint64_t>::max();

/// True when a D3D12 fence reports the device-removal *sentinel* value.
///
/// A removed device makes `ID3D12Fence::GetCompletedValue()` return `UINT64_MAX`
/// for every fence, which a plain `completed >= value` test reads as "ready".  That
/// is a lie -- no copy executed and no ring slot holds data -- so every readiness
/// test of this engine checks the sentinel *first* and treats it as a failure.
[[nodiscard]] bool dxdl_fence_removed(ID3D12Fence *fence) noexcept {
    return fence != nullptr &&
           fence->GetCompletedValue() == std::numeric_limits<uint64_t>::max();
}

/// `completed >= value` for a fence that really progressed (`false` on removal).
[[nodiscard]] bool dxdl_fence_reached(ID3D12Fence *fence, uint64_t value) noexcept {
    if (fence == nullptr) { return false; }
    auto completed = fence->GetCompletedValue();
    return completed != std::numeric_limits<uint64_t>::max() && completed >= value;
}

/// How often the coordinator probes `GetDeviceRemovedReason()` while a readback
/// fence value is still pending.
///
/// The removal *sentinel* (`GetCompletedValue() == UINT64_MAX`) is checked on
/// every poll and is the authoritative removal signal; the reason itself is only
/// needed for the diagnostic message, and `GetDeviceRemovedReason()` is a
/// kernel-mode query.  Probing it once per record per millisecond (the old
/// behaviour: one call per pending record per coordinator tick) dominated the
/// coordinator's profile without adding information, so it is rate limited to one
/// probe per `dxdl_device_probe_ticks` readiness polls of the whole stream.
constexpr uint32_t dxdl_device_probe_ticks = 32u;

/// Microseconds between two steady-clock samples (saturating on a negative span).
[[nodiscard]] uint64_t dxdl_elapsed_us(std::chrono::steady_clock::time_point begin,
                                       std::chrono::steady_clock::time_point end) noexcept {
    if (end <= begin) { return 0u; }
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count());
}

void dxdl_count_add(std::atomic_uint64_t &counter, uint64_t value = 1u) noexcept {
    counter.fetch_add(value, std::memory_order_relaxed);
}

/// Raise a peak counter to `value` (monotonic maximum, lock free).
void dxdl_count_peak(std::atomic_uint64_t &peak, uint64_t value) noexcept {
    auto current = peak.load(std::memory_order_relaxed);
    while (current < value &&
           !peak.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
    }
}

/// Field list of `DStorageStreamCounters` (name-for-name), so the atomic storage
/// below and its snapshot can never drift from the reporting contract.
#define DXDL_COUNTER_FIELDS(F)     \
    F(commands)                    \
    F(descriptors)                 \
    F(coalesced_copies)            \
    F(copy_submissions)            \
    F(io_submissions)              \
    F(io_writes)                   \
    F(command_buffers)             \
    F(fences)                      \
    F(events)                      \
    F(callbacks)                   \
    F(slot_acquires)               \
    F(slot_waits)                  \
    F(slot_wait_microseconds)      \
    F(slot_reuses)                 \
    F(gpu_ready_requests)          \
    F(gpu_ready_bytes)             \
    F(host_retired_requests)       \
    F(host_retired_bytes)          \
    F(allocation_operations)       \
    F(registration_operations)     \
    F(staged_fallbacks)            \
    F(direct_io_failures)          \
    F(d2h_copies)                  \
    F(d2h_bytes)                   \
    F(host_memcpy_bytes)           \
    F(repitch_bytes)               \
    F(zero_fill_bytes)             \
    F(bytes_read)                  \
    F(bytes_written)               \
    F(short_writes)                \
    F(texture_staging_allocations) \
    F(sparse_tile_copies)          \
    F(metadata_operations)         \
    F(preallocation_operations)    \
    F(append_reservations)         \
    F(commit_stalls)               \
    F(flush_operations)            \
    F(flush_microseconds)          \
    F(delay_injections)            \
    F(injected_delay_microseconds) \
    F(peak_readback_bytes)         \
    F(peak_pinned_bytes)           \
    F(peak_device_staging_bytes)   \
    F(peak_operation_depth)        \
    F(peak_worker_queue_depth)     \
    F(lock_wait_microseconds)      \
    F(lock_hold_microseconds)      \
    F(poll_operations)             \
    F(spin_operations)             \
    F(block_operations)

/// Lock-free, monotonic diagnostics of one download stream.
///
/// The counters are plain atomics: the reporting layer takes a snapshot without
/// any lock, so measuring never becomes the bottleneck.  A counter that this
/// backend does not instrument stays zero *and* is absent from
/// `DStorageStreamInfo::counter_validity_mask` (see
/// `dxdl_counter_validity_mask`), which is what separates "no activity" from
/// "not instrumented"; `counters_reported` alone only says that a block was
/// filled in.
///
/// Deliberately left at zero by this backend (they are unmeasurable here instead
/// of being estimated):
///  * `coalesced_copies`  - no adjacent-range copy fusion exists on this path;
///  * `direct_io_failures`/`staged_fallbacks` - a download stream has no native
///    GPU-to-storage route and no direct-I/O route to fall back from or to;
///  * `registration_operations` - no registration based API is used;
///  * `bytes_read`        - a download stream never reads;
///  * `flush_microseconds`/`commit_stalls` - the flush/commit bodies run inside
///    the file scheduler, which does not hand its per-operation timing back.
struct DxdlCounters {
#define DXDL_COUNTER_DECL(name) std::atomic_uint64_t name{0u};
    DXDL_COUNTER_FIELDS(DXDL_COUNTER_DECL)
#undef DXDL_COUNTER_DECL

    void snapshot(DStorageStreamCounters &out) const noexcept {
#define DXDL_COUNTER_COPY(name) \
    out.name = name.load(std::memory_order_relaxed);
        DXDL_COUNTER_FIELDS(DXDL_COUNTER_COPY)
#undef DXDL_COUNTER_COPY
    }
};
#undef DXDL_COUNTER_FIELDS

/// `counter_validity_mask` of this backend: one bit per counter `DxdlCounters`
/// really maintains.
///
/// The deliberately-zero fields listed above are *not* set, so a consumer can tell
/// "measured zero" from "not instrumented" through
/// `dstorage_counter_is_reported()`; `counters_reported` alone only says that a
/// counter block was filled in.
[[nodiscard]] uint64_t dxdl_counter_validity_mask() noexcept {
    using Field = DStorageCounterField;
    constexpr Field fields[]{
        Field::Commands,
        Field::Descriptors,
        Field::CopySubmissions,
        Field::IoSubmissions,
        Field::IoWrites,
        Field::CommandBuffers,
        Field::Fences,
        Field::Events,
        Field::Callbacks,
        Field::SlotAcquires,
        Field::SlotWaits,
        Field::SlotWaitMicroseconds,
        Field::SlotReuses,
        Field::GpuReadyRequests,
        Field::GpuReadyBytes,
        Field::HostRetiredRequests,
        Field::HostRetiredBytes,
        Field::AllocationOperations,
        Field::D2hCopies,
        Field::D2hBytes,
        Field::HostMemcpyBytes,
        Field::RepitchBytes,
        Field::ZeroFillBytes,
        Field::BytesWritten,
        Field::ShortWrites,
        Field::TextureStagingAllocations,
        Field::SparseTileCopies,
        Field::MetadataOperations,
        Field::PreallocationOperations,
        Field::AppendReservations,
        Field::FlushOperations,
        Field::DelayInjections,
        Field::InjectedDelayMicroseconds,
        Field::PeakReadbackBytes,
        Field::PeakPinnedBytes,
        Field::PeakOperationDepth,
        Field::PeakWorkerQueueDepth,
        Field::LockWaitMicroseconds,
        Field::LockHoldMicroseconds,
        Field::PollOperations,
        Field::SpinOperations,
        Field::BlockOperations,
    };
    auto mask = uint64_t{0u};
    for (auto field : fields) { mask |= dstorage_counter_bit(field); }
    return mask;
}

/// Keeps the backend file object (and therefore its OS handles and growth
/// state) alive until every stage of the request that wrote it retired.
struct DxdlFileRetain {
    DStorageFileImpl *file{nullptr};
    ~DxdlFileRetain() noexcept {
        if (file != nullptr) { file->release(); }
    }
};

/// Keeps a backend-owned host allocation alive until its host stage published.
struct DxdlHostRetain {
    DxDStorageState *ext{nullptr};
    uint64_t handle{0u};
    ~DxdlHostRetain() noexcept {
        if (ext != nullptr) { ext->release_host_alloc(handle); }
    }
};

/// Keeps the GPU source resources of a request alive until the copy of every
/// publication that references them completed.
struct DxdlResourceRetain {
    luisa::vector<ComPtr<ID3D12Resource>> resources;
};

/// One shared state of a submitted download *request*.
struct DxdlOperation {
    std::atomic_bool failed{false};
    bool poisons_growth{false};
    DStorageFileImpl *file{nullptr};
    luisa::shared_ptr<DStorageFileControl> control;
    luisa::shared_ptr<DStorageAppendReceipt> receipt;
    /// Shared with this append's file-growth entry. The publication sets it after
    /// retiring queue accounting; only then may the receipt become observable.
    luisa::shared_ptr<std::atomic_bool> accounting_retired;
    uint64_t cancellation_tag{0u};
    std::shared_ptr<DxdlFileRetain> file_retain;
    std::shared_ptr<DxdlHostRetain> host_retain;
    std::shared_ptr<DxdlResourceRetain> resource_retain;

    [[nodiscard]] bool mark_failed() noexcept {
        return !failed.exchange(true, std::memory_order_acq_rel);
    }
};

/// Keeps a sparse-download residency proof until every stage that reads the
/// resource was executed (i.e. after GPU consumption).
/// @details The proof owns the *shared* residency state, never the `SparseTexture`
/// wrapper: the frontend may destroy the `SparseImage` right after the submission,
/// and the wrapper (with its bitmap and mutexes) dies with it.  The native
/// `ID3D12Resource` the `CopyTiles` reads is retained by the publication that
/// recorded it (`DxdlResourceRetain`), so the GPU copy itself stays valid.
struct DxdlSparseProof {
    std::shared_ptr<SparseResidencyProofState> state;
    ~DxdlSparseProof() noexcept {
        if (state != nullptr) { state->release(); }
    }
};

/// One error record whose *user* delivery was deferred from an I/O worker to the
/// publication coordinator (see `DxDownloadEngine::Impl::queue_deferred_error`).
struct DxdlDeferredError {
    DStorageErrorCode code{DStorageErrorCode::Ok};
    int64_t native_code{0};
    uint64_t tag{0u};
    luisa::string message;
};


/// External (host) layout of one texture region.
struct DxdlTextureLayout {
    PixelStorage storage{PixelStorage::BYTE1};
    uint32_t width{0u};
    uint32_t height{0u};
    uint32_t depth{0u};
    uint32_t rows{0u};
    uint32_t block_x{1u};
    uint32_t block_y{1u};
    size_t tight_row{0u};
    size_t ext_row{0u};
    size_t ext_slice{0u};
    size_t placed_row{0u};
};

[[nodiscard]] uint3 dxdl_mip_extent(TextureBase const *tex,
                                    uint32_t level) noexcept {
    auto shift = level >= 32u ? 31u : level;
    auto shrink = [shift](uint32_t v) noexcept {
        return std::max<uint32_t>(v >> shift, 1u);
    };
    auto z = tex->Dimension() == TextureDimension::Tex3D
                 ? shrink(tex->Depth())
                 : std::max<uint32_t>(tex->Depth(), 1u);
    return uint3{shrink(tex->Width()), shrink(tex->Height()), z};
}

[[nodiscard]] uint32_t dxdl_subresource(TextureBase const *tex, uint32_t level,
                                        uint32_t slice) noexcept {
    return level + slice * tex->Mip();
}

[[nodiscard]] bool dxdl_make_texture_layout(
    PixelStorage storage, uint3 region, DStorageTextureLayout layout,
    uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes,
    DxdlTextureLayout &out) noexcept {
    out = DxdlTextureLayout{};
    out.storage = storage;
    out.width = region.x;
    out.height = region.y;
    out.depth = region.z;
    out.block_x = std::max<uint32_t>(dstorage_texture_block_size(storage).x, 1u);
    out.block_y = std::max<uint32_t>(dstorage_texture_block_size(storage).y, 1u);
    out.tight_row = dstorage_texture_tight_row_pitch(storage, region.x);
    out.rows = static_cast<uint32_t>(dstorage_texture_row_count(storage, region.y));
    out.ext_row = dstorage_texture_effective_row_pitch(
        storage, region.x, layout, row_pitch_bytes);
    size_t packed_slice = 0u;
    if (!dstorage_checked_mul(out.ext_row, out.rows, packed_slice)) { return false; }
    out.ext_slice = layout == DStorageTextureLayout::Custom &&
                            slice_pitch_bytes != 0u
                        ? static_cast<size_t>(slice_pitch_bytes)
                        : packed_slice;
    if (out.ext_row < out.tight_row || out.ext_slice < packed_slice) { return false; }
    switch (layout) {
        case DStorageTextureLayout::RowPitchAligned256:
            out.placed_row = out.ext_row;
            break;
        case DStorageTextureLayout::Custom:
            out.placed_row = row_pitch_bytes != 0u && row_pitch_bytes % 256u == 0u
                                 ? static_cast<size_t>(row_pitch_bytes)
                                 : (out.tight_row + 255u) & ~size_t{255u};
            break;
        case DStorageTextureLayout::Tight:
        default:
            out.placed_row = (out.tight_row + 255u) & ~size_t{255u};
            break;
    }
    return out.placed_row >= out.tight_row && out.placed_row != 0u;
}

[[nodiscard]] bool dxdl_block_geometry_legal(
    uint3 offset, uint3 size, uint3 mip_extent,
    uint32_t block_x, uint32_t block_y) noexcept {
    auto legal_axis = [](uint32_t o, uint32_t s, uint32_t extent,
                         uint32_t block) noexcept {
        if (o % block != 0u) { return false; }
        return s % block == 0u || o + s == extent;
    };
    return legal_axis(offset.x, size.x, mip_extent.x, block_x) &&
           legal_axis(offset.y, size.y, mip_extent.y, block_y);
}

struct DxdlSparseClip {
    uint32_t rows{0u};
    uint32_t depth{0u};
    size_t row_bytes{0u};
};

/// Resolved destination of one write request.
struct DxdlResolvedDestination {
    enum class Kind : uint8_t {
        Raw = 0,     ///< CPU pointer (raw range / pinned / readback mapping)
        File = 1,    ///< positional Win32 write
        Readback = 2,///< backend-owned readback resource (direct GPU target)
    };
    Kind kind{Kind::Raw};
    void *raw{nullptr};
    DStorageFileImpl *file{nullptr};
    ID3D12Resource *readback{nullptr};
    size_t readback_offset{0u};
    size_t readback_capacity{0u};
    size_t size_bytes{0u};
    /// Absolute first file byte of the request (file destinations only).
    size_t file_base{0u};
    /// Registered host-range handle and whether the range is backend-owned.
    uint64_t handle{0u};
    bool owned{false};
    /// Set when resolving the range already took the host-allocation reference the
    /// request has to give back exactly once.
    bool retained{false};
};

/// One horizontal band of a texture row whose GPU copy lives in a ring slot.
///
/// A texture region whose *placed* row does not fit a readback slot is split into
/// x-bands (see `encode_texture_region`); every band of every row is one piece, and
/// the host stage places it at `column` of the external row.  Keeping the pieces of
/// a row together is what makes a banded row produce the exact row bytes instead of
/// "last band wins, everything else zero".
struct DxdlTexturePiece {
    size_t slot{dxdl_no_slot};
    size_t slot_offset{0u};
    /// Row pitch inside the slot (the placed footprint row pitch).
    size_t src_row_pitch{0u};
    /// Bytes the GPU copy really wrote for this band's row (whole blocks only).
    size_t copy_bytes{0u};
    /// Bytes the external row reserves for this band (`>= copy_bytes`; the
    /// difference is the padding of a partial block and is zeroed).
    size_t external_bytes{0u};
    /// Byte column of `copy_bytes` inside the external row.
    size_t column{0u};
};

struct DxdlStage {
    enum class Kind : uint8_t {
        CopyToRaw = 0,
        FileWrite = 1,
        PrepareCapacity = 2,
        ZeroFill = 3,
        CommitGrowth = 4,
        Flush = 5,
        SparseTile = 6,
        ZeroDestination = 7,
    };
    Kind kind{Kind::CopyToRaw};
    std::shared_ptr<DxdlOperation> op;
    std::shared_ptr<DxdlSparseProof> proof;
    size_t slot{dxdl_no_slot};
    size_t slot_offset{0u};
    size_t bytes{0u};
    void *raw{nullptr};
    DStorageFileImpl *file{nullptr};
    size_t file_offset{0u};
    uint64_t growth_sequence{dxdl_no_sequence};
    size_t frontier{0u};
    /// Texture payload: `payload_rows` external rows of `payload_row_bytes` bytes,
    /// the first byte of each row being column `payload_column` of the external
    /// row.  The destination of such a stage is contiguous, which is why a payload
    /// that is narrower than one row always covers exactly one row.
    luisa::vector<DxdlTexturePiece> pieces;
    uint32_t payload_rows{0u};
    size_t payload_row_bytes{0u};
    size_t payload_column{0u};
    DxdlTextureLayout layout{};
    DxdlSparseClip clip{};
    size_t tile_row_pitch{0u};
    size_t tile_rows{0u};
    uint64_t cancellation_tag{0u};
    /// The destination is a backend-owned READBACK resource: the stage may only
    /// *read* the ring slot, assemble the bytes in the CPU-writable bounce and
    /// hand them to the GPU fixup copy.  A readback mapping is never written by
    /// the CPU.
    bool owned{false};
    ID3D12Resource *owned_resource{nullptr};
    size_t owned_offset{0u};
    /// Payload of an asynchronous file job (re-pitched rows, a sparse tile
    /// template, ...): the job writes from here, so the bytes have an owner that
    /// outlives the ring slot it was assembled from.
    luisa::vector<std::byte> scratch;
};

struct DxdlPublication;

/// One asynchronous file stage of a publication: the (moved) stage, its payload
/// and the ordered job handed to the target file.  Heap-allocated by the
/// publication so both the payload address and the embedded `OVERLAPPED` are
/// stable until the completion ran.
struct DxdlAsyncJob {
    /// Owning engine (a `DxDownloadEngine::Impl`, opaque here so this helper can
    /// stay outside the class).
    void *impl{nullptr};
    DxdlPublication *publication{nullptr};
    DxdlStage stage{};
    DxFileJob job{};
};

struct DxdlPublication {
    uint64_t sequence{0u};
    uint64_t copy_value{0u};
    bool has_copy{false};
    uint64_t frame{0u};
    luisa::vector<DxdlStage> stages;
    /// Asynchronous stages whose files own a job (kept alive until `finalize`).
    luisa::vector<luisa::unique_ptr<DxdlAsyncJob>> async_jobs;
    luisa::vector<size_t> slots;
    std::shared_ptr<DxdlResourceRetain> resources;
    luisa::vector<std::shared_ptr<DxdlOperation>> ops;
    bool has_event{false};
    LCEvent const *event{nullptr};
    uint64_t event_value{0u};
    /// Completion mirror the event value is published on (never the public GPU
    /// fence of the event) plus the ordering edge snapped when the signal was
    /// recorded (see `DxDownloadEventPublication`).
    ID3D12Fence *event_mirror{nullptr};
    uint64_t event_predecessor{0u};
    bool is_signal{false};
    ID3D12Fence *signal_fence{nullptr};
    uint64_t signal_value{0u};
    luisa::vector<luisa::move_only_function<void()>> callbacks;
    uint32_t retire_requests{0u};
    uint64_t retire_bytes{0u};
    /// ---- coordination state ------------------------------------------------
    /// GPU readback proof observed (coordinator only).
    bool gpu_ready{false};
    /// Stage dispatch cursor (coordinator only).
    size_t next_stage{0u};
    /// Asynchronous file stages dispatched but not finished yet (any thread).
    std::atomic_size_t jobs_left{0u};
    /// Ring credits of this record were already returned to the stream.
    /// Set exactly once: a record whose GPU readback finished and whose last host
    /// stage retired returns its slots *before* the ordered head publication (so a
    /// delayed file write of an earlier record cannot keep the ring hostage), and
    /// `finalize` must not hand the same slot back a second time.
    std::atomic_bool slot_credits_retired{false};
    /// Set when the GPU proof or a host stage failed: nothing of this record is
    /// published as a success (no publication watermark, no event, no signal)
    /// and no further stage is dispatched.
    std::atomic_bool failed{false};
    /// Finalization happened (coordinator only).
    bool finalized{false};
};

struct DxdlBatch {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    luisa::vector<DxdlStage> stages;
    luisa::vector<size_t> slots;
    struct Transition {
        ID3D12Resource *resource;
        uint32_t subresource;
        D3D12_RESOURCE_STATES init_state;
    };
    luisa::vector<Transition> transitioned;
    std::shared_ptr<DxdlResourceRetain> resources;
    luisa::vector<std::shared_ptr<DxdlOperation>> ops;
    bool has_copy{false};
};

[[nodiscard]] D3D12_COMMAND_QUEUE_PRIORITY dxdl_queue_priority(
    DStoragePriority priority) noexcept {
    switch (priority) {
        case DStoragePriority::Low:
        case DStoragePriority::Normal:
        default: return D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        case DStoragePriority::High: return D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
        case DStoragePriority::Realtime: return D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME;
    }
}

void dxdl_require_copy_source(
    ID3D12GraphicsCommandList *list, DxdlBatch &batch,
    ID3D12Resource *resource, uint32_t subresource,
    D3D12_RESOURCE_STATES init_state) noexcept {
    for (auto &&entry : batch.transitioned) {
        if (entry.resource == resource && entry.subresource == subresource) {
            return;
        }
    }
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = subresource;
    // The native list restores the resource to its canonical (init) state, so
    // the copy list starts and ends there.
    barrier.Transition.StateBefore = init_state;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    list->ResourceBarrier(1u, &barrier);
    batch.transitioned.emplace_back(DxdlBatch::Transition{resource, subresource, init_state});
}

}// namespace

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

DxDownloadGeometry dx_download_resolve_geometry(
    const DStorageStreamOption &option, const DStorageConfig &config) noexcept {
    DxDownloadGeometry geometry{};
    auto budget = option.download_staging_buffer_size != 0u
                      ? option.download_staging_buffer_size
                      : dx_download_default_budget;
    auto chunk = option.download_chunk_size != 0u
                     ? option.download_chunk_size
                     : dx_download_default_chunk;
    auto slots = option.download_ring_slots != 0u
                     ? option.download_ring_slots
                     : dx_download_default_ring_slots;
    auto capacity = option.download_queue_capacity != 0u
                        ? option.download_queue_capacity
                        : dx_download_default_queue_capacity;
    // A slot must hold at least one page (buffer/memcpy granularity) and stay
    // inside the selected budget: a hostile geometry is *clamped* to the
    // documented bounds, exactly like the CUDA/Vulkan resolvers do, instead of
    // making stream creation fail.  A 1 KiB budget therefore still yields a
    // bounded one-page ring and a `SIZE_MAX` chunk yields the documented maximum
    // slot size.
    constexpr size_t page = 4096u;
    if (budget < page) { budget = page; }
    chunk = std::clamp<size_t>(chunk, page, dx_download_max_chunk_size);
    // `dx_download_max_chunk_size` is a page multiple, so the rounding below
    // cannot overflow and cannot exceed the documented maximum.
    chunk = ((chunk + page - 1u) / page) * page;
    if (chunk > budget) {
        chunk = (budget / page) * page;
    }
    if (chunk < page) { return {}; }
    auto max_slots = budget / chunk;
    if (slots > max_slots) {
        slots = static_cast<uint32_t>(std::min<size_t>(max_slots, 1024u));
    }
    if (slots == 0u) { slots = 1u; }
    if (capacity == 0u) { capacity = 1u; }
    // The queue capacity bounds outstanding submissions, so a huge request is
    // clamped instead of reserving an unbounded record table.
    capacity = std::min<uint32_t>(capacity, 4096u);
    geometry.budget_bytes = chunk * static_cast<size_t>(slots);
    geometry.chunk_size = chunk;
    geometry.ring_slots = slots;
    geometry.queue_capacity = capacity;
    geometry.io_threads = config.io_threads;
    return geometry;
}

luisa::string_view dx_download_option_error(
    const DStorageStreamOption &option, const DStorageConfig &config) noexcept {
    if (option.type != DStorageStreamType::Download) {
        return "not a download stream option";
    }
    if (option.download_file_io_mode == DStorageFileIOMode::Native) {
        return "download Native file I/O is not available on DirectX "
               "(no GPU-to-storage path)";
    }
    if (option.download_file_io_mode != DStorageFileIOMode::Auto &&
        option.download_file_io_mode != DStorageFileIOMode::HostStaged) {
        return "unknown download file I/O mode";
    }
    if (option.require_hardware_direct_io) {
        return "require_hardware_direct_io is not available on DirectX "
               "downloads (D3D12 readback + Win32 writes)";
    }
    if (!dx_download_resolve_geometry(option, config).valid()) {
        return "invalid download ring geometry (chunk/budget/ring slots)";
    }
    return {};
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

struct DxDownloadEngine::Impl {
    Device *device{nullptr};
    DStorageCommandQueue *queue{nullptr};
    DxDStorageState *ext{nullptr};
    DxDownloadGeometry geometry{};
    bool page_aligned_io{false};
    bool valid{false};

    ComPtr<ID3D12CommandQueue> copy_queue;
    ComPtr<ID3D12Fence> copy_fence;
    std::atomic_uint64_t copy_submitted{0u};
    /// Host-publication timeline.  The copy queue never signals it: the
    /// publication coordinator signals it after every host stage of a record
    /// completed, i.e. it is the host publication proof, not a GPU-copy proof.
    ComPtr<ID3D12Fence> publication_fence;
    std::atomic_uint64_t publication_submitted{0u};
    ComPtr<ID3D12Resource> readback;
    size_t readback_size{0u};
    void *readback_mapped{nullptr};
    /// CPU-writable bounce for the staged routes of a backend-owned `Download`
    /// range.  A READBACK mapping is CPU-read-only, so a re-pitch, a zero tail
    /// or a sparse tile clip is assembled here and copied into the owned
    /// resource by the GPU (see `run_owned_copy`).
    ComPtr<ID3D12Resource> bounce;
    void *bounce_mapped{nullptr};
    /// Zero-filled UPLOAD-heap source for the GPU zero-fill of owned tails.
    ComPtr<ID3D12Resource> zero_source;
    void *zero_source_mapped{nullptr};
    /// Fixup copy state.  Only the publication worker uses it.
    std::mutex fixup_mtx;
    ComPtr<ID3D12CommandAllocator> fixup_allocator;
    ComPtr<ID3D12GraphicsCommandList> fixup_list;
    ComPtr<ID3D12Fence> fixup_fence;
    uint64_t fixup_submitted{0u};
    /// Set once a GPU wait failed unrecoverably: the stream then fails closed
    /// instead of recycling slots a DMA may still be writing.
    std::atomic_bool device_lost{false};
    /// Shared completion-record file I/O service of the device (one IOCP, real
    /// overlapped writes, `DStorageConfig::io_threads` workers).  The stream only
    /// queues ordered jobs into it: no blocking file operation runs on the
    /// publication coordinator.
    std::shared_ptr<DxFileIoService> io_service;
    /// Asynchronous stages dispatched but not finished for this stream.
    std::atomic_uint32_t outstanding_jobs{0u};
    /// Stages of one publication kept in flight at a time (the rest are
    /// dispatched as earlier ones retire, so the record backlog is bounded).
    uint32_t io_dispatch_window{4u};
    /// Bound of `outstanding_jobs` before another publication is admitted.
    uint32_t io_record_limit{64u};
    /// Readiness polls the coordinator performed since the last device-removal probe
    /// (device-lost probe cadence, see `dxdl_device_probe_ticks`).
    uint32_t gpu_poll_ticks{0u};
    /// Bound of the credit wait of a *re-entrant* submission (a callback on the
    /// coordinator thread submitting to this same full stream).  The normal case
    /// (the finalized record released its slots before the callback) is immediate;
    /// the bound only turns "a callback wants more slots than the ring can ever
    /// hold" into a reported failure instead of a dead-lock.
    static constexpr uint32_t reentrant_slot_timeout_ms = 5000u;
    /// Number of GPU waits recorded but not applied yet.  Checked *before* taking
    /// `encode_mtx` by a host publication, so a re-entrant publication never
    /// contends the encoder lock in the common case (publication-vs-encode ABBA).
    std::atomic_uint32_t pending_wait_count{0u};
    /// Test-only host-stage fault injection (`LUISA_DX_DSTORAGE_FAULT_STAGE`).
    /// Spec forms: `"<n>"` (the n-th dispatched file stage of any kind),
    /// `"write:<n>"`, `"zero:<n>"`, `"flush:<n>"`, `"prepare:<n>"`,
    /// `"commit:<n>"` and `"short:<n>"` (the n-th write completes short).
    enum class FaultKind : uint8_t {
        Any = 0,
        Write = 1,
        Zero = 2,
        Flush = 3,
        Prepare = 4,
        Commit = 5,
        Short = 6,
        Count = 7,
    };
    FaultKind fault_kind{FaultKind::Any};
    uint32_t fault_ordinal{0u};
    std::atomic_uint32_t fault_counters[static_cast<size_t>(FaultKind::Count)]{};
    /// Test-only determinism knob (`LUISA_DX_DSTORAGE_HOST_DELAY_MS`): stalls the
    /// stage before the file scheduler queues it (`delay_ms` of the job), so a test
    /// can prove that a deferred host publication really is pending while unrelated
    /// GPU work runs.  It runs on whichever thread drains the scheduler (in
    /// practice the submitting thread, because `submit_job` drains inline), *not* on
    /// an I/O worker: use `delay_us` below for a worker-side injection.  Never set
    /// in production; a set value is logged.
    uint32_t host_delay_ms{0u};
    /// Test-only *stage-typed* delay in microseconds (`LUISA_DX_DSTORAGE_DELAY_US`,
    /// optionally restricted by `LUISA_DX_DSTORAGE_DELAY_STAGE`).  It is armed on
    /// the file job and executed by the I/O worker that owns the stage's real wait
    /// point: before the OS/metadata call of a metadata stage, and at the
    /// completion dequeue of a write/zero-fill stage (whose `WriteFile` is issued
    /// by the scheduler thread).  It is reported through
    /// `DStorageStreamCounters::delay_injections` / `injected_delay_microseconds`
    /// only after a worker really slept.  It is never applied to an inline
    /// (host-memory) stage, which runs on the coordinator: sleeping there would
    /// stall the whole stream instead of exercising the file/worker stage the
    /// bubble belongs to.
    uint32_t delay_us{0u};
    FaultKind delay_kind{FaultKind::Any};
    /// Worker-updated delay accounting of this stream (see `DxFileIoDelayCounter`).
    DxFileIoDelayCounter delay_counter{};
    /// Diagnostic scheduling mode: `serial` retires every record of one submission
    /// (GPU readback, host stages, ordered publication) before the next
    /// submission's GPU copies are recorded, which is the measured serial baseline.
    bool serial_schedule{false};
    /// Read the diagnostic schedule/delay configuration of this stream.
    void configure_diagnostics() noexcept;
    /// Arm (or leave disabled) the typed delay of one file job.
    void apply_delay_hook(DxFileJob &job, DxFileJob::Kind kind) noexcept;
    /// Read the fault spec of this stream (see `FaultKind`).
    void configure_fault_hook() noexcept;
    /// Apply the fault spec to one job (test only; a no-op when unconfigured).
    void apply_fault_hook(DxFileJob &job, DxFileJob::Kind kind) noexcept;
    /// ---- performance diagnostics -----------------------------------------
    /// Lock-free monotonic counters reported through `info()`.
    DxdlCounters counters;
    /// Persistent host-visible auxiliary staging bytes of this stream (CPU-writable
    /// bounce + GPU zero source).  Folded into `peak_pinned_bytes` together with the
    /// live assembled payloads, so the reported peak can never be mistaken for the
    /// ring-only figure of `effective_download_staging_buffer_size`.
    uint64_t aux_staging_bytes{0u};
    /// Assembled (re-pitched / sparse tile) payloads held by in-flight jobs.
    std::atomic_uint64_t live_scratch_bytes{0u};
    /// Account `bytes` of an assembled payload that an in-flight job now holds and
    /// raise the auxiliary-staging peak with the live total.  The bytes are given
    /// back when the record's jobs are freed (see `finalize`).
    void track_scratch(size_t bytes) noexcept {
        auto live = live_scratch_bytes.fetch_add(static_cast<uint64_t>(bytes),
                                                 std::memory_order_acq_rel) +
                    static_cast<uint64_t>(bytes);
        dxdl_count_peak(counters.peak_pinned_bytes, aux_staging_bytes + live);
    }
    /// Give `bytes` of an assembled payload back: the job holding it was dropped
    /// before it was queued (`submit_file_stage` early return), so those bytes never
    /// reach the `finalize` accounting that pays the rest back.
    void release_scratch(size_t bytes) noexcept {
        if (bytes == 0u) { return; }
        live_scratch_bytes.fetch_sub(static_cast<uint64_t>(bytes),
                                     std::memory_order_acq_rel);
    }

    struct RingAllocator {
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        uint64_t busy_value{0u};
    };
    std::mutex allocator_mtx;
    luisa::vector<RingAllocator> allocators;

    std::mutex slot_mtx;
    std::condition_variable slot_cv;
    luisa::vector<size_t> free_slots;
    /// Latched (guarded by `slot_mtx`) once no ring credit can arrive any more:
    /// teardown, a device removal, or a record whose credits were deliberately
    /// dropped.  A submitter waiting for a credit therefore fails closed instead of
    /// sleeping forever, and because both the flag and the predicate are evaluated
    /// under `slot_mtx`, the wakeup can never be lost.
    bool credits_closed{false};

    std::mutex encode_mtx;
    luisa::vector<std::pair<ComPtr<ID3D12Fence>, uint64_t>> pending_waits;

    std::mutex pub_mtx;
    std::condition_variable pub_cv;
    std::condition_variable pub_done_cv;
    /// Records in sequence order waiting to be dispatched by the coordinator.
    std::deque<std::shared_ptr<DxdlPublication>> publications;
    /// Records handed to the coordinator, in sequence order: dispatch/finalize is
    /// per-publication while the *publication* watermark and every event/callback
    /// still retire strictly in this order.
    std::deque<std::shared_ptr<DxdlPublication>> pending;
    uint64_t enqueued_sequence{0u};
    uint64_t published_sequence{0u};
    /// Teardown latch.  Atomic because a submitter reads it to leave a bounded wait
    /// (`ensure_list`) without holding `pub_mtx`; the condition-variable predicates
    /// still read it under `pub_mtx`, which is what makes their wakeup exact.
    std::atomic_bool stopping{false};
    /// `frame -> last sequence of that frame` of the submissions that are not
    /// published yet, in ascending sequence order.
    ///
    /// A deque, not a vector, because the history is *pruned from the front*: an
    /// entry whose publication already happened can never be needed again (the
    /// wait of `complete()` is monotone in `published_sequence`, so such an entry
    /// only maps to a target that is trivially satisfied).  Pruning the published
    /// prefix on every enqueue keeps the history bounded by the admitted backlog
    /// instead of growing with the lifetime of the stream.
    std::deque<std::pair<uint64_t, uint64_t>> frame_history;
    std::thread coordinator;

    std::atomic_uint64_t frame_counter{0u};
    std::atomic_uint64_t last_frame{0u};
    std::atomic_uint32_t pending_requests{0u};
    std::atomic_uint64_t pending_bytes{0u};

mutable std::mutex error_mtx;
  std::shared_ptr<DStorageErrorCallback> error_callback;
  std::atomic_bool has_error_handler{false};
  DStorageErrorRecord last_record;
  /// Error records an I/O worker needs delivered, but cannot deliver itself (see
  /// `queue_deferred_error`).  Guarded by `deferred_mtx`, delivered by the
  /// coordinator without any lock held.
  mutable std::mutex deferred_mtx;
  std::deque<DxdlDeferredError> deferred_errors;
  std::atomic_uint32_t deferred_error_count{0u};
  /// Error records dropped because the bounded delivery queue was full.
  std::atomic_uint32_t dropped_deferred_errors{0u};
  luisa::vector<std::pair<uint64_t, uint64_t>> cancel_rules;

    struct Encoder;

    Impl(Device *dev, DStorageCommandQueue *q, DxDStorageState *e,
         const DStorageStreamOption &option, const DStorageConfig &config) noexcept;
    ~Impl() noexcept;

    void report_error(DStorageErrorCode code, int64_t native_code, uint64_t tag,
                      luisa::string message) noexcept;
    void fail_request(DStorageErrorCode code, int64_t native_code, uint64_t tag,
                      const luisa::string &message) noexcept;

    [[nodiscard]] size_t acquire_slot() noexcept;
    void release_slot(size_t slot) noexcept;
    /// Wait for a free ring credit.  Returns false when no credit can arrive any
    /// more (teardown) or when a re-entrant submission on the coordinator thread
    /// cannot make progress (it would wait for itself).
    [[nodiscard]] bool wait_for_slot_credit() noexcept;
    [[nodiscard]] uint32_t free_credits() noexcept;
    [[nodiscard]] std::byte *slot_pointer(size_t slot) const noexcept;
    [[nodiscard]] size_t slot_base(size_t slot) const noexcept {
        return slot * geometry.chunk_size;
    }

    [[nodiscard]] bool acquire_recording(DxdlBatch &batch) noexcept;
    void finish_recording(DxdlBatch &batch, uint64_t copy_value) noexcept;
    void release_recording(DxdlBatch &batch) noexcept;
    /// Enqueue the pending GPU waits on the copy queue.  Returns true when at
    /// least one wait was applied, so the caller can order a host-only batch
    /// behind it with an (empty) copy submission.
    [[nodiscard]] bool apply_pending_waits() noexcept;

/// Unbounded, device-lost-aware wait for a fence value.  A timeout only
      /// re-checks the device state; it never declares success.  `poison_probe` (an
      /// event timeline) is polled every slice: a timeline that can never publish the
      /// value again aborts the wait instead of blocking the single coordinator
      /// thread forever.
      [[nodiscard]] bool wait_fence_unbounded(ID3D12Fence *fence, uint64_t value,
                                              LCEvent const *poison_probe = nullptr) noexcept;
    /// Submit and wait for one GPU copy of `bytes` from the bounce (or from the
    /// zero source) into a backend-owned readback resource.  Runs on the
    /// publication worker.
    [[nodiscard]] bool run_owned_copy(ID3D12Resource *dst, size_t dst_offset,
                                      size_t bytes, bool zero) noexcept;
    /// Mark every operation of `publication` failed and report the reason.  The
    /// publication then publishes nothing (no event, no signal fence) and its
    /// slots are never recycled.
    void fail_publication(DxdlPublication &publication, DStorageErrorCode code,
                          luisa::string_view reason) noexcept;
      /// The synchronous half of `fail_stage_operation`: flip the abort flag of the
      /// operation and its receipt/growth state, *without* invoking the user error
      /// handler.  An I/O worker calls this before it drops its in-flight count and
      /// lets the coordinator deliver the error record (see `queue_deferred_error`).
      void mark_stage_failure(DxdlPublication &publication,
                              DxdlStage const &stage) noexcept;
      /// Fail the operation one host stage belongs to (operation-wide: every other
      /// chunk/stage of the same request is skipped through its abort flag) and
      /// fail the publication, so no success event is ever published for it.
      void fail_stage_operation(DxdlPublication &publication, DxdlStage const &stage,
                                DStorageErrorCode code, uint32_t native_error,
                                luisa::string_view reason) noexcept;
      /// Fail only the *event value* of `publication` and report it.
      /// @details Used when the value cannot be published because the timeline was
      /// poisoned by an earlier, unrelated failed publication: the payload and the
      /// receipt of this record are not at fault and stay untouched.
      void fail_event_publication(DxdlPublication &publication,
                                  luisa::string_view reason) noexcept;
      /// One error record whose *user* delivery was deferred from an I/O worker to the
      /// Queue an error record for delivery on the coordinator.  An I/O worker must
      /// never invoke the user error handler itself: the handler may call
      /// `synchronize()`/`Complete()` of this stream, which publishes only after the
      /// worker's `jobs_left` decrement -- waiting its own decrement deadlocks the
      /// stream.
      void queue_deferred_error(DStorageErrorCode code, int64_t native_code,
                                uint64_t tag, luisa::string message) noexcept;
      /// Deliver every queued error record, outside any lock (coordinator thread).
      void drain_deferred_errors() noexcept;
    /// Enqueue a host-only publication (event signal / public fence signal) in
    /// stream record order: pending GPU waits recorded since the last submission
    /// are applied first, so the publication can never run before them.
    void enqueue_host_boundary(std::shared_ptr<DxdlPublication> publication) noexcept;
    /// Queue one record; returns the sequence it was assigned (0 when the stream
    /// is stopping and the record was dropped).  The encoder needs the value for
    /// the serial-schedule barrier, which is taken *after* the encoder lock was
    /// released.
    uint64_t enqueue_publication(
        std::shared_ptr<DxdlPublication> publication) noexcept;
    /// Block until `sequence` was published (serial diagnostic schedule only).
    /// Never waits when called from the coordinator thread: a re-entrant
    /// submission would wait for work only itself can publish.
    void wait_publication(uint64_t sequence) noexcept;
    /// Return the ring credits of `publication` exactly once.
    ///
    /// `recycle == false` (device removed) drops the slots instead of returning
    /// them: a DMA may still be writing them, so a credit must never reappear.
    /// Both the early retirement of the coordinator and `finalize()` call this;
    /// the per-record flag makes the second call a no-op.
    void retire_slots(DxdlPublication &publication, bool recycle) noexcept;
    /// Return the credits of every record whose slots can no longer be read
    /// (GPU ready, every stage dispatched, no file job in flight), independently
    /// of its position in the ordered publication queue.  Coordinator only.
    void retire_ready_slots() noexcept;
    /// Latch that no ring credit can arrive any more (teardown, device removal, a
    /// record whose credits were deliberately dropped) and wake every blocked
    /// credit waiter.  Takes `slot_mtx` itself, so the latch and the credit-wait
    /// predicate are one synchronized protocol: a waiter either observes the flag
    /// before it sleeps or is woken by the notify.
    void close_slot_credits() noexcept;
    /// Latch the device-removal state and close the ring credits: a submitter that
    /// waits for a credit of a removed device would otherwise never return.
    void mark_device_lost() noexcept;
    /// Drop the frame-history entries whose publication already happened and
    /// merge the oldest entries if the history somehow exceeded its bound.
    /// `pub_mtx` must be held.
    void prune_frame_history_locked() noexcept;
    /// Probe `GetDeviceRemovedReason()` (rate limited; see
    /// `dxdl_device_probe_ticks`) and remember the value for the message.
    [[nodiscard]] HRESULT probe_removal_reason() noexcept;
    /// Publication coordinator: dispatches stages, then finalizes the completed
    /// publications in sequence order.  It never performs a blocking file
    /// operation itself (those run on the I/O workers).
    void coordinator_loop() noexcept;
    /// One GPU-readiness poll of `publication` (never blocks; the device-lost
    /// probe runs every few ticks).
    [[nodiscard]] bool check_gpu_ready(DxdlPublication &publication) noexcept;
    /// Dispatch the stages of one GPU-ready publication, bounded by
    /// `io_dispatch_window` in-flight jobs.  Returns whether at least one stage
    /// was consumed (the coordinator uses it to decide if it made progress).
    [[nodiscard]] bool dispatch_stages(DxdlPublication &publication) noexcept;
    /// Queue one file stage as an ordered job of its file.
    void submit_file_stage(DxdlPublication &publication, DxdlStage stage,
                           DxFileJob::Kind kind) noexcept;
    /// Assemble the texture payload of `stage` (its band pieces) into `dst`, which
    /// holds exactly `payload_rows * payload_row_bytes` bytes.  Every byte the
    /// native copy did not cover (partial-block padding, the external row tail)
    /// is zeroed, so the destination never keeps stale bytes.
    void assemble_texture_payload(DxdlStage const &stage, std::byte *dst) noexcept;
    /// Execute a host-memory / GPU-fixup stage on the coordinator.
    void run_inline_stage(DxdlPublication &publication, DxdlStage &stage) noexcept;
    /// Completion of one asynchronous file stage (worker thread).
    static void stage_job_done(DxFileJob *job, DxFileJob::Status status,
                               size_t bytes, uint32_t error) noexcept;
    /// Retire the queue accounting of one record (idempotent).
    ///
    /// It runs *before* any public completion state of the record becomes
    /// observable (its append receipt, its event value, its stream fence, its
    /// callbacks), so `query_queue_status().pending_requests` can never still count
    /// a request whose receipt/event already reports completion.
    void retire_accounting(DxdlPublication &publication) noexcept;
    /// Publish the receipt/event/callback tail of one record (in stream order).
    void finalize(DxdlPublication &publication) noexcept;
    /// Publish the event value of `publication` on the event's host-only fence,
    /// after observing its GPU and host predecessors (runs on the coordinator).
    void publish_event_record(DxdlPublication &publication) noexcept;
    void complete(uint64_t frame) noexcept;

    [[nodiscard]] uint64_t execute(
        const luisa::vector<luisa::compute::DStorageCommand> &commands,
        luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept;
};


// ---------------------------------------------------------------------------
// Impl helpers
// ---------------------------------------------------------------------------

DxDownloadEngine::Impl::Impl(
    Device *dev, DStorageCommandQueue *q, DxDStorageState *e,
    const DStorageStreamOption &option, const DStorageConfig &config) noexcept
    : device{dev}, queue{q}, ext{e} {
    geometry = dx_download_resolve_geometry(option, config);
    page_aligned_io = option.page_aligned_io;
    if (auto *delay = std::getenv("LUISA_DX_DSTORAGE_HOST_DELAY_MS")) {
        auto value = std::strtoul(delay, nullptr, 10);
        if (value != 0ul && value <= 60000ul) {
            host_delay_ms = static_cast<uint32_t>(value);
            LUISA_WARNING("DirectX download: LUISA_DX_DSTORAGE_HOST_DELAY_MS delays "
                          "every host stage of this stream by {} ms (test only).",
                          host_delay_ms);
        }
    }
    configure_fault_hook();
    configure_diagnostics();
    if (serial_schedule && geometry.valid()) {
        // A frame-level barrier alone is not a serial baseline: the encoder may
        // already have recorded several D2H copies into that frame.  One ring
        // credit forces acquisition of chunk N+1 to flush and retire chunk N;
        // together with the post-submission publication barrier this makes the
        // measured order D2H(N) -> host consumer(N) -> D2H(N+1).
        geometry.ring_slots = 1u;
        geometry.queue_capacity = 1u;
        geometry.budget_bytes = geometry.chunk_size;
        LUISA_WARNING("DirectX download serial diagnostic: effective ring and "
                      "queue capacity are both 1, forcing final host retirement "
                      "between consecutive readback chunks.");
    }
    if (!geometry.valid()) { return; }
    // Every stage that writes a file runs on the shared completion-record
    // service, never on the coordinator: the service is created here so the
    // reported `effective_io_threads` is the real pool size.
    io_service = ext != nullptr ? ext->ensure_io_service() : nullptr;
    if (io_service == nullptr) {
        LUISA_WARNING("DirectX download: the file I/O completion service is not "
                      "available; the stream fails closed.");
        return;
    }
    geometry.io_threads = io_service->worker_count();
    // The dispatch window bounds how many ordered jobs of one publication are in
    // flight; the record limit bounds the whole stream, so a batch of thousands
    // of descriptors cannot allocate an unbounded completion-record table.
    io_dispatch_window = std::clamp<uint32_t>(geometry.ring_slots, 2u, 8u);
    auto window_publications = std::min<uint32_t>(geometry.queue_capacity, 8u);
    io_record_limit = std::max<uint32_t>(8u, io_dispatch_window * window_publications);
    if (serial_schedule) {
        // Serial diagnostic schedule: one file stage of one record at a time (the
        // coordinator already only looks at the head record), so the serial baseline
        // really has no host-stage concurrency of its own.
        io_dispatch_window = 1u;
    }
    // The configured `DirectXDeviceConfigExt::CreateQueue` hook owns queue
    // creation when it implements it (a vendor/interop configuration has to see
    // the COPY queue its fences are signalled/waited on); the native queue is
    // the fallback.
    if (device->device_settings != nullptr) {
        if (auto *configured = device->device_settings->CreateQueue(
                D3D12_COMMAND_LIST_TYPE_COPY)) {
            copy_queue.Attach(configured);
        }
    }
    if (copy_queue == nullptr) {
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
        queue_desc.Priority = dxdl_queue_priority(option.priority);
        queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
        if (FAILED(device->device->CreateCommandQueue(
                &queue_desc, IID_PPV_ARGS(copy_queue.GetAddressOf())))) {
            LUISA_WARNING("DirectX download: cannot create the D3D12 COPY queue.");
            return;
        }
    }
    if (FAILED(device->device->CreateFence(
            0u, D3D12_FENCE_FLAG_NONE,
            IID_PPV_ARGS(copy_fence.GetAddressOf())))) {
        LUISA_WARNING("DirectX download: cannot create the readback fence.");
        return;
    }
    if (FAILED(device->device->CreateFence(
            0u, D3D12_FENCE_FLAG_NONE,
            IID_PPV_ARGS(publication_fence.GetAddressOf())))) {
        LUISA_WARNING("DirectX download: cannot create the publication fence.");
        return;
    }
    readback_size = geometry.chunk_size * static_cast<size_t>(geometry.ring_slots);
    auto desc = CD3DX12_RESOURCE_DESC::Buffer(readback_size);
    auto prop = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
    if (FAILED(device->device->CreateCommittedResource(
            &prop, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
            IID_PPV_ARGS(readback.GetAddressOf())))) {
        LUISA_WARNING("DirectX download: cannot allocate the {} byte readback ring.",
                      readback_size);
        return;
    }
    if (FAILED(readback->Map(0u, nullptr, &readback_mapped)) ||
        readback_mapped == nullptr) {
        LUISA_WARNING("DirectX download: cannot map the readback ring.");
        return;
    }
    {
        auto upload_prop = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
        auto bounce_desc = CD3DX12_RESOURCE_DESC::Buffer(geometry.chunk_size);
        if (FAILED(device->device->CreateCommittedResource(
                &upload_prop, D3D12_HEAP_FLAG_NONE, &bounce_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                IID_PPV_ARGS(bounce.GetAddressOf()))) ||
            FAILED(bounce->Map(0u, nullptr, &bounce_mapped)) ||
            bounce_mapped == nullptr) {
            LUISA_WARNING("DirectX download: cannot allocate the CPU-writable "
                          "staging bounce for owned download destinations.");
            return;
        }
        if (FAILED(device->device->CreateCommittedResource(
                &upload_prop, D3D12_HEAP_FLAG_NONE, &bounce_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                IID_PPV_ARGS(zero_source.GetAddressOf()))) ||
            FAILED(zero_source->Map(0u, nullptr, &zero_source_mapped)) ||
            zero_source_mapped == nullptr) {
            LUISA_WARNING("DirectX download: cannot allocate the GPU zero source "
                          "for owned download destinations.");
            return;
        }
        std::memset(zero_source_mapped, 0, geometry.chunk_size);
        // Reported peaks: the ring is the readback memory the stream really owns,
        // while the CPU-writable bounce and the GPU zero source are *auxiliary*
        // host-visible staging that the reported effective staging size must not
        // hide (see `peak_pinned_bytes` below and in `info()`).
        dxdl_count_peak(counters.peak_readback_bytes, readback_size);
        aux_staging_bytes = static_cast<uint64_t>(geometry.chunk_size) * 2ull;
        dxdl_count_peak(counters.peak_pinned_bytes, aux_staging_bytes);
        // Three committed resources; flat afterwards (the budget gate checks that
        // this does not grow per request).
        dxdl_count_add(counters.allocation_operations, 3u);
        if (FAILED(device->device->CreateCommandAllocator(
                D3D12_COMMAND_LIST_TYPE_COPY,
                IID_PPV_ARGS(fixup_allocator.GetAddressOf()))) ||
            FAILED(device->device->CreateCommandList(
                0u, D3D12_COMMAND_LIST_TYPE_COPY, fixup_allocator.Get(),
                nullptr, IID_PPV_ARGS(fixup_list.GetAddressOf()))) ||
            FAILED(device->device->CreateFence(
                0u, D3D12_FENCE_FLAG_NONE,
                IID_PPV_ARGS(fixup_fence.GetAddressOf())))) {
            LUISA_WARNING("DirectX download: cannot create the fixup copy state.");
            return;
        }
        fixup_list->Close();
    }
    auto allocator_count = static_cast<size_t>(geometry.ring_slots) + 2u;
    allocators.resize(allocator_count);
    for (auto &entry : allocators) {
        if (FAILED(device->device->CreateCommandAllocator(
                D3D12_COMMAND_LIST_TYPE_COPY,
                IID_PPV_ARGS(entry.allocator.GetAddressOf())))) {
            LUISA_WARNING("DirectX download: cannot create a COPY command allocator.");
            return;
        }
        if (FAILED(device->device->CreateCommandList(
                0u, D3D12_COMMAND_LIST_TYPE_COPY,
                entry.allocator.Get(), nullptr,
                IID_PPV_ARGS(entry.list.GetAddressOf())))) {
            LUISA_WARNING("DirectX download: cannot create a COPY command list.");
            return;
        }
        entry.list->Close();
    }
    free_slots.reserve(geometry.ring_slots);
    for (uint32_t i = 0u; i < geometry.ring_slots; ++i) {
        free_slots.emplace_back(i);
    }
    coordinator = std::thread([this] { coordinator_loop(); });
    valid = true;
}

DxDownloadEngine::Impl::~Impl() noexcept {
    {
        std::lock_guard lck{pub_mtx};
        stopping = true;
    }
    pub_cv.notify_all();
    // A submission thread can be blocked on a ring credit (a record whose slots can
    // never be recycled after a device removal, or a full ring at teardown) or on the
    // serial-schedule publication barrier.  The credit wait is released through the
    // `slot_mtx`-guarded `credits_closed` latch, which is set *before* the notify and
    // under the same mutex its predicate reads: a waiter that has not entered the wait
    // yet observes the latch, so the wakeup cannot be lost.  Without this the join
    // below would wait for a coordinator that is waiting for the encoder.
    close_slot_credits();
    pub_done_cv.notify_all();
    // The coordinator drains every queued/pending record (including its awaited
    // completion records) before it exits, so no OVERLAPPED operation can still
    // reference this engine, a ring slot or a source after the join.
    if (coordinator.joinable()) { coordinator.join(); }
    // Deliver the error records a worker queued while the coordinator was already
    // winding down (the user otherwise never learns about the last failure).
    drain_deferred_errors();
    if (auto dropped = dropped_deferred_errors.load(std::memory_order_acquire); dropped != 0u) {
        LUISA_WARNING("DirectX download: {} error record(s) were dropped because the "
                      "deferred delivery queue was full.",
                      dropped);
    }
    if (copy_fence && copy_queue) {
        auto value = copy_submitted.load(std::memory_order_acquire);
        if (value != 0u) { device->wait_fence(copy_fence.Get(), value); }
    }
    if (fixup_fence && copy_queue) {
        auto value = fixup_submitted;
        if (value != 0u) { device->wait_fence(fixup_fence.Get(), value); }
    }
    if (readback && readback_mapped != nullptr) {
        readback->Unmap(0u, nullptr);
        readback_mapped = nullptr;
    }
    if (bounce && bounce_mapped != nullptr) {
        bounce->Unmap(0u, nullptr);
        bounce_mapped = nullptr;
    }
    if (zero_source && zero_source_mapped != nullptr) {
        zero_source->Unmap(0u, nullptr);
        zero_source_mapped = nullptr;
    }
}

void DxDownloadEngine::Impl::report_error(
    DStorageErrorCode code, int64_t native_code, uint64_t tag,
    luisa::string message) noexcept {
    std::shared_ptr<DStorageErrorCallback> handler;
    DStorageErrorRecord record{};
    record.code = code;
    record.failure_count = 1u;
    record.native_error_code = native_code;
    record.cancellation_tag = tag;
    record.message = std::move(message);
    {
        std::lock_guard lck{error_mtx};
        if (last_record.code == DStorageErrorCode::Ok) {
            last_record = record;
        } else {
            last_record.failure_count += 1u;
        }
        // Share the handler's lifetime across the unlocked invocation. Moving the
        // callback out and later restoring it races concurrent reporters and can
        // leave a moved-from function behind; a handler is allowed to poll, cancel,
        // synchronize, or replace itself re-entrantly.
        if (has_error_handler.load(std::memory_order_acquire)) {
            handler = error_callback;
        }
    }
    if (handler) {
        (*handler)(record);
    } else {
        LUISA_WARNING("DirectStorage download error ({}): {}",
                      static_cast<uint32_t>(record.code), record.message);
    }
}

void DxDownloadEngine::Impl::fail_request(
    DStorageErrorCode code, int64_t native_code, uint64_t tag,
    const luisa::string &message) noexcept {
    if (has_error_handler.load(std::memory_order_acquire)) {
        report_error(code, native_code, tag, message);
        return;
    }
    LUISA_ERROR_WITH_LOCATION("{}", message);
}

size_t DxDownloadEngine::Impl::acquire_slot() noexcept {
    std::lock_guard lck{slot_mtx};
    if (free_slots.empty()) { return dxdl_no_slot; }
    auto slot = free_slots.back();
    free_slots.pop_back();
    dxdl_count_add(counters.slot_acquires);
    return slot;
}

void DxDownloadEngine::Impl::release_slot(size_t slot) noexcept {
    if (slot == dxdl_no_slot) { return; }
    {
        std::lock_guard lck{slot_mtx};
        free_slots.emplace_back(slot);
    }
    // One ring slot became reusable (early retirement and ordered retirement both
    // land here; `retire_slots` guarantees it happens once per slot).
    dxdl_count_add(counters.slot_reuses);
    slot_cv.notify_all();
}

uint32_t DxDownloadEngine::Impl::free_credits() noexcept {
    std::lock_guard lck{slot_mtx};
    return static_cast<uint32_t>(free_slots.size());
}

void DxDownloadEngine::Impl::close_slot_credits() noexcept {
    {
        std::lock_guard lck{slot_mtx};
        credits_closed = true;
    }
    slot_cv.notify_all();
}

void DxDownloadEngine::Impl::mark_device_lost() noexcept {
    device_lost.store(true, std::memory_order_release);
    // No credit of a removed device can ever be handed back safely (a DMA may still
    // be writing the slots), so the credit pool is closed here: a submitter waiting
    // for one fails closed instead of blocking for the life of the stream.
    close_slot_credits();
}

bool DxDownloadEngine::Impl::wait_for_slot_credit() noexcept {
    std::unique_lock lck{slot_mtx};
    // Both the predicate and `credits_closed` are guarded by `slot_mtx` (the latch
    // is set under this mutex by teardown, device removal, or a dropped credit), so
    // a wakeup cannot be lost and no unsynchronized read of `stopping` is needed.
    auto ready = [this] { return !free_slots.empty() || credits_closed; };
    if (ready()) {
        // A credit arrived between the failed `acquire_slot()` and this lock: the
        // call never blocked, so it is not reported as a credit wait.
        return !credits_closed;
    }
    auto wait_begin = std::chrono::steady_clock::now();
    auto account = [this, wait_begin]() noexcept {
        // Counted only after a wait that really had to block.
        dxdl_count_add(counters.slot_waits);
        dxdl_count_add(counters.slot_wait_microseconds,
                       dxdl_elapsed_us(wait_begin, std::chrono::steady_clock::now()));
    };
    if (std::this_thread::get_id() == coordinator.get_id()) {
        // A re-entrant submission: the caller is a user callback running on this
        // very coordinator, so the credits are released by *this* thread.  Waiting
        // unboundedly for one that never arrives would dead-lock the whole stream,
        // so the wait is bounded and a pathological submit either succeeds (the
        // usual case: the finalized record already released its slots) or fails
        // closed.
        auto got = slot_cv.wait_for(
            lck, std::chrono::milliseconds{reentrant_slot_timeout_ms}, ready);
        account();
        return got && !credits_closed;
    }
    slot_cv.wait(lck, ready);
    account();
    return !credits_closed;
}

std::byte *DxDownloadEngine::Impl::slot_pointer(size_t slot) const noexcept {
    return static_cast<std::byte *>(readback_mapped) + slot_base(slot);
}

bool DxDownloadEngine::Impl::acquire_recording(DxdlBatch &batch) noexcept {
    if (copy_fence == nullptr) { return false; }
    auto completed = copy_fence->GetCompletedValue();
    if (completed == std::numeric_limits<uint64_t>::max()) {
        // Device removed: the sentinel would read as "every allocator retired",
        // recycling the command allocators of a submission whose DMA state is
        // unknown.  Fail closed instead.
        mark_device_lost();
        report_error(DStorageErrorCode::DeviceError,
                     static_cast<int64_t>(device->device->GetDeviceRemovedReason()),
                     0u,
                     "DirectX download: the device was removed; no command "
                     "allocator is recycled and the stream fails closed.");
        return false;
    }
    std::lock_guard lck{allocator_mtx};
    for (auto &entry : allocators) {
        if (entry.busy_value != 0u && entry.busy_value > completed) { continue; }
        if (FAILED(entry.allocator->Reset())) { return false; }
        if (FAILED(entry.list->Reset(entry.allocator.Get(), nullptr))) { return false; }
        batch.allocator = entry.allocator;
        batch.list = entry.list;
        return true;
    }
    return false;
}

void DxDownloadEngine::Impl::finish_recording(DxdlBatch &batch,
                                              uint64_t copy_value) noexcept {
    auto *allocator = batch.allocator.Get();
    std::lock_guard lck{allocator_mtx};
    for (auto &entry : allocators) {
        if (entry.allocator.Get() == allocator) {
            entry.busy_value = copy_value;
            return;
        }
    }
}

void DxDownloadEngine::Impl::release_recording(DxdlBatch &batch) noexcept {
    auto *allocator = batch.allocator.Get();
    {
        std::lock_guard lck{allocator_mtx};
        for (auto &entry : allocators) {
            if (entry.allocator.Get() == allocator) {
                entry.busy_value = 0u;
                break;
            }
        }
    }
    batch.allocator.Reset();
    batch.list.Reset();
}

bool DxDownloadEngine::Impl::apply_pending_waits() noexcept {
    // The stream encoder owns `encode_mtx` for the whole dispatch, so no lock is
    // taken here.
    if (pending_waits.empty()) { return false; }
    for (auto &&wait : pending_waits) {
        if (wait.first == nullptr) { continue; }
        if (device->device_settings &&
            device->device_settings->WaitFence(copy_queue.Get(), wait.first.Get(),
                                               wait.second)) {
            continue;
        }
        if (FAILED(copy_queue->Wait(wait.first.Get(), wait.second))) {
            report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                         "DirectX download: failed to enqueue a copy-queue wait.");
        }
    }
    pending_waits.clear();
    pending_wait_count.store(0u, std::memory_order_release);
    return true;
}

bool DxDownloadEngine::Impl::wait_fence_unbounded(ID3D12Fence *fence,
                                                 uint64_t value,
                                                 LCEvent const *poison_probe) noexcept {
    if (fence == nullptr) { return false; }
    // A timeline that is already poisoned will never publish `value`: waiting it
    // would block this (single) coordinator thread, and with it every later record,
    // callback and `synchronize()` of the stream.
    if (poison_probe != nullptr && poison_probe->poisoned()) { return false; }
    // The removal sentinel (`UINT64_MAX`) reads as "completed" but proves nothing:
    // treating it as readiness is exactly how a removed device used to publish
    // garbage as a success.
    if (dxdl_fence_removed(fence)) {
        mark_device_lost();
        report_error(DStorageErrorCode::DeviceError,
                     static_cast<int64_t>(device->device->GetDeviceRemovedReason()),
                     0u,
                     luisa::format("DirectX download: the device was removed while "
                                   "fence value {} was pending (removal sentinel).",
                                   value));
        return false;
    }
    if (fence->GetCompletedValue() >= value) { return true; }
    if (device->device_settings &&
        device->device_settings->SyncFence(fence, value)) {
        // A configuration that implements the synchronous wait itself owns the
        // device-lost policy; a false return above means "not implemented".
        // Re-check the sentinel: a configuration that returns true on a removed
        // device must not be read as "the data is ready" either.
        if (dxdl_fence_removed(fence)) {
            mark_device_lost();
            report_error(DStorageErrorCode::DeviceError,
                         static_cast<int64_t>(device->device->GetDeviceRemovedReason()),
                         0u,
                         "DirectX download: the device was removed while a "
                         "configured fence wait was pending.");
            return false;
        }
        return true;
    }
    // The wait is deliberately unbounded: the COPY queue is created with
    // DISABLE_GPU_TIMEOUT, so a slow copy is legal, and a timeout must never be
    // turned into "the data is ready" (that would read a slot a DMA may still
    // be writing).  A removed device is the only failure.
    auto evt = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (evt == nullptr) {
        report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                     "DirectX download: cannot create a fence wait event.");
        return false;
    }
    auto cleanup = [evt](bool ok) noexcept {
        ::CloseHandle(evt);
        return ok;
    };
    if (FAILED(fence->SetEventOnCompletion(value, evt))) {
        report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                     "DirectX download: cannot register the fence completion.");
        return cleanup(false);
    }
    for (;;) {
        auto wait = ::WaitForSingleObject(evt, 1000u);
        if (wait == WAIT_OBJECT_0) {
            // The event can also be signalled *because* the device was removed (the
            // runtime completes every pending wait with the sentinel value): the
            // timeout is never a readiness proof and the sentinel is never one
            // either.
            if (dxdl_fence_removed(fence)) {
                mark_device_lost();
                report_error(DStorageErrorCode::DeviceError,
                             static_cast<int64_t>(
                                 device->device->GetDeviceRemovedReason()),
                             0u,
                             luisa::format("DirectX download: the device was removed "
                                           "while waiting for fence value {} "
                                           "(completion sentinel).",
                                           value));
                return cleanup(false);
            }
            return cleanup(true);
        }
        if (wait != WAIT_TIMEOUT) {
            report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                         luisa::format("DirectX download: waiting for fence value {} "
                                       "failed ({}).",
                                       value, static_cast<uint32_t>(::GetLastError())));
            return cleanup(false);
        }
        // Polled every slice: a timeline that can no longer publish the value must
        // abort the wait instead of blocking the coordinator (and every later record
        // of the stream) forever.
        if (poison_probe != nullptr && poison_probe->poisoned()) {
            return cleanup(false);
        }
        auto reason = device->device->GetDeviceRemovedReason();
        if (reason != S_OK) {
            report_error(DStorageErrorCode::DeviceError,
                         static_cast<int64_t>(reason), 0u,
                         luisa::format("DirectX download: the device was removed "
                                       "while waiting for fence value {} "
                                       "(reason 0x{:08x}).",
                                       value, static_cast<uint32_t>(reason)));
            mark_device_lost();
            return cleanup(false);
        }
    }
}

bool DxDownloadEngine::Impl::run_owned_copy(ID3D12Resource *dst, size_t dst_offset,
                                            size_t bytes, bool zero) noexcept {
    if (bytes == 0u) { return true; }
    if (dst == nullptr || copy_queue == nullptr || fixup_fence == nullptr) {
        return false;
    }
    if (device_lost.load(std::memory_order_acquire) ||
        dxdl_fence_removed(copy_fence.Get())) {
        mark_device_lost();
        return false;
    }
    auto *source = zero ? zero_source.Get() : bounce.Get();
    if (source == nullptr || (!zero && bytes > geometry.chunk_size)) { return false; }
    std::lock_guard lck{fixup_mtx};
    if (FAILED(fixup_allocator->Reset()) ||
        FAILED(fixup_list->Reset(fixup_allocator.Get(), nullptr))) {
        report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                     "DirectX download: cannot reset the fixup command list.");
        return false;
    }
    size_t consumed = 0u;
    while (consumed < bytes) {
        auto part = std::min(bytes - consumed, geometry.chunk_size);
        fixup_list->CopyBufferRegion(dst, dst_offset + consumed, source, 0u, part);
        consumed += part;
    }
    if (FAILED(fixup_list->Close())) {
        report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                     "DirectX download: cannot close the fixup command list.");
        return false;
    }
    ID3D12CommandList *lists[] = {fixup_list.Get()};
    copy_queue->ExecuteCommandLists(1u, lists);
    dxdl_count_add(counters.copy_submissions);
    dxdl_count_add(counters.command_buffers);
    auto value = ++fixup_submitted;
    dxdl_count_add(counters.fences);
    if (FAILED(copy_queue->Signal(fixup_fence.Get(), value))) {
        report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                     "DirectX download: cannot signal the fixup fence.");
        return false;
    }
    return wait_fence_unbounded(fixup_fence.Get(), value);
}

void DxDownloadEngine::Impl::configure_fault_hook() noexcept {
    auto *env = std::getenv("LUISA_DX_DSTORAGE_FAULT_STAGE");
    if (env == nullptr || env[0] == '\0') { return; }
    auto kind = FaultKind::Any;
    auto *scan = env;
    if (auto *colon = std::strchr(env, ':')) {
        auto name_length = static_cast<size_t>(colon - env);
        auto matches = [&](char const *name) noexcept {
            return std::strlen(name) == name_length &&
                   std::strncmp(env, name, name_length) == 0;
        };
        if (matches("write")) {
            kind = FaultKind::Write;
        } else if (matches("zero")) {
            kind = FaultKind::Zero;
        } else if (matches("flush")) {
            kind = FaultKind::Flush;
        } else if (matches("prepare")) {
            kind = FaultKind::Prepare;
        } else if (matches("commit")) {
            kind = FaultKind::Commit;
        } else if (matches("short")) {
            kind = FaultKind::Short;
        } else if (matches("any")) {
            kind = FaultKind::Any;
        } else {
            LUISA_WARNING("DirectX download: unknown LUISA_DX_DSTORAGE_FAULT_STAGE "
                          "stage '{}'; injection stays disabled.",
                          luisa::string{env, name_length});
            return;
        }
        scan = colon + 1;
    }
    auto ordinal = std::strtoul(scan, nullptr, 10);
    if (ordinal == 0ul || ordinal > 0xfffffffful) {
        LUISA_WARNING("DirectX download: LUISA_DX_DSTORAGE_FAULT_STAGE needs a "
                      "1-based stage ordinal; injection stays disabled.");
        return;
    }
    fault_kind = kind;
    fault_ordinal = static_cast<uint32_t>(ordinal);
    LUISA_WARNING("DirectX download: LUISA_DX_DSTORAGE_FAULT_STAGE injects a failure "
                  "into host stage {} of kind {} (test only).",
                  fault_ordinal, static_cast<uint32_t>(fault_kind));
}

void DxDownloadEngine::Impl::apply_fault_hook(DxFileJob &job,
                                              DxFileJob::Kind kind) noexcept {
    if (fault_ordinal == 0u) { return; }
    auto counter = [this](FaultKind k) noexcept {
        return fault_counters[static_cast<size_t>(k)].fetch_add(
                   1u, std::memory_order_relaxed) +
               1u;
    };
    auto base = FaultKind::Any;
    switch (kind) {
        case DxFileJob::Kind::Write: base = FaultKind::Write; break;
        case DxFileJob::Kind::ZeroFill: base = FaultKind::Zero; break;
        case DxFileJob::Kind::Flush: base = FaultKind::Flush; break;
        case DxFileJob::Kind::PrepareCapacity: base = FaultKind::Prepare; break;
        case DxFileJob::Kind::CommitGrowth: base = FaultKind::Commit; break;
    }
    // The unqualified form counts every dispatched file stage; a qualified form
    // counts only its own kind, which is what makes "the 2nd write of this
    // append" or "the 1st gap fill" addressable.
    auto any_ordinal = counter(FaultKind::Any);
    auto kind_ordinal = counter(base);
    auto short_ordinal = base == FaultKind::Write ? counter(FaultKind::Short) : 0u;
    auto matches = [this](FaultKind k, uint32_t ordinal) noexcept {
        return fault_kind == k && fault_ordinal == ordinal;
    };
    if (matches(FaultKind::Any, any_ordinal) || matches(base, kind_ordinal)) {
        job.force_fail = true;
    }
    if (fault_kind == FaultKind::Short && base == FaultKind::Write &&
        short_ordinal != 0u && fault_ordinal == short_ordinal) {
        job.force_short = true;
    }
}

void DxDownloadEngine::Impl::configure_diagnostics() noexcept {
    // Diagnostic controls are sampled once, at stream creation: a schedule must
    // never change under a running measurement, and a per-request environment read
    // is exactly the kind of hidden cost these knobs exist to measure.
    if (auto *schedule = std::getenv("LUISA_DX_DSTORAGE_SCHEDULE")) {
        if (std::strcmp(schedule, "serial") == 0) {
            serial_schedule = true;
            LUISA_WARNING("DirectX download: LUISA_DX_DSTORAGE_SCHEDULE=serial waits "
                          "for the ordered publication of a submission before the "
                          "next one records GPU copies (diagnostic serial baseline, "
                          "never an Auto policy).");
        } else if (std::strcmp(schedule, "pipelined") == 0) {
            serial_schedule = false;
        } else {
            LUISA_WARNING("DirectX download: unknown LUISA_DX_DSTORAGE_SCHEDULE '{}' "
                          "(expected pipelined|serial); the stream stays pipelined.",
                          luisa::string{schedule});
        }
    }
    auto *delay = std::getenv("LUISA_DX_DSTORAGE_DELAY_US");
    if (delay == nullptr || delay[0] == '\0') { return; }
    auto *scan = delay;
    auto kind = FaultKind::Any;
    auto parse_kind = [](char const *name, size_t length) noexcept {
        auto matches = [&](char const *candidate) noexcept {
            return std::strlen(candidate) == length &&
                   std::strncmp(name, candidate, length) == 0;
        };
        if (matches("write")) { return FaultKind::Write; }
        if (matches("zero")) { return FaultKind::Zero; }
        if (matches("flush")) { return FaultKind::Flush; }
        if (matches("prepare")) { return FaultKind::Prepare; }
        if (matches("commit")) { return FaultKind::Commit; }
        if (matches("any")) { return FaultKind::Any; }
        return FaultKind::Count;
    };
    if (auto *colon = std::strchr(delay, ':')) {
        kind = parse_kind(delay, static_cast<size_t>(colon - delay));
        if (kind == FaultKind::Count) {
            LUISA_WARNING("DirectX download: unknown stage in "
                          "LUISA_DX_DSTORAGE_DELAY_US ('{}'); the delay stays "
                          "disabled.",
                          luisa::string{delay, static_cast<size_t>(colon - delay)});
            return;
        }
        scan = colon + 1;
    }
    if (auto *stage = std::getenv("LUISA_DX_DSTORAGE_DELAY_STAGE")) {
        if (stage[0] != '\0') {
            auto parsed = parse_kind(stage, std::strlen(stage));
            if (parsed == FaultKind::Count) {
                LUISA_WARNING("DirectX download: unknown LUISA_DX_DSTORAGE_DELAY_STAGE "
                              "'{}'; the delay stays disabled.",
                              luisa::string{stage});
                return;
            }
            kind = parsed;
        }
    }
    auto value = static_cast<uint64_t>(std::strtoul(scan, nullptr, 10));
    if (value == 0u) {
        // Zero means "no delay": a requested but empty delay is not an armed hook
        // and is therefore never counted as one.
        return;
    }
    constexpr uint64_t max_delay_us = 60u * 1000u * 1000u;
    if (value > max_delay_us) {
        LUISA_WARNING("DirectX download: LUISA_DX_DSTORAGE_DELAY_US is clamped from "
                      "{} to {} microseconds.",
                      value, max_delay_us);
        value = max_delay_us;
    }
    delay_us = static_cast<uint32_t>(value);
    delay_kind = kind;
    LUISA_WARNING("DirectX download: LUISA_DX_DSTORAGE_DELAY_US delays every file "
                  "stage of kind {} by {} microseconds on the I/O worker: before the "
                  "OS/metadata call of a metadata stage, and at the completion "
                  "dequeue of a write/zero-fill stage (test only; counted only after "
                  "the worker really slept).",
                  static_cast<uint32_t>(delay_kind), delay_us);
}

void DxDownloadEngine::Impl::apply_delay_hook(DxFileJob &job,
                                              DxFileJob::Kind kind) noexcept {
    if (delay_us == 0u) { return; }
    auto selected = [this, kind]() noexcept {
        switch (delay_kind) {
            case FaultKind::Any: return true;
            case FaultKind::Write: return kind == DxFileJob::Kind::Write;
            case FaultKind::Zero: return kind == DxFileJob::Kind::ZeroFill;
            case FaultKind::Flush: return kind == DxFileJob::Kind::Flush;
            case FaultKind::Prepare: return kind == DxFileJob::Kind::PrepareCapacity;
            case FaultKind::Commit: return kind == DxFileJob::Kind::CommitGrowth;
            default: return false;
        }
    };
    if (!selected()) { return; }
    // Arming only: the I/O worker executes (*and* counts) the delay at the stage's
    // real wait point, so arming must not touch the counters.
    job.delay_us = delay_us;
    job.delay_counter = &delay_counter;
}

HRESULT DxDownloadEngine::Impl::probe_removal_reason() noexcept {
    if (device == nullptr || device->device == nullptr) { return E_FAIL; }
    return device->device->GetDeviceRemovedReason();
}

void DxDownloadEngine::Impl::fail_publication(
    DxdlPublication &publication, DStorageErrorCode code,
    luisa::string_view reason) noexcept {
    publication.failed.store(true, std::memory_order_release);
    if (publication.event != nullptr) {
        // The value of this record will never be published: the timeline must not
        // make any later `sync`/wait/destruction wait it forever.
        publication.event->poison();
    }
    for (auto &op : publication.ops) {
        if (op == nullptr) { continue; }
        if (op->mark_failed()) {
            if (op->poisons_growth && op->file != nullptr) {
                op->file->report_growth_failure();
            } else if (op->receipt != nullptr) {
                (void)op->receipt->set_failed();
            }
        }
    }
    report_error(code, 0, 0, luisa::string{reason});
}

void DxDownloadEngine::Impl::fail_event_publication(
    DxdlPublication &publication, luisa::string_view reason) noexcept {
    // The event *value* of this record can never be published (the timeline is
    // poisoned).  The payload, the receipt and the growth state of the record are
    // not at fault, so they are left alone -- only the event side fails.
    publication.failed.store(true, std::memory_order_release);
    if (publication.event != nullptr) { publication.event->poison(); }
    report_error(DStorageErrorCode::DeviceError, 0, 0, luisa::string{reason});
}

void DxDownloadEngine::Impl::mark_stage_failure(
    DxdlPublication &publication, DxdlStage const &stage) noexcept {
    // Operation-wide and synchronous: the abort flag is what stops every later
    // chunk/stage of the same request, and the receipt/growth state has to be
    // failed before a consumer can poll it -- both are independent of *who*
    // delivers the user error record.
    publication.failed.store(true, std::memory_order_release);
    auto *op = stage.op.get();
    if (op != nullptr && op->mark_failed()) {
        // Poisoning is growing-only: a failed *fixed* write must leave future
        // growth of the handle usable.
        if (op->poisons_growth && op->file != nullptr) {
            op->file->report_growth_failure();
        } else if (op->receipt != nullptr) {
            (void)op->receipt->set_failed();
        }
    }
}

void DxDownloadEngine::Impl::fail_stage_operation(
    DxdlPublication &publication, DxdlStage const &stage, DStorageErrorCode code,
    uint32_t native_error, luisa::string_view reason) noexcept {
    mark_stage_failure(publication, stage);
    report_error(code, static_cast<int64_t>(native_error), stage.cancellation_tag,
                 luisa::string{reason});
}

void DxDownloadEngine::Impl::queue_deferred_error(DStorageErrorCode code,
                                                  int64_t native_code, uint64_t tag,
                                                  luisa::string message) noexcept {
    // Called from an I/O worker, before its `jobs_left` decrement: the user error
    // handler must not run here (it may synchronize this stream, which publishes only
    // after that decrement), so the record is queued for the coordinator instead.
    std::lock_guard lck{deferred_mtx};
    if (deferred_errors.size() < 256u) {
        deferred_errors.emplace_back(DxdlDeferredError{code, native_code, tag,
                                                       std::move(message)});
        deferred_error_count.fetch_add(1u, std::memory_order_acq_rel);
        return;
    }
    // Bounded: a pathological failure storm must not grow this queue without limit.
    // Dropping is still preferred over invoking the handler on the worker thread.
    dropped_deferred_errors.fetch_add(1u, std::memory_order_acq_rel);
}

void DxDownloadEngine::Impl::drain_deferred_errors() noexcept {
    if (deferred_error_count.load(std::memory_order_acquire) == 0u) { return; }
    for (;;) {
        DxdlDeferredError error;
        {
            std::lock_guard lck{deferred_mtx};
            if (deferred_errors.empty()) { return; }
            error = std::move(deferred_errors.front());
            deferred_errors.pop_front();
            deferred_error_count.fetch_sub(1u, std::memory_order_acq_rel);
        }
        // No lock is held: the handler may poll this stream, install another handler
        // or synchronize it (a coordinator-thread synchronize is a documented no-op).
        report_error(error.code, error.native_code, error.tag, std::move(error.message));
    }
}

void DxDownloadEngine::Impl::enqueue_host_boundary(
    std::shared_ptr<DxdlPublication> publication) noexcept {
    // The encoder lock is only needed when a GPU wait recorded since the last
    // submission has to be applied in front of this publication.  A re-entrant
    // publication (a user callback running on the coordinator) must not queue
    // behind an encoder thread that is itself waiting for a ring credit this
    // coordinator has to release, so the common "no pending wait" case takes no
    // lock at all.
    if (pending_wait_count.load(std::memory_order_acquire) != 0u) {
        std::lock_guard lck{encode_mtx};
        if (!pending_waits.empty()) {
            apply_pending_waits();
            auto value = copy_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            dxdl_count_add(counters.fences);
            if (FAILED(copy_queue->Signal(copy_fence.Get(), value))) {
                report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                             "DirectX download: cannot signal the wait boundary fence.");
            } else {
                publication->has_copy = true;
                publication->copy_value = value;
            }
        }
    }
    auto sequence = enqueue_publication(std::move(publication));
    // Serial diagnostic schedule: an ordered host boundary (a fence signal or an
    // event value) also retires before the next submission records GPU work.  The
    // wait holds neither the publication nor the encoder lock.
    if (serial_schedule) { wait_publication(sequence); }
}

uint64_t DxDownloadEngine::Impl::enqueue_publication(
    std::shared_ptr<DxdlPublication> publication) noexcept {
    bool abandoned = false;
    uint64_t sequence = 0u;
    {
        std::unique_lock lck{pub_mtx};
        // A callback that runs on the coordinator may publish again
        // (`signal`/`AddEvent` from a completion callback).  Blocking there would
        // dead-lock on the only consumer, so a re-entrant publication is queued
        // beyond the soft capacity instead of waiting.
        if (std::this_thread::get_id() != coordinator.get_id()) {
            pub_done_cv.wait(lck, [this] {
                return stopping || publications.size() < geometry.queue_capacity;
            });
        }
        if (stopping) {
            abandoned = true;
        } else {
            publication->sequence = ++enqueued_sequence;
            sequence = publication->sequence;
            if (publication->frame != 0u) {
                frame_history.emplace_back(publication->frame, publication->sequence);
                prune_frame_history_locked();
            }
            publications.emplace_back(std::move(publication));
            // Only `publications` is readable here: `pending` belongs to the
            // coordinator thread (see the admission step of the loop, which raises
            // the peak with the total admitted backlog).
            dxdl_count_peak(counters.peak_operation_depth,
                            static_cast<uint64_t>(publications.size()));
        }
    }
    if (abandoned) {
        // The coordinator already exited: nothing will ever run this record.
        // Release what it owns instead of dropping it silently, including the
        // queue accounting it reserved (a request that never retires would leave
        // `query_queue_status()` lying for the rest of the stream's life).
        if (publication != nullptr) {
            if (publication->event != nullptr) {
                publication->event->poison();
                publication->event->release();
                publication->event = nullptr;
            }
            // The record never reached the GPU: its credits are clean.
            retire_slots(*publication, true);
            dxdl_count_add(counters.host_retired_requests,
                           publication->retire_requests);
            dxdl_count_add(counters.host_retired_bytes, publication->retire_bytes);
            publication->stages.clear();
            publication->async_jobs.clear();
            publication->ops.clear();
            publication->resources.reset();
            if (publication->retire_requests != 0u) {
                pending_requests.fetch_sub(publication->retire_requests,
                                           std::memory_order_relaxed);
            }
            if (publication->retire_bytes != 0u) {
                pending_bytes.fetch_sub(publication->retire_bytes,
                                        std::memory_order_relaxed);
            }
            auto callbacks = std::move(publication->callbacks);
            for (auto &callback : callbacks) {
                if (callback) {
                    dxdl_count_add(counters.callbacks);
                    callback();
                }
            }
        }
        pub_done_cv.notify_all();
        return 0u;
    }
    pub_cv.notify_one();
    return sequence;
}

void DxDownloadEngine::Impl::wait_publication(uint64_t sequence) noexcept {
    if (sequence == 0u) { return; }
    if (coordinator.joinable() &&
        std::this_thread::get_id() == coordinator.get_id()) {
        // A re-entrant publication waits for work only this thread can publish.
        return;
    }
    std::unique_lock lck{pub_mtx};
    dxdl_count_add(counters.block_operations);
    pub_done_cv.wait(lck, [this, sequence] {
        return stopping || published_sequence >= sequence;
    });
}

void DxDownloadEngine::Impl::retire_slots(DxdlPublication &publication,
                                          bool recycle) noexcept {
    // Exactly-once: the early coordinator path and `finalize()` both call this,
    // and a credit must never be returned twice (two `free_slots` entries would
    // hand one ring slot to two concurrent records).
    if (publication.slot_credits_retired.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    if (recycle) {
        for (auto slot : publication.slots) { release_slot(slot); }
    } else {
        // The credits of this record are dropped, so no submitter can receive one on
        // its behalf: close the pool so a blocked credit wait fails instead of
        // waiting for a credit that can never arrive (every dropped-credit path is a
        // removed device, i.e. the whole stream fails closed).
        close_slot_credits();
    }
    // Also clears the list when the credits were deliberately dropped: the record
    // is failed closed and a slot a DMA may still touch never becomes a credit.
    publication.slots.clear();
}

void DxDownloadEngine::Impl::retire_ready_slots() noexcept {
    // `pending` is only mutated by the coordinator, but the container is read
    // under its lock so the invariant stays obvious; the publications' own stage
    // state is coordinator-owned, so the credits are returned outside the lock.
    luisa::vector<DxdlPublication *> ready;
    {
        std::lock_guard lck{pub_mtx};
        for (auto &&record : pending) {
            if (record->finalized || record->slots.empty()) { continue; }
            if (!record->gpu_ready) { continue; }
            // No stage can be dispatched any more: either all of them were, or the
            // record already failed (a failed record dispatches nothing further).
            if (!record->failed.load(std::memory_order_acquire) &&
                record->next_stage < record->stages.size()) {
                continue;
            }
            // No file job is in flight, so no worker still reads a ring slot.  The
            // inline host stages already ran on this thread, before `jobs_left`
            // was ever incremented for them.
            if (record->jobs_left.load(std::memory_order_acquire) != 0u) { continue; }
            ready.emplace_back(record.get());
        }
    }
    if (ready.empty()) { return; }
    auto recycle = !device_lost.load(std::memory_order_acquire);
    for (auto *record : ready) { retire_slots(*record, recycle); }
}

void DxDownloadEngine::Impl::prune_frame_history_locked() noexcept {
    // A frame entry whose publication already happened can never produce a target
    // `complete()` still has to wait for: the wait is monotone in
    // `published_sequence`, so dropping it keeps older-frame completion exact.
    // Entries are ordered by *sequence*, never by frame: two threads take their
    // frame before `encode_mtx` and their sequence inside it, so `first` is not
    // necessarily ascending.  Only `second` may therefore drive the pruning.
    while (!frame_history.empty() &&
           frame_history.front().second <= published_sequence) {
        frame_history.pop_front();
    }
    // Defensive bound: the admitted backlog already caps this history (an entry
    // exists only while its record is queued or pending), and the merged floor entry
    // keeps a pathological stream from growing it without limit.  The merge keeps the
    // *minimum* frame as its key and the *maximum* sequence as its bound: `complete()`
    // accepts every entry with `entry.first <= frame`, so a floor keyed by the lowest
    // merged frame still matches all the older frames of the block and makes them wait
    // for the whole collapsed range (conservative), while a key of the largest frame
    // would silently skip them and let an older frame report completion early.
    constexpr size_t max_frame_history = 4096u;
    if (frame_history.size() <= max_frame_history) { return; }
    auto merge = frame_history.size() - max_frame_history;
    auto frame = frame_history.front().first;
    auto sequence = frame_history.front().second;
    for (size_t i = 0u; i < merge; ++i) {
        frame = std::min(frame, frame_history.front().first);
        sequence = std::max(sequence, frame_history.front().second);
        frame_history.pop_front();
    }
    frame_history.emplace_front(frame, sequence);
}

bool DxDownloadEngine::Impl::check_gpu_ready(DxdlPublication &publication) noexcept {
    if (!publication.has_copy || copy_fence == nullptr) { return true; }
    if (device_lost.load(std::memory_order_acquire)) {
        fail_publication(publication, DStorageErrorCode::DeviceError,
                         "DirectX download: the stream already failed closed after "
                         "a device removal; this request is failed instead of being "
                         "published from a slot a DMA may still write.");
        return true;
    }
    dxdl_count_add(counters.poll_operations);
    auto completed = copy_fence->GetCompletedValue();
    if (completed != std::numeric_limits<uint64_t>::max() &&
        completed >= publication.copy_value) {
        return true;
    }
    // A removed device is the only failure of the readback proof: the copy queue
    // runs with DISABLE_GPU_TIMEOUT, so a slow DMA is legal and must never be
    // turned into "the slot is ready" (that would read a slot a DMA may still be
    // writing).  `GetCompletedValue() == UINT64_MAX` *is* the removal sentinel and
    // is therefore always a failure, never a readiness signal -- and it is checked
    // on *every* poll, so the removal itself is never delayed by the rate limit
    // below.
    auto reason = S_OK;
    if (completed == std::numeric_limits<uint64_t>::max()) {
        // The sentinel is authoritative: probe the reason once for the message.
        reason = probe_removal_reason();
    } else if ((++gpu_poll_ticks % dxdl_device_probe_ticks) == 0u) {
        // `GetDeviceRemovedReason()` is a kernel-mode query.  Probing it once per
        // pending record per coordinator tick (the old behaviour) put one
        // device-level call into every millisecond of every record's wait; the
        // sentinel above already reports the removal, so the reason is sampled on a
        // fixed cadence instead.
        reason = probe_removal_reason();
    }
    if (completed == std::numeric_limits<uint64_t>::max() || reason != S_OK) {
        mark_device_lost();
        fail_publication(
            publication, DStorageErrorCode::DeviceError,
            luisa::format("DirectX download: the device was removed while the "
                          "readback copy of a publication was pending (reason "
                          "0x{:08x}, fence value {}); the request is failed instead "
                          "of being published from a slot a DMA may still write.",
                          static_cast<uint32_t>(reason), publication.copy_value));
        return true;
    }
    return false;
}

void DxDownloadEngine::Impl::assemble_texture_payload(DxdlStage const &stage,
                                                       std::byte *dst) noexcept {
    auto const &layout = stage.layout;
    auto row_bytes = stage.payload_row_bytes;
    // Reported as a re-pitch/repack: this is the host-side formation of the external
    // row layout (including the padding and the row tail it zeroes), counted by the
    // bytes it produces rather than by the bytes the GPU copied.
    dxdl_count_add(counters.repitch_bytes,
                   static_cast<uint64_t>(stage.payload_rows) * row_bytes);
    auto full_row = row_bytes == layout.ext_row && stage.payload_column == 0u;
    for (uint32_t r = 0u; r < stage.payload_rows; ++r) {
        auto *row = dst + static_cast<size_t>(r) * row_bytes;
        auto covered = size_t{0u};
        for (auto const &piece : stage.pieces) {
            if (piece.slot == dxdl_no_slot || piece.column < stage.payload_column) {
                continue;
            }
            auto column = piece.column - stage.payload_column;
            if (column >= row_bytes) { continue; }
            if (column > covered) {
                // Padding before this piece (a zero gap the request still owns).
                std::memset(row + covered, 0, column - covered);
            }
            auto copy = std::min(piece.copy_bytes, row_bytes - column);
            auto const *src = slot_pointer(piece.slot) + piece.slot_offset +
                              static_cast<size_t>(r) * piece.src_row_pitch;
            std::memcpy(row + column, src, copy);
            auto end = std::min(column + std::max(piece.external_bytes, copy),
                                row_bytes);
            if (end > column + copy) {
                // The final block of a block-compressed edge region is padded: the
                // native copy only covered whole blocks, so the remainder of the
                // external row is zero.
                std::memset(row + column + copy, 0, end - (column + copy));
            }
            covered = std::max(covered, end);
        }
        if (covered < row_bytes) {
            // The external row tail (`ext_row - tight_row`) and anything the band
            // pieces did not cover are zero.
            std::memset(row + covered, 0, row_bytes - covered);
        }
        if (full_row && layout.ext_row > layout.tight_row) {
            std::memset(row + layout.tight_row, 0, layout.ext_row - layout.tight_row);
        }
    }
}

void DxDownloadEngine::Impl::run_inline_stage(DxdlPublication &publication,
                                              DxdlStage &stage) noexcept {
    // `LUISA_DX_DSTORAGE_HOST_DELAY_MS` deliberately does not sleep here: the
    // coordinator must never be blocked by a (test-injected) slow host stage.  An
    // inline stage is a plain memcpy / GPU fixup; the file stages carry the delay
    // into the I/O worker.
    //
    // The payload copies below stay on the coordinator on purpose.  A worker cannot
    // run them safely today: a `CopyToRaw`/`SparseTile` destination is a raw caller
    // pointer with no lifetime token of its own, and an owned destination shares the
    // single persistent bounce resource plus `run_owned_copy`'s GPU submit-and-wait.
    // Moving the copy to the I/O pool would therefore need a per-job bounce buffer
    // *and* a slot lifetime that survives a worker (which `jobs_left` alone does not
    // express for an inline stage).  Until that exists, the bounded work is kept
    // here and the cost is reported as `host_memcpy_bytes`/`repitch_bytes`/
    // `zero_fill_bytes` instead of being hidden.
    auto fail = [&](DStorageErrorCode code, uint32_t native) noexcept {
        fail_stage_operation(
            publication, stage, code, native,
            luisa::format("DirectStorage download host stage {} failed at file offset "
                          "{} ({} byte(s), short {} byte(s), native code {}).",
                          static_cast<uint32_t>(stage.kind), stage.file_offset,
                          stage.bytes,
                          stage.file != nullptr
                              ? stage.file->short_write_bytes.load(
                                    std::memory_order_acquire)
                              : size_t{0u},
                          native));
    };
    auto *src = readback_mapped != nullptr && stage.slot != dxdl_no_slot
                    ? slot_pointer(stage.slot) + stage.slot_offset
                    : nullptr;
    switch (stage.kind) {
        case DxdlStage::Kind::CopyToRaw: {
            if (stage.owned) {
                // A D3D12_HEAP_TYPE_READBACK mapping is CPU-read-only.  The
                // per-band placement and the padding are assembled in the
                // CPU-writable bounce and the GPU copies it into the owned
                // resource, so the owned range is produced by the GPU only.
                auto *bounce_bytes = static_cast<std::byte *>(bounce_mapped);
                if (bounce_bytes == nullptr || stage.bytes > geometry.chunk_size) {
                    fail(DStorageErrorCode::IoError, 0u);
                    break;
                }
                if (!stage.pieces.empty()) {
                    assemble_texture_payload(stage, bounce_bytes);
                } else if (src != nullptr) {
                    std::memcpy(bounce_bytes, src, stage.bytes);
                    dxdl_count_add(counters.host_memcpy_bytes, stage.bytes);
                } else {
                    fail(DStorageErrorCode::IoError, 0u);
                    break;
                }
                if (!run_owned_copy(stage.owned_resource, stage.owned_offset,
                                    stage.bytes, false)) {
                    fail_publication(publication, DStorageErrorCode::DeviceError,
                                     "DirectX download: the GPU copy into a "
                                     "backend-owned readback destination failed.");
                }
                break;
            }
            if (stage.raw == nullptr) {
                fail(DStorageErrorCode::IoError, 0u);
                break;
            }
            if (!stage.pieces.empty()) {
                assemble_texture_payload(stage, static_cast<std::byte *>(stage.raw));
            } else if (src != nullptr) {
                std::memcpy(stage.raw, src, stage.bytes);
                dxdl_count_add(counters.host_memcpy_bytes, stage.bytes);
            } else {
                fail(DStorageErrorCode::IoError, 0u);
                break;
            }
            break;
        }
        case DxdlStage::Kind::SparseTile: {
            if (src == nullptr) {
                fail(DStorageErrorCode::IoError, 0u);
                break;
            }
            luisa::vector<std::byte> tile(dstorage_sparse_tile_size, std::byte{0});
            dxdl_count_add(counters.host_memcpy_bytes,
                           static_cast<uint64_t>(stage.clip.depth) *
                               stage.clip.rows * stage.clip.row_bytes);
            for (uint32_t z = 0u; z < stage.clip.depth; ++z) {
                for (uint32_t r = 0u; r < stage.clip.rows; ++r) {
                    auto offset = (static_cast<size_t>(z) * stage.tile_rows + r) *
                                  stage.tile_row_pitch;
                    std::memcpy(tile.data() + offset, src + offset,
                                stage.clip.row_bytes);
                }
            }
            if (stage.owned) {
                // The 64 KiB tile template (clipped rows plus the zeroed padding
                // the native copy does not establish) is assembled in the
                // CPU-writable bounce; a READBACK mapping is never written from
                // the CPU.
                auto *bounce_bytes = static_cast<std::byte *>(bounce_mapped);
                if (bounce_bytes == nullptr ||
                    tile.size() != dstorage_sparse_tile_size) {
                    fail(DStorageErrorCode::IoError, 0u);
                    break;
                }
                std::memcpy(bounce_bytes, tile.data(), tile.size());
                dxdl_count_add(counters.host_memcpy_bytes, tile.size());
                if (!run_owned_copy(stage.owned_resource, stage.owned_offset,
                                    tile.size(), false)) {
                    fail_publication(publication, DStorageErrorCode::DeviceError,
                                     "DirectX download: the sparse tile GPU copy into "
                                     "a backend-owned readback destination failed.");
                }
                break;
            }
            if (stage.raw != nullptr) {
                std::memcpy(stage.raw, tile.data(), tile.size());
                dxdl_count_add(counters.host_memcpy_bytes, tile.size());
            } else {
                fail(DStorageErrorCode::IoError, 0u);
            }
            break;
        }
        case DxdlStage::Kind::ZeroDestination: {
            if (stage.owned) {
                if (!run_owned_copy(stage.owned_resource, stage.owned_offset,
                                    stage.bytes, true)) {
                    fail_publication(publication, DStorageErrorCode::DeviceError,
                                     "DirectX download: the GPU zero-fill of a "
                                     "backend-owned readback tail failed.");
                }
                break;
            }
            if (stage.raw == nullptr) {
                fail(DStorageErrorCode::IoError, 0u);
                break;
            }
            std::memset(stage.raw, 0, stage.bytes);
            dxdl_count_add(counters.zero_fill_bytes, stage.bytes);
            break;
        }
        default:
            fail(DStorageErrorCode::Unsupported, 0u);
            break;
    }
}

void DxDownloadEngine::Impl::submit_file_stage(DxdlPublication &publication,
                                               DxdlStage stage,
                                               DxFileJob::Kind kind) noexcept {
    auto *file = stage.file;
    if (file == nullptr) {
        // `dispatch_stages` already accounted the assembled payload of this stage as
        // live; the stage is destroyed with this early return, so the bytes have to
        // be given back or the reported auxiliary-staging peak keeps a phantom
        // payload for the rest of the stream's life.
        release_scratch(stage.scratch.size());
        fail_stage_operation(publication, stage, DStorageErrorCode::IoError, 0u,
                             "DirectStorage download file stage carries no handle.");
        return;
    }
    auto async = luisa::make_unique<DxdlAsyncJob>();
    async->impl = this;
    async->publication = &publication;
    async->stage = std::move(stage);
    auto &payload = async->stage;
    auto &job = async->job;
    job.kind = kind;
    job.done = &DxDownloadEngine::Impl::stage_job_done;
    job.owner = async.get();
    job.file = file;
    job.abort = payload.op != nullptr ? &payload.op->failed : nullptr;
    job.delay_ms = host_delay_ms;
    job.offset = payload.file_offset;
    job.bytes = payload.bytes;
    job.frontier = payload.frontier;
    job.growth_sequence = payload.growth_sequence;
    if (kind == DxFileJob::Kind::Write) {
        if (!payload.scratch.empty()) {
            // The payload was assembled on the coordinator (re-pitched rows or a
            // sparse tile template); the job writes it instead of the ring slot.
            job.src = payload.scratch.data();
            job.bytes = payload.scratch.size();
        } else {
            if (readback_mapped == nullptr || payload.slot == dxdl_no_slot) {
                release_scratch(payload.scratch.size());
                fail_stage_operation(publication, payload,
                                     DStorageErrorCode::IoError, 0u,
                                     "DirectStorage download file stage has no "
                                     "readback slot.");
                return;
            }
            job.src = slot_pointer(payload.slot) + payload.slot_offset;
        }
    }
    apply_fault_hook(job, kind);
    apply_delay_hook(job, kind);
    // Counted before the file can complete it synchronously; the completion
    // handler decrements both counters.
    publication.jobs_left.fetch_add(1u, std::memory_order_acq_rel);
    dxdl_count_peak(counters.peak_worker_queue_depth,
                    static_cast<uint64_t>(
                        outstanding_jobs.fetch_add(1u, std::memory_order_acq_rel) + 1u));
    dxdl_count_add(counters.io_submissions);
    if (kind == DxFileJob::Kind::Write) { dxdl_count_add(counters.io_writes); }
    auto *raw = &async->job;
    publication.async_jobs.emplace_back(std::move(async));
    if (!file->submit_job(raw)) {
        publication.jobs_left.fetch_sub(1u, std::memory_order_acq_rel);
        outstanding_jobs.fetch_sub(1u, std::memory_order_acq_rel);
        fail_stage_operation(publication, payload, DStorageErrorCode::IoError,
                             static_cast<uint32_t>(::GetLastError()),
                             "DirectStorage download cannot queue an asynchronous "
                             "write on this file handle.");
    }
}

bool DxDownloadEngine::Impl::dispatch_stages(DxdlPublication &publication) noexcept {
    // Only the coordinator dispatches, so `next_stage` needs no lock.  At most
    // `io_dispatch_window` jobs of one publication are in flight, which bounds
    // the completion-record table of a request with thousands of descriptors.
    if (device_lost.load(std::memory_order_acquire) &&
        !publication.failed.load(std::memory_order_acquire)) {
        // A removed device invalidates the readback proof of every pending record:
        // no host stage may run on a slot a DMA may still write.
        fail_publication(publication, DStorageErrorCode::DeviceError,
                         "DirectX download: the device was removed; no host stage of "
                         "this request is executed.");
        return false;
    }
    auto progressed = false;
    while (!publication.failed.load(std::memory_order_acquire) &&
           publication.next_stage < publication.stages.size() &&
           publication.jobs_left.load(std::memory_order_acquire) < io_dispatch_window) {
        progressed = true;
        auto index = publication.next_stage++;
        auto &stage = publication.stages[index];
        if (stage.op != nullptr && stage.op->failed.load(std::memory_order_acquire)) {
            // An earlier chunk/stage of this operation failed: its later stages
            // must not publish bytes of a failed request.
            continue;
        }
        switch (stage.kind) {
            case DxdlStage::Kind::FileWrite: {
                if (!stage.pieces.empty()) {
                    // The banded/re-pitched payload is assembled here, on the
                    // coordinator, so the asynchronous write has a payload whose
                    // lifetime is the job (never a ring slot that a later
                    // publication may recycle).
                    if (readback_mapped == nullptr) {
                        fail_stage_operation(publication, stage,
                                             DStorageErrorCode::IoError, 0u,
                                             "DirectStorage download texture stage "
                                             "has no readback ring.");
                        break;
                    }
                    auto payload = static_cast<size_t>(stage.payload_rows) *
                                   stage.payload_row_bytes;
                    if (payload == 0u) {
                        fail_stage_operation(publication, stage,
                                             DStorageErrorCode::IoError, 0u,
                                             "DirectStorage download texture stage "
                                             "has an empty payload.");
                        break;
                    }
                    stage.scratch.resize(payload);
                    stage.bytes = payload;
                    assemble_texture_payload(stage, stage.scratch.data());
                    // The assembled payload is auxiliary host staging: its live bytes
                    // are tracked so the reported peak covers it instead of pretending
                    // the ring is the only staging of this stream.
                    dxdl_count_add(counters.texture_staging_allocations);
                    track_scratch(payload);
                }
                submit_file_stage(publication, std::move(stage),
                                  DxFileJob::Kind::Write);
                break;
            }
            case DxdlStage::Kind::SparseTile: {
                if (stage.file == nullptr) {
                    run_inline_stage(publication, stage);
                    break;
                }
                auto *src = readback_mapped != nullptr
                                ? slot_pointer(stage.slot) + stage.slot_offset
                                : nullptr;
                if (src == nullptr) {
                    fail_stage_operation(publication, stage,
                                         DStorageErrorCode::IoError, 0u,
                                         "DirectStorage download sparse tile stage has "
                                         "no readback slot.");
                    break;
                }
                stage.scratch.assign(dstorage_sparse_tile_size, std::byte{0});
                dxdl_count_add(counters.host_memcpy_bytes,
                               static_cast<uint64_t>(stage.clip.depth) *
                                   stage.clip.rows * stage.clip.row_bytes);
                for (uint32_t z = 0u; z < stage.clip.depth; ++z) {
                    for (uint32_t r = 0u; r < stage.clip.rows; ++r) {
                        auto offset =
                            (static_cast<size_t>(z) * stage.tile_rows + r) *
                            stage.tile_row_pitch;
                        std::memcpy(stage.scratch.data() + offset, src + offset,
                                    stage.clip.row_bytes);
                    }
                }
                // One 64 KiB tile template (clipped rows plus the zero padding the
                // native copy does not establish) is written to the file: the sparse
                // tile copy this stream really performs.  The GPU `CopyTiles` that
                // produced it is a D2H copy and is counted at its recording site.
                dxdl_count_add(counters.sparse_tile_copies);
                dxdl_count_add(counters.texture_staging_allocations);
                track_scratch(stage.scratch.size());
                submit_file_stage(publication, std::move(stage),
                                  DxFileJob::Kind::Write);
                break;
            }
            case DxdlStage::Kind::CopyToRaw:
                run_inline_stage(publication, stage);
                break;
            case DxdlStage::Kind::ZeroDestination: {
                if (stage.file != nullptr) {
                    dxdl_count_add(counters.zero_fill_bytes, stage.bytes);
                    submit_file_stage(publication, std::move(stage),
                                      DxFileJob::Kind::ZeroFill);
                } else {
                    run_inline_stage(publication, stage);
                }
                break;
            }
            case DxdlStage::Kind::PrepareCapacity:
                dxdl_count_add(counters.metadata_operations);
                dxdl_count_add(counters.preallocation_operations);
                submit_file_stage(publication, std::move(stage),
                                  DxFileJob::Kind::PrepareCapacity);
                break;
            case DxdlStage::Kind::ZeroFill:
                dxdl_count_add(counters.zero_fill_bytes, stage.bytes);
                submit_file_stage(publication, std::move(stage),
                                  DxFileJob::Kind::ZeroFill);
                break;
            case DxdlStage::Kind::CommitGrowth:
                dxdl_count_add(counters.metadata_operations);
                submit_file_stage(publication, std::move(stage),
                                  DxFileJob::Kind::CommitGrowth);
                break;
            case DxdlStage::Kind::Flush:
                dxdl_count_add(counters.flush_operations);
                submit_file_stage(publication, std::move(stage),
                                  DxFileJob::Kind::Flush);
                break;
        }
    }
    return progressed;
}

void DxDownloadEngine::Impl::stage_job_done(DxFileJob *job,
                                            DxFileJob::Status status,
                                            size_t bytes, uint32_t error) noexcept {
    auto *async = job != nullptr ? static_cast<DxdlAsyncJob *>(job->owner) : nullptr;
    if (async == nullptr || async->publication == nullptr || async->impl == nullptr) {
        return;
    }
    auto &impl = *static_cast<DxDownloadEngine::Impl *>(async->impl);
    auto &publication = *async->publication;
    auto &stage = async->stage;
    // Bytes the worker really moved.  A chained zero fill reports only its final
    // chunk, and then the whole range is written; a failed write reports the byte
    // count it really transferred, which is what makes a short write visible.
    if (job->kind == DxFileJob::Kind::Write ||
        job->kind == DxFileJob::Kind::ZeroFill) {
        if (status == DxFileJob::Status::Ok) {
            dxdl_count_add(impl.counters.bytes_written,
                           job->kind == DxFileJob::Kind::ZeroFill ? job->bytes : bytes);
        } else {
            dxdl_count_add(impl.counters.bytes_written, bytes);
            if (bytes != 0u && bytes < job->bytes) {
                dxdl_count_add(impl.counters.short_writes);
            }
        }
    }
    // A failure is marked *synchronously* (operation abort flag, receipt, growth
    // state) so every later chunk/stage of the same request is skipped, but the user
    // error handler is *not* invoked from this I/O worker: a handler is allowed to call
    // `synchronize()`/`Complete()` of this very stream, which publishes only after the
    // `jobs_left` decrement below -- waiting its own decrement would deadlock the
    // stream.  The error record is handed to the coordinator instead, which delivers it
    // with no lock held and with publication progress guaranteed.
    if (status == DxFileJob::Status::Failed) {
        auto *file = stage.file;
        // Everything the message needs is read *before* the record may be finalized
        // by the coordinator.
        auto message = luisa::format(
            "DirectStorage download host stage {} failed at file offset "
            "{} ({} byte(s) requested, {} transferred, {} short byte(s), "
            "native code {}).",
            static_cast<uint32_t>(stage.kind), job->offset, job->bytes,
            bytes,
            file != nullptr
                ? file->short_write_bytes.load(std::memory_order_acquire)
                : size_t{0u},
            error);
        impl.mark_stage_failure(publication, stage);
        impl.queue_deferred_error(DStorageErrorCode::IoError, error,
                                  stage.cancellation_tag, std::move(message));
    }
    // Exactly one decrement per dispatched job, and never a load()+store(): the
    // coordinator keeps *incrementing* `jobs_left` (the next stage of the same
    // publication) from `dispatch_stages` while this worker retires one, so a
    // read-modify-write here can drop that increment.  The coordinator would then
    // observe `jobs_left == 0` and finalize the publication -- freeing the
    // `DxdlAsyncJob` whose embedded OVERLAPPED the kernel still writes through,
    // and recycling the ring slot the in-flight WriteFile reads.  `fetch_sub` is a
    // single atomic RMW, so no increment can be lost.
    publication.jobs_left.fetch_sub(1u, std::memory_order_acq_rel);
    impl.outstanding_jobs.fetch_sub(1u, std::memory_order_acq_rel);
    // Nothing below may touch `publication`/`stage`: from here on the coordinator is
    // free to finalize (and destroy) the record as soon as it observes the counter at
    // zero, which is exactly what lets a re-entrant handler complete this stream.
    impl.pub_cv.notify_all();
}

void DxDownloadEngine::Impl::publish_event_record(DxdlPublication &publication) noexcept {
    auto *evt = publication.event;
    if (evt == nullptr) { return; }
    // One ordered event-value publication attempt of this stream.
    dxdl_count_add(counters.events);
    auto *mirror = publication.event_mirror;
    if (mirror == nullptr) {
        evt->poison();
        fail_publication(publication, DStorageErrorCode::DeviceError,
                         "DirectX download: the event publication carried no "
                         "completion mirror; the value is not published.");
        return;
    }
    // A timeline that a failed publication (of this or of any earlier record) already
    // poisoned will never publish a value again: the record fails promptly instead of
    // waiting an ordering edge -- or signalling -- on a dead timeline.  This is what
    // keeps a *duplicate* signal of a value whose first publication failed from
    // blocking the single coordinator thread forever.
    if (evt->poisoned()) {
        fail_event_publication(publication,
                               "DirectX download: the event timeline is poisoned; the "
                               "value is not published (the timeline cannot publish any "
                               "more).");
        return;
    }
    // The ordering edge was snapped under `LCEvent::event_mtx` when the signal was
    // recorded: it is the largest value recorded *before* this one by either backend
    // producer (an earlier host publication -- possibly on another download stream --
    // or an earlier GPU signal), never the value itself.  It is waited here, on the
    // coordinator, so no event lock is held across a fence wait.
    if (publication.event_predecessor != 0u &&
        !dxdl_fence_reached(mirror, publication.event_predecessor)) {
        if (!wait_fence_unbounded(mirror, publication.event_predecessor, evt)) {
            // A predecessor that will never land -- or a timeline that was poisoned
            // while it was pending -- also means this value can never be published:
            // poison (idempotent) so later waits/sync/destruction of the event return
            // instead of waiting it forever.
            evt->poison();
            fail_publication(publication, DStorageErrorCode::DeviceError,
                             "DirectX download: the predecessor value of an event "
                             "publication did not complete; the value is not "
                             "published and the timeline is poisoned.");
            return;
        }
        if (evt->poisoned()) {
            fail_event_publication(publication,
                                   "DirectX download: the event timeline was poisoned "
                                   "while the predecessor value of a publication was "
                                   "pending; the value is not published.");
            return;
        }
    }
    // Host-only signal of the completion mirror; the public GPU fence is never
    // signalled from here, so a completed GPU value can never be lowered by a
    // deferred host value.
    if (FAILED(mirror->Signal(publication.event_value))) {
        evt->poison();
        fail_publication(publication, DStorageErrorCode::DeviceError,
                         "DirectX download: cannot publish the event value on the "
                         "completion mirror; the timeline is poisoned so no waiter "
                         "hangs.");
        return;
    }
    // Only now is the value (and every earlier value of the timeline) really
    // observable: publish the completion watermark the frontend polls.
    evt->publish_finished(publication.event_value);
}

void DxDownloadEngine::Impl::retire_accounting(DxdlPublication &publication) noexcept {
    // Ordered host retirement watermark: monotonic, and updated for a failed
    // record too (its requests leave the backlog exactly like a successful one).
    // The counters are moved out first, so a second call (finalize after an early
    // retirement, or `release_owned` after this) cannot subtract twice.
    auto requests = std::exchange(publication.retire_requests, uint32_t{0u});
    auto bytes = std::exchange(publication.retire_bytes, uint64_t{0u});
    if (requests != 0u) {
        dxdl_count_add(counters.host_retired_requests, requests);
        pending_requests.fetch_sub(requests, std::memory_order_relaxed);
    }
    if (bytes != 0u) {
        dxdl_count_add(counters.host_retired_bytes, bytes);
        pending_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    }
}

void DxDownloadEngine::Impl::finalize(DxdlPublication &publication) noexcept {
    // Everything the record owns -- the asynchronous jobs (and their embedded
    // OVERLAPPED records), the assembled payloads, the ring slots, the retained
    // sources/destinations and the queue accounting -- is released *before* any
    // user callback runs.  A callback is allowed to submit to this very stream
    // again (`signal`/`AddEvent`/another write from a completion callback); if the
    // ring were still full of this record's slots at that point, the re-entrant
    // submission would wait for a credit only this finalize could produce and the
    // stream would dead-lock.
    // The record's completion token (its append receipt), its event value, its
    // stream fence and its callbacks are published below.  Retire the queue
    // accounting first, so none of them can ever be observable while
    // `query_queue_status().pending_requests` still counts this request.
    retire_accounting(publication);
    // The receipts were held back by `DStorageFileImpl::complete_growth` (it runs on
    // an I/O worker, i.e. before the accounting above); publishing them here keeps
    // the token and the retired accounting coherent while the committed frontier
    // itself already advanced at commit time.
    // Mark every operation before publishing any receipt: one publication may
    // contain several appends to one file, and its accounting covers all of them.
    for (auto &op : publication.ops) {
        if (op != nullptr && op->accounting_retired != nullptr) {
            op->accounting_retired->store(true, std::memory_order_release);
        }
    }
    for (auto &op : publication.ops) {
        if (op != nullptr && op->file != nullptr) { op->file->publish_ready_receipts(); }
    }
    auto release_owned = [this](DxdlPublication &p, bool recycle_slots) noexcept {
        // Assembled payloads of the record are freed together with its jobs: give
        // their live bytes back so the auxiliary-staging peak stays truthful.
        auto scratch_released = size_t{0u};
        for (auto &job : p.async_jobs) {
            if (job != nullptr) { scratch_released += job->stage.scratch.size(); }
        }
        if (scratch_released != 0u) {
            live_scratch_bytes.fetch_sub(static_cast<uint64_t>(scratch_released),
                                         std::memory_order_acq_rel);
        }
        p.async_jobs.clear();
        p.stages.clear();
        // Exactly-once credit retirement: the coordinator may already have returned
        // them as soon as the last stage retired (see `retire_ready_slots`), in which
        // case `slots` is empty and this call is a no-op.
        retire_slots(p, recycle_slots);
        p.resources.reset();
        p.ops.clear();
        // Idempotent: the accounting is normally already retired before the
        // record's terminal state was published (see `retire_accounting`), and this
        // covers the abandoned/failed-without-publication paths.
        retire_accounting(p);
    };
    auto run_callbacks = [this](DxdlPublication &p) noexcept {
        // Ordered after the release above: a callback may re-enter the stream.
        auto callbacks = std::move(p.callbacks);
        for (auto &callback : callbacks) {
            if (callback) {
                dxdl_count_add(counters.callbacks);
                callback();
            }
        }
    };
    if (publication.failed.load(std::memory_order_acquire)) {
        // Nothing of this record becomes observable as success: no publication
        // watermark, no event, no signal fence.  The slots are deliberately *not*
        // recycled when the GPU proof failed (a DMA may still be writing them);
        // a host-stage failure after a completed copy keeps them reusable.
        auto device_failed = device_lost.load(std::memory_order_acquire);
        if (publication.event != nullptr) {
            // A failed publication of an event value can never be published
            // afterwards: poison the timeline so `sync()`, routed waits and the
            // destructor return instead of waiting that value forever.
            publication.event->poison();
            publication.event->release();
            publication.event = nullptr;
        }
        release_owned(publication, !device_failed);
        run_callbacks(publication);
        return;
    }
    // Host publication watermark: signalled only here, in contiguous publication
    // order, after every host stage (memcpy / file write / flush / growth commit)
    // of this record finished.  A failed signal is reported instead of being
    // silently dropped (`publication_submitted` is diagnostics only).
    if (publication_fence) {
        dxdl_count_add(counters.fences);
        if (FAILED(publication_fence->Signal(publication.sequence))) {
            report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                         luisa::format("DirectX download: cannot signal the "
                                       "publication watermark {}.",
                                       publication.sequence));
        } else {
            publication_submitted.store(publication.sequence,
                                        std::memory_order_release);
        }
    }
    if (publication.has_event) {
        publish_event_record(publication);
    }
    if (publication.is_signal && publication.signal_fence != nullptr) {
        dxdl_count_add(counters.fences);
        if (FAILED(publication.signal_fence->Signal(publication.signal_value))) {
            report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                         luisa::format("DirectX download: cannot signal the stream "
                                       "fence with value {}.",
                                       publication.signal_value));
        }
    }
    if (publication.event != nullptr) {
        publication.event->release();
        publication.event = nullptr;
    }
    release_owned(publication, !device_lost.load(std::memory_order_acquire));
    run_callbacks(publication);
}

void DxDownloadEngine::Impl::coordinator_loop() noexcept {
    for (;;) {
        auto did_work = false;
        // ---- (0) deliver the error records the I/O workers could not deliver ----
        // An I/O worker marks a failure synchronously and queues the *user* delivery;
        // running the handler here (on the only thread that publishes this stream)
        // guarantees the worker's `jobs_left` decrement already happened, so a handler
        // that calls `synchronize()`/`Complete()` cannot wait itself.
        drain_deferred_errors();
        // ---- (1) finalize the completed records, strictly in sequence order ---
        for (;;) {
            DxdlPublication *front = nullptr;
            {
                std::lock_guard lck{pub_mtx};
                if (!pending.empty()) {
                    auto &candidate = *pending.front();
                    if (candidate.gpu_ready &&
                        (candidate.failed.load(std::memory_order_acquire) ||
                         candidate.next_stage >= candidate.stages.size()) &&
                        candidate.jobs_left.load(std::memory_order_acquire) == 0u) {
                        front = &candidate;
                    }
                }
            }
            if (front == nullptr) { break; }
            finalize(*front);
            {
                std::lock_guard lck{pub_mtx};
                front->finalized = true;
                published_sequence = front->sequence;
                pending.pop_front();
                // Drop the frame entries this publication just satisfied (see
                // `prune_frame_history_locked`): the history then only holds the
                // admitted backlog instead of growing with the stream's lifetime.
                prune_frame_history_locked();
            }
            pub_done_cv.notify_all();
            slot_cv.notify_all();
            did_work = true;
        }
        // ---- (2) dispatch the stages of the admitted records -----------------
        {
            luisa::vector<DxdlPublication *> worklist;
            {
                std::lock_guard lck{pub_mtx};
                if (serial_schedule) {
                    // Diagnostic serial schedule: only the record at the head of the
                    // ordered queue may poll its GPU proof and run its host stages, so
                    // no later record's file/memcpy stage can ever be in flight while
                    // an earlier one is still pending.  This is a real execution
                    // change, not a label: the loop below simply never looks at the
                    // rest of the queue.
                    if (!pending.empty()) {
                        auto &front = *pending.front();
                        if (!front.gpu_ready ||
                            (!front.failed.load(std::memory_order_acquire) &&
                             front.next_stage < front.stages.size())) {
                            worklist.emplace_back(&front);
                        }
                    }
                } else {
                    for (auto &&record : pending) {
                        if (!record->gpu_ready ||
                            (!record->failed.load(std::memory_order_acquire) &&
                             record->next_stage < record->stages.size())) {
                            worklist.emplace_back(record.get());
                        }
                    }
                }
            }
            for (auto *record : worklist) {
                if (!record->gpu_ready) {
                    if (!check_gpu_ready(*record)) { continue; }
                    record->gpu_ready = true;
                    // Monotonic GPU-ready progress: the readback proof of this
                    // record's requests was observed (a record with no copy at all
                    // is trivially ready and counts as such).  A record failed by a
                    // device removal returns "ready" from the check *without* any
                    // proof, so it must not be reported as GPU-ready progress.
                    if (!record->failed.load(std::memory_order_acquire)) {
                        dxdl_count_add(counters.gpu_ready_requests, record->retire_requests);
                        dxdl_count_add(counters.gpu_ready_bytes, record->retire_bytes);
                    }
                    did_work = true;
                }
                // `dispatch_stages` reports whether it really consumed a stage, so
                // a record that is merely waiting for an I/O slot does not turn
                // this loop into a spin.
                if (dispatch_stages(*record)) { did_work = true; }
            }
        }
        // ---- (2b) return ring credits independently of the ordered head ------
        // A record whose GPU readback completed and whose last slot-reading stage
        // retired hands its slots back *now*, even while an earlier record's file
        // write is still delayed.  The ordered publication (watermark, event values,
        // callbacks, queue accounting) is untouched: only the credits move, so the
        // submitter stops waiting for a ring that a later, independent record already
        // finished with.
        retire_ready_slots();
        // ---- (3) admit the next record ---------------------------------------
        std::shared_ptr<DxdlPublication> admitted;
        {
            std::unique_lock lck{pub_mtx};
            if (!publications.empty() && pending.size() < geometry.queue_capacity &&
                outstanding_jobs.load(std::memory_order_acquire) < io_record_limit) {
                admitted = std::move(publications.front());
                publications.pop_front();
                // The encoder waits for capacity on `pub_done_cv`.
                pub_done_cv.notify_all();
            }
        }
        if (admitted != nullptr) {
            {
                std::lock_guard lck{pub_mtx};
                pending.emplace_back(std::move(admitted));
                // Total admitted backlog: queued records plus the records the
                // coordinator already owns (the deepest point of the pipeline).
                dxdl_count_peak(counters.peak_operation_depth,
                                static_cast<uint64_t>(publications.size() +
                                                      pending.size()));
            }
            continue;
        }
        if (did_work) {
            // A busy coordinator iteration that did not have to block.
            dxdl_count_add(counters.spin_operations);
            continue;
        }
        std::unique_lock lck{pub_mtx};
        if (stopping && publications.empty() && pending.empty()) { return; }
        dxdl_count_add(counters.block_operations);
        if (pending.empty()) {
            // Nothing admitted yet: wait for a record (or for the teardown flag).
            pub_cv.wait(lck, [this] {
                return stopping || !publications.empty();
            });
        } else {
            // A record is waiting for its GPU fence or for an in-flight job:
            // poll so finalization and the device-lost probe keep progressing.
            pub_cv.wait_for(lck, std::chrono::milliseconds{1});
        }
    }
}

// ---------------------------------------------------------------------------
// Encoder: one dispatch being recorded
// ---------------------------------------------------------------------------

struct DxDownloadEngine::Impl::Encoder {
    Impl &impl;
    DxdlBatch batch;
    DStorageWriteReservationCursor cursor;
    luisa::vector<std::pair<uint64_t, uint64_t>> cancel_rules;
    uint32_t requests{0u};
    uint64_t bytes{0u};

    explicit Encoder(Impl &owner) noexcept : impl{owner} {}
    Encoder(const Encoder &) = delete;
    Encoder &operator=(const Encoder &) = delete;
    ~Encoder() noexcept {
        if (batch.list) { impl.release_recording(batch); }
    }

    [[nodiscard]] bool ensure_list() noexcept {
        if (batch.list) { return true; }
        for (;;) {
            if (impl.acquire_recording(batch)) { return true; }
            // Every allocator is busy with a submission whose copy fence did not
            // retire yet.  The publication worker notifies `pub_done_cv` when a
            // record retired; the bounded wait keeps a ring that is not bounded by
            // `queue_capacity` (direct-readback batches consume allocators but no
            // ring slots) from spinning a core.
            {
                std::unique_lock lck{impl.pub_mtx};
                impl.pub_done_cv.wait_for(lck, std::chrono::milliseconds{1});
            }
            // Both latches are terminal for a submission: a torn-down stream and a
            // removed device can never hand an allocator back, so retrying would be an
            // endless wait instead of a failure.
            if (impl.stopping || impl.device_lost.load(std::memory_order_acquire)) {
                return false;
            }
            // An allocator whose fence completed is free again; loop and retry.
        }
    }

    /// Acquire one readback-ring slot, flushing the recorded batch when the ring is
    /// exhausted.  Returns `dxdl_no_slot` when no credit can arrive any more (a
    /// torn-down stream, or a re-entrant submission that would wait for itself).
    [[nodiscard]] size_t obtain_slot() noexcept {
        for (;;) {
            auto slot = impl.acquire_slot();
            if (slot != dxdl_no_slot) { return slot; }
            flush();
            if (!impl.wait_for_slot_credit()) { return dxdl_no_slot; }
        }
    }

    void flush() noexcept {
        if (!batch.list) {
            // A record that needs no GPU command list at all -- a zero-byte
            // `FlushOnCompletion`, a zero-byte append (CommitGrowth + Flush), an
            // operation whose stages are all host-side -- still has to be
            // published.  Dropping it left its append receipt `Reserved` forever
            // and its request counted as pending for the rest of the stream's life.
            if (batch.stages.empty() && batch.ops.empty() && requests == 0u &&
                impl.pending_waits.empty()) {
                return;
            }
            auto publication = std::make_shared<DxdlPublication>();
            publication->stages = std::move(batch.stages);
            publication->slots = std::move(batch.slots);
            publication->resources = std::move(batch.resources);
            publication->ops = std::move(batch.ops);
            publication->retire_requests = requests;
            publication->retire_bytes = bytes;
            requests = 0u;
            bytes = 0u;
            if (!impl.pending_waits.empty()) {
                // A signal-only / host-only / empty-copy dispatch still carries
                // the GPU waits recorded since the last submission: apply them
                // and give the record a fence value, or a later publication
                // would run before the wait.
                impl.apply_pending_waits();
                auto value = impl.copy_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                dxdl_count_add(impl.counters.fences);
                if (FAILED(impl.copy_queue->Signal(impl.copy_fence.Get(), value))) {
                    impl.fail_publication(
                        *publication, DStorageErrorCode::DeviceError,
                        "DirectX download: cannot signal the wait boundary fence; "
                        "the record is failed instead of being published unordered.");
                } else {
                    publication->has_copy = true;
                    publication->copy_value = value;
                }
            }
            impl.enqueue_publication(std::move(publication));
            return;
        }
        if (!batch.has_copy && batch.stages.empty() && batch.slots.empty()) {
            impl.release_recording(batch);
            return;
        }
        for (auto &&entry : batch.transitioned) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition.pResource = entry.resource;
            barrier.Transition.Subresource = entry.subresource;
            barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            barrier.Transition.StateAfter = entry.init_state;
            batch.list->ResourceBarrier(1u, &barrier);
        }
        batch.transitioned.clear();
        batch.list->Close();
        if (impl.apply_pending_waits()) {
            // A host-only batch (a zero-byte append, for example) must still be
            // ordered after the wait: an empty copy submission gives it a fence
            // value that is signalled only after the queue wait.
            batch.has_copy = true;
        }
        auto publication = std::make_shared<DxdlPublication>();
        publication->stages = std::move(batch.stages);
        publication->slots = std::move(batch.slots);
        publication->resources = std::move(batch.resources);
        publication->ops = std::move(batch.ops);
        publication->retire_requests = requests;
        publication->retire_bytes = bytes;
        requests = 0u;
        bytes = 0u;
        if (batch.has_copy) {
            ID3D12CommandList *lists[] = {batch.list.Get()};
            impl.copy_queue->ExecuteCommandLists(1u, lists);
            dxdl_count_add(impl.counters.copy_submissions);
            dxdl_count_add(impl.counters.command_buffers);
            auto value = impl.copy_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            dxdl_count_add(impl.counters.fences);
            if (FAILED(impl.copy_queue->Signal(impl.copy_fence.Get(), value))) {
                auto reason = static_cast<uint32_t>(
                    impl.device->device->GetDeviceRemovedReason());
                // The submitted list can no longer be proven complete: fail the
                // record closed instead of publishing host stages that read ring
                // slots a DMA may still write.
                impl.fail_publication(
                    *publication, DStorageErrorCode::DeviceError,
                    luisa::format("DirectX download: cannot signal the readback "
                                  "fence (device removed reason 0x{:08x}).",
                                  reason));
                if (reason != 0u) {
                    impl.mark_device_lost();
                }
            }
            publication->copy_value = value;
            publication->has_copy = true;
            impl.finish_recording(batch, value);
        } else {
            impl.release_recording(batch);
        }
        batch.allocator.Reset();
        batch.list.Reset();
        batch.has_copy = false;
        impl.enqueue_publication(std::move(publication));
    }

    /// Flush the last batch and queue the frame boundary; returns the boundary's
    /// publication sequence (0 when the stream already stopped), which the caller
    /// needs for the serial-schedule barrier taken outside the encoder lock.
    uint64_t submit_frame(uint64_t frame,
                          luisa::vector<luisa::move_only_function<void()>> &&callbacks) noexcept {
        flush();
        auto boundary = std::make_shared<DxdlPublication>();
        boundary->frame = frame;
        boundary->callbacks = std::move(callbacks);
        return impl.enqueue_publication(std::move(boundary));
    }

    /// Emit one buffer-to-destination chunk (direct readback copy or ring + stage).
    [[nodiscard]] bool emit_buffer_chunk(
        DxdlResolvedDestination const &dst, size_t dst_offset,
        ID3D12Resource *source, size_t source_offset, size_t bytes,
        D3D12_RESOURCE_STATES init_state,
        const std::shared_ptr<DxdlOperation> &op) noexcept {
        if (dst.kind == DxdlResolvedDestination::Kind::Readback &&
            dst.readback != nullptr) {
            // Buffer ranges copy straight into the backend-owned resource, so the
            // whole owned route stays GPU-produced (no CPU write into a READBACK
            // mapping, at any offset).
            if (dst_offset > dst.readback_capacity ||
                bytes > dst.readback_capacity - dst_offset) {
                impl.fail_request(DStorageErrorCode::OutOfRange, 0,
                                  op != nullptr ? op->cancellation_tag : 0u,
                                  "DStorage download range exceeds the backend-owned "
                                  "readback destination.");
                return false;
            }
            if (!ensure_list()) { return false; }
            if (!batch.resources) { batch.resources = std::make_shared<DxdlResourceRetain>(); }
            batch.resources->resources.emplace_back(source);
            // A buffer created in COMMON is implicitly promotable to COPY_SOURCE
            // on a copy queue and decays back; an external/sparse buffer with a
            // declared non-COMMON canonical state gets the explicit transition
            // pair instead of relying on an assumption that is false for it.
            if (init_state != D3D12_RESOURCE_STATE_COMMON) {
                dxdl_require_copy_source(batch.list.Get(), batch, source, 0u,
                                         init_state);
            }
            batch.list->CopyBufferRegion(dst.readback, dst.readback_offset + dst_offset,
                                         source, source_offset, bytes);
            batch.has_copy = true;
            dxdl_count_add(impl.counters.d2h_copies);
            dxdl_count_add(impl.counters.d2h_bytes, bytes);
            return true;
        }
        auto slot = obtain_slot();
        if (slot == dxdl_no_slot) {
            impl.fail_request(DStorageErrorCode::IoError, 0,
                              op != nullptr ? op->cancellation_tag : 0u,
                              "DStorage download cannot obtain a readback ring "
                              "slot (the stream is stopping, the device was removed, "
                              "or a re-entrant submission cannot make progress).");
            return false;
        }
        if (!ensure_list()) {
            impl.release_slot(slot);
            return false;
        }
        // The retain is added *after* obtain_slot()/ensure_list(): either can
        // flush the current batch, and the flushed publication already owns the
        // sources of the copies it recorded.
        if (!batch.resources) { batch.resources = std::make_shared<DxdlResourceRetain>(); }
        batch.resources->resources.emplace_back(source);
        if (init_state != D3D12_RESOURCE_STATE_COMMON) {
            dxdl_require_copy_source(batch.list.Get(), batch, source, 0u, init_state);
        }
        batch.list->CopyBufferRegion(impl.readback.Get(), impl.slot_base(slot),
                                     source, source_offset, bytes);
        batch.has_copy = true;
        dxdl_count_add(impl.counters.d2h_copies);
        dxdl_count_add(impl.counters.d2h_bytes, bytes);
        DxdlStage stage{};
        stage.op = op;
        stage.slot = slot;
        stage.bytes = bytes;
        stage.cancellation_tag = op != nullptr ? op->cancellation_tag : 0u;
        if (dst.kind == DxdlResolvedDestination::Kind::File) {
            stage.kind = DxdlStage::Kind::FileWrite;
            stage.file = dst.file;
            stage.file_offset = dst.file_base + dst_offset;
        } else {
            stage.kind = DxdlStage::Kind::CopyToRaw;
            stage.owned = dst.kind == DxdlResolvedDestination::Kind::Readback;
            if (stage.owned) {
                stage.owned_resource = dst.readback;
                stage.owned_offset = dst.readback_offset + dst_offset;
            } else {
                stage.raw = static_cast<std::byte *>(dst.raw) + dst_offset;
            }
        }
        batch.stages.emplace_back(std::move(stage));
        batch.slots.emplace_back(slot);
        return true;
    }

    /// Record the GPU copy of one band of one external row block and describe the
    /// piece the host stage has to place at the destination.
    ///
    /// `box` is the exact native copy box (whole blocks only), `rows` its block-row
    /// count, and `band_*` describe the external byte layout of this band.
    [[nodiscard]] bool emit_texture_piece(
        TextureBase *texture, uint32_t subresource, const D3D12_BOX &box,
        uint32_t rows, uint32_t band_width, size_t band_placed_row,
        size_t band_copy_bytes, size_t band_external_bytes, size_t band_column,
        uint32_t footprint_height, DxdlTexturePiece &piece,
        const std::shared_ptr<DxdlOperation> &op) noexcept {
        if (band_placed_row > std::numeric_limits<UINT>::max()) {
            impl.fail_request(DStorageErrorCode::Unsupported, 0,
                              op != nullptr ? op->cancellation_tag : 0u,
                              luisa::format("DStorage texture row pitch of {} byte(s) "
                                            "does not fit the D3D12 footprint field.",
                                            band_placed_row));
            return false;
        }
        D3D12_TEXTURE_COPY_LOCATION source{};
        source.pResource = texture->GetResource();
        source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        source.SubresourceIndex = subresource;
        D3D12_TEXTURE_COPY_LOCATION destination{};
        destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        destination.PlacedFootprint.Footprint.Format =
            static_cast<DXGI_FORMAT>(texture->Format());
        destination.PlacedFootprint.Footprint.Width = band_width;
        destination.PlacedFootprint.Footprint.Height = footprint_height;
        destination.PlacedFootprint.Footprint.Depth = 1u;
        destination.PlacedFootprint.Footprint.RowPitch =
            static_cast<UINT>(band_placed_row);
        // Acquire the slot first: exhausting the ring flushes the recorded batch,
        // so the state transition has to be (re-)recorded in the *new* list.
        auto slot = obtain_slot();
        if (slot == dxdl_no_slot) {
            impl.fail_request(DStorageErrorCode::IoError, 0,
                              op != nullptr ? op->cancellation_tag : 0u,
                              "DStorage download cannot obtain a readback ring "
                              "slot for a texture piece (the stream is stopping or "
                              "the device was removed).");
            return false;
        }
        if (!ensure_list()) {
            impl.release_slot(slot);
            return false;
        }
        // See emit_buffer_chunk: the retain has to belong to the list that
        // actually records this copy, not to a batch the slot acquisition
        // flushed.
        if (!batch.resources) { batch.resources = std::make_shared<DxdlResourceRetain>(); }
        batch.resources->resources.emplace_back(texture->GetResource());
        if (!texture->AllowSimulAccess()) {
            dxdl_require_copy_source(batch.list.Get(), batch,
                                     texture->GetResource(), subresource,
                                     texture->GetInitState());
        }
        destination.pResource = impl.readback.Get();
        destination.PlacedFootprint.Offset = impl.slot_base(slot);
        batch.list->CopyTextureRegion(&destination, 0u, 0u, 0u, &source, &box);
        batch.has_copy = true;
        // The destination footprint is what the copy touches (rows times the
        // aligned pitch); the external payload may be narrower than that.
        dxdl_count_add(impl.counters.d2h_copies);
        dxdl_count_add(impl.counters.d2h_bytes,
                       static_cast<uint64_t>(band_placed_row) * footprint_height);
        batch.slots.emplace_back(slot);
        piece = DxdlTexturePiece{};
        piece.slot = slot;
        piece.slot_offset = 0u;
        piece.src_row_pitch = band_placed_row;
        piece.copy_bytes = band_copy_bytes;
        piece.external_bytes = band_external_bytes;
        piece.column = band_column;
        (void)rows;
        return true;
    }

    /// Emit one texture piece straight into a backend-owned readback resource (no
    /// ring slot, no host stage): only legal for a full, unpadded row block whose
    /// destination offset honours the 512-byte placement rule.
    [[nodiscard]] bool emit_texture_piece_direct(
        TextureBase *texture, const DxdlTextureLayout &layout, uint32_t subresource,
        const D3D12_BOX &box, uint32_t rows, uint32_t band_width,
        size_t band_placed_row, const DxdlResolvedDestination &dst,
        size_t dst_offset, uint32_t footprint_height,
        const std::shared_ptr<DxdlOperation> &op) noexcept {
        if (band_placed_row > std::numeric_limits<UINT>::max()) {
            impl.fail_request(DStorageErrorCode::Unsupported, 0,
                              op != nullptr ? op->cancellation_tag : 0u,
                              luisa::format("DStorage texture row pitch of {} byte(s) "
                                            "does not fit the D3D12 footprint field.",
                                            band_placed_row));
            return false;
        }
        D3D12_TEXTURE_COPY_LOCATION source{};
        source.pResource = texture->GetResource();
        source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        source.SubresourceIndex = subresource;
        D3D12_TEXTURE_COPY_LOCATION destination{};
        destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        destination.PlacedFootprint.Footprint.Format =
            static_cast<DXGI_FORMAT>(texture->Format());
        destination.PlacedFootprint.Footprint.Width = band_width;
        destination.PlacedFootprint.Footprint.Height = footprint_height;
        destination.PlacedFootprint.Footprint.Depth = 1u;
        destination.PlacedFootprint.Footprint.RowPitch =
            static_cast<UINT>(band_placed_row);
        destination.pResource = dst.readback;
        destination.PlacedFootprint.Offset = dst.readback_offset + dst_offset;
        if (!ensure_list()) { return false; }
        if (!batch.resources) { batch.resources = std::make_shared<DxdlResourceRetain>(); }
        batch.resources->resources.emplace_back(texture->GetResource());
        if (!texture->AllowSimulAccess()) {
            dxdl_require_copy_source(batch.list.Get(), batch,
                                     texture->GetResource(), subresource,
                                     texture->GetInitState());
        }
        batch.list->CopyTextureRegion(&destination, 0u, 0u, 0u, &source, &box);
        batch.has_copy = true;
        dxdl_count_add(impl.counters.d2h_copies);
        dxdl_count_add(impl.counters.d2h_bytes,
                       static_cast<uint64_t>(band_placed_row) * footprint_height);
        (void)rows;
        (void)layout;
        return true;
    }

    /// Emit one sparse 64 KiB tile.
    [[nodiscard]] bool emit_sparse_tile(
        SparseTexture *texture, uint32_t level, uint3 tile_coord,
        const DxdlSparseClip &clip, size_t tile_row_pitch, size_t tile_rows,
        const DxdlResolvedDestination &dst, size_t dst_offset,
        const std::shared_ptr<DxdlOperation> &op,
        const std::shared_ptr<DxdlSparseProof> &proof) noexcept {
        auto slot = obtain_slot();
        if (slot == dxdl_no_slot) {
            impl.fail_request(DStorageErrorCode::IoError, 0,
                              op != nullptr ? op->cancellation_tag : 0u,
                              "DStorage download cannot obtain a readback ring "
                              "slot for a sparse tile (the stream is stopping or "
                              "the device was removed).");
            return false;
        }
        if (!ensure_list()) {
            impl.release_slot(slot);
            return false;
        }
        // See emit_buffer_chunk: the source must be retained by the publication
        // that records this CopyTiles.
        if (!batch.resources) { batch.resources = std::make_shared<DxdlResourceRetain>(); }
        batch.resources->resources.emplace_back(texture->GetResource());
// Order the COPY queue behind *every* live UpdateTileMappings
          // transaction recorded on this resource: the residency bitmap is
          // record-time state, and D3D12 reads of a not-yet-mapped tile return
          // zeros without any runtime error.  Each transaction publishes its own
          // `(fence, value)` token -- two streams have independent counters, so a
          // single "max value + last fence" pair would name a value the other
          // fence never reaches.
          {
              auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds{5000};
              luisa::vector<SparseMappingToken> tokens;
              for (;;) {
                  auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       deadline - std::chrono::steady_clock::now())
                                       .count();
                  if (remaining < 0) { remaining = 0; }
                  auto status = texture->pending_mapping_tokens(
                      tokens, static_cast<uint32_t>(remaining));
                  if (status == SparseMappingTokenResult::Timeout) {
                      // A mapping transaction of this resource is being recorded but
                      // never published its token: the residency bitmap already says
                      // "mapped" and the copy must not read the tile behind it.
                      impl.fail_request(DStorageErrorCode::DeviceError, 0,
                                        op != nullptr ? op->cancellation_tag : 0u,
                                        "DirectX download: a sparse mapping transaction of "
                                        "this resource did not publish its submission "
                                        "token; the download is rejected instead of reading "
                                        "a tile whose mapping was never ordered.");
                      return false;
                  }
                  if (status == SparseMappingTokenResult::DeviceRemoved) {
                      impl.mark_device_lost();
                      impl.fail_request(DStorageErrorCode::DeviceError, 0,
                                        op != nullptr ? op->cancellation_tag : 0u,
                                        "DirectX download: a mapping fence of this sparse "
                                        "resource reported the device-removal sentinel; the "
                                        "download is rejected instead of reading a tile whose "
                                        "mapping can no longer be proven.");
                      return false;
                  }
                  if (impl.copy_queue != nullptr) {
                      for (auto const &token : tokens) {
                          // Only an *actually* completed value is skipped; the removal
                          // sentinel read as "completed" is how a removed device used to
                          // be turned into a success.
                          if (dxdl_fence_removed(token.fence.Get())) {
                              impl.mark_device_lost();
                              impl.fail_request(DStorageErrorCode::DeviceError, 0,
                                                op != nullptr ? op->cancellation_tag : 0u,
                                                "DirectX download: the device was removed "
                                                "while a sparse mapping transaction of the "
                                                "source resource was pending.");
                              return false;
                          }
                          if (token.fence->GetCompletedValue() >= token.value) { continue; }
                          if (impl.device->device_settings &&
                              impl.device->device_settings->WaitFence(
                                  impl.copy_queue.Get(), token.fence.Get(), token.value)) {
                              // recorded by the vendor configuration
                          } else if (FAILED(impl.copy_queue->Wait(token.fence.Get(),
                                                                 token.value))) {
                              impl.fail_request(DStorageErrorCode::DeviceError, 0,
                                                op != nullptr ? op->cancellation_tag : 0u,
                                                "DirectX download: cannot order the COPY queue "
                                                "behind a sparse mapping transaction.");
                              return false;
                          }
                      }
                  }
                  // Re-check the guard *after* the snapshot and the waits: a
                  // transaction that armed meanwhile is invisible to the snapshot
                  // above, so its token has to be collected too before the copy may
                  // be recorded.
                  if (!texture->mapping_in_progress()) { break; }
                  if (std::chrono::steady_clock::now() >= deadline) {
                      impl.fail_request(DStorageErrorCode::DeviceError, 0,
                                        op != nullptr ? op->cancellation_tag : 0u,
                                        "DirectX download: a sparse mapping transaction of "
                                        "this resource kept arming while the download waited "
                                        "for its token; the download is rejected.");
                      return false;
                  }
              }
          }
        if (!texture->AllowSimulAccess()) {
            dxdl_require_copy_source(batch.list.Get(), batch,
                                     texture->GetResource(),
                                     dxdl_subresource(texture, level, 0u),
                                     texture->GetInitState());
        }
        D3D12_TILED_RESOURCE_COORDINATE coordinate{};
        coordinate.X = tile_coord.x;
        coordinate.Y = tile_coord.y;
        coordinate.Z = tile_coord.z;
        coordinate.Subresource = level;
        D3D12_TILE_REGION_SIZE region{};
        region.NumTiles = 1u;
        region.UseBox = TRUE;
        region.Width = 1u;
        region.Height = 1u;
        region.Depth = 1u;
        batch.list->CopyTiles(
            texture->GetResource(), &coordinate, &region, impl.readback.Get(),
            impl.slot_base(slot),
            D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
        batch.has_copy = true;
        dxdl_count_add(impl.counters.d2h_copies);
        dxdl_count_add(impl.counters.d2h_bytes, dstorage_sparse_tile_size);
        DxdlStage stage{};
        stage.kind = DxdlStage::Kind::SparseTile;
        stage.op = op;
        stage.proof = proof;
        stage.slot = slot;
        stage.clip = clip;
        stage.tile_row_pitch = tile_row_pitch;
        stage.tile_rows = tile_rows;
        stage.cancellation_tag = op != nullptr ? op->cancellation_tag : 0u;
        if (dst.kind == DxdlResolvedDestination::Kind::File) {
            stage.file = dst.file;
            stage.file_offset = dst.file_base + dst_offset;
        } else if (dst.kind == DxdlResolvedDestination::Kind::Readback) {
            stage.owned = true;
            stage.owned_resource = dst.readback;
            stage.owned_offset = dst.readback_offset + dst_offset;
            stage.bytes = dstorage_sparse_tile_size;
        } else {
            stage.raw = static_cast<std::byte *>(dst.raw) + dst_offset;
        }
        batch.stages.emplace_back(std::move(stage));
        batch.slots.emplace_back(slot);
        return true;
    }

    [[nodiscard]] bool cancelled(uint64_t tag) const noexcept {
        for (auto &&rule : cancel_rules) {
            if ((tag & rule.first) == rule.second) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool encode_write(
        const DStorageWriteCommand::Source &source,
        const DStorageWriteCommand::Destination &destination,
        DStorageTextureDownloadMode mode, bool flush, uint64_t cancellation_tag) noexcept;

    [[nodiscard]] bool encode_buffer_source(
        const DStorageWriteCommand::BufferSource &source,
        const DxdlResolvedDestination &dst,
        const std::shared_ptr<DxdlOperation> &op) noexcept;

    [[nodiscard]] bool encode_texture_region(
        TextureBase *texture, uint32_t level, uint3 offset, uint3 size,
        PixelStorage storage, DStorageTextureLayout layout,
        uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes,
        size_t dst_base, const DxdlResolvedDestination &dst,
        const std::shared_ptr<DxdlOperation> &op) noexcept;

    [[nodiscard]] bool encode_texture_source(
        const DStorageWriteCommand::TextureSource &source,
        const DxdlResolvedDestination &dst,
        const std::shared_ptr<DxdlOperation> &op) noexcept;

    [[nodiscard]] bool encode_multi_subresource_source(
        const DStorageWriteCommand::MultiSubresourceTextureSource &source,
        const DxdlResolvedDestination &dst,
        const std::shared_ptr<DxdlOperation> &op) noexcept;

    [[nodiscard]] bool encode_sparse_source(
        const DStorageWriteCommand::SparseTileSource &source,
        const DxdlResolvedDestination &dst,
        const std::shared_ptr<DxdlOperation> &op) noexcept;
};

// ---------------------------------------------------------------------------
// Write encoding
// ---------------------------------------------------------------------------

namespace {

/// Resolve the destination range of one write into a CPU/file/readback target.
[[nodiscard]] bool dxdl_resolve_destination(
    DxDStorageState *ext,
    const DStorageWriteCommand::Destination &destination,
    DStorageFileImpl *&file, DxdlResolvedDestination &resolved,
    DStorageWriteDestinationState &state,
    luisa::shared_ptr<DStorageFileControl> &control,
    luisa::shared_ptr<DStorageAppendReceipt> &receipt) noexcept {
    file = nullptr;
    control = nullptr;
    receipt = nullptr;
    resolved = DxdlResolvedDestination{};
    if (auto file_destination = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
        file = reinterpret_cast<DStorageFileImpl *>(file_destination->handle);
        if (file == nullptr || file_destination->control == nullptr ||
            file_destination->control->handle() != file_destination->handle) {
            return false;
        }
        control = file_destination->control;
        state.known = true;
        state.handle = file_destination->handle;
        state.access = control->access();
        state.committed_size_bytes = control->committed_size();
        state.reserved_size_bytes = control->reserved_size();
        state.growth_failed = control->growth_failed();
        resolved.kind = DxdlResolvedDestination::Kind::File;
        resolved.file = file;
        return true;
    }
    if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
        file = reinterpret_cast<DStorageFileImpl *>(append->handle);
        if (file == nullptr || append->control == nullptr ||
            append->control->handle() != append->handle || append->receipt == nullptr) {
            return false;
        }
        control = append->control;
        receipt = append->receipt;
        state.known = true;
        state.handle = append->handle;
        state.access = control->access();
        state.committed_size_bytes = control->committed_size();
        state.reserved_size_bytes = control->reserved_size();
        state.growth_failed = control->growth_failed();
        resolved.kind = DxdlResolvedDestination::Kind::File;
        resolved.file = file;
        return true;
    }
    if (auto memory = luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination)) {
        DxDownloadHostRange host{};
        if (!ext->resolve_download_host_range(memory->handle, memory->offset_bytes,
                                              memory->size_bytes, host)) {
            return false;
        }
        state.known = true;
        state.handle = memory->handle;
        state.access = dstorage_host_memory_access(host.usage);
        state.committed_size_bytes = host.size_bytes;
        state.reserved_size_bytes = host.size_bytes;
        resolved.size_bytes = host.size_bytes;
        resolved.handle = host.handle;
        resolved.owned = host.owned;
        if (host.zero_copy) {
            resolved.kind = DxdlResolvedDestination::Kind::Readback;
            resolved.readback = host.readback;
            resolved.readback_offset = memory->offset_bytes;
            resolved.readback_capacity = host.readback_size_bytes;
            // A READBACK-heap mapping is CPU-read-only: there is deliberately no
            // CPU-writable pointer for this destination.
            resolved.raw = nullptr;
        } else {
            resolved.kind = DxdlResolvedDestination::Kind::Raw;
            resolved.raw = host.ptr;
        }
        return true;
    }
    if (auto raw = luisa::get_if<DStorageWriteCommand::RawMemoryDestination>(&destination)) {
        if (raw->data == nullptr && raw->size_bytes != 0u) { return false; }
        resolved.kind = DxdlResolvedDestination::Kind::Raw;
        resolved.raw = raw->data;
        resolved.size_bytes = raw->size_bytes;
        return true;
    }
    return false;
}

}// namespace

bool DxDownloadEngine::Impl::Encoder::encode_buffer_source(
    const DStorageWriteCommand::BufferSource &source,
    const DxdlResolvedDestination &dst,
    const std::shared_ptr<DxdlOperation> &op) noexcept {
    auto *buffer = reinterpret_cast<Buffer *>(source.handle);
    if (buffer == nullptr || buffer->GetResource() == nullptr) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0,
                          op != nullptr ? op->cancellation_tag : 0u,
                          "DStorage buffer source is not a readable device buffer.");
        return false;
    }
    auto total = buffer->GetByteSize();
    if (source.offset_bytes > total ||
        source.size_bytes > total - source.offset_bytes) {
        impl.fail_request(DStorageErrorCode::OutOfRange, 0,
                          op != nullptr ? op->cancellation_tag : 0u,
                          luisa::format("DStorage buffer source range ({} + {}) exceeds "
                                        "the {} byte buffer.",
                                        source.offset_bytes, source.size_bytes, total));
        return false;
    }
    size_t consumed = 0u;
    while (consumed < source.size_bytes) {
        auto chunk = std::min(source.size_bytes - consumed,
                              impl.geometry.chunk_size);
        if (!emit_buffer_chunk(dst, consumed, buffer->GetResource(),
                               source.offset_bytes + consumed, chunk,
                               buffer->GetInitState(), op)) {
            return false;
        }
        consumed += chunk;
    }
    return true;
}

bool DxDownloadEngine::Impl::Encoder::encode_texture_region(
    TextureBase *texture, uint32_t level, uint3 offset, uint3 size,
    PixelStorage storage, DStorageTextureLayout layout,
    uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes,
    size_t dst_base, const DxdlResolvedDestination &dst,
    const std::shared_ptr<DxdlOperation> &op) noexcept {
    auto tag_value = op != nullptr ? op->cancellation_tag : 0u;
    if (level >= texture->Mip()) {
        impl.fail_request(DStorageErrorCode::OutOfRange, 0, tag_value,
                          luisa::format("DStorage texture level {} is out of range "
                                        "({} mip(s)).",
                                        level, texture->Mip()));
        return false;
    }
    auto extent = dxdl_mip_extent(texture, level);
    if (offset.x > extent.x || offset.y > extent.y || offset.z > extent.z ||
        size.x == 0u || size.y == 0u || size.z == 0u ||
        size.x > extent.x - offset.x || size.y > extent.y - offset.y ||
        size.z > extent.z - offset.z) {
        impl.fail_request(DStorageErrorCode::OutOfRange, 0, tag_value,
                          "DStorage texture region is out of the mip extent.");
        return false;
    }
    DxdlTextureLayout region{};
    if (!dxdl_make_texture_layout(storage, size, layout, row_pitch_bytes,
                                  slice_pitch_bytes, region)) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage texture layout cannot describe the requested "
                          "region.");
        return false;
    }
    if (!dxdl_block_geometry_legal(offset, size, extent, region.block_x,
                                   region.block_y)) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage block-compressed region is not block aligned "
                          "and does not reach the mip edge.");
        return false;
    }
    // A native copy only addresses whole blocks.  A final partial block is
    // therefore excluded from the copy box and zeroed in the external layout; a
    // region narrower/shorter than one block cannot be described at all.
    auto copied_rows = static_cast<uint32_t>(dstorage_texture_row_count(
        storage, size.y));
    if (region.block_y > 1u && size.y % region.block_y != 0u) {
        copied_rows = size.y / region.block_y;
    }
    if (copied_rows == 0u) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage block-compressed region is smaller than one "
                          "block; the native copy cannot describe it.");
        return false;
    }
    struct Band {
        uint32_t start;
        uint32_t width;       ///< external texel width of this band
        uint32_t copy_width;  ///< whole-block width the copy covers
        size_t copy_bytes;    ///< tight bytes of `copy_width`
        size_t external_bytes;///< tight bytes of `width`
        size_t placed_row;    ///< row pitch inside the readback slot
        size_t column;        ///< external byte offset of the band start
        bool last;
    };
    luisa::vector<Band> bands;
    auto full_placed = layout == DStorageTextureLayout::RowPitchAligned256
                           ? region.ext_row
                           : ((region.tight_row + 255u) & ~size_t{255u});
    if (region.block_x > 1u && size.x % region.block_x != 0u) {
        full_placed = (dstorage_texture_tight_row_pitch(
                           storage, size.x - size.x % region.block_x) +
                       255u) &
                      ~size_t{255u};
    }
    if (full_placed <= impl.geometry.chunk_size) {
        auto copy_width = size.x;
        if (region.block_x > 1u && size.x % region.block_x != 0u) {
            copy_width = size.x - size.x % region.block_x;
        }
        if (copy_width == 0u) {
            impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                              "DStorage block-compressed region is smaller than one "
                              "block; the native copy cannot describe it.");
            return false;
        }
        auto copy_bytes = dstorage_texture_tight_row_pitch(storage, copy_width);
        bands.emplace_back(Band{0u, size.x, copy_width, copy_bytes,
                                dstorage_texture_tight_row_pitch(storage, size.x),
                                full_placed, 0u, true});
    } else {
        auto unit_texels = region.block_x;
        auto unit_bytes = dstorage_texture_tight_row_pitch(storage, unit_texels);
        if (unit_bytes == 0u) {
            impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                              "DStorage texture row pitch of one block column is "
                              "zero; the region cannot be split.");
            return false;
        }
        auto max_units = (impl.geometry.chunk_size & ~size_t{255u}) / unit_bytes;
        if (max_units == 0u) {
            impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                              "DStorage texture row does not fit a readback slot "
                              "even as one block column.");
            return false;
        }
        auto band_texels = static_cast<uint32_t>(
            std::min<size_t>(max_units * unit_texels, size.x));
        for (uint32_t start = 0u; start < size.x; start += band_texels) {
            auto width = std::min(band_texels, size.x - start);
            auto copy_width = width;
            if (start + width == size.x && region.block_x > 1u &&
                size.x % region.block_x != 0u) {
                auto whole = size.x - size.x % region.block_x;
                copy_width = whole > start ? whole - start : 0u;
            }
            if (copy_width == 0u) {
                impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                                  "DStorage block-compressed band is smaller than "
                                  "one block; the native copy cannot describe it.");
                return false;
            }
            auto copy_bytes = dstorage_texture_tight_row_pitch(storage, copy_width);
            auto placed = (copy_bytes + 255u) & ~size_t{255u};
            bands.emplace_back(Band{start, width, copy_width, copy_bytes,
                                    dstorage_texture_tight_row_pitch(storage, width),
                                    placed,
                                    dstorage_texture_tight_row_pitch(storage, start),
                                    start + width == size.x});
        }
    }
    // Cross-check the external `storage` against the native format: the copyable
    // footprint of the *full* mip must have exactly the tight row the storage
    // derives, otherwise the request describes different bytes than the texture
    // holds.  (The placed footprint used below is the region's own layout.)
    {
        D3D12_RESOURCE_DESC desc = texture->GetResource()->GetDesc();
        auto subresource =
            texture->Dimension() == TextureDimension::Tex3D
                ? dxdl_subresource(texture, level, 0u)
                : dxdl_subresource(texture, level, offset.z);
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        UINT rows = 0u;
        UINT64 row_size = 0u;
        UINT64 total = 0u;
        impl.device->device->GetCopyableFootprints(
            &desc, subresource, 1u, 0u, &footprint, &rows, &row_size, &total);
        auto expected_full_row = dstorage_texture_tight_row_pitch(storage, extent.x);
        if (row_size != expected_full_row) {
            impl.fail_request(
                DStorageErrorCode::Unsupported, 0, tag_value,
                luisa::format("DStorage texture storage row of {} byte(s) does not "
                              "match the native copyable row of {} byte(s).",
                              expected_full_row, row_size));
            return false;
        }
    }
    auto chunk = impl.geometry.chunk_size;
    auto owned_target = dst.kind == DxdlResolvedDestination::Kind::Readback &&
                        dst.readback != nullptr;
    // A single-band region covers the whole external row (its band padding and the
    // external tail included), so it stays a contiguous row block; a region split
    // into several x-bands is emitted band by band, one external row at a time,
    // because the destination rows of a narrower payload are strided.
    auto single_band = bands.size() == 1u;
    auto is_3d = texture->Dimension() == TextureDimension::Tex3D;
    for (uint32_t slice = 0u; slice < size.z; ++slice) {
        auto z_abs = offset.z + slice;
        auto subresource = is_3d ? dxdl_subresource(texture, level, 0u)
                                 : dxdl_subresource(texture, level, z_abs);
        uint32_t row_start = 0u;
        while (row_start < copied_rows) {
            // Rows one stage may cover: every band's placed row has to fit a
            // readback slot and (for a backend-owned destination) the assembled
            // payload has to fit the CPU-writable bounce.
            auto max_rows = static_cast<size_t>(copied_rows - row_start);
            for (auto const &band : bands) {
                auto fit = band.placed_row != 0u ? chunk / band.placed_row : 0u;
                max_rows = std::min<size_t>(max_rows, std::max<size_t>(fit, 1u));
            }
            if (owned_target) {
                auto fit = region.ext_row != 0u ? chunk / region.ext_row : 0u;
                max_rows = std::min<size_t>(max_rows, std::max<size_t>(fit, 1u));
            }
            if (!single_band) { max_rows = 1u; }
            auto rows = static_cast<uint32_t>(max_rows);
            auto texel_top = offset.y + row_start * region.block_y;
            auto row_base = dst_base + static_cast<size_t>(slice) * region.ext_slice +
                            static_cast<size_t>(row_start) * region.ext_row;
            if (single_band) {
                auto const &band = bands.front();
                D3D12_BOX box{};
                box.left = offset.x;
                box.top = texel_top;
                box.front = z_abs;
                box.right = offset.x + band.copy_width;
                box.bottom = texel_top + rows * region.block_y;
                box.back = z_abs + 1u;
                auto direct = owned_target &&
                              band.placed_row == region.ext_row &&
                              band.copy_bytes == region.ext_row &&
                              band.external_bytes == region.ext_row &&
                              (dst.readback_offset + row_base) % 512u == 0u &&
                              row_base <= dst.readback_capacity &&
                              static_cast<size_t>(rows) * band.placed_row <=
                                  dst.readback_capacity - row_base;
                if (direct) {
                    if (!emit_texture_piece_direct(texture, region, subresource, box,
                                                   rows, band.copy_width,
                                                   band.placed_row, dst, row_base,
                                                   rows * region.block_y, op)) {
                        return false;
                    }
                } else {
                    DxdlTexturePiece piece{};
                    if (!emit_texture_piece(texture, subresource, box, rows,
                                            band.copy_width, band.placed_row,
                                            band.copy_bytes, band.external_bytes,
                                            band.column, rows * region.block_y,
                                            piece, op)) {
                        return false;
                    }
                    DxdlStage stage{};
                    stage.op = op;
                    stage.cancellation_tag = tag_value;
                    stage.layout = region;
                    stage.payload_rows = rows;
                    stage.payload_row_bytes = region.ext_row;
                    stage.payload_column = 0u;
                    stage.pieces.emplace_back(piece);
                    stage.bytes = static_cast<size_t>(rows) * region.ext_row;
                    if (dst.kind == DxdlResolvedDestination::Kind::File) {
                        stage.kind = DxdlStage::Kind::FileWrite;
                        stage.file = dst.file;
                        stage.file_offset = dst.file_base + row_base;
                    } else {
                        stage.kind = DxdlStage::Kind::CopyToRaw;
                        stage.owned = owned_target;
                        if (stage.owned) {
                            stage.owned_resource = dst.readback;
                            stage.owned_offset = dst.readback_offset + row_base;
                        } else {
                            stage.raw = static_cast<std::byte *>(dst.raw) + row_base;
                        }
                    }
                    batch.stages.emplace_back(std::move(stage));
                }
                row_start += rows;
                continue;
            }
            // ---- several bands: one external row (block row) per stage ---------
            for (size_t band_index = 0u; band_index < bands.size(); ++band_index) {
                auto const &band = bands[band_index];
                auto is_last = band_index + 1u == bands.size();
                D3D12_BOX box{};
                box.left = offset.x + band.start;
                box.top = texel_top;
                box.front = z_abs;
                box.right = offset.x + band.start + band.copy_width;
                box.bottom = texel_top + region.block_y;
                box.back = z_abs + 1u;
                // The last band of the row also publishes the external row tail
                // (`ext_row - tight_row`) so the row is complete after the band
                // stages; a tail that does not fit the bounce is zeroed separately.
                size_t tail = 0u;
                if (is_last && region.ext_row > region.tight_row) {
                    tail = region.ext_row - region.tight_row;
                    if (owned_target && band.external_bytes + tail > chunk) {
                        tail = 0u;
                    }
                }
                DxdlTexturePiece piece{};
                if (!emit_texture_piece(texture, subresource, box, 1u,
                                        band.copy_width, band.placed_row,
                                        band.copy_bytes, band.external_bytes,
                                        band.column, region.block_y, piece, op)) {
                    return false;
                }
                DxdlStage stage{};
                stage.op = op;
                stage.cancellation_tag = tag_value;
                stage.layout = region;
                stage.payload_rows = 1u;
                stage.payload_row_bytes = band.external_bytes;
                stage.payload_column = band.column;
                stage.pieces.emplace_back(piece);
                stage.bytes = band.external_bytes + tail;
                auto piece_base = row_base + band.column;
                if (dst.kind == DxdlResolvedDestination::Kind::File) {
                    stage.kind = DxdlStage::Kind::FileWrite;
                    stage.file = dst.file;
                    stage.file_offset = dst.file_base + piece_base;
                    // The assembled payload of a write is `stage.bytes` long: the
                    // extra tail bytes are zeroed by the assembly.
                    stage.payload_row_bytes = stage.bytes;
                } else {
                    stage.kind = DxdlStage::Kind::CopyToRaw;
                    stage.owned = owned_target;
                    if (stage.owned) {
                        // The payload (band bytes plus a possible row tail) is
                        // assembled in the bounce and copied by the GPU; the
                        // destination is a *contiguous* range of the external row.
                        stage.owned_resource = dst.readback;
                        stage.owned_offset = dst.readback_offset + piece_base;
                        stage.payload_row_bytes = stage.bytes;
                    } else {
                        stage.raw = static_cast<std::byte *>(dst.raw) + piece_base;
                        stage.payload_row_bytes = stage.bytes;
                    }
                }
                batch.stages.emplace_back(std::move(stage));
                if (is_last && region.ext_row > region.tight_row && tail == 0u) {
                    // The row tail did not fit the stage payload: zero it as its own
                    // contiguous range of the external row.
                    DxdlStage zero{};
                    zero.kind = DxdlStage::Kind::ZeroDestination;
                    zero.op = op;
                    zero.bytes = region.ext_row - region.tight_row;
                    zero.cancellation_tag = tag_value;
                    auto tail_base = row_base + region.tight_row;
                    if (dst.kind == DxdlResolvedDestination::Kind::File) {
                        zero.file = dst.file;
                        zero.file_offset = dst.file_base + tail_base;
                    } else if (owned_target) {
                        zero.owned = true;
                        zero.owned_resource = dst.readback;
                        zero.owned_offset = dst.readback_offset + tail_base;
                    } else {
                        zero.raw = static_cast<std::byte *>(dst.raw) + tail_base;
                    }
                    batch.stages.emplace_back(std::move(zero));
                }
            }
            row_start += 1u;
        }
        // Everything after the copied whole rows of this slice (a partial edge
        // block row plus the external slice-pitch tail) is part of the request
        // and must be zero.
        auto zero_begin = static_cast<size_t>(copied_rows) * region.ext_row;
        if (region.ext_slice > zero_begin) {
            auto tail_offset = dst_base +
                               static_cast<size_t>(slice) * region.ext_slice +
                               zero_begin;
            DxdlStage zero{};
            zero.kind = DxdlStage::Kind::ZeroDestination;
            zero.op = op;
            zero.bytes = region.ext_slice - zero_begin;
            zero.cancellation_tag = tag_value;
            if (dst.kind == DxdlResolvedDestination::Kind::File) {
                zero.file = dst.file;
                zero.file_offset = dst.file_base + tail_offset;
            } else if (owned_target) {
                zero.owned = true;
                zero.owned_resource = dst.readback;
                zero.owned_offset = dst.readback_offset + tail_offset;
            } else {
                zero.raw = static_cast<std::byte *>(dst.raw) + tail_offset;
            }
            batch.stages.emplace_back(std::move(zero));
        }
    }
    return true;
}

bool DxDownloadEngine::Impl::Encoder::encode_texture_source(
    const DStorageWriteCommand::TextureSource &source,
    const DxdlResolvedDestination &dst,
    const std::shared_ptr<DxdlOperation> &op) noexcept {
    auto tag_value = op != nullptr ? op->cancellation_tag : 0u;
    auto *texture = reinterpret_cast<TextureBase *>(source.handle);
    if (texture == nullptr) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage texture source carries no handle.");
        return false;
    }
    if (auto reject = dstorage_check_texture_write_layout(source);
        reject != DStorageWriteReject::None) {
        impl.fail_request(DStorageErrorCode::Unsupported,
                          static_cast<int64_t>(reject), tag_value,
                          luisa::format("DStorage texture source is rejected: {}.",
                                        dstorage_write_reject_name(reject)));
        return false;
    }
    return encode_texture_region(
        texture, source.level,
        uint3{source.offset[0], source.offset[1], source.offset[2]},
        uint3{source.size[0], source.size[1], source.size[2]},
        source.storage, source.layout, source.row_pitch_bytes,
        source.slice_pitch_bytes, 0u, dst, op);
}

bool DxDownloadEngine::Impl::Encoder::encode_multi_subresource_source(
    const DStorageWriteCommand::MultiSubresourceTextureSource &source,
    const DxdlResolvedDestination &dst,
    const std::shared_ptr<DxdlOperation> &op) noexcept {
    auto tag_value = op != nullptr ? op->cancellation_tag : 0u;
    auto *texture = reinterpret_cast<TextureBase *>(source.handle);
    if (texture == nullptr) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage mip-chain source carries no handle.");
        return false;
    }
    if (auto reject = dstorage_check_multi_subresource_write_layout(source);
        reject != DStorageWriteReject::None) {
        impl.fail_request(DStorageErrorCode::Unsupported,
                          static_cast<int64_t>(reject), tag_value,
                          luisa::format("DStorage mip-chain source is rejected: {}.",
                                        dstorage_write_reject_name(reject)));
        return false;
    }
    if (source.base_size[0] != texture->Width() ||
        source.base_size[1] != texture->Height() ||
        source.base_size[2] != texture->Depth()) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage mip-chain base size does not match the texture.");
        return false;
    }
    if (source.first_level >= texture->Mip() ||
        source.level_count > texture->Mip() - source.first_level) {
        impl.fail_request(DStorageErrorCode::OutOfRange, 0, tag_value,
                          "DStorage mip-chain level range is out of the texture.");
        return false;
    }
    size_t dst_base = 0u;
    for (uint32_t i = 0u; i < source.level_count; ++i) {
        auto level = source.first_level + i;
        auto extent = dxdl_mip_extent(texture, level);
        if (!encode_texture_region(texture, level, uint3{0u}, extent,
                                   source.storage, source.layout, 0u, 0u,
                                   dst_base, dst, op)) {
            return false;
        }
        DxdlTextureLayout level_layout{};
        if (!dxdl_make_texture_layout(source.storage, extent, source.layout,
                                      0u, 0u, level_layout)) {
            return false;
        }
        dst_base += level_layout.ext_slice * static_cast<size_t>(extent.z);
    }
    return true;
}

bool DxDownloadEngine::Impl::Encoder::encode_sparse_source(
    const DStorageWriteCommand::SparseTileSource &source,
    const DxdlResolvedDestination &dst,
    const std::shared_ptr<DxdlOperation> &op) noexcept {
    auto tag_value = op != nullptr ? op->cancellation_tag : 0u;
    if (auto reject = dstorage_check_sparse_tile_write_layout(source);
        reject != DStorageWriteReject::None) {
        impl.fail_request(DStorageErrorCode::Unsupported,
                          static_cast<int64_t>(reject), tag_value,
                          luisa::format("DStorage sparse-tile source is rejected: {}.",
                                        dstorage_write_reject_name(reject)));
        return false;
    }
    auto *texture = reinterpret_cast<SparseTexture *>(source.request.handle);
    if (texture == nullptr || texture->get_tag() != Resource::Tag::SparseTexture) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage sparse source is not a sparse texture.");
        return false;
    }
    auto const &request = source.request;
    auto stride = source.tile_size_bytes != 0u ? source.tile_size_bytes
                                               : dstorage_sparse_tile_size;
    if (stride != dstorage_sparse_tile_size) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage sparse tile stride must be the 64 KiB D3D12 "
                          "tile size.");
        return false;
    }
    if (texture->PackedMips()) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage sparse download of a packed mip tail is not "
                          "supported.");
        return false;
    }
    if (impl.geometry.chunk_size < dstorage_sparse_tile_size ||
        impl.geometry.chunk_size % dstorage_sparse_tile_size != 0u) {
        // CopyTiles addresses a 64 KiB-aligned linear destination and one tile is
        // exactly 64 KiB, so a ring whose slots are smaller/misaligned cannot
        // carry a tile at all.
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          "DStorage sparse download needs 64 KiB-aligned readback "
                          "slots; this stream's chunk size cannot carry a tile.");
        return false;
    }
    auto tile_shape = uint3{source.tile_shape[0], source.tile_shape[1],
                            source.tile_shape[2]};
    if (tile_shape.x != texture->TileShape().x ||
        tile_shape.y != texture->TileShape().y ||
        tile_shape.z != texture->TileShape().z) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                          luisa::format("DStorage sparse tile shape ({}, {}, {}) does "
                                        "not match the resource's native tile shape "
                                        "({}, {}, {}).",
                                        tile_shape.x, tile_shape.y, tile_shape.z,
                                        texture->TileShape().x, texture->TileShape().y,
                                        texture->TileShape().z));
        return false;
    }
    auto extent = dxdl_mip_extent(texture, request.level);
    if (request.level >= texture->Mip()) {
        impl.fail_request(DStorageErrorCode::OutOfRange, 0, tag_value,
                          "DStorage sparse mip level is out of range.");
        return false;
    }
    auto tile_offset = uint3{request.tile_offset[0], request.tile_offset[1],
                             request.tile_offset[2]};
    auto tile_count = uint3{request.tile_count[0], request.tile_count[1],
                            request.tile_count[2]};
    if (auto reject = dstorage_check_sparse_tile_grid(
            uint3{texture->Width(), texture->Height(), texture->Depth()},
            texture->TileShape(), texture->Mip(), request.level,
            tile_offset, tile_count);
        reject != DStorageWriteReject::None) {
        impl.fail_request(DStorageErrorCode::OutOfRange,
                          static_cast<int64_t>(reject), tag_value,
                          luisa::format("DStorage sparse tile box is rejected: {}.",
                                        dstorage_write_reject_name(reject)));
        return false;
    }
    // The requested storage must describe exactly the native copyable row of the
    // mip (same cross-check as the dense texture path), otherwise a hand-built
    // tile source would describe different bytes than the tile holds.
    {
        D3D12_RESOURCE_DESC desc = texture->GetResource()->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        UINT rows = 0u;
        UINT64 row_size = 0u;
        UINT64 total = 0u;
        auto subresource = texture->Dimension() == TextureDimension::Tex3D
                               ? dxdl_subresource(texture, request.level, 0u)
                               : dxdl_subresource(texture, request.level, 0u);
        impl.device->device->GetCopyableFootprints(
            &desc, subresource, 1u, 0u, &footprint, &rows, &row_size, &total);
        auto expected_row = dstorage_texture_tight_row_pitch(source.request.storage,
                                                             extent.x);
        if (row_size != expected_row) {
            impl.fail_request(
                DStorageErrorCode::Unsupported, 0, tag_value,
                luisa::format("DStorage sparse tile storage row of {} byte(s) does not "
                              "match the native copyable row of {} byte(s).",
                              expected_row, row_size));
            return false;
        }
    }
// Residency test and proof acquisition are one atomic step under the
  // residency lock: a concurrent unmap either happens before (the test fails)
  // or waits for this proof to retire after GPU consumption.  The proof retains the
  // *shared* proof state (never the wrapper), so destroying the frontend resource
  // right after this submission cannot leave it dangling.
  std::shared_ptr<SparseResidencyProofState> proof_state;
  if (!texture->try_acquire_download_proof(tile_offset, tile_count,
                                           request.level, proof_state)) {
      impl.fail_request(DStorageErrorCode::Unsupported, 0, tag_value,
                        "DStorage sparse download requires every source tile to "
                        "be mapped; an unmapped tile is never read implicitly.");
      return false;
  }
  auto proof = std::make_shared<DxdlSparseProof>();
  proof->state = std::move(proof_state);
    auto tight_row = dstorage_texture_tight_row_pitch(source.request.storage,
                                                      tile_shape.x);
    auto tile_rows = dstorage_texture_row_count(source.request.storage,
                                               tile_shape.y);
    auto tile_slices = std::max<uint32_t>(tile_shape.z, 1u);
    auto tile_row_pitch = tight_row;
    auto ordinal = size_t{0u};
    for (uint32_t z = 0u; z < tile_count.z; ++z) {
        for (uint32_t y = 0u; y < tile_count.y; ++y) {
            for (uint32_t x = 0u; x < tile_count.x; ++x, ++ordinal) {
                auto tile_x = tile_offset.x + x;
                auto tile_y = tile_offset.y + y;
                auto tile_z = tile_offset.z + z;
                auto tile_origin = uint3{tile_x * tile_shape.x,
                                         tile_y * tile_shape.y,
                                         tile_z * tile_shape.z};
                auto remain = uint3{extent.x > tile_origin.x ? extent.x - tile_origin.x : 0u,
                                    extent.y > tile_origin.y ? extent.y - tile_origin.y : 0u,
                                    extent.z > tile_origin.z ? extent.z - tile_origin.z : 0u};
                DxdlSparseClip clip{};
                clip.rows = static_cast<uint32_t>(dstorage_texture_row_count(
                    source.request.storage, std::min(tile_shape.y, remain.y)));
                clip.depth = std::min(tile_shape.z, remain.z);
                clip.row_bytes = dstorage_texture_tight_row_pitch(
                    source.request.storage, std::min(tile_shape.x, remain.x));
                if (clip.rows == 0u || clip.depth == 0u || clip.row_bytes == 0u) {
                    impl.fail_request(DStorageErrorCode::OutOfRange, 0, tag_value,
                                      "DStorage sparse edge tile clips to zero "
                                      "texels.");
                    return false;
                }
                if (!emit_sparse_tile(texture, request.level,
                                      uint3{tile_x, tile_y, tile_z}, clip,
                                      tile_row_pitch,
                                      static_cast<size_t>(tile_rows),
                                      dst, ordinal * dstorage_sparse_tile_size,
                                      op, proof)) {
                    return false;
                }
                (void)tile_slices;
            }
        }
    }
    return true;
}

bool DxDownloadEngine::Impl::Encoder::encode_write(
    const DStorageWriteCommand::Source &source,
    const DStorageWriteCommand::Destination &destination,
    DStorageTextureDownloadMode mode, bool flush, uint64_t cancellation_tag) noexcept {
    if (cancelled(cancellation_tag)) {
        // A cancelled request retires without touching its destination, but an
        // append receipt is a completion token: it must reach a terminal state
        // instead of leaving the caller polling `Pending` forever.
        if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
            if (append->receipt != nullptr) { (void)append->receipt->set_failed(); }
        }
        impl.report_error(DStorageErrorCode::Cancelled, 0, cancellation_tag,
                          "DirectStorage download request was cancelled.");
        return true;
    }
    if (mode == DStorageTextureDownloadMode::HostImageCopy) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, cancellation_tag,
                          "DStorageTextureDownloadMode::HostImageCopy is not "
                          "available on DirectX.");
        return false;
    }
    DStorageFileImpl *file = nullptr;
    DxdlResolvedDestination dst{};
    DStorageWriteDestinationState state{};
    luisa::shared_ptr<DStorageFileControl> control;
    luisa::shared_ptr<DStorageAppendReceipt> receipt;
    // One DStorage write descriptor is being encoded (a batch contributes one per
    // request, the same way the frontend counts them).
    dxdl_count_add(impl.counters.descriptors);
    if (!dxdl_resolve_destination(impl.ext, destination, file, dst, state,
                                  control, receipt)) {
        impl.fail_request(DStorageErrorCode::Unsupported, 0, cancellation_tag,
                          "DStorage write destination cannot be resolved (missing "
                          "control block, unknown host range or non-writable "
                          "usage).");
        return false;
    }
    std::shared_ptr<DxdlFileRetain> file_token;
    std::shared_ptr<DxdlHostRetain> host_token;
    if (file != nullptr) {
        file->retain();
        file_token = std::make_shared<DxdlFileRetain>();
        file_token->file = file;
    }
    if (dst.owned && dst.retained) {
        // `resolve_download_host_range` already took the reference *under the
        // pinned-range lock*, in the same critical section that resolved the
        // pointer/resource: there is no resolve -> unlock -> retain window in which
        // a concurrent `free_host_memory_handle()` could free the block and let an
        // unrelated allocation reuse the handle value.  The RAII token below gives
        // that one reference back exactly once, on every path (including the early
        // errors further down).
        host_token = std::make_shared<DxdlHostRetain>();
        host_token->ext = impl.ext;
        host_token->handle = dst.handle;
    }
    DStorageWritePlan plan{};
    auto reject = cursor.plan_write(source, destination, state, plan);
    if (reject != DStorageWriteReject::None) {
        auto code = reject == DStorageWriteReject::DestinationTooSmall ||
                            reject == DStorageWriteReject::FixedBeyondCommitted ||
                            reject == DStorageWriteReject::DestinationOffsetOverflow ||
                            reject == DStorageWriteReject::SparseTileOutOfRange
                        ? DStorageErrorCode::OutOfRange
                        : DStorageErrorCode::Unsupported;
        impl.fail_request(code, static_cast<int64_t>(reject), cancellation_tag,
                          luisa::format("DStorage write is rejected before "
                                        "submission: {}.",
                                        dstorage_write_reject_name(reject)));
        return false;
    }
    if (plan.no_op) {
        // A zero-byte request transfers nothing, but a zero-byte *append* still
        // exists to publish an ordered receipt: it reserves the (empty) range and
        // completes the receipt, and a requested flush still runs.
        auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination);
        if (append == nullptr) {
            if (!flush || file == nullptr) { return true; }
            // A zero-byte *fixed* write with FlushOnCompletion still has to
            // publish an ordered flush of the handle (the append path below did
            // this, the fixed path silently dropped it).
            auto op = std::make_shared<DxdlOperation>();
            op->file = file;
            op->control = control;
            op->cancellation_tag = cancellation_tag;
            batch.ops.emplace_back(op);
            op->file_retain = file_token;
            op->host_retain = host_token;
            DxdlStage flush_stage{};
            flush_stage.kind = DxdlStage::Kind::Flush;
            flush_stage.op = op;
            flush_stage.file = file;
            flush_stage.cancellation_tag = cancellation_tag;
            batch.stages.emplace_back(std::move(flush_stage));
            ++requests;
            impl.pending_requests.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        if (file == nullptr) { return true; }
        auto reservation = append->control->reserve_append(0u);
        dxdl_count_add(impl.counters.append_reservations);
        if (!reservation.ok()) {
            (void)append->receipt->set_failed();
            impl.fail_request(DStorageErrorCode::IoError, 0, cancellation_tag,
                              "DStorage empty append could not reserve its range.");
            return false;
        }
        (void)append->receipt->set_reserved(reservation.offset_bytes);
        auto accounting_retired = luisa::make_shared<std::atomic_bool>(false);
        auto sequence = file->begin_growth(reservation.frontier_after,
                                           append->control, append->receipt,
                                           accounting_retired);
        if (sequence == DStorageFileImpl::invalid_growth_sequence) {
            file->report_growth_failure();
            (void)append->receipt->set_failed();
            impl.fail_request(DStorageErrorCode::IoError, 0, cancellation_tag,
                              "DStorage empty append on a growth-poisoned handle.");
            return false;
        }
        auto op = std::make_shared<DxdlOperation>();
        op->poisons_growth = true;
        op->file = file;
        op->control = append->control;
        op->receipt = append->receipt;
        op->accounting_retired = std::move(accounting_retired);
        op->cancellation_tag = cancellation_tag;
        batch.ops.emplace_back(op);
        op->file_retain = file_token;
        op->host_retain = host_token;
        DxdlStage commit{};
        commit.kind = DxdlStage::Kind::CommitGrowth;
        commit.op = op;
        commit.file = file;
        commit.growth_sequence = sequence;
        commit.cancellation_tag = cancellation_tag;
        batch.stages.emplace_back(std::move(commit));
        if (flush) {
            DxdlStage flush_stage{};
            flush_stage.kind = DxdlStage::Kind::Flush;
            flush_stage.op = op;
            flush_stage.file = file;
            flush_stage.cancellation_tag = cancellation_tag;
            batch.stages.emplace_back(std::move(flush_stage));
        }
        ++requests;
        impl.pending_requests.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    size_t data_offset = plan.data_offset_bytes;
    size_t frontier = 0u;
    size_t zero_offset = 0u;
    size_t zero_size = 0u;
    uint64_t growth_sequence = dxdl_no_sequence;
    luisa::shared_ptr<std::atomic_bool> growth_accounting_retired;
    if (plan.grows) {
        auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination);
        auto reservation = append != nullptr
                               ? control->reserve_append(plan.data_size_bytes)
                               : control->reserve_positioned(plan.data_offset_bytes,
                                                             plan.data_size_bytes);
        if (!reservation.ok()) {
            if (receipt != nullptr) { (void)receipt->set_failed(); }
            auto code = reservation.status == DStorageFileControl::Reservation::Status::GrowthFailed
                            ? DStorageErrorCode::IoError
                            : DStorageErrorCode::OutOfRange;
            impl.fail_request(code, static_cast<int64_t>(reservation.status),
                              cancellation_tag,
                              "DStorage growing write could not reserve its range.");
            return false;
        }
        if (append != nullptr) {
            dxdl_count_add(impl.counters.append_reservations);
        }
        data_offset = reservation.offset_bytes;
        frontier = reservation.frontier_after;
        zero_offset = reservation.fill_begin_bytes();
        zero_size = reservation.fill_size_bytes();
        if (append != nullptr &&
            !append->receipt->set_reserved(data_offset)) {
            (void)append->receipt->set_failed();
            file->report_growth_failure();
            impl.fail_request(DStorageErrorCode::Unsupported, 0, cancellation_tag,
                              "DStorage append receipt was already reserved; the "
                              "request is rejected.");
            return false;
        }
        growth_accounting_retired = luisa::make_shared<std::atomic_bool>(false);
        growth_sequence = file->begin_growth(frontier, control, receipt,
                                             growth_accounting_retired);
        if (growth_sequence == DStorageFileImpl::invalid_growth_sequence) {
            // The receipt is already `Reserved` at this point: it has to reach a
            // terminal state, or a caller polling it would wait forever.
            if (receipt != nullptr) { (void)receipt->set_failed(); }
            file->report_growth_failure();
            impl.fail_request(DStorageErrorCode::IoError, 0, cancellation_tag,
                              "DStorage growth of this handle already failed; the "
                              "request is rejected instead of being written.");
            return false;
        }
    }
    // `page_aligned_io` is a caller promise, not a hint: a violating request is
    // reported instead of being rounded or served unaligned.  The offset check
    // uses the *reserved* offset: an append takes its position from the shared
    // frontier, so the planned offset (observed while planning) may differ from
    // the one actually written.
    if (impl.page_aligned_io) {
        constexpr size_t page = 4096u;
        auto aligned = data_offset % page == 0u &&
                       plan.data_size_bytes % page == 0u;
        if (auto buffer_source = luisa::get_if<DStorageWriteCommand::BufferSource>(&source)) {
            aligned = aligned && buffer_source->offset_bytes % page == 0u &&
                      buffer_source->size_bytes % page == 0u;
        }
        if (!aligned) {
            // The reservation and growth sequence already exist when the actual
            // append offset is known. Fail both terminals and poison later growth;
            // otherwise this unfinished sequence blocks the commit prefix forever.
            if (plan.grows) {
                if (receipt != nullptr) { (void)receipt->set_failed(); }
                file->report_growth_failure();
            }
            impl.fail_request(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                              "DStorage page_aligned_io request has an offset or "
                              "size that is not a 4 KiB multiple.");
            return false;
        }
    }
    if (dst.kind == DxdlResolvedDestination::Kind::File) {
        dst.file_base = data_offset;
        dst.size_bytes = plan.data_size_bytes;
    }
    auto op = std::make_shared<DxdlOperation>();
    op->poisons_growth = plan.grows;
    op->file = file;
    op->control = control;
    op->receipt = receipt;
    op->accounting_retired = std::move(growth_accounting_retired);
    op->cancellation_tag = cancellation_tag;
    batch.ops.emplace_back(op);
    op->file_retain = file_token;
    op->host_retain = host_token;
    if (plan.grows) {
        DxdlStage prepare{};
        prepare.kind = DxdlStage::Kind::PrepareCapacity;
        prepare.op = op;
        prepare.file = file;
        prepare.frontier = frontier;
        prepare.cancellation_tag = cancellation_tag;
        batch.stages.emplace_back(std::move(prepare));
        if (zero_size != 0u) {
            DxdlStage fill{};
            fill.kind = DxdlStage::Kind::ZeroFill;
            fill.op = op;
            fill.file = file;
            fill.file_offset = zero_offset;
            fill.bytes = zero_size;
            fill.cancellation_tag = cancellation_tag;
            batch.stages.emplace_back(std::move(fill));
        }
    }
    auto ok = luisa::visit(
        [&]<typename T>(T const &s) noexcept -> bool {
            if constexpr (std::is_same_v<T, DStorageWriteCommand::BufferSource>) {
                return encode_buffer_source(s, dst, op);
            } else if constexpr (std::is_same_v<T, DStorageWriteCommand::TextureSource>) {
                return encode_texture_source(s, dst, op);
            } else if constexpr (std::is_same_v<T, DStorageWriteCommand::MultiSubresourceTextureSource>) {
                return encode_multi_subresource_source(s, dst, op);
            } else if constexpr (std::is_same_v<T, DStorageWriteCommand::SparseTileSource>) {
                return encode_sparse_source(s, dst, op);
            } else {
                static_assert(!std::is_same_v<T, T>, "unhandled DStorage write source");
            }
        },
        source);
    if (!ok) {
        if (op->mark_failed()) {
            if (plan.grows) {
                file->report_growth_failure();
            } else if (receipt != nullptr) {
                (void)receipt->set_failed();
            }
        }
        return false;
    }
    if (plan.grows) {
        DxdlStage commit{};
        commit.kind = DxdlStage::Kind::CommitGrowth;
        commit.op = op;
        commit.file = file;
        commit.growth_sequence = growth_sequence;
        commit.cancellation_tag = cancellation_tag;
        batch.stages.emplace_back(std::move(commit));
    }
    if (flush) {
        if (file == nullptr) {
            impl.fail_request(DStorageErrorCode::Unsupported, 0, cancellation_tag,
                              "FlushOnCompletion needs a file destination.");
            return false;
        }
        DxdlStage flush_stage{};
        flush_stage.kind = DxdlStage::Kind::Flush;
        flush_stage.op = op;
        flush_stage.file = file;
        flush_stage.cancellation_tag = cancellation_tag;
        batch.stages.emplace_back(std::move(flush_stage));
    }
      ++requests;
      bytes += plan.data_size_bytes;
      impl.pending_requests.fetch_add(1u, std::memory_order_relaxed);
      impl.pending_bytes.fetch_add(plan.data_size_bytes, std::memory_order_relaxed);
      return true;
  }

// ---------------------------------------------------------------------------
// Public engine API
// ---------------------------------------------------------------------------

uint64_t DxDownloadEngine::Impl::execute(
    const luisa::vector<luisa::compute::DStorageCommand> &commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept {
    // Only the encoder lock is timed (two clock reads per *submission*, never per
    // byte or per record): it is the one lock a submitter waits on in a steady
    // stream, so its wait/hold time is what the "submitter wait" split reports.
    auto lock_begin = std::chrono::steady_clock::now();
    std::unique_lock encode_lock{encode_mtx};
    auto lock_acquired = std::chrono::steady_clock::now();
    dxdl_count_add(counters.lock_wait_microseconds,
                   dxdl_elapsed_us(lock_begin, lock_acquired));
    auto frame = frame_counter.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    last_frame.store(frame, std::memory_order_release);
    Encoder encoder{*this};
    {
        std::lock_guard rule_lock{error_mtx};
        for (auto &&rule : cancel_rules) { encoder.cancel_rules.emplace_back(rule); }
    }
    for (auto const &command : commands) {
        switch (luisa::compute::dstorage_command_kind(command)) {
            case luisa::compute::DStorageCommandKind::Write: {
                auto const &write = luisa::get<luisa::compute::DStorageWriteCommand>(command);
                (void)encoder.encode_write(write.source(), write.destination(),
                                           write.texture_download_mode(),
                                           write.flush_on_completion(),
                                           write.cancellation_tag());
            } break;
            case luisa::compute::DStorageCommandKind::WriteBatch: {
                auto const &batch = luisa::get<luisa::compute::DStorageWriteBatchCommand>(command);
                auto flush = batch.flush_on_completion();
                for (auto &&desc : batch.requests()) {
                    (void)encoder.encode_write(
                        desc.source, desc.destination, desc.texture_download_mode,
                        flush || desc.flush_on_completion(),
                        batch.cancellation_tag());
                }
            } break;
            case luisa::compute::DStorageCommandKind::Read:
            case luisa::compute::DStorageCommandKind::ReadBatch:
                // A Download stream never accepts a read: the directions have separate
                // native queues and there is no mixed-direction contract.
                fail_request(DStorageErrorCode::Unsupported, 0, 0u,
                             "A DStorage read command cannot be submitted to a Download "
                             "stream; create a separate Upload stream.");
                break;
        }
    }
    dxdl_count_add(counters.commands, static_cast<uint64_t>(commands.size()));
    auto boundary_sequence = encoder.submit_frame(frame, std::move(funcs));
    dxdl_count_add(counters.lock_hold_microseconds,
                   dxdl_elapsed_us(lock_acquired, std::chrono::steady_clock::now()));
    // The serial diagnostic schedule has to retire this submission before the next
    // one records GPU copies.  The wait is taken *after* `encode_mtx` is released:
    // a callback that re-enters this stream would otherwise block on the encoder
    // lock while the coordinator (which has to run that callback before the
    // publication watermark advances) is the only thread that could release it.
    encode_lock.unlock();
    if (serial_schedule) { wait_publication(boundary_sequence); }
    return frame;
}

void DxDownloadEngine::Impl::complete(uint64_t frame) noexcept {
    // A callback that runs on the publication worker may call `synchronize()`:
    // waiting for a later publication of the very queue it is draining would
    // deadlock, and clearing the frame history would race the live backlog.  The
    // current publication's stages already finished at this point, so the
    // re-entrant call is a no-op completion of the work it can observe.
    if (coordinator.joinable() &&
        std::this_thread::get_id() == coordinator.get_id()) {
        return;
    }
    // A wait recorded after the last submission has no following dispatch to be
    // applied by: apply it here and wait for it, so `wait_event(producer);
    // synchronize();` really blocks until the producer completed.
    {
        std::lock_guard lck{encode_mtx};
        if (!pending_waits.empty()) {
            apply_pending_waits();
            auto value = copy_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            if (FAILED(copy_queue->Signal(copy_fence.Get(), value))) {
                report_error(DStorageErrorCode::DeviceError, 0u, 0u,
                             "DirectX download: cannot signal the trailing wait "
                             "fence.");
            } else {
                (void)wait_fence_unbounded(copy_fence.Get(), value);
            }
        }
    }
    uint64_t target = 0u;
    {
        std::lock_guard lck{pub_mtx};
        if (frame >= last_frame.load(std::memory_order_acquire)) {
            target = enqueued_sequence;
        } else {
            for (auto &&entry : frame_history) {
                if (entry.first <= frame && entry.second > target) {
                    target = entry.second;
                }
            }
        }
    }
    if (target != 0u) {
        std::unique_lock lck{pub_mtx};
        pub_done_cv.wait(lck, [this, target] {
            return published_sequence >= target;
        });
    }
    if (frame >= last_frame.load(std::memory_order_acquire)) {
        std::lock_guard lck{pub_mtx};
        frame_history.clear();
        // Complete() is the documented point where the cancellation state of the
        // stream is cleared: a rule must not silently keep retiring *later*
        // requests for the rest of the stream's life.
        std::lock_guard rule_lock{error_mtx};
        cancel_rules.clear();
    }
}

// ---------------------------------------------------------------------------
// Pimpl forwarding
// ---------------------------------------------------------------------------

DxDownloadEngine::DxDownloadEngine(
    Device *device, DStorageCommandQueue *queue, DxDStorageState *ext,
    const DStorageStreamOption &option, const DStorageConfig &config) noexcept
    : _impl{luisa::make_unique<Impl>(device, queue, ext, option, config)} {}

DxDownloadEngine::~DxDownloadEngine() noexcept = default;

bool DxDownloadEngine::valid() const noexcept { return _impl != nullptr && _impl->valid; }

const DxDownloadGeometry &DxDownloadEngine::geometry() const noexcept {
    return _impl->geometry;
}

DStorageStreamInfo DxDownloadEngine::info() const noexcept {
    DStorageStreamInfo info{};
    info.type = DStorageStreamType::Download;
    info.native_upload_stream_registered = false;
    info.native_download_stream_registered = false;
    info.effective_download_staging_buffer_size = _impl->geometry.budget_bytes;
    info.effective_download_queue_capacity = _impl->geometry.queue_capacity;
    info.effective_download_chunk_size = _impl->geometry.chunk_size;
    info.effective_download_ring_slots = _impl->geometry.ring_slots;
    info.effective_io_threads = _impl->geometry.io_threads;
    // This backend has no upload ring of its own; the readback ring is reported
    // through `effective_download_staging_buffer_size`, and the auxiliary staging
    // (bounce, zero source, assembled payloads) through the counters below, so the
    // effective staging size is never mistaken for the whole host footprint.
    info.effective_staging_buffer_size = 0u;
    if (!_impl->valid) {
        // A stream that failed to create reports nothing: its counters would be
        // indistinguishable from an idle stream's.
        return info;
    }
    info.counters_reported = true;
    info.schedule = _impl->serial_schedule
                        ? DStorageStreamSchedule::Serial
                        : DStorageStreamSchedule::Pipelined;
    // The only timeline evidence this engine has is a D3D12 fence: the readback COPY
    // fence for the GPU proof and the host publication fence/mirror.  The COPY queue
    // is not queried for timestamps and no GPU timestamps are collected, so no
    // valid-bit count is claimed.
    info.timestamp_source = DStorageTimestampSource::Fence;
    info.timestamp_valid_bits = 0u;
    // Which counters of this block are real: the bits are exactly the fields this
    // backend maintains, so a gate must ask `dstorage_counter_is_reported()` and
    // never read `counters_reported` as "every field is instrumented".
    info.counter_validity_mask = dxdl_counter_validity_mask();
    _impl->counters.snapshot(info.counters);
    // The injected-delay counters are owned by the I/O workers (a delay is only
    // counted where it really blocked a worker), so they are read from their own
    // storage instead of from the coordinator's copy.
    info.counters.delay_injections =
        _impl->delay_counter.injections.load(std::memory_order_relaxed);
    info.counters.injected_delay_microseconds =
        _impl->delay_counter.microseconds.load(std::memory_order_relaxed);
    // `peak_device_staging_bytes` stays 0 (and is not marked as valid) because this
    // engine allocates no device-local staging: the readback ring is a READBACK
    // resource (reported as `peak_readback_bytes`) and the bounce/zero source are
    // host-visible UPLOAD resources (reported through `peak_pinned_bytes` together
    // with the assembled payloads).
    // A live sample of the auxiliary staging peak, so a caller that polls the info
    // while a large re-pitched payload is in flight sees it.  The write only raises a
    // monotonic atomic high-water mark, so sampling from a `const` query never
    // changes stream behaviour.
    auto live_scratch = _impl->live_scratch_bytes.load(std::memory_order_relaxed);
    if (live_scratch != 0u) {
        dxdl_count_peak(_impl->counters.peak_pinned_bytes,
                        _impl->aux_staging_bytes + live_scratch);
    }
    return info;
}

DStorageQueueStatus DxDownloadEngine::status() const noexcept {
    DStorageQueueStatus status{};
    status.pending_requests = _impl->pending_requests.load(std::memory_order_relaxed);
    status.pending_bytes = _impl->pending_bytes.load(std::memory_order_relaxed);
    status.available_slots = _impl->free_credits();
    return status;
}

bool DxDownloadEngine::has_error_handler() const noexcept {
    return _impl->has_error_handler.load(std::memory_order_acquire);
}

void DxDownloadEngine::set_error_callback(DStorageErrorCallback callback) noexcept {
    std::shared_ptr<DStorageErrorCallback> handler;
    if (callback) {
        handler = std::make_shared<DStorageErrorCallback>(std::move(callback));
    }
    std::lock_guard lck{_impl->error_mtx};
    _impl->error_callback = std::move(handler);
    _impl->has_error_handler.store(_impl->error_callback != nullptr,
                                   std::memory_order_release);
}

DStorageErrorRecord DxDownloadEngine::poll_last_error() noexcept {
    std::lock_guard lck{_impl->error_mtx};
    auto record = std::move(_impl->last_record);
    _impl->last_record = DStorageErrorRecord{};
    return record;
}

void DxDownloadEngine::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    std::lock_guard lck{_impl->error_mtx};
    _impl->cancel_rules.emplace_back(mask, value);
}

void DxDownloadEngine::wait(ID3D12Fence *fence, uint64_t value) noexcept {
    if (fence == nullptr) { return; }
    std::lock_guard lck{_impl->encode_mtx};
    auto completed = fence->GetCompletedValue();
    if (completed != std::numeric_limits<uint64_t>::max() && completed >= value) {
        return;
    }
    if (completed == std::numeric_limits<uint64_t>::max()) {
        // The removal sentinel reads as "already complete" but proves nothing: the
        // wait is not recorded (the request fails closed through the copy proof)
        // and the stream is flagged.
        _impl->mark_device_lost();
        return;
    }
    _impl->pending_waits.emplace_back(ComPtr<ID3D12Fence>{fence}, value);
    _impl->pending_wait_count.fetch_add(1u, std::memory_order_acq_rel);
}

void DxDownloadEngine::signal(ID3D12Fence *fence, uint64_t value) noexcept {
    if (fence == nullptr) { return; }
    auto publication = std::make_shared<DxdlPublication>();
    publication->is_signal = true;
    publication->signal_fence = fence;
    publication->signal_value = value;
    _impl->enqueue_host_boundary(std::move(publication));
}

void DxDownloadEngine::publish_event(const DxDownloadEventPublication &publication_info) noexcept {
    auto *evt = publication_info.event;
    if (evt == nullptr) { return; }
    // Hold the event until this publication ran: the frontend may destroy the
    // event handle right after queuing the signal (see `LCEvent::_ref_count`), and
    // a deferred publication still has to land.
    evt->retain();
    auto publication = std::make_shared<DxdlPublication>();
    publication->has_event = true;
    publication->event = evt;
    publication->event_value = publication_info.value;
    publication->event_mirror = publication_info.mirror_fence;
    publication->event_predecessor = publication_info.predecessor;
    _impl->enqueue_host_boundary(std::move(publication));
}

uint64_t DxDownloadEngine::execute(
    const luisa::vector<luisa::compute::DStorageCommand> &commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs) noexcept {
    return _impl->execute(commands, std::move(funcs));
}

void DxDownloadEngine::complete(uint64_t frame) noexcept { _impl->complete(frame); }

uint64_t DxDownloadEngine::last_frame() const noexcept {
    return _impl->last_frame.load(std::memory_order_acquire);
}

}// namespace lc::dx
