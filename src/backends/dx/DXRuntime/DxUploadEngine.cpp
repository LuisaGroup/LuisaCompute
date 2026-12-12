// Software host-staged upload engine of the DirectX backend.
//
// One `Upload` (or `AnySource`) DirectStorage stream owns exactly one of these.
// It replaces the Microsoft DirectStorage upload path with a backend-owned
// implementation: a bounded ring of CPU-writable UPLOAD-heap staging slots filled
// from positional `DStorageFileImpl::read_at` reads or from the caller's pinned
// memory, one D3D12 COPY queue that runs the recorded copies, and the
// engine-frame/native-frame bookkeeping that publishes events, runs callbacks and
// releases sources only after the exact submission using them retired.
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

#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/rhi/dstorage_write_plan.h>
#include <luisa/vstl/common.h>
#include <luisa/vstl/functional.h>

#include "../common/dstorage_gdeflate_cpu.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>

namespace lc::dx {
namespace {

/// Alignment of every staging-slot offset.  A placed texture footprint needs
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT` (512) inside the slot and a buffer
/// copy only 1, so the stricter value keeps the slot layout request-independent.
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
    // Slot geometry: budget/8 clamped to [4 KiB, 16 MiB], then a slot count in
    // [2, 16]; the slot size is reduced (never the count below two) when the
    // product would exceed the budget.
    auto slot_size = std::clamp<size_t>(budget / 8u, dx_upload_min_slot, dx_upload_max_slot);
    slot_size = (slot_size / dx_upload_min_slot) * dx_upload_min_slot;
    size_t slot_count = std::clamp<size_t>(budget / slot_size, 2u, 16u);
    while (slot_count > 2u && slot_size / dx_upload_min_slot * slot_count >
                                  budget / dx_upload_min_slot) {
        slot_size = std::max(dx_upload_min_slot, slot_size - dx_upload_min_slot);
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

    /// One persistent staging slot.  The allocator/list pair belongs to the slot,
    /// so a slot can only be reset after *its own* submission retired.
    struct Slot {
        ComPtr<ID3D12Resource> resource;
        std::byte *mapped{nullptr};
        size_t capacity{0u};
        uint64_t busy_fence{0u};
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        bool open{false};
    };
    luisa::vector<Slot> slots;
    /// Round-robin cursor of the slot ring.
    size_t next_slot{0u};
    static constexpr size_t no_slot = std::numeric_limits<size_t>::max();
    size_t current_slot{no_slot};
    size_t current_offset{0u};
    bool current_has_copy{false};

    /// One destination-resource state transition of the current submission.
    struct Transition {
        ID3D12Resource *resource{nullptr};
        uint32_t subresource{UINT32_MAX};
        D3D12_RESOURCE_STATES before{D3D12_RESOURCE_STATE_COMMON};
    };
    luisa::vector<Transition> transitions;

    /// Pending GPU waits (`wait()`), applied to the next submission.
    luisa::vector<std::pair<ComPtr<ID3D12Fence>, uint64_t>> pending_waits;
    std::mutex wait_mtx;

    /// Cancellation rules `(mask, value)`: a descriptor whose tag satisfies
    /// `(tag & mask) == value` is skipped and reported as `Cancelled`.
    luisa::vector<std::pair<uint64_t, uint64_t>> cancel_rules;
    std::mutex cancel_mtx;

    /// One engine frame whose retention/callbacks retire with `native_frame`.
    struct FrameRecord {
        uint64_t frame{0u};
        /// Highest submitted COPY-fence value of this frame (0 => host-only).
        uint64_t native_frame{0u};
        luisa::vector<DStorageFileImpl *> files;
        luisa::vector<uint64_t> host_allocs;
        luisa::vector<ComPtr<ID3D12Resource>> resources;
        luisa::vector<vstd::function<void()>> callbacks;
        luisa::vector<LCEvent const *> events;
        luisa::vector<uint64_t> event_values;
        uint32_t requests{0u};
        uint64_t bytes{0u};
        bool failed{false};
    };
    std::mutex frame_mtx;
    std::condition_variable frame_cv;
    /// Frames with a native submission, ascending; the front is the oldest.
    std::deque<FrameRecord> frames;
    /// `signal`/`add_event` publication records (not part of an engine frame).
    std::deque<FrameRecord> publications;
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

    [[nodiscard]] bool wait_fence(uint64_t value, bool ignore_stopping = false) noexcept;
    [[nodiscard]] bool acquire_slot() noexcept;
    void abort_submission() noexcept;
    [[nodiscard]] std::byte *reserve(size_t bytes, size_t &slot_out, size_t &offset_out) noexcept;
    [[nodiscard]] bool require_copy_dest(ID3D12Resource *resource, uint32_t subresource,
                                         D3D12_RESOURCE_STATES init_state) noexcept;
    /// Close, restore destination states, submit and signal.  Returns the new
    /// COPY-fence value (0 on failure).
    [[nodiscard]] uint64_t flush_submission() noexcept;
    /// Submit the pending GPU waits on the COPY queue.  Returns false on failure.
    [[nodiscard]] bool apply_pending_waits() noexcept;
    /// Signal `fences` on the COPY queue ordered behind prior submissions.
    [[nodiscard]] uint64_t submit_signals(luisa::span<ID3D12Fence *const> fences,
                                          luisa::span<const uint64_t> values) noexcept;

    void retain_file(DStorageFileImpl *file) noexcept;
    void retain_resource(ID3D12Resource *resource) noexcept;
    void release_record(FrameRecord &record) noexcept;
    void poison_and_release_record(FrameRecord &record) noexcept;

    void retire_loop() noexcept;
    void reap_completed() noexcept;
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
    if (!create_resources()) { return; }
    valid = true;
    retire_thread = std::thread{[this] { retire_loop(); }};
}

DxUploadEngine::Impl::~Impl() noexcept {
    stopping.store(true, std::memory_order_release);
    retire_cv.notify_all();
    if (retire_thread.joinable()) { retire_thread.join(); }
    // Drain every GPU submission before the slots, allocators, lists and native
    // resources are released.  `ignore_stopping = true` ensures we still wait for
    // in-flight GPU work even though `stopping` is already set.
    if (copy_fence != nullptr) {
        auto target = copy_submitted.load(std::memory_order_acquire);
        if (target != 0u) { (void)wait_fence(target, /*ignore_stopping=*/true); }
    }
    {
        std::lock_guard lck{frame_mtx};
        for (auto &record : frames) { poison_and_release_record(record); }
        frames.clear();
        for (auto &record : publications) { poison_and_release_record(record); }
        publications.clear();
    }
    for (auto &slot : slots) {
        if (slot.mapped != nullptr && slot.resource != nullptr) {
            slot.resource->Unmap(0u, nullptr);
            slot.mapped = nullptr;
        }
    }
    slots.clear();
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
    slots.resize(geometry.slot_count);
    auto desc = CD3DX12_RESOURCE_DESC::Buffer(geometry.slot_size);
    auto prop = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
    for (auto &slot : slots) {
        if (FAILED(device->device->CreateCommittedResource(
                &prop, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                IID_PPV_ARGS(slot.resource.GetAddressOf())))) {
            LUISA_WARNING("DirectX upload: cannot allocate a {} byte staging slot.",
                          geometry.slot_size);
            return false;
        }
        void *mapped = nullptr;
        if (FAILED(slot.resource->Map(0u, nullptr, &mapped)) || mapped == nullptr) {
            LUISA_WARNING("DirectX upload: cannot map a staging slot.");
            return false;
        }
        slot.mapped = static_cast<std::byte *>(mapped);
        slot.capacity = geometry.slot_size;
        if (FAILED(device->device->CreateCommandAllocator(
                D3D12_COMMAND_LIST_TYPE_COPY,
                IID_PPV_ARGS(slot.allocator.GetAddressOf())))) {
            LUISA_WARNING("DirectX upload: cannot create a COPY command allocator.");
            return false;
        }
        if (FAILED(device->device->CreateCommandList(
                0u, D3D12_COMMAND_LIST_TYPE_COPY, slot.allocator.Get(),
                nullptr, IID_PPV_ARGS(slot.list.GetAddressOf())))) {
            LUISA_WARNING("DirectX upload: cannot create a COPY command list.");
            return false;
        }
        // A fresh list is created open; close it so `acquire_slot()` always
        // resets a closed list.
        (void)slot.list->Close();
        slot.open = false;
    }
    return true;
}

bool DxUploadEngine::Impl::wait_fence(uint64_t value, bool ignore_stopping) noexcept {
    if (value == 0u) { return true; }
    auto *fence = copy_fence.Get();
    if (fence == nullptr) { return false; }
    for (;;) {
        auto completed = fence->GetCompletedValue();
        if (completed == std::numeric_limits<uint64_t>::max()) {
            device_lost.store(true, std::memory_order_release);
            LUISA_WARNING("DirectX upload: the staging fence ({}) reported device "
                          "removal (completed = {:#x}, want {}, device reason {:#x}); "
                          "the stream fails closed.",
                          static_cast<void *>(fence), completed, value,
                          static_cast<uint32_t>(device->device->GetDeviceRemovedReason()));
            return false;
        }
        if (completed >= value) { return true; }
        if (!ignore_stopping && stopping.load(std::memory_order_acquire)) { return false; }
        // Bounded sleep instead of a Win32 event: the retire thread polls the same
        // fence, so no wakeup can be lost.
        std::this_thread::sleep_for(std::chrono::microseconds(200u));
    }
}

void DxUploadEngine::Impl::abort_submission() noexcept {
    if (current_slot == no_slot) { return; }
    auto &slot = slots[current_slot];
    if (slot.open) {
        (void)slot.list->Close();
        slot.open = false;
    }
    current_slot = no_slot;
    current_offset = 0u;
    current_has_copy = false;
    transitions.clear();
}

bool DxUploadEngine::Impl::acquire_slot() noexcept {
    abort_submission();
    if (device_lost.load(std::memory_order_acquire)) { return false; }
    if (slots.empty()) { return false; }
    reap_completed();
    auto index = no_slot;
    for (size_t attempt = 0u; attempt < slots.size(); attempt++) {
        auto candidate = (next_slot + attempt) % slots.size();
        auto &slot = slots[candidate];
        if (slot.busy_fence == 0u || wait_fence(slot.busy_fence)) {
            index = candidate;
            break;
        }
    }
    if (index == no_slot) {
        LUISA_WARNING("DirectX upload: no staging slot retired in time.");
        return false;
    }
    auto &slot = slots[index];
    if (FAILED(slot.allocator->Reset()) ||
        FAILED(slot.list->Reset(slot.allocator.Get(), nullptr))) {
        LUISA_WARNING("DirectX upload: cannot reset a COPY command allocator/list.");
        return false;
    }
    slot.open = true;
    next_slot = (index + 1u) % slots.size();
    current_slot = index;
    current_offset = 0u;
    current_has_copy = false;
    transitions.clear();
    return true;
}

std::byte *DxUploadEngine::Impl::reserve(size_t bytes, size_t &slot_out,
                                         size_t &offset_out) noexcept {
    if (bytes == 0u || bytes > geometry.slot_size) {
        LUISA_WARNING("DirectX upload: a {} byte staged region does not fit the "
                      "{} byte slot size.",
                      bytes, geometry.slot_size);
        return nullptr;
    }
    auto aligned = align_up(bytes, staging_alignment);
    if (current_slot == no_slot || current_offset + aligned > slots[current_slot].capacity) {
        // Flush the slot being filled (the ring is what pipelines the copies) and
        // take the next retired one.
        if (current_has_copy) {
            if (flush_submission() == 0u) { return nullptr; }
        } else if (current_slot != no_slot) {
            abort_submission();
        }
        if (!acquire_slot()) { return nullptr; }
    }
    auto offset = current_offset;
    current_offset += aligned;
    slot_out = current_slot;
    offset_out = offset;
    return slots[current_slot].mapped + offset;
}

bool DxUploadEngine::Impl::require_copy_dest(ID3D12Resource *resource, uint32_t subresource,
                                             D3D12_RESOURCE_STATES init_state) noexcept {
    if (resource == nullptr) { return false; }
    // A transition must be recorded into an open list; the first copy of a
    // dispatch therefore acquires the first slot even before it reserves staging
    // space.
    if (current_slot == no_slot && !acquire_slot()) { return false; }
    for (auto const &entry : transitions) {
        if (entry.resource == resource && entry.subresource == subresource) { return true; }
    }
    if (!needs_explicit_transition(init_state)) {
        // Implicit promotion (see `needs_explicit_transition`): remember the
        // resource so the restore loop does not try to transition it back.
        transitions.emplace_back(Transition{resource, subresource, init_state});
        return true;
    }
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = subresource;
    barrier.Transition.StateBefore = init_state;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    slots[current_slot].list->ResourceBarrier(1u, &barrier);
    transitions.emplace_back(Transition{resource, subresource, init_state});
    return true;
}

uint64_t DxUploadEngine::Impl::flush_submission() noexcept {
    if (current_slot == no_slot) { return submission_max; }
    auto &slot = slots[current_slot];
    if (!slot.open) {
        current_slot = no_slot;
        current_offset = 0u;
        current_has_copy = false;
        transitions.clear();
        return submission_max;
    }
    // Restore every destination to the canonical state an ordinary stream leaves
    // behind, in reverse order of the transitions we recorded.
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
        slot.list->ResourceBarrier(1u, &barrier);
    }
    transitions.clear();
    auto value = copy_submitted.load(std::memory_order_relaxed) + 1u;
    auto close_hr = slot.list->Close();
    if (FAILED(close_hr)) {
        LUISA_WARNING("DirectX upload: cannot close the staging copy list (hr = {:#x}).",
                      static_cast<uint32_t>(close_hr));
        if (is_device_removed_hr(close_hr)) {
            device_lost.store(true, std::memory_order_release);
        }
        slot.open = false;
        current_slot = no_slot;
        current_offset = 0u;
        current_has_copy = false;
        fail_request(dstorage_classify_native_error(static_cast<int64_t>(close_hr)),
                     static_cast<int64_t>(close_hr), 0u,
                     "the D3D12 COPY command list of an upload could not be closed");
        abort_submission();
        return 0u;
    }
    // `ExecuteCommandLists` reports no HRESULT; a failed submission is observed
    // through the fence below and through the device-removal probe of the waits.
    ID3D12CommandList *lists[] = {slot.list.Get()};
    copy_queue->ExecuteCommandLists(1u, lists);
    auto signal_result = copy_queue->Signal(copy_fence.Get(), value);
    if (FAILED(signal_result)) {
        LUISA_WARNING("DirectX upload: cannot submit the staging copy list (hr = {:#x}).",
                      static_cast<uint32_t>(signal_result));
        if (is_device_removed_hr(signal_result)) {
            device_lost.store(true, std::memory_order_release);
        }
        slot.open = false;
        current_slot = no_slot;
        current_offset = 0u;
        current_has_copy = false;
        fail_request(dstorage_classify_native_error(static_cast<int64_t>(signal_result)),
                     static_cast<int64_t>(signal_result), 0u,
                     "the D3D12 COPY submission of an upload failed");
        abort_submission();
        return 0u;
    }
    slot.open = false;
    slot.busy_fence = value;
    copy_submitted.store(value, std::memory_order_release);
    has_unflushed_gpu_waits = false;
    submission_max = std::max(submission_max, value);
    if (recording != nullptr) {
        recording->native_frame = std::max(recording->native_frame, value);
    }
    current_slot = no_slot;
    current_offset = 0u;
    current_has_copy = false;
    return value;
}

bool DxUploadEngine::Impl::apply_pending_waits() noexcept {
    luisa::vector<std::pair<ComPtr<ID3D12Fence>, uint64_t>> waits;
    {
        std::lock_guard lck{wait_mtx};
        waits.swap(pending_waits);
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

void DxUploadEngine::Impl::retain_file(DStorageFileImpl *file) noexcept {
    if (file == nullptr || recording == nullptr) { return; }
    for (auto *retained : recording->files) {
        if (retained == file) { return; }
    }
    file->retain();
    recording->files.emplace_back(file);
}

void DxUploadEngine::Impl::retain_resource(ID3D12Resource *resource) noexcept {
    if (resource == nullptr || recording == nullptr) { return; }
    for (auto const &retained : recording->resources) {
        if (retained.Get() == resource) { return; }
    }
    recording->resources.emplace_back(resource);
}

void DxUploadEngine::Impl::release_record(FrameRecord &record) noexcept {
    for (auto *file : record.files) { file->release(); }
    record.files.clear();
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

void DxUploadEngine::Impl::retire_loop() noexcept {
    for (;;) {
        if (stopping.load(std::memory_order_acquire)) { return; }
        FrameRecord work{};
        bool has_work = false;
        bool is_frame = false;
        bool lost = false;
        std::deque<FrameRecord> lost_frames;
        std::deque<FrameRecord> lost_publications;
        {
            std::unique_lock lck{frame_mtx};
            auto probe_completed = [this]() noexcept -> uint64_t {
                return copy_fence != nullptr
                           ? copy_fence->GetCompletedValue()
                           : std::numeric_limits<uint64_t>::max();
            };
            auto ready = [this, &probe_completed]() noexcept {
                if (stopping.load(std::memory_order_acquire)) { return true; }
                auto completed = probe_completed();
                if (completed == std::numeric_limits<uint64_t>::max() ||
                    device_lost.load(std::memory_order_acquire)) {
                    return !frames.empty() || !publications.empty();
                }
                if (!frames.empty() && frames.front().native_frame <= completed) {
                    return true;
                }
                if (!publications.empty() &&
                    publications.front().native_frame <= completed &&
                    (frames.empty() ||
                     publications.front().native_frame < frames.front().native_frame)) {
                    return true;
                }
                return false;
            };
            if (!ready()) {
                retire_cv.wait_for(lck, std::chrono::microseconds(500u));
                continue;
            }
            if (stopping.load(std::memory_order_acquire)) { return; }
            auto completed = probe_completed();
            if (completed == std::numeric_limits<uint64_t>::max() ||
                device_lost.load(std::memory_order_acquire)) {
                device_lost.store(true, std::memory_order_release);
                lost_frames.swap(frames);
                lost_publications.swap(publications);
                lost = true;
            } else if (!frames.empty() && frames.front().native_frame <= completed) {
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
            for (auto &rec : lost_publications) {
                poison_and_release_record(rec);
            }
            inside_callback = false;
            frame_cv.notify_all();
            continue;
        }
        if (!has_work) { continue; }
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

void DxUploadEngine::Impl::reap_completed() noexcept {
    if (copy_fence == nullptr) { return; }
    auto completed = copy_fence->GetCompletedValue();
    if (completed == std::numeric_limits<uint64_t>::max()) {
        device_lost.store(true, std::memory_order_release);
    }
    // Wake the retire thread; it owns the actual release so the accounting is
    // single-threaded.
    retire_cv.notify_all();
}

void DxUploadEngine::Impl::publish_frame(FrameRecord &&record) noexcept {
    {
        std::lock_guard lck{frame_mtx};
        frames.emplace_back(std::move(record));
    }
    retire_cv.notify_all();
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
    size_t written = 0u;
    if (!dstorage_gdeflate::gdeflate_decompress(compressed_scratch.data(), src_size,
                                                decode_scratch.data(), uncompressed,
                                                written) ||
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
    // directly with no read-modify-write round trip.
    size_t consumed = 0u;
    while (consumed < bytes) {
        auto remaining = bytes - consumed;
        auto chunk = std::min(remaining, geometry.slot_size);
        size_t slot = 0u;
        size_t slot_offset = 0u;
        auto *staging = reserve(chunk, slot, slot_offset);
        if (staging == nullptr) {
            fail_request(DStorageErrorCode::DeviceError, 0, tag,
                         "cannot reserve staging space for a buffer upload");
            return false;
        }
        if (!read_source(src, consumed, staging, chunk)) {
            auto native_err =
                src.from_file && src.file != nullptr
                    ? static_cast<int64_t>(src.file->last_error.load(std::memory_order_acquire))
                    : 0;
            auto code = native_err != 0 ? dstorage_classify_native_error(native_err)
                                        : DStorageErrorCode::IoError;
            fail_request(code, native_err, tag,
                         luisa::format("cannot read {} byte(s) at source offset {}",
                                       chunk, consumed));
            return false;
        }
        if (!require_copy_dest(resource, UINT32_MAX, init_state)) {
            fail_request(DStorageErrorCode::DeviceError, 0, tag,
                         "cannot record the destination copy-barrier");
            return false;
        }
        slots[current_slot].list->CopyBufferRegion(
            resource, dst_offset + consumed,
            slots[slot].resource.Get(), slot_offset, chunk);
        current_has_copy = true;
        consumed += chunk;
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
    if (current_has_copy && flush_submission() == 0u) { return false; }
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
        if (!wait_fence(fence_val)) {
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
        if (!src.from_file) {
            aligned_base = src.memory + consumed;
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
        if (!src.from_file) {
            unpacked_base = src.memory + consumed;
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
            size_t slot = 0u;
            size_t slot_offset = 0u;
            auto *staging = reserve(run_bytes, slot, slot_offset);
            if (staging == nullptr) {
                fail_request(DStorageErrorCode::DeviceError, 0, tag,
                             "cannot reserve staging space for a texture upload");
                return false;
            }
            auto run_rel = static_cast<size_t>(z) * aligned_slice +
                           static_cast<size_t>(y) * aligned_pitch;
            if (stream_direct_from_file) {
                if (!read_source(src, consumed + run_rel, staging, run_bytes)) {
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
                std::memcpy(staging, aligned_base + run_rel, run_bytes);
            }
            // Acquire the destination transition AFTER `reserve()` so a slot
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
            D3D12_TEXTURE_COPY_LOCATION source_location{};
            source_location.pResource = slots[slot].resource.Get();
            source_location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source_location.PlacedFootprint.Offset = slot_offset;
            source_location.PlacedFootprint.Footprint.Format = dxgi_format;
            source_location.PlacedFootprint.Footprint.Width = copy_w;
            source_location.PlacedFootprint.Footprint.Height = footprint_h;
            source_location.PlacedFootprint.Footprint.Depth = 1u;
            source_location.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(dx_pitch);
            D3D12_TEXTURE_COPY_LOCATION dest_location{};
            dest_location.pResource = resource;
            dest_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dest_location.SubresourceIndex = level;
            slots[current_slot].list->CopyTextureRegion(
                &dest_location, box_offset[0],
                box_offset[1] + static_cast<UINT>(run_top),
                box_offset[2] + z,
                &source_location, nullptr);
            current_has_copy = true;
        }
    }
    consumed += needed;
    return true;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------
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
    // Pending GPU waits are ordered in front of everything this dispatch records.
    (void)apply_pending_waits();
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
    if (current_has_copy) { (void)flush_submission(); }
    abort_submission();
    recording = nullptr;
    // Order this frame behind everything submitted up to now (including earlier
    // GPU frames when this dispatch was host-only), so callbacks and
    // `completed_frame` always retire in strict FIFO frame order.
    record.native_frame = std::max(
        submission_max, copy_submitted.load(std::memory_order_acquire));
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
                retain_file(file);
            } else {
                if (source.handle == 0u) {
                    fail_request(DStorageErrorCode::Unsupported, 0, desc.tag,
                                 "the pinned-memory source handle is null");
                    source_ok = false;
                    return;
                }
                if (ext != nullptr) {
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
                } else {
                    src.memory = reinterpret_cast<std::byte const *>(source.handle) +
                                 source.offset_bytes;
                }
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

void DxUploadEngine::Impl::record_success(size_t bytes) noexcept {
    if (recording == nullptr) { return; }
    recording->requests++;
    recording->bytes += static_cast<uint64_t>(bytes);
}

void DxUploadEngine::Impl::complete(uint64_t frame) noexcept {
    if (frame == 0u) { return; }
    // A callback delivered by the retire thread cannot wait for its own
    // retirement; the submission it belongs to already retired when it runs.
    if (inside_callback) { return; }
    for (;;) {
        if (completed_frame.load(std::memory_order_acquire) >= frame) { break; }
        if (device_lost.load(std::memory_order_acquire)) { break; }
        if (stopping.load(std::memory_order_acquire)) { break; }
        std::unique_lock lck{frame_mtx};
        frame_cv.wait_for(lck, std::chrono::milliseconds(2u));
    }
    reap_completed();
    // Cancellation filters only live until the stream is fully synchronized,
    // exactly like the Vulkan stream.
    if (frame >= last_frame.load(std::memory_order_acquire)) {
        std::lock_guard lck{cancel_mtx};
        cancel_rules.clear();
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
            return;
        }
    }
    pending_waits.emplace_back(ComPtr<ID3D12Fence>{fence}, value);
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
}

void DxUploadEngine::Impl::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    if (mask == 0u) { return; }
    std::lock_guard lck{cancel_mtx};
    cancel_rules.emplace_back(mask, value);
}

luisa::compute::DStorageQueueStatus DxUploadEngine::Impl::status() const noexcept {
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
