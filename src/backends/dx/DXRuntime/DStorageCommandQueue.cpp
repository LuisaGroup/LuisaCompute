#include "DStorageCommandQueue.h"
#include <DXApi/LCEvent.h>
#include <DXApi/ext.h>
#include <luisa/core/logging.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/backends/ext/dstorage_cmd.h>
#include <Resource/SparseTexture.h>
#include <Resource/Buffer.h>
#include <Resource/TextureBase.h>
namespace lc::dx {
namespace {
namespace DStorageCommandQueue_detail {
[[nodiscard]] bool dstorage_is_read_command(luisa::compute::Command const *cmd) noexcept {
    return cmd->tag() == luisa::compute::Command::Tag::ECustomCommand &&
           static_cast<luisa::compute::CustomCommand const *>(cmd)->custom_cmd_uuid() ==
               luisa::to_underlying(luisa::compute::CustomCommandUUID::DSTORAGE_READ);
}
/// Publish `value` into `target` if it is larger (monotonic "last frame"
/// bookkeeping shared between the submitting thread and the callback thread).
/// Returns whether `target` actually changed.
bool dstorage_publish_max(std::atomic_uint64_t &target, uint64_t value) noexcept {
    auto prev = target.load(std::memory_order_relaxed);
    while (prev < value) {
        if (target.compare_exchange_weak(prev, value,
                                         std::memory_order_release,
                                         std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}
/// Whether `next` starts exactly where `base + offset` ends.
[[nodiscard]] bool dstorage_is_adjacent(void const *base, size_t offset, void const *next) noexcept {
    return reinterpret_cast<uintptr_t>(base) + offset == reinterpret_cast<uintptr_t>(next);
}
/// Chunk size used for *uncompressed* requests: a quarter of the staging ring
/// so DirectStorage can keep several staging entries in flight instead of
/// stop-and-go serializing one ring-sized request.  Clamped to [1 MiB, 16 MiB]
/// and never larger than the staging buffer itself (so a small staging buffer
/// is never split further than before).  `0` means "do not split".
[[nodiscard]] size_t dstorage_pipeline_chunk_size(size_t staging_bytes) noexcept {
    if (staging_bytes == 0u) { return 0u; }
    // 1 MiB keeps a 1 MiB staging buffer unsplit; 16 MiB pipelines a 64 MiB ring 4x.
    constexpr size_t kMinPipelineChunk = 1ull << 20;
    constexpr size_t kMaxPipelineChunk = 16ull << 20;
    auto quarter = staging_bytes / 4u;
    auto clamped = std::clamp(quarter, kMinPipelineChunk, kMaxPipelineChunk);
    return std::min(clamped, staging_bytes);
}
}  // namespace DStorageCommandQueue_detail
}// namespace

void dstorage_split_texture_region(
    luisa::compute::PixelStorage storage,
    uint32_t const *offset, uint32_t const *size,
    size_t staging_buffer_size,
    luisa::DefaultBlob<alignof(DStorageTextureSubRegion)> &result) noexcept {
    result.clear();
    if (size[0] == 0u || size[1] == 0u || size[2] == 0u) { return; }
    auto pitch = luisa::compute::dstorage_texture_row_pitch(storage, size[0]);
    // Number of rows (spanning whole planes when possible) that fit into one
    // staging buffer.  `staging_buffer_size == 0` means "do not split".
    auto max_rows = (staging_buffer_size == 0u || pitch == 0u)
                        ? std::numeric_limits<size_t>::max()
                        : std::max<size_t>(1u, staging_buffer_size / pitch);
    auto plane_rows = static_cast<size_t>(size[1]);
    uint32_t y = 0u;
    for (uint32_t z = 0u; z < size[2];) {
        if (plane_rows <= max_rows) {
            // Take as many whole planes as fit.
            auto planes = std::max<size_t>(1u, max_rows / std::max<size_t>(1u, plane_rows));
            auto take = static_cast<uint32_t>(
                std::min<size_t>(planes, static_cast<size_t>(size[2] - z)));
            DStorageTextureSubRegion r{};
            r.offset[0] = offset[0];
            r.offset[1] = offset[1];
            r.offset[2] = offset[2] + z;
            r.size[0] = size[0];
            r.size[1] = size[1];
            r.size[2] = take;
            r.source_bytes = pitch * plane_rows * take;
            result.append(&r, sizeof(r));
            z += take;
            y = 0u;
        } else {
            // Split the current plane by rows.
            auto take = static_cast<uint32_t>(
                std::min<size_t>(max_rows, plane_rows - y));
            DStorageTextureSubRegion r{};
            r.offset[0] = offset[0];
            r.offset[1] = offset[1] + y;
            r.offset[2] = offset[2] + z;
            r.size[0] = size[0];
            r.size[1] = take;
            r.size[2] = 1u;
            r.source_bytes = pitch * take;
            result.append(&r, sizeof(r));
            y += take;
            if (y == size[1]) {
                y = 0u;
                ++z;
            }
        }
    }
}

void DStorageCommandQueue::ExecuteThread() {
    auto PublishCompletion = [this](uint64_t frame) {
        bool changed = false;
        {
            // Publish under the mutex so a concurrent `Complete()` cannot miss
            // the wake-up (checked-then-wait pattern).
            std::lock_guard lck{_cb_mtx};
            changed = DStorageCommandQueue_detail::dstorage_publish_max(
                _executed_callback_frame, frame);
        }
        if (changed) { _cb_done_cv.notify_all(); }
    };
    auto ExecuteCallbacks = [&](CallbackWork &work) {
        // Wait for *this* submission's work on every native queue it used.
        if (work.file_fence > 0u && _file_fence) {
            device->wait_fence(_file_fence.Get(), work.file_fence);
        }
        if (work.memory_fence > 0u && _memory_fence) {
            device->wait_fence(_memory_fence.Get(), work.memory_fence);
        }
        for (auto &&f : work.funcs) {
            f();
        }
    };
    auto ExecuteEvent = [&](LCEvent const *evt, uint64_t value) {
        device->wait_fence(evt->fence(), value);
        {
            std::lock_guard lck(evt->event_mtx);
            const auto next_val = std::max<uint64_t>(
                value, evt->finished_event.load(std::memory_order_relaxed));
            evt->finished_event.store(next_val, std::memory_order_release);
        }
        evt->finished_event.notify_all();
        // Last touch of `evt`: give back the reference `AddEvent` took. It may
        // destroy the event, which is the retirement the frontend relies on.
        evt->release();
    };
    for (;;) {
        vstd::optional<CallbackEvent> work;
        {
            std::unique_lock lck{_cb_mtx};
            // Sleep instead of spinning: the submitting thread notifies us.
            _cb_cv.wait(lck, [this] {
                return !enabled.load(std::memory_order_acquire) ||
                       executedAllocators.length() != 0u;
            });
            work = executedAllocators.dequeue();
        }
        if (!work) {
            if (!enabled.load(std::memory_order_acquire)) { return; }
            continue;
        }
        auto frame = work->frame;
        auto value = work->value;
        work->evt.multi_visit(
            ExecuteCallbacks,
            [&](LCEvent const *evt) { ExecuteEvent(evt, value); });
        PublishCompletion(frame);
    }
}
void DStorageCommandQueue::AddEvent(LCEvent const *evt, uint64_t fenceIdx) {
    auto curFrame = ++lastFrame;
    // Hold the event until this callback has published into it: the frontend may
    // destroy the event right after queuing the signal (see `LCEvent::_ref_count`).
    evt->retain();
    {
        std::lock_guard lck{_cb_mtx};
        DStorageCommandQueue_detail::dstorage_publish_max(_last_callback_frame, curFrame);
        executedAllocators.enqueue(evt, curFrame, fenceIdx);
    }
    _cb_cv.notify_one();
}
uint64_t DStorageCommandQueue::Execute(
    vstd::span<const luisa::unique_ptr<luisa::compute::Command>> commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs) {
    uint64_t curFrame = 0u;
    uint64_t wait_file_fence = 0u;
    uint64_t wait_memory_fence = 0u;
    {
        std::lock_guard lck{exec_mtx};
        _prune_completed_waits_locked();
        auto [wait_fence, wait_value] = _resolve_wait_fence_locked();
        if (wait_fence != nullptr &&
            ((_file_queue && !_file_queue3) || (_memory_queue && !_memory_queue3))) {
            if (!_queue3_wait_warned) {
                _queue3_wait_warned = true;
                LUISA_WARNING(
                    "DirectStorage runtime does not expose IDStorageQueue3; "
                    "falling back to host fence wait for DirectStorage wait_event.");
            }
            device->wait_fence(wait_fence, wait_value);
            _pending_waits.clear();
            _wait_uncovered = false;
            wait_fence = nullptr;
            wait_value = 0u;
        }
        bool used_file = false;
        bool used_memory = false;
        // When a device-side fence wait is active, collect requests per native
        // queue and submit them via `IDStorageQueue3::EnqueueRequests` so the
        // GPU waits on the fence without stalling the host.  Chunk at half the
        // queue capacity so a large batch never fills the queue in one call.
        constexpr size_t kMaxEnqueueBatch = DSTORAGE_MAX_QUEUE_CAPACITY / 2u;
        vstd::vector<DSTORAGE_REQUEST> file_wait_reqs;
        vstd::vector<DSTORAGE_REQUEST> memory_wait_reqs;
        auto flush_wait_reqs = [&](ComPtr<IDStorageQueue3> &queue3,
                                   vstd::vector<DSTORAGE_REQUEST> &reqs) {
            if (reqs.empty()) { return; }
            // Wait before reading the source / claiming the process-global staging
            // buffer: otherwise a later-fenced request on another queue (e.g. a
            // fast memory queue) could occupy the shared staging buffer while
            // waiting on a fence that an earlier-fenced file queue must unblock.
            queue3->EnqueueRequests(
                reqs.data(),
                static_cast<UINT>(reqs.size()),
                wait_fence,
                wait_value,
                DSTORAGE_ENQUEUE_REQUEST_FLAG_FENCE_WAIT_BEFORE_SOURCE_ACCESS);
            reqs.clear();
        };
        auto enqueue_request = [&](DSTORAGE_REQUEST &request) {
            if (request.Options.SourceType == DSTORAGE_REQUEST_SOURCE_FILE) {
                if (!_file_queue) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "A file-sourced DirectStorage request was dispatched on a "
                        "memory-only stream. Create the stream with "
                        "DStorageStreamSource::FileSource or AnySource.");
                }
                used_file = true;
                _file_pending = true;
                if (wait_fence != nullptr) {
                    file_wait_reqs.emplace_back(request);
                    if (file_wait_reqs.size() >= kMaxEnqueueBatch) {
                        flush_wait_reqs(_file_queue3, file_wait_reqs);
                    }
                } else {
                    _file_queue->EnqueueRequest(&request);
                }
            } else {
                if (!_memory_queue) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "A memory-sourced DirectStorage request was dispatched on a "
                        "file-only stream. Create the stream with "
                        "DStorageStreamSource::MemorySource or AnySource.");
                }
                used_memory = true;
                _memory_pending = true;
                if (wait_fence != nullptr) {
                    memory_wait_reqs.emplace_back(request);
                    if (memory_wait_reqs.size() >= kMaxEnqueueBatch) {
                        flush_wait_reqs(_memory_queue3, memory_wait_reqs);
                    }
                } else {
                    _memory_queue->EnqueueRequest(&request);
                }
            }
        };
        auto check_staging = [&](size_t bytes, char const *what) {
            if (staging_buffer_size != 0u && bytes > staging_buffer_size) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION(
                    "DirectStorage request {} ({} byte(s)) exceeds the process-global "
                    "staging buffer size ({} byte(s)). Create the first DirectStorage "
                    "stream with a larger DStorageStreamOption::staging_buffer_size.",
                    what, bytes, staging_buffer_size);
            }
        };
        // Uncompressed buffer/memory copies are first *coalesced* into one
        // contiguous run and only then split into pipelined chunks.  Without
        // this, 1024 adjacent 4 KiB requests would become 1024 tiny native
        // requests (queue/notification overhead per request) instead of a
        // handful of 1..16 MiB ones.
        struct PendingRun {
            bool active{false};
            bool from_file{false};
            bool dst_is_buffer{true};
            IDStorageFile *file{nullptr};
            std::byte const *memory_base{nullptr};// base + src_offset of the run start
            size_t src_offset{0u};                // offset from the file start
            ID3D12Resource *dst_resource{nullptr};
            size_t dst_offset{0u};
            std::byte *dst_memory{nullptr};
            size_t total_bytes{0u};
        };
        PendingRun pending{};
        // Quarter-of-staging chunks keep several staging entries in flight.
        auto pipeline_chunk = DStorageCommandQueue_detail::dstorage_pipeline_chunk_size(staging_buffer_size);
        auto chunk_limit = pipeline_chunk == 0u ? std::numeric_limits<size_t>::max() : pipeline_chunk;
        auto flush_pending = [&]() {
            if (!pending.active || pending.total_bytes == 0u) {
                pending = PendingRun{};
                return;
            }
            // DirectStorage treats `UncompressedSize == 0` as "source size" for
            // uncompressed requests, which is exactly what we want here.
            DSTORAGE_REQUEST request{};
            if (pending.from_file) {
                request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                request.Source.File.Source = pending.file;
            } else {
                request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY;
            }
            if (pending.dst_is_buffer) {
                request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                request.Destination.Buffer.Resource = pending.dst_resource;
            } else {
                request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
            }
            size_t consumed = 0u;
            while (consumed < pending.total_bytes) {
                auto chunk = std::min(pending.total_bytes - consumed, chunk_limit);
                if (pending.from_file) {
                    request.Source.File.Offset = pending.src_offset + consumed;
                    request.Source.File.Size = chunk;
                } else {
                    request.Source.Memory.Source = pending.memory_base + consumed;
                    request.Source.Memory.Size = chunk;
                }
                if (pending.dst_is_buffer) {
                    request.Destination.Buffer.Offset = pending.dst_offset + consumed;
                    request.Destination.Buffer.Size = chunk;
                } else {
                    request.Destination.Memory.Buffer = pending.dst_memory + consumed;
                    request.Destination.Memory.Size = chunk;
                }
                enqueue_request(request);
                consumed += chunk;
            }
            pending = PendingRun{};
        };
        auto transfer_uncompressed = [&](bool dst_is_buffer,
                                         ID3D12Resource *dst_resource,
                                         size_t dst_offset,
                                         std::byte *dst_memory,
                                         size_t bytes,
                                         bool from_file,
                                         IDStorageFile *src_file,
                                         std::byte const *memory_base,
                                         size_t src_offset) {
            if (bytes == 0u) { return; }
            auto can_extend = pending.active &&
                              pending.from_file == from_file &&
                              pending.dst_is_buffer == dst_is_buffer;
            if (can_extend) {
                if (from_file) {
                    can_extend = pending.file == src_file &&
                                 pending.src_offset + pending.total_bytes == src_offset;
                } else {
                    can_extend = DStorageCommandQueue_detail::dstorage_is_adjacent(
                        pending.memory_base, pending.total_bytes, memory_base);
                }
            }
            if (can_extend) {
                if (dst_is_buffer) {
                    can_extend = pending.dst_resource == dst_resource &&
                                 pending.dst_offset + pending.total_bytes == dst_offset;
                } else {
                    can_extend = DStorageCommandQueue_detail::dstorage_is_adjacent(
                        pending.dst_memory, pending.total_bytes, dst_memory);
                }
            }
            if (can_extend) {
                pending.total_bytes += bytes;
                return;
            }
            flush_pending();
            pending.active = true;
            pending.from_file = from_file;
            pending.dst_is_buffer = dst_is_buffer;
            pending.file = src_file;
            pending.memory_base = memory_base;
            pending.src_offset = src_offset;
            pending.dst_resource = dst_resource;
            pending.dst_offset = dst_offset;
            pending.dst_memory = dst_memory;
            pending.total_bytes = bytes;
        };
        // Memory sources usually come from one pinned range: cache the lookup so
        // a batch of requests does not take the extension lock 1024 times.
        constexpr uint64_t kNoPinnedHandle = std::numeric_limits<uint64_t>::max();
        auto pinned_cache_handle = kNoPinnedHandle;
        size_t pinned_cache_size = 0u;
        for (auto &&i : commands) {
            if (!DStorageCommandQueue_detail::dstorage_is_read_command(i.get())) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION("Only DStorage commands are allowed in this stream.");
            }
            auto cmd = static_cast<luisa::compute::DStorageReadCommand const *>(i.get());
            auto compressed = cmd->is_compressed();
            auto transfer = cmd->effective_transfer_size();
            // ---- bind the source -------------------------------------------
            size_t src_offset = 0u;
            size_t src_size = 0u;
            bool from_file = false;
            std::byte const *memory_base = nullptr;
            IDStorageFile *src_file = nullptr;
            luisa::visit(
                [&]<typename T>(T const &s) {
                    src_offset = s.offset_bytes;
                    src_size = s.size_bytes;
                    if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::FileSource>) {
                        from_file = true;
                        if (s.handle == luisa::compute::invalid_resource_handle) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "DStorage file source is invalid (the file failed to open).");
                        }
                        auto file = reinterpret_cast<DStorageFileImpl *>(s.handle);
                        // Per-request bounds check against the real file size
                        // (mirrors the reference implementation).
                        LUISA_ASSERT(src_offset <= file->size_bytes &&
                                         src_size <= file->size_bytes - src_offset,
                                     "DStorage file source out of range: offset {} + size {} "
                                     "exceeds file size {}.",
                                     src_offset, src_size, file->size_bytes);
                        src_file = file->file.Get();
                    } else {
                        auto base = reinterpret_cast<std::byte const *>(s.handle);
                        if (base == nullptr) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "DStorage memory source is null (the pinned-memory handle "
                                "is invalid).");
                        }
                        if (_ext != nullptr) {
                            size_t pinned = 0u;
                            if (pinned_cache_handle == s.handle) {
                                pinned = pinned_cache_size;
                            } else {
                                pinned = _ext->pinned_memory_size(s.handle);
                                pinned_cache_handle = s.handle;
                                pinned_cache_size = pinned;
                            }
                            if (pinned != 0u) {
                                LUISA_ASSERT(src_offset <= pinned &&
                                                 src_size <= pinned - src_offset,
                                             "DStorage memory source out of range: offset {} + "
                                             "size {} exceeds the pinned range {}.",
                                             src_offset, src_size, pinned);
                            }
                        }
                        memory_base = base + src_offset;
                    }
                },
                cmd->source());
            auto init_request = [&]() {
                DSTORAGE_REQUEST req{};
                if (compressed) {
                    req.Options.CompressionFormat =
                        DSTORAGE_COMPRESSION_FORMAT::DSTORAGE_COMPRESSION_FORMAT_GDEFLATE;
                }
                if (from_file) {
                    req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                    req.Source.File.Source = src_file;
                } else {
                    req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY;
                    req.Source.Memory.Source = memory_base;
                }
                return req;
            };
            auto set_source_chunk = [&](DSTORAGE_REQUEST &req, size_t consumed, size_t bytes) {
                if (from_file) {
                    req.Source.File.Offset = src_offset + consumed;
                    req.Source.File.Size = bytes;
                } else {
                    req.Source.Memory.Source = memory_base + consumed;
                    req.Source.Memory.Size = bytes;
                }
            };

            // ---- bind the destination and emit requests ---------------------
            luisa::visit(
                [&]<typename T>(T const &dst) {
                    if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::BufferRequest>) {
                        auto *buffer = reinterpret_cast<Buffer *>(dst.handle);
                        if (compressed) {
                            flush_pending();
                            auto request = init_request();
                            // Compressed requests are *not* byte-sliceable: the
                            // source is one contiguous compressed blob and the
                            // destination gets the whole decompressed payload.
                            // `UncompressedSize` is the number of bytes written,
                            // so `Destination.Buffer.Size` is that same value
                            // ("number of bytes to write to the destination").
                            auto uncompressed = dst.size_bytes;
                            check_staging(uncompressed, "uncompressed size");
                            check_staging(src_size, "source size");
                            request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                            request.Destination.Buffer.Resource = buffer->GetResource();
                            request.Destination.Buffer.Offset = dst.offset_bytes;
                            request.Destination.Buffer.Size = uncompressed;
                            request.UncompressedSize = static_cast<UINT32>(uncompressed);
                            set_source_chunk(request, 0u, src_size);
                            enqueue_request(request);
                        } else {
                            transfer_uncompressed(
                                true, buffer->GetResource(), dst.offset_bytes, nullptr,
                                transfer, from_file, src_file, memory_base, src_offset);
                        }
                    } else if constexpr (std::is_same_v<T, luisa::compute::DStorageReadCommand::TextureRequest>) {
                        flush_pending();
                        auto request = init_request();
                        auto required = cmd->required_source_size_bytes();
                        auto *tex = reinterpret_cast<TextureBase *>(dst.handle);
                        auto region = luisa::make_uint3(dst.size[0], dst.size[1], dst.size[2]);
                        // DirectStorage requires the source to be the D3D12
                        // "copyable footprint" of the region, i.e. rows padded
                        // to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256 bytes).
                        // `dstorage_texture_source_size` derives that pitch
                        // from the row (`align(width * pixel_size, 256)`), which
                        // D3D12 also uses for the subresource layout, so no
                        // extra pitch check is needed here.  This is exactly
                        // what the old `CalcAlign(tex_size / row_count, 256)`
                        // computed.
                        auto padded = luisa::compute::dstorage_texture_source_size(dst.storage, region);
                        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION;
                        request.Destination.Texture.Resource = tex->GetResource();
                        request.Destination.Texture.SubresourceIndex = dst.level;
                        if (compressed) {
                            check_staging(src_size, "compressed source size");
                            check_staging(padded, "uncompressed size");
                            request.Destination.Texture.Region = D3D12_BOX{
                                dst.offset[0], dst.offset[1], dst.offset[2],
                                dst.offset[0] + dst.size[0],
                                dst.offset[1] + dst.size[1],
                                dst.offset[2] + dst.size[2]};
                            request.UncompressedSize = static_cast<UINT32>(padded);
                            set_source_chunk(request, 0u, src_size);
                            enqueue_request(request);
                        } else {
                            if (src_size < required) [[unlikely]] {
                                LUISA_ERROR_WITH_LOCATION(
                                    "DStorage texture source is too small: {} byte(s) available, "
                                    "but the pitch-aligned layout of a {}x{}x{} region needs {} "
                                    "byte(s). Lay out texture sources with "
                                    "dstorage_texture_row_pitch()/dstorage_texture_source_size(), "
                                    "or use a buffer destination.",
                                    src_size, region.x, region.y, region.z, required);
                            }
                            dstorage_split_texture_region(
                                dst.storage, dst.offset, dst.size,
                                staging_buffer_size, _texture_sub_regions);
                            size_t consumed = 0u;
                            for (auto const &sub : _texture_sub_regions.as_span<DStorageTextureSubRegion>()) {
                                request.Destination.Texture.Region = D3D12_BOX{
                                    sub.offset[0], sub.offset[1], sub.offset[2],
                                    sub.offset[0] + sub.size[0],
                                    sub.offset[1] + sub.size[1],
                                    sub.offset[2] + sub.size[2]};
                                set_source_chunk(request, consumed, sub.source_bytes);
                                enqueue_request(request);
                                consumed += sub.source_bytes;
                            }
                        }
                    } else {// MemoryRequest
                        auto *data = static_cast<std::byte *>(dst.data);
                        if (data == nullptr) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION("DStorage memory destination is null.");
                        }
                        if (compressed) {
                            flush_pending();
                            auto request = init_request();
                            auto uncompressed = dst.size_bytes;
                            request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
                            request.Destination.Memory.Buffer = data;
                            request.Destination.Memory.Size = uncompressed;
                            request.UncompressedSize = static_cast<UINT32>(uncompressed);
                            set_source_chunk(request, 0u, src_size);
                            enqueue_request(request);
                        } else {
                            transfer_uncompressed(
                                false, nullptr, 0u, data,
                                transfer, from_file, src_file, memory_base, src_offset);
                        }
                    }
                },
                cmd->request());
        }
        flush_pending();
        if (wait_fence != nullptr) {
            flush_wait_reqs(_file_queue3, file_wait_reqs);
            flush_wait_reqs(_memory_queue3, memory_wait_reqs);
            if (used_file || used_memory) {
                _wait_uncovered = false;
            }
        }
        // Frames are assigned *before* signalling so the values written into the
        // D3D12 fences are strictly monotonic.
        curFrame = ++lastFrame;
        if (used_file) {
            _file_queue->EnqueueSignal(_file_fence.Get(), curFrame);
            _file_queue->Submit();
            _last_file_submitted.store(curFrame, std::memory_order_release);
        }
        if (used_memory) {
            _memory_queue->EnqueueSignal(_memory_fence.Get(), curFrame);
            _memory_queue->Submit();
            _last_memory_submitted.store(curFrame, std::memory_order_release);
        }
        wait_file_fence = _last_file_submitted.load(std::memory_order_relaxed);
        wait_memory_fence = _last_memory_submitted.load(std::memory_order_relaxed);
    }
    // Fast path: nothing to run, so the callback thread is not involved at all.
    if (funcs.empty()) { return curFrame; }
    {
        CallbackWork work;
        work.file_fence = wait_file_fence;
        work.memory_fence = wait_memory_fence;
        work.funcs = std::move(funcs);
        std::lock_guard lck{_cb_mtx};
        DStorageCommandQueue_detail::dstorage_publish_max(_last_callback_frame, curFrame);
        executedAllocators.enqueue(std::move(work), curFrame, 0u);
    }
    _cb_cv.notify_one();
    return curFrame;
}
void DStorageCommandQueue::Complete(uint64_t fence) {
    // Wait for the native queues directly on their persistent fences: no Win32
    // event, no worker-thread hop.
    if (_file_fence) {
        auto f_submitted = _last_file_submitted.load(std::memory_order_acquire);
        auto f_target = std::min(fence, f_submitted);
        if (f_target > 0u) {
            device->wait_fence(_file_fence.Get(), f_target);
        }
    }
    if (_memory_fence) {
        auto m_submitted = _last_memory_submitted.load(std::memory_order_acquire);
        auto m_target = std::min(fence, m_submitted);
        if (m_target > 0u) {
            device->wait_fence(_memory_fence.Get(), m_target);
        }
    }
    if (_join_fence) {
        auto j_submitted = _last_join_submitted.load(std::memory_order_acquire);
        if (j_submitted > 0u) {
            device->wait_fence(_join_fence.Get(), j_submitted);
        }
    }
    // ... and for the callbacks / timeline events queued up to `fence`.
    auto cb_target = std::min(fence, _last_callback_frame.load(std::memory_order_acquire));
    if (cb_target > 0u &&
        _executed_callback_frame.load(std::memory_order_acquire) < cb_target) {
        std::unique_lock lck{_cb_mtx};
        _cb_done_cv.wait(lck, [this, cb_target] {
            return _executed_callback_frame.load(std::memory_order_acquire) >= cb_target;
        });
    }
    if (fence >= lastFrame.load(std::memory_order_acquire)) {
        // Every submitted batch has completed, so no native queue holds
        // uncovered work any more (`Signal` uses these flags to decide which
        // queues a fence must be enqueued on).  Any dangling `Wait()` with no
        // following request is satisfied here so `synchronize()` observes it.
        vstd::vector<PendingWait> dangling_waits;
        {
            std::lock_guard lck{exec_mtx};
            if (fence >= lastFrame.load(std::memory_order_relaxed)) {
                _file_pending = false;
                _memory_pending = false;
                _prune_completed_waits_locked();
                if (_wait_uncovered && !_pending_waits.empty()) {
                    dangling_waits = std::move(_pending_waits);
                    _pending_waits.clear();
                    _wait_uncovered = false;
                }
            }
        }
        for (auto const &w : dangling_waits) {
            device->wait_fence(w.fence.Get(), w.value);
        }
    }
}
void DStorageCommandQueue::Complete() {
    Complete(lastFrame);
}
void DStorageCommandQueue::_ensure_join_queue_locked() {
    if (_join_queue) { return; }
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
    desc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    desc.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
    ThrowIfFailed(device->device->CreateCommandQueue(
        &desc, IID_PPV_ARGS(_join_queue.GetAddressOf())));
    ThrowIfFailed(device->device->CreateFence(
        0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(_join_fence.GetAddressOf())));
}
void DStorageCommandQueue::_prune_completed_waits_locked() {
    for (size_t i = 0u; i < _pending_waits.size();) {
        auto completed = _pending_waits[i].fence->GetCompletedValue();
        if (completed != std::numeric_limits<UINT64>::max() &&
            completed >= _pending_waits[i].value) {
            _pending_waits[i] = std::move(_pending_waits.back());
            _pending_waits.pop_back();
        } else {
            ++i;
        }
    }
    if (_pending_waits.empty()) {
        _wait_uncovered = false;
    }
}
std::pair<ID3D12Fence *, UINT64> DStorageCommandQueue::_resolve_wait_fence_locked() {
    if (_pending_waits.empty()) {
        return {nullptr, 0u};
    }
    if (_pending_waits.size() == 1u) {
        return {_pending_waits[0].fence.Get(), _pending_waits[0].value};
    }
    _ensure_join_queue_locked();
    for (auto const &w : _pending_waits) {
        ThrowIfFailed(_join_queue->Wait(w.fence.Get(), w.value));
    }
    auto join_val = _last_join_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    ThrowIfFailed(_join_queue->Signal(_join_fence.Get(), join_val));
    _pending_waits.clear();
    _pending_waits.emplace_back(PendingWait{_join_fence, join_val});
    return {_join_fence.Get(), join_val};
}
DStorageCommandQueue::DStorageCommandQueue(DStorageExtImpl *ext,
                                           IDStorageFactory *factory,
                                           Device *device,
                                           luisa::compute::DStorageStreamSource source,
                                           size_t staging_buffer_size)
    : CmdQueueBase(device, CmdQueueTag::DStorage),
      _ext{ext},
      _source_hint{source},
      thd([this] { ExecuteThread(); }) {
    this->staging_buffer_size = staging_buffer_size;
    auto create_queue = [&](DSTORAGE_REQUEST_SOURCE_TYPE type,
                            ComPtr<IDStorageQueue2> &queue,
                            ComPtr<IDStorageQueue3> &queue3,
                            ComPtr<ID3D12Fence> &fence) {
        DSTORAGE_QUEUE_DESC queue_desc{
            .SourceType = type,
            .Capacity = DSTORAGE_MAX_QUEUE_CAPACITY,
            .Priority = DSTORAGE_PRIORITY_NORMAL,
            .Device = device->device.Get()};
        ThrowIfFailed(factory->CreateQueue(&queue_desc, IID_PPV_ARGS(queue.GetAddressOf())));
        (void)queue.As(&queue3);
        // One persistent fence per queue: `Execute` signals it with the
        // submission frame instead of creating a Win32 event per submit.
        ThrowIfFailed(device->device->CreateFence(
            0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(fence.GetAddressOf())));
    };
    switch (source) {
        case DStorageStreamSource::FileSource:
            create_queue(DSTORAGE_REQUEST_SOURCE_FILE, _file_queue, _file_queue3, _file_fence);
            break;
        case DStorageStreamSource::MemorySource:
            create_queue(DSTORAGE_REQUEST_SOURCE_MEMORY, _memory_queue, _memory_queue3, _memory_fence);
            break;
        case DStorageStreamSource::AnySource:
            create_queue(DSTORAGE_REQUEST_SOURCE_FILE, _file_queue, _file_queue3, _file_fence);
            create_queue(DSTORAGE_REQUEST_SOURCE_MEMORY, _memory_queue, _memory_queue3, _memory_fence);
            break;
        default:
            LUISA_ERROR("Unsupported DirectStorage source type.");
            break;
    }
}
void DStorageCommandQueue::Wait(ID3D12Fence *fence, UINT64 value) {
    if (fence == nullptr) { return; }
    auto completed = fence->GetCompletedValue();
    if (completed != std::numeric_limits<UINT64>::max() && completed >= value) {
        return;
    }
    std::lock_guard lck{exec_mtx};
    _prune_completed_waits_locked();
    for (auto &w : _pending_waits) {
        if (w.fence.Get() == fence) {
            if (value > w.value) {
                w.value = value;
            }
            _wait_uncovered = true;
            return;
        }
    }
    _pending_waits.emplace_back(PendingWait{fence, value});
    _wait_uncovered = true;
}
void DStorageCommandQueue::Signal(ID3D12Fence *fence, UINT64 value) {
    std::lock_guard lck{exec_mtx};
    _prune_completed_waits_locked();
    // Signal only the queues that still hold uncovered work: an *empty* native
    // queue executes `EnqueueSignal` immediately, which would let a shared
    // fence reach `value` before the queue that actually has work is done.
    auto signal_queue = [&](ComPtr<IDStorageQueue2> &queue) {
        queue->EnqueueSignal(fence, value);
        queue->Submit();
    };
    auto file = _file_pending;
    auto memory = _memory_pending;
    auto has_uncovered_wait = _wait_uncovered && !_pending_waits.empty();
    if (has_uncovered_wait || (file && memory)) {
        // Join outstanding native queue(s) and/or pending fence waits purely on
        // the GPU via the lightweight copy queue, with no host wait.
        _ensure_join_queue_locked();
        if (file && _file_fence) {
            auto f = _last_file_submitted.load(std::memory_order_acquire);
            if (f > 0u) {
                ThrowIfFailed(_join_queue->Wait(_file_fence.Get(), f));
            }
        }
        if (memory && _memory_fence) {
            auto m = _last_memory_submitted.load(std::memory_order_acquire);
            if (m > 0u) {
                ThrowIfFailed(_join_queue->Wait(_memory_fence.Get(), m));
            }
        }
        if (has_uncovered_wait) {
            for (auto const &w : _pending_waits) {
                ThrowIfFailed(_join_queue->Wait(w.fence.Get(), w.value));
            }
        }
        ThrowIfFailed(_join_queue->Signal(fence, value));
        auto join_val = _last_join_submitted.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        ThrowIfFailed(_join_queue->Signal(_join_fence.Get(), join_val));
        _file_pending = false;
        _memory_pending = false;
        _wait_uncovered = false;
        return;
    }
    if (!file && !memory) {
        // Nothing outstanding: fire from the primary queue so waiters unblock.
        if (_file_queue) {
            signal_queue(_file_queue);
        } else if (_memory_queue) {
            signal_queue(_memory_queue);
        }
        return;
    }
    if (file && _file_queue) {
        signal_queue(_file_queue);
        _file_pending = false;
    }
    if (memory && _memory_queue) {
        signal_queue(_memory_queue);
        _memory_pending = false;
    }
}
DStorageCommandQueue::~DStorageCommandQueue() {
    if (_join_fence) {
        auto j_submitted = _last_join_submitted.load(std::memory_order_acquire);
        if (j_submitted > 0u) {
            device->wait_fence(_join_fence.Get(), j_submitted);
        }
    }
    {
        std::lock_guard lck{_cb_mtx};
        enabled = false;
    }
    _cb_cv.notify_all();
    thd.join();
    // Callbacks queued but never executed still hold the reference `AddEvent` took.
    for (;;) {
        vstd::optional<CallbackEvent> pending;
        {
            std::lock_guard lck{_cb_mtx};
            pending = executedAllocators.dequeue();
        }
        if (!pending) { break; }
        pending->evt.multi_visit(
            [](CallbackWork &) {},
            [](LCEvent const *evt) { evt->release(); });
    }
}
}// namespace lc::dx
