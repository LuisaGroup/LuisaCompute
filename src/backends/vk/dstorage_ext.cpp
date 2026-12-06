#include "dstorage_ext.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <luisa/core/magic_enum.h>
#include <luisa/runtime/rhi/pixel.h>
// `StreamSignalEventCommand` signals the staging ring's timeline event in the very
// same native submission as the copy batch it retires.
#include <luisa/backends/ext/batch_copy_cmd.h>
// `CommandList::steal_presents()` returns a `luisa::vector<SwapchainPresent>` by
// value, so the type must be complete here (with the system STL this is an error
// rather than a deferred instantiation).
#include <luisa/runtime/swapchain.h>
#include "event.h"
#include "log.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lc::vk {

namespace {

// Ring slot bounds: a slot is never smaller than 256 KiB (so a small staging
// request still produces few, large copies) and never larger than 16 MiB (so a
// single slot stays inside a comfortably large PCIe transfer).
constexpr size_t kMinSlotSize = 256ull << 10;
constexpr size_t kMaxSlotSize = 16ull << 20;
constexpr size_t kDefaultSlotSize = 8ull << 20;
constexpr size_t kSlotAlignment = 4096u;
static_assert(VkDStorageStream::kRingSlots > 1u,
              "The staging ring needs at least two slots to overlap the host fill "
              "with the GPU copy of the previous one.");

[[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
    return (value + (alignment - 1u)) & ~(alignment - 1u);
}

}// namespace

// ---------------------------------------------------------------------------
// VkDStorageFile: read-only mapping with a positional-read fallback
// ---------------------------------------------------------------------------

VkDStorageFile::VkDStorageFile(luisa::string_view path) noexcept {
    _path = luisa::string{path};
#if defined(_WIN32)
    auto handle = CreateFileA(_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) { return; }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle, &size) || size.QuadPart < 0) {
        CloseHandle(handle);
        return;
    }
    _file_handle = handle;
    _size_bytes = static_cast<size_t>(size.QuadPart);
    if (_size_bytes == 0u) {
        // Nothing to map: the handle alone keeps the (empty) file open, which is
        // what `open_file_handle` reports as an unusable file.
        return;
    }
    auto mapping = CreateFileMappingA(handle, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
    if (mapping == nullptr) {
        // Keep the handle: every read falls back to positional `ReadFile`.
        return;
    }
    auto view = MapViewOfFile(mapping, FILE_MAP_READ, 0u, 0u, 0u);
    if (view == nullptr) {
        CloseHandle(mapping);
        return;
    }
    _file_mapping = mapping;
    _mapped_data = static_cast<const std::byte *>(view);
#else
    auto fd = ::open(_path.c_str(), O_RDONLY);
    if (fd < 0) { return; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return;
    }
    _file_handle = reinterpret_cast<void *>(static_cast<std::intptr_t>(fd));
    _size_bytes = static_cast<size_t>(st.st_size);
    if (_size_bytes == 0u) { return; }
    auto mapping = ::mmap(nullptr, _size_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapping == MAP_FAILED) {
        // Keep the descriptor: every read falls back to positional `pread`.
        return;
    }
    _mapped_data = static_cast<const std::byte *>(mapping);
#endif
}

VkDStorageFile::~VkDStorageFile() noexcept {
#if defined(_WIN32)
    if (_mapped_data != nullptr) {
        UnmapViewOfFile(_mapped_data);
        _mapped_data = nullptr;
    }
    if (_file_mapping != nullptr) {
        CloseHandle(static_cast<HANDLE>(_file_mapping));
        _file_mapping = nullptr;
    }
    if (_file_handle != nullptr) {
        // Closing the handle is what lets a caller delete the file right after
        // `close_file_handle`.
        CloseHandle(static_cast<HANDLE>(_file_handle));
        _file_handle = nullptr;
    }
#else
    if (_mapped_data != nullptr) {
        ::munmap(const_cast<std::byte *>(_mapped_data), _size_bytes);
        _mapped_data = nullptr;
    }
    if (_file_handle != nullptr) {
        ::close(static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle)));
        _file_handle = nullptr;
    }
#endif
}

bool VkDStorageFile::read(uint64_t offset, size_t size, void *dst) noexcept {
    if (_file_handle == nullptr) { return false; }
    if (offset > _size_bytes || size > _size_bytes - offset) { return false; }
    if (size == 0u) { return true; }
    if (dst == nullptr) { return false; }
    if (_mapped_data != nullptr) {
        std::memcpy(dst, _mapped_data + offset, size);
        return true;
    }
#if defined(_WIN32)
    // Positional read: the handle is synchronous (no FILE_FLAG_OVERLAPPED), so an
    // OVERLAPPED with an explicit offset reads at that offset without moving the
    // file pointer, and `OffsetHigh` covers offsets above 4 GiB.
    auto handle = static_cast<HANDLE>(_file_handle);
    auto *bytes = static_cast<std::byte *>(dst);
    size_t done = 0u;
    while (done < size) {
        auto position = offset + done;
        OVERLAPPED overlapped{};
        overlapped.Offset = static_cast<DWORD>(position & 0xffffffffull);
        overlapped.OffsetHigh = static_cast<DWORD>(position >> 32u);
        // `nNumberOfBytesToRead` is 32-bit, so long reads are issued in slices.
        auto slice = static_cast<DWORD>(
            std::min<size_t>(size - done, 0x40000000ull));
        DWORD transferred = 0u;
        if (ReadFile(handle, bytes + done, slice, &transferred, &overlapped) == FALSE) {
            return false;
        }
        if (transferred == 0u) { return false; }
        done += static_cast<size_t>(transferred);
    }
    return true;
#else
    auto fd = static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle));
    auto *bytes = static_cast<std::byte *>(dst);
    size_t done = 0u;
    while (done < size) {
        auto transferred = ::pread(fd, bytes + done, size - done,
                                   static_cast<off_t>(offset + done));
        if (transferred < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (transferred == 0) { return false; }
        done += static_cast<size_t>(transferred);
    }
    return true;
#endif
}

// ---------------------------------------------------------------------------
// VkDStorageStream
// ---------------------------------------------------------------------------

VkDStorageStream::VkDStorageStream(Device *device, VkDStorageExt *ext,
                                   size_t staging_buffer_size) noexcept
    : _device{device}, _ext{ext} {
    // Split the requested staging budget over the ring: 64 MiB -> 4 x 16 MiB,
    // 32 MiB -> 4 x 8 MiB, 1 MiB -> 4 x 256 KiB.  The budget is a hint, so a very
    // small one is clamped up to keep the copies reasonably large.
    auto const requested = staging_buffer_size == 0u ?
                               kDefaultSlotSize :
                               staging_buffer_size / kRingSlots;
    _slot_size = align_up(std::clamp(requested, kMinSlotSize, kMaxSlotSize),
                          kSlotAlignment);
    // A dedicated timeline event retires each staged batch on the GPU, which is
    // what lets the host refill a slot without waiting for the whole stream.
    auto evt_info = device->create_event();
    if (evt_info.handle != 0u &&
        evt_info.handle != luisa::compute::invalid_resource_handle) {
        _ring_event_handle = evt_info.handle;
        _ring_event = reinterpret_cast<Event *>(evt_info.handle);
    }
    // A real COPY stream: `StreamTag::COPY` uses the copy queue family and owns
    // its own timeline event, so `synchronize()`/`signal()`/`wait()` behave
    // exactly like on a user-created COPY stream.
    auto info = device->create_stream(StreamTag::COPY);
    if (info.handle != luisa::compute::invalid_resource_handle) {
        _copy_stream_handle = info.handle;
        _copy_stream = reinterpret_cast<Stream *>(info.handle);
    } else {
        LUISA_WARNING("Vulkan DirectStorage fallback failed to create its internal COPY stream.");
    }
}

VkDStorageStream::~VkDStorageStream() noexcept {
    // Destruction order matters for Vulkan: every staged batch reads one of the
    // slots and signals `_ring_event`, so the COPY stream has to be completely
    // drained before either the slot buffers or the timeline semaphore are
    // released (VUID-vkDestroySemaphore-semaphore-05149 / -vkDestroyBuffer).
    if (_device != nullptr && _copy_stream_handle != 0u) {
        _device->synchronize_stream(_copy_stream_handle);
    }
    for (auto &slot : _slots) {
        slot.buffer.reset();
        slot.capacity = 0u;
        slot.pending_fence = 0u;
    }
    if (_device != nullptr && _ring_event_handle != 0u) {
        _device->destroy_event(_ring_event_handle);
        _ring_event_handle = 0u;
        _ring_event = nullptr;
    }
    if (_device != nullptr && _copy_stream_handle != 0u) {
        _device->destroy_stream(_copy_stream_handle);
        _copy_stream_handle = 0u;
        _copy_stream = nullptr;
    }
}

void VkDStorageStream::synchronize() noexcept {
    if (_copy_stream_handle != 0u) {
        _device->synchronize_stream(_copy_stream_handle);
    }
}

void VkDStorageStream::signal(Event *event, uint64_t fence) noexcept {
    if (_copy_stream != nullptr) {
        _copy_stream->signal(event, fence);
    }
}

void VkDStorageStream::wait(Event *event, uint64_t fence) noexcept {
    if (_copy_stream != nullptr) {
        _copy_stream->wait(event, fence);
    }
}

void VkDStorageStream::set_log_callback(const DeviceInterface::StreamLogCallback &callback) noexcept {
    if (_copy_stream != nullptr) {
        _copy_stream->logger = callback;
    }
}

VkDStorageStream::StagingSlot &VkDStorageStream::_acquire_slot() noexcept {
    auto &slot = _slots[_next_slot];
    _next_slot = (_next_slot + 1u) % kRingSlots;
    if (slot.buffer == nullptr) {
        slot.buffer = vstd::make_unique<UploadBuffer>(
            _device, _slot_size, AccessType::kHostSequentialUpload);
        slot.capacity = _slot_size;
        slot.pending_fence = 0u;
    }
    if (slot.pending_fence != 0u) {
        if (_ring_event != nullptr && !_ring_event->gpu_completed(slot.pending_fence)) {
            // Wait directly on the GPU timeline this slot's batch signalled.
            // `StreamSignalEventCommand` signals the event's VkSemaphore inside the
            // copy batch's own submission, so the semaphore value - not a
            // retirement-thread notification - is the ground truth here.
            VkSemaphore semaphore = _ring_event->semaphore();
            uint64_t value = slot.pending_fence;
            VkSemaphoreWaitInfo wait_info{};
            wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wait_info.semaphoreCount = 1u;
            wait_info.pSemaphores = &semaphore;
            wait_info.pValues = &value;
            VK_CHECK_RESULT(vkWaitSemaphores(
                _device->logic_device(), &wait_info,
                std::numeric_limits<uint64_t>::max()));
        }
        slot.pending_fence = 0u;
    }
    return slot;
}

void VkDStorageStream::_flush_slot(
    StagingSlot &slot, size_t slot_used,
    luisa::vector<CoalescedCopy> &copies,
    luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept {
    bool const has_copies = !copies.empty();
    bool const has_callbacks = final_callbacks != nullptr && !final_callbacks->empty();
    if (!has_copies && !has_callbacks) { return; }
    luisa::vector<luisa::move_only_function<void()>> callbacks;
    if (has_callbacks) {
        callbacks = std::move(*final_callbacks);
        final_callbacks->clear();
    }
    luisa::vector<luisa::unique_ptr<Command>> batch_cmds;
    if (has_copies) {
        // Publish the host writes to the device before the copies are submitted
        // (a no-op for HOST_COHERENT staging memory).
        slot.buffer->flush_range(0u, slot_used);
        batch_cmds.reserve(copies.size() + 1u);
        for (auto const &copy : copies) {
            batch_cmds.emplace_back(luisa::make_unique<BufferCopyCommand>(
                reinterpret_cast<uint64_t>(slot.buffer.get()), copy.dst_handle,
                copy.src_offset, copy.dst_offset, copy.size));
        }
        copies.clear();
        if (_ring_event_handle != 0u) {
            auto fence = ++_ring_fence;
            batch_cmds.emplace_back(luisa::make_unique<StreamSignalEventCommand>(
                _ring_event_handle, fence));
            slot.pending_fence = fence;
        }
    }
    if (_copy_stream != nullptr) {
        // No `inqueue_limit` here: the ring itself bounds the work in flight, and
        // the device-wide in-flight cap would serialize the four slots.
        _copy_stream->dispatch(
            vstd::span<const luisa::unique_ptr<Command>>{
                batch_cmds.data(), batch_cmds.size()},
            std::move(callbacks), {}, /*inqueue_limit=*/false);
        if (has_copies && _ring_event_handle == 0u) {
            // Without a timeline value there is no way to tell when this slot is
            // free again, so fall back to waiting for the stream right away.
            _device->synchronize_stream(_copy_stream_handle);
        }
    } else if (!callbacks.empty()) {
        for (auto &callback : callbacks) { callback(); }
    }
}

void VkDStorageStream::dispatch(CommandList &&list) noexcept {
    std::lock_guard lck{_mtx};
    if (_copy_stream == nullptr) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "Vulkan DirectStorage fallback stream is invalid "
            "(its internal COPY stream could not be created).");
    }
    // Take ownership of the batch: the incoming list must end up empty
    // (`CommandList::~CommandList` asserts that it was committed or emptied),
    // and the commands must stay alive until the internal COPY stream has
    // recorded them (which `Stream::dispatch` does synchronously, below).
    auto commands = list.steal_commands();
    auto callbacks = list.steal_callbacks();
    auto presents = list.steal_presents();
    if (!presents.empty()) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "Present commands are not allowed on a DirectStorage stream.");
    }
    // ---- validation only (pass 1) ------------------------------------------
    // Nothing is allocated here: the old fallback sized (and zero-initialised) a
    // per-dispatch scratch vector from this loop, up to 256 MiB of page faults per
    // dispatch even for requests that never touch a staging buffer.
    for (auto &&command : commands) {
        if (command->tag() != Command::Tag::ECustomCommand ||
            static_cast<CustomCommand const *>(command.get())->custom_cmd_uuid() !=
                to_underlying(CustomCommandUUID::DSTORAGE_READ)) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "Only DStorageReadCommand is allowed on a DirectStorage stream.");
        }
        auto *cmd = static_cast<DStorageReadCommand const *>(command.get());
        if (cmd->is_compressed()) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "The Vulkan DirectStorage fallback cannot decompress (got {}). "
                "Use DStorageCompression::None, or decompress on the CPU "
                "(DStorageExt::supports_compression() reports the capability).",
                to_string(cmd->compression()));
        }
        if (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(cmd->request()) &&
            cmd->source_size_bytes() < cmd->required_source_size_bytes()) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "DStorage texture source is too small: {} byte(s) available, but the "
                "pitch-aligned layout needs {} byte(s). Lay out texture sources with "
                "dstorage_texture_row_pitch()/dstorage_texture_source_size(), or use a "
                "buffer destination.",
                cmd->source_size_bytes(), cmd->required_source_size_bytes());
        }
    }
    // ---- host staging + command emission (pass 2) --------------------------
    luisa::vector<CoalescedCopy> pending_copies;
    StagingSlot *cur_slot = nullptr;
    size_t slot_used = 0u;
    // Pinned-range validation is a locked map lookup, so it is only repeated when
    // the handle actually changes: a batch of 1024 fragments of one pinned range
    // takes the lock once instead of 1024 times.
    uint64_t pinned_handle = 0u;
    size_t pinned_size = 0u;
    bool pinned_known = false;
    for (auto &&command : commands) {
        auto *cmd = static_cast<DStorageReadCommand const *>(command.get());
        auto transfer = cmd->effective_transfer_size();
        if (transfer == 0u) { continue; }
        // Resolve the source once per command: a mapped file hands out a pointer
        // straight into the mapping, otherwise the (file, offset) pair is kept so
        // the bytes can be pulled into the slot on demand.
        VkDStorageFile *file = nullptr;
        size_t src_offset = 0u;
        const std::byte *src_ptr = nullptr;
        luisa::visit(
            [&]<typename T>(T const &src) {
                if constexpr (std::is_same_v<T, DStorageReadCommand::FileSource>) {
                    if (src.handle == luisa::compute::invalid_resource_handle) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "DStorage file source is invalid (the file failed to open).");
                    }
                    file = reinterpret_cast<VkDStorageFile *>(src.handle);
                    src_offset = src.offset_bytes;
                    if (src_offset > file->size_bytes() ||
                        transfer > file->size_bytes() - src_offset) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "Failed to read {} byte(s) at offset {} from '{}'.",
                            transfer, src_offset, file->path());
                    }
                    src_ptr = file->mapped_data() == nullptr ?
                                  nullptr :
                                  file->mapped_data() + src_offset;
                } else {
                    auto base = reinterpret_cast<std::byte const *>(src.handle);
                    if (base == nullptr) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "DStorage memory source is null (the pinned-memory handle "
                            "is invalid).");
                    }
                    if (_ext != nullptr) {
                        if (!pinned_known || pinned_handle != src.handle) {
                            pinned_handle = src.handle;
                            pinned_size = _ext->pinned_memory_size(src.handle);
                            pinned_known = true;
                        }
                        if (pinned_size != 0u) {
                            LUISA_ASSERT(src.offset_bytes <= pinned_size &&
                                             src.size_bytes <= pinned_size - src.offset_bytes,
                                         "DStorage memory source out of range: offset {} + "
                                         "size {} exceeds the pinned range {}.",
                                         src.offset_bytes, src.size_bytes, pinned_size);
                        }
                    }
                    src_ptr = base + src.offset_bytes;
                }
            },
            cmd->source());
        luisa::visit(
            [&]<typename T>(T const &dst) {
                if constexpr (std::is_same_v<T, DStorageReadCommand::BufferRequest>) {
                    size_t consumed = 0u;
                    while (consumed < transfer) {
                        if (cur_slot == nullptr) {
                            cur_slot = &_acquire_slot();
                            slot_used = 0u;
                        }
                        // Chunks of the same request stay contiguous in the slot so
                        // they merge into a single native copy; a chunk that starts a
                        // new copy is 16-byte aligned and padded away from the
                        // previous one.
                        bool contiguous =
                            !pending_copies.empty() &&
                            pending_copies.back().dst_handle == dst.handle &&
                            pending_copies.back().dst_offset + pending_copies.back().size ==
                                dst.offset_bytes + consumed;
                        size_t write_off = contiguous ?
                                               slot_used :
                                               align_up(slot_used, 16u);
                        if (write_off >= cur_slot->capacity) {
                            _flush_slot(*cur_slot, slot_used, pending_copies, nullptr);
                            cur_slot = &_acquire_slot();
                            slot_used = 0u;
                            write_off = 0u;
                            contiguous = false;// the flushed copies are gone
                        }
                        auto space = cur_slot->capacity - write_off;
                        auto take = std::min(transfer - consumed, space);
                        auto *dst_ptr = static_cast<std::byte *>(
                                            cur_slot->buffer->mapped_ptr()) +
                                        write_off;
                        if (src_ptr != nullptr) {
                            std::memcpy(dst_ptr, src_ptr + consumed, take);
                        } else if (!file->read(src_offset + consumed, take, dst_ptr)) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "Failed to read {} byte(s) at offset {} from '{}'.",
                                take, src_offset + consumed, file->path());
                        }
                        if (contiguous) {
                            pending_copies.back().size += take;
                        } else {
                            pending_copies.emplace_back(CoalescedCopy{
                                .dst_handle = dst.handle,
                                .src_offset = write_off,
                                .dst_offset = dst.offset_bytes + consumed,
                                .size = take});
                        }
                        slot_used = write_off + take;
                        consumed += take;
                        if (slot_used >= cur_slot->capacity) {
                            // Submit while the host still has to fill the next slot:
                            // this is what turns the fallback into a pipeline.
                            _flush_slot(*cur_slot, slot_used, pending_copies, nullptr);
                            cur_slot = nullptr;
                            slot_used = 0u;
                        }
                    }
                } else if constexpr (std::is_same_v<T, DStorageReadCommand::TextureRequest>) {
                    // Strict command order: everything staged before this upload is
                    // submitted first, and the upload then runs on the same (ordered)
                    // COPY stream.
                    if (cur_slot != nullptr) {
                        _flush_slot(*cur_slot, slot_used, pending_copies, nullptr);
                        cur_slot = nullptr;
                        slot_used = 0u;
                    }
                    auto offset = uint3{dst.offset[0], dst.offset[1], dst.offset[2]};
                    auto region = uint3{dst.size[0], dst.size[1], dst.size[2]};
                    LUISA_VERBOSE("VK DStorage texture upload: level={}, offset=({},{},{}), size=({},{},{}), transfer={}.",
                                  dst.level, offset.x, offset.y, offset.z,
                                  region.x, region.y, region.z, transfer);
                    auto pitch = dstorage_texture_row_pitch(dst.storage, region.x);
                    auto tight_row = pixel_storage_size(dst.storage, uint3{region.x, 1u, 1u});
                    const std::byte *tex_src = src_ptr;
                    if (tex_src == nullptr) {
                        // The upload path reads host memory while recording, so the
                        // bytes are pulled into the reusable scratch first.  The
                        // scratch may be reused right after `Stream::dispatch`
                        // returns because it copies texture data into its own upload
                        // allocation synchronously.
                        _reusable_file_scratch.resize(transfer);
                        if (!file->read(src_offset, transfer,
                                        _reusable_file_scratch.data())) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "Failed to read {} byte(s) at offset {} from '{}'.",
                                transfer, src_offset, file->path());
                        }
                        tex_src = _reusable_file_scratch.data();
                    }
                    const void *data = tex_src;
                    if (pitch != tight_row) {
                        // The VK upload path expects tightly packed rows; the
                        // direct-storage contract pads them to 256 bytes, so
                        // repack here into a reused (not per-dispatch) scratch.
                        _reusable_tight_scratch.resize(
                            pixel_storage_size(dst.storage, region));
                        auto *tight = _reusable_tight_scratch.data();
                        for (uint32_t z = 0u; z < region.z; ++z) {
                            for (uint32_t y = 0u; y < region.y; ++y) {
                                auto row = static_cast<size_t>(z) * region.y + y;
                                std::memcpy(tight + row * tight_row,
                                            tex_src + row * pitch,
                                            tight_row);
                            }
                        }
                        data = tight;
                    }
                    luisa::vector<luisa::unique_ptr<Command>> upload_cmds;
                    upload_cmds.emplace_back(luisa::make_unique<TextureUploadCommand>(
                        dst.handle, dst.storage, dst.level, region, data, offset));
                    // Throttled like any other batch: a texture upload does not own a
                    // staging slot, so only the stream-wide in-flight bound keeps a
                    // long list of uploads from growing without limit.
                    _copy_stream->dispatch(
                        vstd::span<const luisa::unique_ptr<Command>>{
                            upload_cmds.data(), upload_cmds.size()},
                        {}, {}, /*inqueue_limit=*/true);
                } else {// MemoryRequest
                    // Host-side destination: no GPU command is needed.
                    if (src_ptr != nullptr) {
                        std::memcpy(dst.data, src_ptr, transfer);
                    } else if (!file->read(src_offset, transfer, dst.data)) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "Failed to read {} byte(s) at offset {} from '{}'.",
                            transfer, src_offset, file->path());
                    }
                }
            },
            cmd->request());
    }
    // The callbacks of this batch ride along with the last staged copies, so they
    // run once every byte of the batch has landed on the device.
    if (cur_slot != nullptr && !pending_copies.empty()) {
        _flush_slot(*cur_slot, slot_used, pending_copies, &callbacks);
    }
    if (!callbacks.empty()) {
        // Either nothing needed staging (host-only requests, zero-length reads) or
        // the last staged batch was already submitted; an empty batch on the same
        // stream still runs the callbacks in strict stream order.
        luisa::vector<luisa::unique_ptr<Command>> empty_cmds;
        _copy_stream->dispatch(
            vstd::span<const luisa::unique_ptr<Command>>{
                empty_cmds.data(), empty_cmds.size()},
            std::move(callbacks), {}, /*inqueue_limit=*/false);
    }
}

// ---------------------------------------------------------------------------
// VkDStorageExt
// ---------------------------------------------------------------------------

VkDStorageExt::~VkDStorageExt() noexcept {
    // Custom streams are normally destroyed by the runtime `Stream` destructor
    // (which calls `Device::destroy_stream`); ~Device has a safety net for any
    // that survive.  Nothing to release here.
}

ResourceCreationInfo VkDStorageExt::create_stream_handle(const DStorageStreamOption &option) noexcept {
    auto *stream = new VkDStorageStream{_device, this, option.staging_buffer_size};
    if (!stream->valid()) [[unlikely]] {
        delete stream;
        return ResourceCreationInfo::make_invalid();
    }
    _device->add_custom_stream(reinterpret_cast<uint64_t>(stream), stream);
    LUISA_INFO(
        "Vulkan DirectStorage fallback stream created: host-staged reads on an "
        "internal COPY stream, staging_buffer_size = {} byte(s), source hint = {}.",
        option.staging_buffer_size, to_string(option.source));
    ResourceCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(stream);
    info.native_handle = stream->queue();
    return info;
}

DStorageExt::FileCreationInfo VkDStorageExt::open_file_handle(luisa::string_view path) noexcept {
    auto *file = new (std::nothrow) VkDStorageFile{path};
    if (file == nullptr || !file->valid() || file->size_bytes() == 0u) {
        LUISA_WARNING("Vulkan DirectStorage fallback could not open file '{}'.", path);
        delete file;
        return FileCreationInfo::make_invalid();
    }
    FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = nullptr;
    info.size_bytes = file->size_bytes();
    return info;
}

void VkDStorageExt::close_file_handle(uint64_t handle) noexcept {
    delete reinterpret_cast<VkDStorageFile *>(handle);
}

DStorageExt::PinnedMemoryInfo VkDStorageExt::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
    // The fallback reads host memory directly, so the raw pointer *is* the
    // handle (documented in dstorage_ext_interface.h).  The range is recorded
    // so memory-sourced requests can be validated.
    if (ptr == nullptr || size_bytes == 0u) [[unlikely]] {
        LUISA_WARNING("Cannot pin a null or empty host range "
                      "(pointer = {}, size = {} byte(s)).",
                      ptr, size_bytes);
        return PinnedMemoryInfo::make_invalid();
    }
    auto handle = reinterpret_cast<uint64_t>(ptr);
    {
        std::lock_guard lck{_mtx};
        auto iter = _pinned_ranges.try_emplace(handle, size_bytes);
        if (!iter.second) {
            iter.first->second = std::max(iter.first->second, size_bytes);
        }
    }
    PinnedMemoryInfo info{};
    info.handle = handle;
    info.native_handle = ptr;
    info.size_bytes = size_bytes;
    return info;
}

void VkDStorageExt::unpin_host_memory(uint64_t handle) noexcept {
    std::lock_guard lck{_mtx};
    _pinned_ranges.erase(handle);
}

size_t VkDStorageExt::pinned_memory_size(uint64_t handle) noexcept {
    std::lock_guard lck{_mtx};
    auto iter = _pinned_ranges.find(handle);
    return iter == _pinned_ranges.end() ? 0u : iter->second;
}

void VkDStorageExt::compress(const void *data, size_t size_bytes,
                             Compression algorithm, CompressionQuality quality,
                             luisa::vector<std::byte> &result) noexcept {
    static_cast<void>(quality);
    if (algorithm == Compression::None) {
        result.resize(size_bytes);
        if (size_bytes != 0u) {
            std::memcpy(result.data(), data, size_bytes);
        }
        return;
    }
    LUISA_ERROR_WITH_LOCATION(
        "The Vulkan DirectStorage fallback does not provide a {} compressor. "
        "Use DStorageCompression::None (a plain copy) or compress the data "
        "offline with a backend that supports it.",
        to_string(algorithm));
}

}// namespace lc::vk