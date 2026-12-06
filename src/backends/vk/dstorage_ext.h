#pragma once
#include <cstddef>
#include <luisa/core/logging.h>
#include <luisa/core/spin_mutex.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/backends/ext/dstorage_cmd.h>
#include "device.h"
// `CustomStream` uses the complete `lc::vk::Stream`/`Event` types (the internal
// COPY stream is signalled/waited through them), not just the forward
// declarations `device.h` carries.
#include "stream.h"
#include "upload_buffer.h"

namespace lc::vk {

class VkDStorageExt;

/// A file opened by the Vulkan direct-storage fallback.
///
/// The whole file is mapped read-only, so the common case (an uncompressed
/// `FileSource` read) is a plain `memcpy` out of the mapping instead of a
/// seek + read pair per request, and no CRT file cursor is involved at all.  The
/// OS handle stays open next to the mapping so `read()` can still serve a
/// request through positional reads when the mapping could not be created (e.g.
/// virtual-address exhaustion); the destructor releases the mapping, the mapping
/// object and the file handle, so a temporary file can be deleted right after
/// `close_file_handle`.
class VkDStorageFile {
    luisa::string _path;
    size_t _size_bytes{0u};
    // Opaque OS handles, kept as `void *` so <windows.h> never has to leak into
    // this header: on Windows these are `HANDLE`s, on POSIX `_file_handle` is the
    // encoded file descriptor and `_file_mapping` stays null.
    void *_file_handle{nullptr};
    void *_file_mapping{nullptr};
    /// Read-only view of the whole file, or null when the mapping failed and
    /// `read()` has to fall back to positional reads.
    const std::byte *_mapped_data{nullptr};

public:
    explicit VkDStorageFile(luisa::string_view path) noexcept;
    ~VkDStorageFile() noexcept;
    VkDStorageFile(VkDStorageFile const &) noexcept = delete;
    VkDStorageFile(VkDStorageFile &&) noexcept = delete;
    VkDStorageFile &operator=(VkDStorageFile const &) noexcept = delete;
    VkDStorageFile &operator=(VkDStorageFile &&) noexcept = delete;
    [[nodiscard]] bool valid() const noexcept { return _file_handle != nullptr; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }
    [[nodiscard]] luisa::string_view path() const noexcept { return _path; }
    /// Base of the read-only file mapping, or null when the file could not be
    /// mapped (`read()` then serves every request with positional reads).
    [[nodiscard]] const std::byte *mapped_data() const noexcept { return _mapped_data; }
    /// Read `size` bytes at `offset` into `dst`.  Returns false (without
    /// touching `dst`) when the range is out of bounds or the read fails.
    [[nodiscard]] bool read(uint64_t offset, size_t size, void *dst) noexcept;
};

/// Host-staged direct-storage stream for the Vulkan backend.
///
/// Requests are split across a small ring of persistent host-visible staging
/// buffers.  Each slot is filled on the CPU and then handed to the internal COPY
/// stream as a batch of coalesced `BufferCopyCommand`s, so the GPU transfer of
/// one slot overlaps with the host filling the next one instead of waiting for a
/// single monolithic staging allocation.  Raw-memory destinations are written
/// directly on the host and emit no GPU command at all.
class VkDStorageStream final : public CustomStream {
public:
    /// Slots of the pipelined staging ring.
    static constexpr size_t kRingSlots = 4u;

    struct StagingSlot {
        vstd::unique_ptr<UploadBuffer> buffer;
        size_t capacity{0u};
        /// Timeline value that retires the last batch reading this slot (0 when
        /// the slot is free or no timeline event is available).
        uint64_t pending_fence{0u};
    };

    /// One staged buffer-to-buffer copy.  Consecutive chunks of the same request
    /// stay contiguous inside the slot so they merge into a single native copy.
    struct CoalescedCopy {
        uint64_t dst_handle{0u};
        size_t src_offset{0u};
        size_t dst_offset{0u};
        size_t size{0u};
    };

private:
    Device *_device{nullptr};
    VkDStorageExt *_ext{nullptr};
    uint64_t _copy_stream_handle{0u};
    Stream *_copy_stream{nullptr};
    luisa::spin_mutex _mtx;

    // ---- pipelined staging ring -------------------------------------------
    size_t _slot_size{0u};
    StagingSlot _slots[kRingSlots]{};
    size_t _next_slot{0u};
    /// Timeline event signalled at the end of every staged batch, used to know
    /// when a slot may be refilled without stalling the whole stream.
    uint64_t _ring_event_handle{0u};
    Event *_ring_event{nullptr};
    uint64_t _ring_fence{0u};
    // Reusable host scratch, only needed for a texture request whose source is
    // not mapped and/or whose rows have to be repacked to tight rows.
    luisa::vector<std::byte> _reusable_file_scratch;
    luisa::vector<std::byte> _reusable_tight_scratch;

    /// Next ring slot whose previous GPU reads have completed, allocated on first
    /// use.
    [[nodiscard]] StagingSlot &_acquire_slot() noexcept;
    /// Submit the coalesced copies staged in `slot` (plus a trailing timeline
    /// signal) with the optional callbacks attached to that very batch.
    void _flush_slot(StagingSlot &slot, size_t slot_used,
                     luisa::vector<CoalescedCopy> &copies,
                     luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept;

public:
    VkDStorageStream(Device *device, VkDStorageExt *ext, size_t staging_buffer_size) noexcept;
    ~VkDStorageStream() noexcept override;
    VkDStorageStream(VkDStorageStream const &) noexcept = delete;
    VkDStorageStream(VkDStorageStream &&) noexcept = delete;

    [[nodiscard]] bool valid() const noexcept { return _copy_stream != nullptr; }
    [[nodiscard]] VkQueue queue() const noexcept { return _copy_stream == nullptr ? VK_NULL_HANDLE : _copy_stream->queue(); }

    void dispatch(CommandList &&list) noexcept override;
    void synchronize() noexcept override;
    void signal(Event *event, uint64_t fence) noexcept override;
    void wait(Event *event, uint64_t fence) noexcept override;
    void set_log_callback(const DeviceInterface::StreamLogCallback &callback) noexcept override;
};

/// Vulkan `DStorageExt`: a host-staged fallback (no native DirectStorage).
///
/// Supported:
///   * file- and pinned-memory-sourced reads into buffers, textures and raw
///     memory, split by a staging ring on the CPU side;
///   * `Compression::None` only (`supports_compression` reports exactly that).
/// Not supported (reported, never silently ignored): compressed reads, sparse
/// destinations and custom decompression queues.
class VkDStorageExt final : public DStorageExt {
    Device *_device{nullptr};
    luisa::spin_mutex _mtx;
    // Pinned host ranges, keyed by the opaque handle (the raw host pointer).
    luisa::unordered_map<uint64_t, size_t> _pinned_ranges;

public:
    explicit VkDStorageExt(Device *device) noexcept : _device{device} {}
    ~VkDStorageExt() noexcept;

protected:
    [[nodiscard]] DeviceInterface *device() const noexcept override { return _device; }
    [[nodiscard]] ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept override;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path) noexcept override;
    void close_file_handle(uint64_t handle) noexcept override;
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept override;
    void unpin_host_memory(uint64_t handle) noexcept override;

public:
    /// Size of a previously pinned host range, or 0 when unknown.
    [[nodiscard]] size_t pinned_memory_size(uint64_t handle) noexcept;
    [[nodiscard]] bool supports_compression(Compression algorithm) const noexcept override {
        return algorithm == Compression::None;
    }
    void compress(const void *data, size_t size_bytes,
                  Compression algorithm, CompressionQuality quality,
                  luisa::vector<std::byte> &result) noexcept override;
};

}// namespace lc::vk