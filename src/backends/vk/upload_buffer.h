#pragma once
#include "buffer.h"
#include "vk_allocator.h"
namespace lc::vk {
class UploadBuffer : public Buffer {
    AllocatedBuffer _res;
    void *_mapped_ptr{};
    mutable BufferFlusher _flusher;
    /// True when the allocation landed in HOST_COHERENT memory, i.e. every host
    /// write becomes device visible without an explicit `vmaFlushAllocation`.
    /// Cached once at construction (one `vmaGetAllocationMemoryProperties`) so the
    /// per-batch flush path is a single predictable branch instead of a VMA call.
    bool _host_coherent{false};

public:
    /// `download_destination` additionally sets `VK_BUFFER_USAGE_TRANSFER_DST_BIT`,
    /// so the same mapped range can be the target of a device-to-host copy (a
    /// `DStorageHostMemoryUsage::Download`/`Bidirectional` range).  Upload-only
    /// ranges keep their exact previous usage mask, so the legacy upload path is
    /// unchanged.
    UploadBuffer(Device *device, size_t size_bytes, AccessType access = AccessType::kUpload,
                 bool download_destination = false);
    ~UploadBuffer();
    void copy_from(void const *data, size_t offset, size_t size) const;
    VkBuffer vk_buffer() const override { return _res.buffer; }
    void *mapped_ptr() const { return _mapped_ptr; }
    bool flush_host() const override;
    void flush_range(size_t begin, size_t end) override;
    [[nodiscard]] bool is_host_coherent() const noexcept { return _host_coherent; }
    /// The VMA allocation behind the mapped memory, so a caller can query the
    /// memory type the driver actually granted (`vmaGetAllocationMemoryProperties`).
    [[nodiscard]] VmaAllocation allocation() const noexcept { return _res.allocation; }
};
}// namespace lc::vk
