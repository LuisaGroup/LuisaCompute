#pragma once

#include <luisa/backends/ext/pinned_memory_ext.hpp>

namespace luisa::compute {

// On CPU devices both owned and imported buffers already expose the host
// address. The buffer owns an allocation only in the former case.
class HostPinnedMemoryExt final : public PinnedMemoryExt {
private:
    DeviceInterface *_device;

public:
    explicit HostPinnedMemoryExt(DeviceInterface *device) noexcept
        : _device{device} {}
    [[nodiscard]] DeviceInterface *device() const noexcept override { return _device; }

protected:
    [[nodiscard]] BufferCreationInfo _pin_host_memory(
        const Type *elem_type, size_t elem_count,
        void *host_ptr, const PinnedMemoryOption &) noexcept override {
        return _device->create_buffer(elem_type, elem_count, host_ptr);
    }
    [[nodiscard]] BufferCreationInfo _allocate_pinned_memory(
        const Type *elem_type, size_t elem_count,
        const PinnedMemoryOption &) noexcept override {
        return _device->create_buffer(elem_type, elem_count, nullptr);
    }
};

}// namespace luisa::compute
