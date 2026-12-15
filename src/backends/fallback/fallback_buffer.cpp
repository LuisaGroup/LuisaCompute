#include "fallback_buffer.h"

#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>

namespace luisa::compute::fallback {

FallbackBuffer::FallbackBuffer(size_t size_bytes) noexcept
    : _size{size_bytes} {
    _data = luisa::allocate_with_allocator<std::byte>(_size);
}

FallbackBuffer::FallbackBuffer(
    size_t size_bytes, size_t indirect_dispatch_capacity) noexcept
    : _size{size_bytes},
      _indirect_dispatch_capacity{indirect_dispatch_capacity} {
    LUISA_ASSERT(
        indirect_dispatch_capacity != 0u,
        "Fallback indirect-dispatch buffer capacity must be positive.");
    _data = luisa::allocate_with_allocator<std::byte>(_size);
}

FallbackBuffer::FallbackBuffer(std::byte *data, size_t size_bytes) noexcept
    : _data{data}, _size{size_bytes}, _external{true} {}

FallbackBuffer::~FallbackBuffer() noexcept {
    if (!_external) { luisa::deallocate_with_allocator(_data); }
}

FallbackHostBufferView FallbackBuffer::view(
    size_t offset, size_t size) noexcept {
    LUISA_DEBUG_ASSERT(
        offset <= _size && size <= _size - offset,
        "Fallback buffer view out of range.");
    return {.data = _data + offset, .size_bytes = size};
}

FallbackHostBufferView FallbackBuffer::view_with_offset(
    size_t offset) noexcept {
    LUISA_DEBUG_ASSERT(offset <= _size, "Fallback buffer view out of range.");
    return view(offset, _size - offset);
}

}// namespace luisa::compute::fallback
