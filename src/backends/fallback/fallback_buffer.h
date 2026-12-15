#pragma once

#include <cstddef>

#include "llvm/llvm_schedule_codegen.h"

namespace luisa::compute::fallback {

class FallbackBuffer {

private:
    std::byte *_data{nullptr};
    size_t _size{0u};
    size_t _indirect_dispatch_capacity{0u};
    bool _external{false};

public:
    explicit FallbackBuffer(size_t size_bytes) noexcept;
    FallbackBuffer(size_t size_bytes,
                   size_t indirect_dispatch_capacity) noexcept;
    FallbackBuffer(std::byte *data, size_t size_bytes) noexcept;
    ~FallbackBuffer() noexcept;

    [[nodiscard]] FallbackHostBufferView view(
        size_t offset, size_t size) noexcept;
    [[nodiscard]] FallbackHostBufferView view_with_offset(
        size_t offset) noexcept;
    [[nodiscard]] auto data() noexcept { return _data; }
    [[nodiscard]] auto size() const noexcept { return _size; }
    [[nodiscard]] auto is_indirect_dispatch_buffer() const noexcept {
        return _indirect_dispatch_capacity != 0u;
    }
    [[nodiscard]] auto indirect_dispatch_capacity() const noexcept {
        return _indirect_dispatch_capacity;
    }
};

}// namespace luisa::compute::fallback
