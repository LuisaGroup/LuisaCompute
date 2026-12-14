//
// Created by swfly on 2024/11/21.
//

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

namespace luisa::compute::fallback {

struct alignas(16) FallbackBufferView {
    void *ptr;
    size_t size;
};

// Host-side indirect dispatch ABI.  Keep this layout identical to the CUDA
// source ABI: a 16-byte count header followed by 32-byte dispatch records.
struct alignas(16) FallbackIndirectDispatchHeader {
    uint32_t count;
    uint32_t reserved[3];
};

struct alignas(16) FallbackIndirectDispatch {
    uint32_t block_size[3];
    uint32_t reserved;
    uint32_t dispatch_size_and_kernel_id[4];
};

struct alignas(16) FallbackIndirectDispatchView {
    std::byte *data;
    uint32_t offset;
    uint32_t capacity;
};

static_assert(sizeof(FallbackIndirectDispatchHeader) == 16u);
static_assert(sizeof(FallbackIndirectDispatch) == 32u);
static_assert(sizeof(FallbackIndirectDispatchView) == 16u);

class FallbackBuffer {

private:
    std::byte *_data{};
    size_t _size : 63;
    size_t _is_external : 1;

public:
    explicit FallbackBuffer(size_t size) noexcept;
    FallbackBuffer(std::byte *data, size_t size) noexcept;// create from external memory
    ~FallbackBuffer() noexcept;
    [[nodiscard]] auto data() noexcept { return _data; }
    [[nodiscard]] auto size_bytes() const noexcept { return static_cast<size_t>(_size); }
    [[nodiscard]] FallbackBufferView view(size_t offset, size_t size) noexcept;
    [[nodiscard]] FallbackBufferView view_with_offset(size_t offset) noexcept;
};

}// namespace luisa::compute::fallback
