#pragma once

#include <luisa/runtime/swapchain.h>

namespace luisa::compute::fallback {

class FallbackStream;
class FallbackTexture;

class FallbackSwapchain {

private:
    FallbackStream *_bound_stream;
    void *_handle{};
    void *_native_handle{};
    uint2 _size;
    PixelStorage _storage{PixelStorage::BYTE4};

public:
    FallbackSwapchain(FallbackStream *bound_stream, const SwapchainOption &option) noexcept;
    ~FallbackSwapchain() noexcept;
    FallbackSwapchain(const FallbackSwapchain &) = delete;
    FallbackSwapchain &operator=(const FallbackSwapchain &) = delete;

    void present(FallbackStream *stream, const FallbackTexture *frame) noexcept;
    [[nodiscard]] auto native_handle() const noexcept { return _native_handle; }
    [[nodiscard]] auto storage() const noexcept { return _storage; }
};

}// namespace luisa::compute::fallback
