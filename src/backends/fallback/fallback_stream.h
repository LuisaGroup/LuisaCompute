#pragma once

#include <luisa/runtime/command_list.h>
#include <luisa/runtime/rhi/device_interface.h>

namespace luisa::compute::fallback {

class FallbackThreadPool;

class FallbackStream {

private:
    FallbackThreadPool *_thread_pool;
    DeviceInterface::StreamLogCallback _log_callback;

public:
    explicit FallbackStream(FallbackThreadPool *thread_pool) noexcept
        : _thread_pool{thread_pool} {}
    ~FallbackStream() noexcept = default;

    void dispatch(CommandList &&list) noexcept;
    void synchronize() noexcept {}
    void set_log_callback(
        DeviceInterface::StreamLogCallback callback) noexcept {
        _log_callback = std::move(callback);
    }
    [[nodiscard]] auto native_handle() noexcept { return this; }

    // Extensions that run their own host-side work (for example the BC6H/BC7
    // texture compressor) reuse the device task pool so CPU oversubscription
    // and LUISA_SINGLE_THREADING behave identically everywhere.
    [[nodiscard]] FallbackThreadPool &thread_pool() noexcept { return *_thread_pool; }
};

}// namespace luisa::compute::fallback
