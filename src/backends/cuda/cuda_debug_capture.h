#pragma once

#include <atomic>

#include <luisa/backends/ext/debug_capture_ext.hpp>

namespace luisa::compute::cuda {

class CUDADevice;

// CUDA implementation of DebugCaptureExt: NVTX ranges for scope marks and
// cuProfilerStart/cuProfilerStop brackets so ncu --profile-from-start off and
// nsys bracket exactly one capture scope. All entry points are no-ops when
// the scope handle is 0 or the driver call is unavailable; no exceptions.
class CUDADebugCaptureExt final : public DebugCaptureExt {
private:
    CUDADevice *_device;
    mutable std::atomic_bool _profiler_active{false};
    mutable std::atomic_bool _profiler_warned{false};

    uint64_t create_device_capture_scope(luisa::string_view label,
                                         const Option &option) const noexcept override;
    uint64_t create_stream_capture_scope(uint64_t stream_handle,
                                         luisa::string_view label,
                                         const Option &option) const noexcept override;
    void destroy_capture_scope(uint64_t handle) const noexcept override;
    void start_debug_capture(uint64_t handle) const noexcept override;
    void stop_debug_capture() const noexcept override;
    void mark_scope_begin(uint64_t handle) const noexcept override;
    void mark_scope_end(uint64_t handle) const noexcept override;

public:
    explicit CUDADebugCaptureExt(CUDADevice *device) noexcept;
    ~CUDADebugCaptureExt() noexcept;
};

}// namespace luisa::compute::cuda