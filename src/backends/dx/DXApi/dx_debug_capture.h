#pragma once

#include <atomic>

#include <luisa/backends/ext/debug_capture_ext.hpp>

namespace lc::dx {

class LCDevice;

// Attempts to load PIX's WinPixGpuCapturer.dll before the D3D12 device is
// created (PIX installs a capture hook into D3D12GetDebugInterface). Called by
// device creation only when profiling is opted in (LUISA_PROFILE_MARKERS=1 or
// PIX_GPU_CAPTURER_DLL), so a normal run never probes or loads PIX. Never fails
// device creation; logs once if the library is not found.
[[nodiscard]] bool ensure_pix_capture_library() noexcept;

// DirectX 12 implementation of DebugCaptureExt via IDXGraphicsAnalysis
// (BeginCapture / EndCapture). Missing PIX runtime degrades to no-op scopes and
// a single warning; no exceptions.
class DxDebugCaptureExt final : public luisa::compute::DebugCaptureExt {
private:
    LCDevice *_device;
    mutable std::atomic_bool _capture_active{false};
    mutable std::atomic_bool _renderdoc_active{false};
    mutable std::atomic_bool _warned{false};
    mutable void *_analysis{nullptr};// IDXGraphicsAnalysis*, owned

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
    explicit DxDebugCaptureExt(LCDevice *device) noexcept;
    ~DxDebugCaptureExt() noexcept;
};

}// namespace lc::dx