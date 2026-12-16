#pragma once

#include <atomic>

#include <luisa/backends/ext/debug_capture_ext.hpp>

namespace lc::vk {

class Device;

// Vulkan implementation of DebugCaptureExt:
//  * RenderDoc in-app API (renderdoc.dll, RENDERDOC_GetAPI) for Start/EndFrameCapture;
//  * marker-only mode (Tool::NVTX/RGP/PIX/CUPTI, and external Nsight Graphics
//    capture) for debug-utils labels and a VK_EXT_frame_boundary delimiter;
//  * scope marks set the debug-utils dispatch label; start arms the frame
//    boundary for the next submission and stop emits a fallback boundary-only
//    submission when the scope recorded no submission.
// Missing tools degrade to no-ops with one warning; no exceptions.
class VkDebugCaptureExt final : public luisa::compute::DebugCaptureExt {
private:
    Device *_device;
    mutable std::atomic_bool _renderdoc_active{false};
    mutable std::atomic_bool _warned{false};
    mutable void *_renderdoc_api{nullptr};// RENDERDOC_API_1_x*, owned by renderdoc.dll
    mutable uint64_t _active_stream_handle{0u};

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
    explicit VkDebugCaptureExt(Device *device) noexcept;
    ~VkDebugCaptureExt() noexcept;
};

}// namespace lc::vk