#pragma once

#include <cstdint>
#include <luisa/core/stl/string.h>

namespace luisa::compute {

enum struct CustomCommandUUID : uint32_t {

    CUSTOM_DISPATCH_EXT_BEGIN = 0x0000u,
    CUSTOM_DISPATCH = CUSTOM_DISPATCH_EXT_BEGIN,
    /// A `VKCustomCmd` (0x0001u).  Backend-specific so that a stream/queue can
    /// tell a Vulkan custom command from a DirectX one (or from the generic
    /// `CustomDispatchCommand` above) instead of `static_cast`-ing blindly.
    VK_CUSTOM_DISPATCH,
    /// A `DXCustomCmd` (0x0002u), see `VK_CUSTOM_DISPATCH`.
    DX_CUSTOM_DISPATCH,

    RASTER_EXT_BEGIN = 0x0100u,
    RASTER_DRAW_SCENE = RASTER_EXT_BEGIN,
    RASTER_CLEAR_DEPTH,
    RASTER_CLEAR_RENDER_TARGET,


    DENOISER_EXT_BEGIN = 0x0300u,
    DENOISER_DENOISE = DENOISER_EXT_BEGIN,

    CUDA_CUSTOM_COMMAND_BEGIN = 0x0400u,
    CUDA_LCUB_COMMAND = CUDA_CUSTOM_COMMAND_BEGIN,
    /// A `CUDAStreamMemOpCommand` (0x0401u): batched stream memory ops
    /// (write/wait/flush and CUDA 13.5 atomic reductions).
    CUDA_STREAM_MEM_OP,
    /// A `CUDAMemcpyWithAttrsCommand` (0x0402u): attributed async memcpy
    /// (overlap hint / source access order).
    CUDA_MEMCPY_WITH_ATTRS,

    VK_CUDA_CUSTOM_COMMAND_BEGIN = 0x0500u,
    VK_CUDA_LAUNCH_KERNEL = VK_CUDA_CUSTOM_COMMAND_BEGIN,

    NATIVE_SHADER_EXT_BEGIN = 0x0600u,
    NATIVE_SHADER_DISPATCH = NATIVE_SHADER_EXT_BEGIN,

    BATCH_COPY_EXT_BEGIN = 0x0700u,
    BATCH_BUFFER_TO_TEXTURE_COPY = BATCH_COPY_EXT_BEGIN,
    STREAM_SIGNAL_EVENT,

    REGISTERED_END = 0xffffu,
};

}// namespace luisa::compute

namespace luisa {

[[nodiscard]] inline luisa::string to_string(compute::CustomCommandUUID uuid) noexcept {
    switch (uuid) {
        case compute::CustomCommandUUID::CUSTOM_DISPATCH: return "CUSTOM_DISPATCH";
        case compute::CustomCommandUUID::VK_CUSTOM_DISPATCH: return "VK_CUSTOM_DISPATCH";
        case compute::CustomCommandUUID::DX_CUSTOM_DISPATCH: return "DX_CUSTOM_DISPATCH";
        case compute::CustomCommandUUID::RASTER_DRAW_SCENE: return "RASTER_DRAW_SCENE";
        case compute::CustomCommandUUID::RASTER_CLEAR_DEPTH: return "RASTER_CLEAR_DEPTH";
        case compute::CustomCommandUUID::DENOISER_DENOISE: return "DENOISER_DENOISE";
        case compute::CustomCommandUUID::CUDA_LCUB_COMMAND: return "CUDA_LCUB_COMMAND";
        case compute::CustomCommandUUID::CUDA_STREAM_MEM_OP: return "CUDA_STREAM_MEM_OP";
        case compute::CustomCommandUUID::CUDA_MEMCPY_WITH_ATTRS: return "CUDA_MEMCPY_WITH_ATTRS";
        case compute::CustomCommandUUID::VK_CUDA_LAUNCH_KERNEL: return "VK_CUDA_LAUNCH_KERNEL";
        case compute::CustomCommandUUID::NATIVE_SHADER_DISPATCH: return "NATIVE_SHADER_DISPATCH";
        case compute::CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY: return "BATCH_BUFFER_TO_TEXTURE_COPY";
        case compute::CustomCommandUUID::STREAM_SIGNAL_EVENT: return "STREAM_SIGNAL_EVENT";
        default: break;
    }
    return "UNKNOWN";
}

}// namespace luisa
