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

    DSTORAGE_EXT_BEGIN = 0x0200u,
    DSTORAGE_READ = DSTORAGE_EXT_BEGIN,
    /// A batch of reads carried by one `DStorageReadBatchCommand`
    /// (0x0201u).  Registered in `opt.supported_custom` next to
    /// `DSTORAGE_READ`, so a stream accepts either form.
    DSTORAGE_READ_BATCH,
    /// A single device-to-file/host request carried by one
    /// `DStorageWriteCommand` (0x0202u).
    DSTORAGE_WRITE,
    /// A batch of writes carried by one `DStorageWriteBatchCommand` (0x0203u).
    ///
    /// A stream carries exactly one direction: the validation layer registers the
    /// read UUIDs for an `Upload` stream and the write UUIDs for a `Download`
    /// stream, so the wrong direction fails closed at the stream's custom-command
    /// check instead of being accepted and silently dropped.  A backend registers
    /// them in the same change that adds its download engine, and a backend
    /// without one rejects the UUID loudly (it never reinterprets a write as a
    /// read).
    DSTORAGE_WRITE_BATCH,

    DENOISER_EXT_BEGIN = 0x0300u,
    DENOISER_DENOISE = DENOISER_EXT_BEGIN,

    CUDA_CUSTOM_COMMAND_BEGIN = 0x0400u,
    CUDA_LCUB_COMMAND = CUDA_CUSTOM_COMMAND_BEGIN,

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
        case compute::CustomCommandUUID::DSTORAGE_READ: return "DSTORAGE_READ";
        case compute::CustomCommandUUID::DSTORAGE_READ_BATCH: return "DSTORAGE_READ_BATCH";
        case compute::CustomCommandUUID::DSTORAGE_WRITE: return "DSTORAGE_WRITE";
        case compute::CustomCommandUUID::DSTORAGE_WRITE_BATCH: return "DSTORAGE_WRITE_BATCH";
        case compute::CustomCommandUUID::DENOISER_DENOISE: return "DENOISER_DENOISE";
        case compute::CustomCommandUUID::CUDA_LCUB_COMMAND: return "CUDA_LCUB_COMMAND";
        case compute::CustomCommandUUID::VK_CUDA_LAUNCH_KERNEL: return "VK_CUDA_LAUNCH_KERNEL";
        case compute::CustomCommandUUID::NATIVE_SHADER_DISPATCH: return "NATIVE_SHADER_DISPATCH";
        case compute::CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY: return "BATCH_BUFFER_TO_TEXTURE_COPY";
        case compute::CustomCommandUUID::STREAM_SIGNAL_EVENT: return "STREAM_SIGNAL_EVENT";
        default: break;
    }
    return "UNKNOWN";
}

}// namespace luisa
