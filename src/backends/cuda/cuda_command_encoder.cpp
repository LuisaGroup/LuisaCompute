#include <luisa/core/magic_enum.h>
#include <luisa/runtime/command_list.h>
#include <luisa/backends/ext/cuda/lcub/cuda_lcub_command.h>

#include "cuda_error.h"
#include "cuda_buffer.h"
#include "cuda_mesh.h"
#include "cuda_curve.h"
#include "cuda_procedural_primitive.h"
#include "cuda_motion_instance.h"
#include "cuda_accel.h"
#include "cuda_stream.h"
#include "cuda_device.h"
#include "cuda_shader.h"
#include "cuda_host_buffer_pool.h"
#include "cuda_texture.h"
#include "cuda_bindless_array.h"
#include "cuda_command_encoder.h"
#include "native_shader_ext.h"

#include "extensions/cuda_dstorage.h"

#undef None

namespace luisa::compute::cuda {

class UserCallbackContext : public CUDACallbackContext {

public:
    using CallbackContainer = CommandList::CallbackContainer;

private:
    CallbackContainer _functions;

private:
    [[nodiscard]] static auto &_object_pool() noexcept {
        static Pool<UserCallbackContext, true> pool;
        return pool;
    }

public:
    explicit UserCallbackContext(CallbackContainer &&cbs) noexcept
        : _functions{std::move(cbs)} {}

    [[nodiscard]] static auto create(CallbackContainer &&cbs) noexcept {
        return _object_pool().create(std::move(cbs));
    }

    void recycle() noexcept override {
        for (auto &&f : _functions) { f(); }
        _object_pool().destroy(this);
    }
};

void CUDACommandEncoder::commit(CommandList::CallbackContainer &&user_callbacks) noexcept {
    // Anything still queued was encoded before every callback below, so it has
    // to reach the stream first.
    _flush_dstorage_copies();
    constexpr size_t max_deferred_download_batch = 32u;
    if (!user_callbacks.empty() ||
        _stream->deferred_download_count() >= max_deferred_download_batch) {
        _stream->flush_deferred_downloads_inline_locked();
    }
    if (!user_callbacks.empty()) {
        _callbacks.emplace_back(
            UserCallbackContext::create(
                std::move(user_callbacks)));
    }
    // Staging blocks first: the event is recorded before any user-callback host
    // func, and it is what makes the block reusable (no cuLaunchHostFunc needed).
    if (auto deferred = std::move(_deferred); !deferred.empty()) {
        _stream->defer_recycle(std::move(deferred));
    }
    if (auto callbacks = std::move(_callbacks); !callbacks.empty()) {
        _stream->callback(std::move(callbacks));
    }
}

void CUDACommandEncoder::visit(BufferUploadCommand *command) noexcept {
    auto buffer = reinterpret_cast<const CUDABuffer *>(command->handle());
    auto address = buffer->device_address() + command->offset();
    auto data = command->data();
    auto size = command->size();
    if (_stream->sync_if_overlapping_host_download(data, size)) {
        note_pdl_non_kernel_command();
    }
    with_upload_buffer(size, [&](auto upload_buffer) noexcept {
        std::memcpy(upload_buffer->address(), data, size);
        LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(
            address, upload_buffer->address(),
            size, _stream->handle()));
    });
}

void CUDACommandEncoder::visit(BufferDownloadCommand *command) noexcept {
    auto buffer = reinterpret_cast<const CUDABuffer *>(command->handle());
    auto address = buffer->device_address() + command->offset();
    auto data = command->data();
    auto size = command->size();
    auto *download_buffer = _stream->download_pool()->allocate(size, false);
    if (download_buffer != nullptr) {
        LUISA_CHECK_CUDA(cuMemcpyDtoHAsync(
            download_buffer->address(), address,
            size, _stream->handle()));
        _stream->record_deferred_host_download(data, download_buffer, size);
    } else {
        if (_stream->sync_if_overlapping_host_download(data, size)) {
            note_pdl_non_kernel_command();
        }
        LUISA_CHECK_CUDA(cuMemcpyDtoHAsync(
            data, address, size, _stream->handle()));
        _stream->record_pending_host_download(data, size);
    }
}

void CUDACommandEncoder::visit(BufferCopyCommand *command) noexcept {
    auto src_buffer = reinterpret_cast<const CUDABuffer *>(command->src_handle())->device_address() +
                      command->src_offset();
    auto dst_buffer = reinterpret_cast<const CUDABuffer *>(command->dst_handle())->device_address() +
                      command->dst_offset();
    auto size = command->size();
    LUISA_CHECK_CUDA(cuMemcpyDtoDAsync(dst_buffer, src_buffer, size, _stream->handle()));
}

void CUDACommandEncoder::visit(ShaderDispatchCommand *command) noexcept {
    reinterpret_cast<CUDAShader *>(command->handle())->launch(*this, command);
}

namespace detail {

/// `source_pitch == 0` means the source rows are tightly packed (the layout
/// produced by `BufferToTextureCopyCommand`).  A non-zero `source_pitch` lets
/// callers feed a pitch-aligned source, as the direct-storage contract
/// requires; `source_bytes` is then the number of source bytes to account for
/// (defaults to the tightly packed footprint).  `array_offset` addresses a
/// sub-region of the destination array (texels), so sub-region direct-storage
/// reads work like they do on DX and VK.
namespace cuda_command_encoder_detail {
static void memcpy_buffer_to_texture(CUdeviceptr buffer, size_t buffer_offset, size_t buffer_total_size,
                                     CUarray array, PixelStorage array_storage, uint3 array_size,
                                     CUstream stream, size_t source_pitch = 0u,
                                     size_t source_bytes = 0u,
                                     uint3 array_offset = uint3::zero()) noexcept {
    CUDA_MEMCPY3D copy{};
    auto tight_row = pixel_storage_size(array_storage, make_uint3(array_size.x, 1u, 1u));
    auto pitch = source_pitch == 0u ? tight_row : source_pitch;
    auto height = pixel_storage_size(array_storage, make_uint3(array_size.xy(), 1u)) / tight_row;
    auto full_size = source_bytes == 0u ? pixel_storage_size(array_storage, array_size) : source_bytes;
    LUISA_ASSERT(buffer_offset < buffer_total_size &&
                     buffer_total_size - buffer_offset >= full_size,
                 "Buffer size too small for texture copy.");
    // `dstXInBytes` is a byte offset inside a row; block-compressed formats
    // would need block-granular arithmetic, so only allow x == 0 for them.
    auto element_size = pixel_storage_size(array_storage, make_uint3(1u, 1u, 1u));
    if (is_block_compressed(array_storage)) {
        LUISA_ASSERT(array_offset.x == 0u,
                     "Sub-region direct-storage copies into block-compressed "
                     "textures are not supported on CUDA.");
    }
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = buffer + buffer_offset;
    copy.srcPitch = pitch;
    copy.srcHeight = height;
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray = array;
    copy.dstXInBytes = static_cast<size_t>(array_offset.x) * element_size;
    copy.dstY = array_offset.y;
    copy.dstZ = array_offset.z;
    copy.WidthInBytes = tight_row;
    copy.Height = height;
    copy.Depth = array_size.z;
    LUISA_CHECK_CUDA(cuMemcpy3DAsync(&copy, stream));
}

}  // namespace cuda_command_encoder_detail
}// namespace detail

void CUDACommandEncoder::visit(BufferToTextureCopyCommand *command) noexcept {
    auto mipmap_array = reinterpret_cast<CUDATexture *>(command->texture());
    auto array = mipmap_array->level(command->level());
    auto buffer = reinterpret_cast<const CUDABuffer *>(command->buffer());
    detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
        buffer->device_address(), command->buffer_offset(), buffer->size_bytes(),
        array, command->storage(), command->size(), _stream->handle());
}

void CUDACommandEncoder::visit(TextureUploadCommand *command) noexcept {
    auto mipmap_array = reinterpret_cast<CUDATexture *>(command->handle());
    auto array = mipmap_array->level(command->level());
    CUDA_MEMCPY3D copy{};
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    auto size_bytes = pixel_storage_size(command->storage(), command->size());
    auto data = command->data();
    if (_stream->sync_if_overlapping_host_download(data, size_bytes)) {
        note_pdl_non_kernel_command();
    }
    with_upload_buffer(size_bytes, [&](auto upload_buffer) noexcept {
        std::memcpy(upload_buffer->address(), data, size_bytes);
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = upload_buffer->address();
        copy.srcPitch = pitch;
        copy.srcHeight = height;
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.dstArray = array;
        copy.WidthInBytes = pitch;
        copy.Height = height;
        copy.Depth = command->size().z;
        LUISA_CHECK_CUDA(cuMemcpy3DAsync(&copy, _stream->handle()));
    });
}

void CUDACommandEncoder::visit(TextureDownloadCommand *command) noexcept {
    auto mipmap_array = reinterpret_cast<CUDATexture *>(command->handle());
    auto array = mipmap_array->level(command->level());
    CUDA_MEMCPY3D copy{};
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    auto size_bytes = pixel_storage_size(command->storage(), command->size());
    copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.srcArray = array;
    copy.WidthInBytes = pitch;
    copy.Height = height;
    copy.Depth = command->size().z;
    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstPitch = pitch;
    copy.dstHeight = height;
    auto *download_buffer = _stream->download_pool()->allocate(size_bytes, false);
    if (download_buffer != nullptr) {
        copy.dstHost = download_buffer->address();
        LUISA_CHECK_CUDA(cuMemcpy3DAsync(&copy, _stream->handle()));
        _stream->record_deferred_host_download(command->data(), download_buffer, size_bytes);
    } else {
        if (_stream->sync_if_overlapping_host_download(command->data(), size_bytes)) {
            note_pdl_non_kernel_command();
        }
        copy.dstHost = command->data();
        LUISA_CHECK_CUDA(cuMemcpy3DAsync(&copy, _stream->handle()));
        _stream->record_pending_host_download(command->data(), size_bytes);
    }
}

void CUDACommandEncoder::visit(TextureCopyCommand *command) noexcept {
    auto src_mipmap_array = reinterpret_cast<CUDATexture *>(command->src_handle());
    auto dst_mipmap_array = reinterpret_cast<CUDATexture *>(command->dst_handle());
    auto src_array = src_mipmap_array->level(command->src_level());
    auto dst_array = dst_mipmap_array->level(command->dst_level());
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    CUDA_MEMCPY3D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.srcArray = src_array;
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray = dst_array;
    copy.WidthInBytes = pitch;
    copy.Height = height;
    copy.Depth = command->size().z;
    LUISA_CHECK_CUDA(cuMemcpy3DAsync(&copy, _stream->handle()));
}

void CUDACommandEncoder::visit(TextureToBufferCopyCommand *command) noexcept {
    auto mipmap_array = reinterpret_cast<CUDATexture *>(command->texture());
    auto array = mipmap_array->level(command->level());
    CUDA_MEMCPY3D copy{};
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.srcArray = array;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = reinterpret_cast<const CUDABuffer *>(command->buffer())->device_address() +
                     command->buffer_offset();
    copy.dstPitch = pitch;
    copy.dstHeight = height;
    copy.WidthInBytes = pitch;
    copy.Height = height;
    copy.Depth = command->size().z;
    LUISA_CHECK_CUDA(cuMemcpy3DAsync(&copy, _stream->handle()));
}

void CUDACommandEncoder::visit(AccelBuildCommand *command) noexcept {
    // Software fallback: `command->handle()` was handed out by the fallback
    // device, so its build kernels are spliced into this stream at exactly this
    // position instead of building an OptiX IAS.
    if (_stream->device()->owns_fallback_accel(command->handle())) {
        auto list = _stream->device()->fallback_rtx()->build_accel(
            command->handle(), command->instance_count(),
            command->modifications(), command->update_instance_buffer_only());
        for (auto &&cmd : list.steal_commands()) { cmd->accept(*this); }
        // The nested dispatches were accepted directly, so they never reached
        // visit_command(); the enclosing build command is not a kernel launch
        // even when the last spliced command launched a grid.
        note_pdl_non_kernel_command();
        return;
    }
    auto accel = reinterpret_cast<CUDAAccel *>(command->handle());
    accel->build(*this, command);
}

void CUDACommandEncoder::visit(MeshBuildCommand *command) noexcept {
    // Software fallback: build the bottom-level structure of this mesh from the
    // very same buffers the hardware geometry would have been configured from.
    if (_stream->device()->owns_fallback_blas(command->handle())) {
        lc::fallback_rtx::FallbackRtxDevice::MeshGeometry geometry{
            .vertex_buffer = command->vertex_buffer(),
            .vertex_buffer_offset = command->vertex_buffer_offset(),
            .vertex_stride = command->vertex_stride(),
            .vertex_buffer_size = command->vertex_buffer_size(),
            .triangle_buffer = command->triangle_buffer(),
            .triangle_buffer_offset = command->triangle_buffer_offset(),
            .triangle_buffer_size = command->triangle_buffer_size()};
        auto list = _stream->device()->fallback_rtx()->build_blas(command->handle(), geometry);
        for (auto &&cmd : list.steal_commands()) { cmd->accept(*this); }
        // Same as the accel fallback above: this command spliced grids into the
        // stream but is not itself a kernel launch.
        note_pdl_non_kernel_command();
        return;
    }
    auto mesh = reinterpret_cast<CUDAMesh *>(command->handle());
    mesh->build(*this, command);
}

void CUDACommandEncoder::visit(CurveBuildCommand *command) noexcept {
    if (_stream->device()->use_fallback_rtx()) {
        LUISA_ERROR_WITH_LOCATION(
            "Curves are not supported by the CUDA software ray-tracing "
            "fallback (DeviceConfigExt::use_fallback_rtx()).");
    }
    auto curve = reinterpret_cast<CUDACurve *>(command->handle());
    curve->build(*this, command);
}

void CUDACommandEncoder::visit(ProceduralPrimitiveBuildCommand *command) noexcept {
    if (_stream->device()->use_fallback_rtx()) {
        LUISA_ERROR_WITH_LOCATION(
            "Procedural primitives are not supported by the CUDA software "
            "ray-tracing fallback (DeviceConfigExt::use_fallback_rtx()).");
    }
    auto primitive = reinterpret_cast<CUDAProceduralPrimitive *>(command->handle());
    primitive->build(*this, command);
}

void CUDACommandEncoder::visit(BindlessArrayUpdateCommand *command) noexcept {
    auto bindless_array = reinterpret_cast<CUDABindlessArray *>(command->handle());
    bindless_array->update(*this, command);
}

void CUDACommandEncoder::visit(CustomCommand *command) noexcept {
    // Custom commands other than a queued direct-storage read are encoded right
    // away, so they must not overtake the queue.
    if (command->custom_cmd_uuid() != to_underlying(CustomCommandUUID::DSTORAGE_READ)) {
        _flush_dstorage_copies();
    }
    switch (command->custom_cmd_uuid()) {
        case to_underlying(CustomCommandUUID::DSTORAGE_READ): {
            auto ds_command = static_cast<DStorageReadCommand *>(command);
            visit(ds_command);
            break;
        }
        case to_underlying(CustomCommandUUID::CUDA_LCUB_COMMAND): {
            auto lcub_command = static_cast<CudaLCubCommand *>(command);
            LUISA_ASSERT(lcub_command != nullptr, "Invalid CudaLCuBCommand.");
            lcub_command->func(_stream->handle());
            break;
        }
        case to_underlying(CustomCommandUUID::NATIVE_SHADER_DISPATCH): {
            // A native (non-DSL) CUDA kernel: the extension owns the module and
            // the launch-time parameter layout, so it encodes the whole
            // dispatch.
            encode_native_shader_dispatch(
                _stream->device(), this,
                static_cast<NativeShaderDispatchCommand *>(command));
            break;
        }
        default:
            LUISA_ERROR_WITH_LOCATION("Custom command (UUID = 0x{:04x}) "
                                      "is not supported on CUDA.",
                                      command->custom_cmd_uuid());
    }
}

void CUDACommandEncoder::visit(MotionInstanceBuildCommand *command) noexcept {
    if (_stream->device()->use_fallback_rtx()) {
        LUISA_ERROR_WITH_LOCATION(
            "Motion instances are not supported by the CUDA software "
            "ray-tracing fallback (DeviceConfigExt::use_fallback_rtx()).");
    }
    auto motion_instance = reinterpret_cast<CUDAMotionInstance *>(command->handle());
    motion_instance->build(*this, command);
}

namespace detail {

using DSBufferRequest = DStorageReadCommand::BufferRequest;
using DSTextureRequest = DStorageReadCommand::TextureRequest;
using DSMemoryRequest = DStorageReadCommand::MemoryRequest;

namespace cuda_command_encoder_detail {

/// Validate a buffer destination of a direct-storage read and resolve the device
/// range to write.  Returns false when the request moves no bytes at all (a
/// zero-sized request must still pass the range assertion).
[[nodiscard]] static bool resolve_buffer_request_destination(
    size_t input_size, const DStorageReadCommand::BufferRequest &dst,
    CUdeviceptr &dst_address, size_t &valid_size) noexcept {
    auto buffer = reinterpret_cast<const CUDABuffer *>(dst.handle);
    LUISA_ASSERT(dst.offset_bytes < buffer->size_bytes() &&
                     input_size <= buffer->size_bytes() - dst.offset_bytes,
                 "DStorageReadCommand out of range.");
    dst_address = buffer->device_address() + dst.offset_bytes;
    if (dst.size_bytes != input_size) {
        LUISA_WARNING_WITH_LOCATION(
            "DStorageReadCommand size mismatch: "
            "input size = {}, output size = {}.",
            input_size, dst.size_bytes);
    }
    valid_size = std::min(dst.size_bytes, input_size);
    return valid_size != 0u;
}

#if CUDA_VERSION >= 13000
/// The 8-argument form of `cuMemcpyBatchAsync`, i.e. the one `cuda.h` remaps the
/// plain name onto.  A batch pays the driver submission once for many copies,
/// which is exactly the overhead direct-storage reads suffer from on WDDM.
using MemcpyBatchAsync = CUresult(CUDAAPI *)(CUdeviceptr *dsts, CUdeviceptr *srcs,
                                             size_t *sizes, size_t count,
                                             CUmemcpyAttributes *attrs, size_t *attrsIdxs,
                                             size_t numAttrs, CUstream hStream);

/// Resolve the batch entry point once.  A driver that predates the CUDA 13 ABI
/// answers nothing (or an older ABI) here and the per-copy loop stays in charge.
[[nodiscard]] inline MemcpyBatchAsync memcpy_batch_async() noexcept {
    static const auto entry = []() noexcept -> MemcpyBatchAsync {
        for (auto name : {"cuMemcpyBatchAsync_v2", "cuMemcpyBatchAsync"}) {
            void *symbol = nullptr;
            auto symbol_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
            // `cuda.h` remaps `cuGetProcAddress` onto the 5-argument `_v2` form.
            auto error = cuGetProcAddress(name, &symbol, 13000,
                                          CU_GET_PROC_ADDRESS_DEFAULT, &symbol_status);
            if (error == CUDA_SUCCESS && symbol_status == CU_GET_PROC_ADDRESS_SUCCESS &&
                symbol != nullptr) {
                return reinterpret_cast<MemcpyBatchAsync>(symbol);
            }
        }
        return nullptr;
    }();
    return entry;
}

/// Set once the driver answers ::CUDA_ERROR_NOT_SUPPORTED, so the encoder stops
/// paying for a rejected submission on every flush.
[[nodiscard]] inline std::atomic<bool> &memcpy_batch_unsupported() noexcept {
    static std::atomic<bool> unsupported{false};
    return unsupported;
}

/// Log once that the batch entry point is unusable, so a driver that lacks it
/// does not flood the log on every flush.
static void warn_memcpy_batch_fallback(CUresult error) noexcept {
    if (error == CUDA_ERROR_NOT_SUPPORTED) {
        memcpy_batch_unsupported().store(true, std::memory_order_relaxed);
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        const char *error_name = nullptr;
        cuGetErrorName(error, &error_name);
        LUISA_WARNING_WITH_LOCATION(
            "cuMemcpyBatchAsync is unusable ({}); direct-storage reads fall back "
            "to one cuMemcpyDtoDAsync per copy.",
            error_name == nullptr ? "unknown error" : error_name);
    }
}

#define LUISA_CUDA_HAS_MEMCPY_BATCH_ASYNC 1
#else
#define LUISA_CUDA_HAS_MEMCPY_BATCH_ASYNC 0
#endif

static void dstorage_copy(const void *input_host_ptr,
                          CUdeviceptr input_device_ptr,
                          size_t input_size,
                          DStorageReadCommand::Request output_request,
                          CUstream stream) noexcept {

    if (luisa::holds_alternative<DSBufferRequest>(output_request)) {
        // Buffer destinations are normally queued by the encoder (which batches
        // them) instead of reaching this helper.
        auto dst = luisa::get<DSBufferRequest>(output_request);
        auto dst_addr = CUdeviceptr{0u};
        auto valid_size = size_t{0u};
        if (resolve_buffer_request_destination(input_size, dst, dst_addr, valid_size)) {
            LUISA_CHECK_CUDA(cuMemcpyDtoDAsync(dst_addr, input_device_ptr, valid_size, stream));
        }
    } else if (luisa::holds_alternative<DSTextureRequest>(output_request)) {
        auto dst = luisa::get<DSTextureRequest>(output_request);
        auto texture = reinterpret_cast<const CUDATexture *>(dst.handle);
        auto size = make_uint3(dst.size[0], dst.size[1], dst.size[2]);
        auto offset = make_uint3(dst.offset[0], dst.offset[1], dst.offset[2]);
        auto mip_size = max(texture->size() >> dst.level, 1u);
        LUISA_ASSERT(all(offset + size <= mip_size),
                     "DStorageReadCommand region (offset {} + size {}) exceeds the "
                     "destination mip ({}).",
                     offset, size, mip_size);
        auto array = texture->level(dst.level);
        // The direct-storage contract pads source rows to a 256-byte pitch.
        // Accept a tightly packed source as well (`input_size` shorter than the
        // padded layout) so simple callers keep working.
        auto storage = dst.storage;
        auto tight_row = pixel_storage_size(storage, make_uint3(size.x, 1u, 1u));
        auto padded_pitch = dstorage_texture_row_pitch(storage, size.x);
        auto padded_size = dstorage_texture_source_size(storage, size);
        auto src_pitch = (padded_pitch == tight_row || input_size >= padded_size)
                             ? padded_pitch
                             : tight_row;
        detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
            input_device_ptr, 0u, input_size,
            array, storage, size, stream,
            src_pitch, input_size, offset);
    } else if (luisa::holds_alternative<DSMemoryRequest>(output_request)) {
        auto dst = luisa::get<DSMemoryRequest>(output_request);
        auto p = static_cast<std::byte *>(dst.data);
        if (dst.size_bytes != input_size) {
            LUISA_WARNING_WITH_LOCATION(
                "DStorageReadCommand size mismatch: "
                "input size = {}, output size = {}.",
                input_size, dst.size_bytes);
        }
        auto valid_size = std::min(dst.size_bytes, input_size);
        LUISA_CHECK_CUDA(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(p),
                                       reinterpret_cast<CUdeviceptr>(input_host_ptr),
                                       valid_size, stream));
    } else {
        LUISA_ERROR_WITH_LOCATION("Unreachable.");
    }
}

}  // namespace cuda_command_encoder_detail
#ifdef LUISA_COMPUTE_ENABLE_NVCOMP

namespace cuda_command_encoder_detail {
static void dstorage_decompress(DStorageCompression algorithm,
                                CUdeviceptr input_device_ptr, size_t input_size,
                                DStorageReadCommand::Request output_request,
                                CUDACommandEncoder &encoder) noexcept {

    auto stream = encoder.stream()->handle();
    auto decompress_to_buffer = [&](CUdeviceptr in_ptr, size_t in_size,
                                    CUdeviceptr out_ptr, size_t out_size) noexcept {
        // auto comp_stream = dynamic_cast<CUDACompressionStream *>(encoder.stream());
        // LUISA_ASSERT(comp_stream != nullptr,
        //              "DStorageReadCommand must be used "
        //              "with a compression stream.");
        auto comp_stream = static_cast<CUDACompressionStream *>(encoder.stream());
        auto manager = comp_stream->compressor(algorithm);
        LUISA_ASSERT(manager != nullptr,
                     "Failed to get the compression manager for {}.",
                     luisa::to_string(algorithm));
        auto config = manager->configure_decompression(reinterpret_cast<const uint8_t *>(in_ptr));
        manager->decompress(reinterpret_cast<uint8_t *>(out_ptr),
                            reinterpret_cast<const uint8_t *>(in_ptr), config);
    };

    if (luisa::holds_alternative<DSBufferRequest>(output_request)) {
        auto dst = luisa::get<DSBufferRequest>(output_request);
        auto buffer = reinterpret_cast<const CUDABuffer *>(dst.handle);
        LUISA_ASSERT(dst.offset_bytes < buffer->size_bytes() &&
                         input_size <= buffer->size_bytes() - dst.offset_bytes,
                     "DStorageReadCommand out of range.");
        auto dst_addr = buffer->device_address() + dst.offset_bytes;
        decompress_to_buffer(input_device_ptr, input_size, dst_addr, dst.size_bytes);
    } else if (luisa::holds_alternative<DSTextureRequest>(output_request)) {
        auto dst = luisa::get<DSTextureRequest>(output_request);
        auto texture = reinterpret_cast<const CUDATexture *>(dst.handle);
        auto size = make_uint3(dst.size[0], dst.size[1], dst.size[2]);
        auto offset = make_uint3(dst.offset[0], dst.offset[1], dst.offset[2]);
        auto mip_size = max(texture->size() >> dst.level, 1u);
        LUISA_ASSERT(all(offset + size <= mip_size),
                     "DStorageReadCommand region (offset {} + size {}) exceeds the "
                     "destination mip ({}).",
                     offset, size, mip_size);
        auto array = texture->level(dst.level);
        auto storage = dst.storage;
        auto temp_buffer_size = pixel_storage_size(storage, size);
        auto temp_buffer = static_cast<CUdeviceptr>(0ull);
        LUISA_CHECK_CUDA(cuMemAllocAsync(&temp_buffer, temp_buffer_size, stream));
        decompress_to_buffer(input_device_ptr, input_size, temp_buffer, temp_buffer_size);
        detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
            temp_buffer, 0u, temp_buffer_size,
            array, storage, size, stream,
            0u, 0u, offset);
        LUISA_CHECK_CUDA(cuMemFreeAsync(temp_buffer, stream));
    } else if (luisa::holds_alternative<DSMemoryRequest>(output_request)) {
        auto dst = luisa::get<DSMemoryRequest>(output_request);
        auto output_buffer = static_cast<CUdeviceptr>(0u);
        LUISA_CHECK_CUDA(cuMemAllocAsync(&output_buffer, dst.size_bytes, stream));
        decompress_to_buffer(input_device_ptr, input_size, output_buffer, dst.size_bytes);
        LUISA_CHECK_CUDA(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(dst.data),
                                       output_buffer, dst.size_bytes, stream));
        LUISA_CHECK_CUDA(cuMemFreeAsync(output_buffer, stream));
    } else {
        LUISA_ERROR_WITH_LOCATION("Unreachable.");
    }
}

}  // namespace cuda_command_encoder_detail
#endif

}// namespace detail

void CUDACommandEncoder::_flush_dstorage_copies() noexcept {

    if (_pending_dstorage_copies.empty()) { return; }

    auto stream = _stream->handle();

    // A single queued copy (a large read, strict sync, or a run coalesced while
    // encoding) takes the zero-allocation fast path directly.
    if (_pending_dstorage_copies.size() == 1u) {
        auto const copy = _pending_dstorage_copies[0u];
        _pending_dstorage_copies.clear();
        LUISA_CHECK_CUDA(cuMemcpyDtoDAsync(
            copy.dst_dev, copy.src_dev, copy.size, stream));
        return;
    }

    // Detach the queue first: the sources are caller memory that is only
    // guaranteed to live until the command that queued the copy, and no branch
    // below is allowed to keep an entry alive.
    auto copies = std::move(_pending_dstorage_copies);
    _pending_dstorage_copies.clear();
    auto count = copies.size();

    auto batch_usable = false;
#if LUISA_CUDA_HAS_MEMCPY_BATCH_ASYNC
    auto batch_entry = detail::cuda_command_encoder_detail::memcpy_batch_async();
    batch_usable = batch_entry != nullptr &&
                   !detail::cuda_command_encoder_detail::memcpy_batch_unsupported().load(std::memory_order_relaxed);
#endif
    // Tiny scattered fragments (<= 8 KiB) with contiguous GPU destinations pay
    // significant per-descriptor DMA overhead even inside `cuMemcpyBatchAsync`,
    // so packing them into the pinned staging pool and issuing a single large
    // HtoD DMA is faster; larger fragments (>= 16 KiB) stay on `cuMemcpyBatchAsync`
    // for ~21 GB/s zero-CPU-copy throughput.  When batching is unavailable,
    // extend the gather cap to 16 KiB to offset ~6 us/copy WDDM overhead.
    size_t const gather_max_entry_size = batch_usable ? (8ull * 1024ull) : (16ull * 1024ull);
    constexpr size_t kGatherChunkSize = 4ull * 1024ull * 1024ull;

    auto gatherable = [&copies, gather_max_entry_size](size_t i) noexcept {
        return copies[i].size <= gather_max_entry_size &&
               copies[i].src_host != nullptr;
    };
    // `i` begins a gather run: two gatherable copies with adjacent device
    // destinations (which is also the shortest run worth gathering).
    auto gather_run_starts_at = [&](size_t i) noexcept {
        return i + 1u < copies.size() &&
               gatherable(i) && gatherable(i + 1u) &&
               copies[i + 1u].dst_dev == copies[i].dst_dev + copies[i].size;
    };
    // Reading the host source of a copy is only safe once any earlier download
    // into the same memory has completed.  This is the very check the upload
    // paths run, and it costs a spin lock plus an empty scan when nothing is
    // outstanding.
    auto await_host_sources = [&](size_t begin, size_t end) noexcept {
        for (auto i = begin; i < end; i++) {
            _stream->sync_if_overlapping_host_download(copies[i].src_host, copies[i].size);
        }
    };
    // Emit `[begin, end)` in stream order as device-to-device copies.  The
    // caller guarantees that the destinations of the range do not overlap, so
    // the driver may run them as one batch (copies inside a batch are otherwise
    // unordered).
    auto emit_device_copies = [&](size_t begin, size_t end) noexcept {
        if (begin >= end) { return; }
        if (end - begin == 1u) {
            LUISA_CHECK_CUDA(cuMemcpyDtoDAsync(
                copies[begin].dst_dev, copies[begin].src_dev, copies[begin].size, stream));
            return;
        }
#if LUISA_CUDA_HAS_MEMCPY_BATCH_ASYNC
        if (batch_usable) {
            auto batch_size = end - begin;
            _dstorage_batch_arena.reset();
            luisa::ArenaBlob<> dsts_blob{_dstorage_batch_arena, batch_size * sizeof(CUdeviceptr), alignof(CUdeviceptr)};
            luisa::ArenaBlob<> srcs_blob{_dstorage_batch_arena, batch_size * sizeof(CUdeviceptr), alignof(CUdeviceptr)};
            luisa::ArenaBlob<> sizes_blob{_dstorage_batch_arena, batch_size * sizeof(size_t), alignof(size_t)};
            auto dsts = dsts_blob.as_span<CUdeviceptr>();
            auto srcs = srcs_blob.as_span<CUdeviceptr>();
            auto sizes = sizes_blob.as_span<size_t>();
            for (auto i = begin; i < end; i++) {
                auto k = i - begin;
                dsts[k] = copies[i].dst_dev;
                srcs[k] = copies[i].src_dev;
                sizes[k] = copies[i].size;
            }
            CUmemcpyAttributes attributes{};
            attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
            attributes.flags = CU_MEMCPY_FLAG_DEFAULT;
            size_t attribute_index = 0u;
            auto error = batch_entry(dsts.data(), srcs.data(), sizes.data(), batch_size,
                                     &attributes, &attribute_index, 1u, stream);
            if (error == CUDA_SUCCESS) { return; }
            if (error != CUDA_ERROR_NOT_SUPPORTED && error != CUDA_ERROR_INVALID_VALUE) {
                LUISA_CHECK_CUDA(error);
            }
            detail::cuda_command_encoder_detail::warn_memcpy_batch_fallback(error);
        }
#endif
        for (auto i = begin; i < end; i++) {
            LUISA_CHECK_CUDA(cuMemcpyDtoDAsync(
                copies[i].dst_dev, copies[i].src_dev, copies[i].size, stream));
        }
    };

    auto i = size_t{0u};
    while (i < count) {
        // Gather a run of small copies that land contiguously.
        if (gather_run_starts_at(i)) {
            auto run_end = i + 1u;
            while (run_end < count && gatherable(run_end) &&
                   copies[run_end].dst_dev == copies[run_end - 1u].dst_dev + copies[run_end - 1u].size) {
                run_end++;
            }
            auto slice_begin = i;
            while (slice_begin < run_end) {
                auto slice_end = slice_begin;
                auto slice_bytes = size_t{0u};
                while (slice_end < run_end) {
                    auto size = copies[slice_end].size;
                    if (slice_bytes != 0u && slice_bytes + size > kGatherChunkSize) { break; }
                    slice_bytes += size;
                    slice_end++;
                    if (slice_bytes >= kGatherChunkSize) { break; }
                }
                if (slice_end - slice_begin == 1u) {
                    // Only a tail entry is left in this slice: staging it would
                    // cost more than the copy itself.
                    emit_device_copies(slice_begin, slice_end);
                } else if (auto *staging = _stream->upload_pool()->allocate(slice_bytes, false)) {
                    await_host_sources(slice_begin, slice_end);
                    auto *stage = staging->address();
                    auto offset = size_t{0u};
                    for (auto k = slice_begin; k < slice_end; k++) {
                        std::memcpy(stage + offset, copies[k].src_host, copies[k].size);
                        offset += copies[k].size;
                    }
                    LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(
                        copies[slice_begin].dst_dev, stage, slice_bytes, stream));
                    // Recycled by the stream event recorded in commit().
                    _deferred.emplace_back(staging);
                } else {
                    // The staging pool is exhausted: keep the copies where they
                    // were encoded and move them device-to-device instead.
                    emit_device_copies(slice_begin, slice_end);
                }
                slice_begin = slice_end;
            }
            i = run_end;
            continue;
        }
        // Collect a run of copies whose destinations do not overlap, so one
        // submission may carry all of them (copies inside a batch are unordered).
        // A destination that is not above every destination already collected
        // ends the run, which is what keeps overlapping (or reversed) writes in
        // stream order.  Without batching, a run also ends at the next gather.
        auto run_end = i + 1u;
        auto dst_end = copies[i].dst_dev + copies[i].size;
        while (run_end < count && copies[run_end].dst_dev >= dst_end &&
               !gather_run_starts_at(run_end)) {
            dst_end = std::max(dst_end, copies[run_end].dst_dev + copies[run_end].size);
            run_end++;
        }
        emit_device_copies(i, run_end);
        i = run_end;
    }
}

void CUDACommandEncoder::visit(DStorageReadCommand *command) noexcept {
    auto [device_ptr, host_ptr, size] = luisa::visit(
        [](auto src) noexcept {
            using T = std::remove_cvref_t<decltype(src)>;
            auto request_offset_bytes = src.offset_bytes;
            auto request_size_bytes = src.size_bytes;
            if (std::is_same_v<T, DStorageReadCommand::FileSource>) {
                auto source = reinterpret_cast<CUDAMappedFile *>(src.handle);
                LUISA_ASSERT(request_offset_bytes < source->size_bytes() &&
                                 request_size_bytes <= source->size_bytes() - request_offset_bytes,
                             "DStorageReadCommand out of range.");
                return std::make_tuple(source->device_address() + request_offset_bytes,
                                       static_cast<const std::byte *>(source->mapped_pointer()) + request_offset_bytes,
                                       request_size_bytes);
            } else if (std::is_same_v<T, DStorageReadCommand::MemorySource>) {
                auto source = reinterpret_cast<CUDAPinnedMemory *>(src.handle);
                LUISA_ASSERT(request_offset_bytes < source->size_bytes() &&
                                 request_size_bytes <= source->size_bytes() - request_offset_bytes,
                             "DStorageReadCommand out of range.");
                return std::make_tuple(source->device_address() + request_offset_bytes,
                                       static_cast<const std::byte *>(source->host_pointer()) + request_offset_bytes,
                                       request_size_bytes);
            } else {
                LUISA_ERROR_WITH_LOCATION("Unreachable.");
            }
        },
        command->source());

    // Requests built through `DStorageFileView::copy_to` are clamped to the
    // source size (and, for texture destinations, to the pitch-aligned source
    // layout), so transfer exactly that many bytes.  Compressed requests carry
    // the whole compressed blob on the source, untouched by the clamp.
    size = command->is_compressed()
               ? command->source_size_bytes()
               : command->effective_transfer_size();

    // copy or decompress
    switch (auto compression = command->compression()) {
        case DStorageCompression::None:
            if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(command->request())) {
                // Queue the copy so that a run of them becomes one transfer.
                // The range assertions and the size-mismatch warning are the
                // same ones the direct copy path used to run.
                auto dst = luisa::get<DStorageReadCommand::BufferRequest>(command->request());
                auto dst_addr = CUdeviceptr{0u};
                auto valid_size = size_t{0u};
                if (detail::cuda_command_encoder_detail::resolve_buffer_request_destination(
                        size, dst, dst_addr, valid_size)) {
                    // Fuse adjacent contiguous copies in place, so a sequential
                    // read of a buffer ends up as a single queued copy.
                    if (!_pending_dstorage_copies.empty()) {
                        auto &back = _pending_dstorage_copies.back();
                        if (back.src_dev + back.size == device_ptr &&
                            back.dst_dev + back.size == dst_addr &&
                            back.src_host != nullptr && host_ptr != nullptr &&
                            back.src_host + back.size == host_ptr) {
                            back.size += valid_size;
                            break;
                        }
                    }
                    _pending_dstorage_copies.emplace_back(
                        PendingDStorageCopy{host_ptr, device_ptr, dst_addr, valid_size});
                }
            } else {
                // Texture and memory destinations are encoded right away, so
                // everything already queued must reach the stream first.
                _flush_dstorage_copies();
                detail::cuda_command_encoder_detail::dstorage_copy(
                    host_ptr, device_ptr, size,
                    command->request(), _stream->handle());
            }
            break;
#ifdef LUISA_COMPUTE_ENABLE_NVCOMP
        default:
            // Decompression is not batched; keep it ordered after the queue.
            _flush_dstorage_copies();
            detail::cuda_command_encoder_detail::dstorage_decompress(
                compression, device_ptr, size,
                command->request(), *this);
            break;
#else
        default: LUISA_ERROR_WITH_LOCATION(
            "Unsupported DStorage compression method {}.",
            to_string(compression));
#endif
    }
}

}// namespace luisa::compute::cuda
