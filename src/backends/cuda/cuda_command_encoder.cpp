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

/// Releases the reference the encode path took on a direct-storage source, once
/// the stream event recorded by `CUDACommandEncoder::commit()` retired the copies
/// that read it.
///
/// It is a `CUDACallbackContext`, so `CUDAStream::defer_recycle` reclaims it on
/// the callback thread after `cuEventQuery` reports completion - no
/// `cuLaunchHostFunc` and no extra submission.  The design guarantees the order:
/// the event is recorded after *every* command of the submission, so the copies
/// that read the mapping are complete by the time `recycle()` runs.
class CUDADStorageSourceRecycler final : public CUDACallbackContext {

private:
    CUDADevice *_device{nullptr};
    CUDAMappedFile *_file{nullptr};
    CUDAPinnedMemory *_pinned{nullptr};
    std::atomic_bool _done{};

    [[nodiscard]] static auto &_object_pool() noexcept {
        static Pool<CUDADStorageSourceRecycler, true> pool;
        return pool;
    }

public:
    [[nodiscard]] static auto create(CUDADevice *device, CUDAMappedFile *file,
                                     CUDAPinnedMemory *pinned) noexcept {
        auto *x = _object_pool().create();
        x->_device = device;
        x->_file = file;
        x->_pinned = pinned;
        return x;
    }

    void recycle() noexcept override {
        if (_done.exchange(true, std::memory_order_acq_rel)) { return; }
        auto *device = _device;
        auto *file = _file;
        auto *pinned = _pinned;
        _device = nullptr;
        _file = nullptr;
        _pinned = nullptr;
        if (device != nullptr && (file != nullptr || pinned != nullptr)) {
            // `~CUDAMappedFile` / `~CUDAPinnedMemory` call `cuMemHostUnregister` /
            // `cuMemFreeHost` / `munmap`, all of which need the owning context.
            device->with_handle([file, pinned] {
                if (file != nullptr) { file->release(); }
                if (pinned != nullptr) { pinned->release(); }
            });
        }
        _object_pool().destroy(this);
    }
};

/// Subtracts the backlog counters (`query_queue_status`) one submission added,
/// once that submission's stream event has fired.
class CUDADStorageBacklogRecycler final : public CUDACallbackContext {

private:
    CUDADStorageStream *_stream{nullptr};
    uint32_t _requests{0u};
    uint64_t _bytes{0u};
    std::atomic_bool _done{};

    [[nodiscard]] static auto &_object_pool() noexcept {
        static Pool<CUDADStorageBacklogRecycler, true> pool;
        return pool;
    }

public:
    [[nodiscard]] static auto create(CUDADStorageStream *stream, uint32_t requests,
                                     uint64_t bytes) noexcept {
        auto *x = _object_pool().create();
        x->_stream = stream;
        x->_requests = requests;
        x->_bytes = bytes;
        return x;
    }

    void recycle() noexcept override {
        if (_done.exchange(true, std::memory_order_acq_rel)) { return; }
        auto *stream = _stream;
        _stream = nullptr;
        if (stream != nullptr) { stream->account_completed(_requests, _bytes); }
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
    if (_dstorage_backlog_requests != 0u) {
        // Subtract the backlog this submission added once its stream event fired.
        _deferred.emplace_back(
            CUDADStorageBacklogRecycler::create(
                static_cast<CUDADStorageStream *>(_stream),
                _dstorage_backlog_requests, _dstorage_backlog_bytes));
    }
    if (auto deferred = std::move(_deferred); !deferred.empty()) {
        _stream->defer_recycle(std::move(deferred));
    }
    // The recyclers queued above consumed the retained source reference and the
    // backlog of this submission; the next submission starts from scratch.
    _dstorage_retained_file = nullptr;
    _dstorage_retained_pinned = nullptr;
    _dstorage_backlog_requests = 0u;
    _dstorage_backlog_bytes = 0u;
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
            uint3 array_offset = uint3::zero(),
            bool source_is_host = false,
            size_t source_slice_height = 0u) noexcept {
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
    // `source_is_host` serves a mapped file whose host registration was
    // skipped (see `cuda_dstorage_detail::file_registration_enabled()`):
    // `buffer` is then the host address of the mapping, not a device pointer.
    copy.srcMemoryType = source_is_host ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    if (source_is_host) {
        copy.srcHost = reinterpret_cast<const void *>(buffer + buffer_offset);
    } else {
        copy.srcDevice = buffer + buffer_offset;
    }
copy.srcPitch = pitch;
        // `srcHeight` is the number of *pitch rows* between two slices.  It only
        // differs from the block-row count when the source has an explicit slice
        // pitch (`DStorageTextureLayout::Custom`).
        copy.srcHeight = source_slice_height == 0u ? height : source_slice_height;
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
    if (!_is_dstorage_read(command)) {
        _flush_dstorage_copies();
    }
    switch (command->custom_cmd_uuid()) {
        case to_underlying(CustomCommandUUID::DSTORAGE_READ): {
            auto ds_command = static_cast<DStorageReadCommand *>(command);
            visit(ds_command);
            break;
        }
        case to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH): {
            auto ds_command = static_cast<DStorageReadBatchCommand *>(command);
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
        // A source without a device address (`input_device_ptr == 0`) is host-only:
        // a mapped file whose registration was skipped, or a host range the driver
        // refused to register.  Its bytes are still readable from `input_host_ptr`,
        // so those requests become host-to-device transfers.
        // Buffer destinations are normally queued by the encoder (which batches
        // them) instead of reaching this helper.
        auto dst = luisa::get<DSBufferRequest>(output_request);
        auto dst_addr = CUdeviceptr{0u};
        auto valid_size = size_t{0u};
        if (resolve_buffer_request_destination(input_size, dst, dst_addr, valid_size)) {
            if (input_device_ptr == 0u) {
                LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(dst_addr, input_host_ptr, valid_size, stream));
            } else {
                LUISA_CHECK_CUDA(cuMemcpyDtoDAsync(dst_addr, input_device_ptr, valid_size, stream));
            }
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
        // Explicit source layout: the effective pitches decide the source
        // stride, so a `Tight` source is copied with no repacking at all and a
        // `Custom` one honours the caller's pitches (including a slice pitch
        // whose ratio to the row pitch becomes the copy's `srcHeight`).
        auto storage = dst.storage;
        auto tight_row = dstorage_texture_tight_row_pitch(storage, size.x);
        auto eff_row = dstorage_texture_effective_row_pitch(
            storage, size.x, dst.layout, dst.row_pitch_bytes);
        auto eff_slice = dstorage_texture_effective_slice_pitch(
            storage, size.xy(), dst.layout, dst.row_pitch_bytes, dst.slice_pitch_bytes);
        auto src_pitch = eff_row == tight_row ? size_t{0u} : eff_row;
        auto slice_height = size_t{0u};
        if (dst.layout == DStorageTextureLayout::Custom && dst.slice_pitch_bytes != 0u) {
            LUISA_ASSERT(eff_row != 0u && eff_slice % eff_row == 0u,
                         "DStorageTextureLayout::Custom slice pitch ({}) must be a "
                         "multiple of the row pitch ({}).",
                         eff_slice, eff_row);
            slice_height = eff_slice / eff_row;
        }
        detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
            input_device_ptr == 0u ? reinterpret_cast<CUdeviceptr>(input_host_ptr) : input_device_ptr,
            0u, input_size,
            array, storage, size, stream,
            src_pitch, input_size, offset,
            /*source_is_host=*/input_device_ptr == 0u,
            slice_height);

} else if (luisa::holds_alternative<DStorageReadCommand::MultiSubresourceTextureRequest>(output_request)) {
        // The mips are packed back to back in the source (see
        // `dstorage_multi_subresource_source_size`), so each level is one
        // `cuMemcpy3DAsync` on the same stream: no host round trip.
        auto dst = luisa::get<DStorageReadCommand::MultiSubresourceTextureRequest>(output_request);
        auto texture = reinterpret_cast<const CUDATexture *>(dst.handle);
        auto base = make_uint3(dst.base_size[0], dst.base_size[1], dst.base_size[2]);
        auto storage = dst.storage;
        auto consumed = size_t{0u};
        auto const end_level = dst.first_level + dst.level_count;
        for (auto level = dst.first_level; level < end_level; level++) {
            auto shift = level >= 32u ? 31u : level;
            auto mip = max(base >> shift, 1u);
            auto required = dstorage_texture_source_size(storage, mip, dst.layout);
            LUISA_ASSERT(consumed <= input_size && required <= input_size - consumed,
                         "DStorage mip chain source is too small for level {} "
                         "(needs {} byte(s) at offset {} of {}).",
                         level, required, consumed, input_size);
            auto tight_row = dstorage_texture_tight_row_pitch(storage, mip.x);
            auto eff_row = dstorage_texture_effective_row_pitch(
                storage, mip.x, dst.layout);
            auto src_pitch = eff_row == tight_row ? size_t{0u} : eff_row;
            detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
                input_device_ptr == 0u ? reinterpret_cast<CUdeviceptr>(input_host_ptr) : input_device_ptr,
                consumed, input_size,
                texture->level(level), storage, mip, stream,
                src_pitch, required, uint3::zero(),
                /*source_is_host=*/input_device_ptr == 0u);
            consumed += required;
        }
    } else if (luisa::holds_alternative<DStorageReadCommand::SparseTileRequest>(output_request)) {
        LUISA_ERROR_WITH_LOCATION(
            "CUDA direct storage does not support SparseTileRequest: sparse (64 KiB "
            "tiled) resources are not implemented by this backend.");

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
        if (input_device_ptr == 0u) {
            // Host-only source and a host destination: there is no device-visible
            // side to this transfer, so it is a plain host copy, ordered after the
            // stream (an earlier download may still be writing this range).
            LUISA_CHECK_CUDA(cuStreamSynchronize(stream));
            std::memcpy(p, input_host_ptr, valid_size);
        } else {
            LUISA_CHECK_CUDA(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(p),
                                           reinterpret_cast<CUdeviceptr>(input_host_ptr),
                                           valid_size, stream));
        }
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
    // auto comp_stream = dynamic_cast<CUDACompressionStream *>(encoder.stream());
    // LUISA_ASSERT(comp_stream != nullptr,
    //              "DStorageReadCommand must be used "
    //              "with a compression stream.");
    auto comp_stream = static_cast<CUDACompressionStream *>(encoder.stream());
    auto manager = comp_stream->compressor(algorithm);
    LUISA_ASSERT(manager != nullptr,
                 "Failed to get the compression manager for {}.",
                 luisa::to_string(algorithm));
    // The uncompressed size lives in the *compressed* header, so the config has
    // to be queried before any destination is sized or written.  Sizing from the
    // request instead (as the texture path used to, with the tightly packed
    // footprint) lets the codec write the pitch-aligned layout into a smaller
    // allocation and overruns it by (pitch - tight_row) bytes per row.
    auto config = manager->configure_decompression(
        reinterpret_cast<const uint8_t *>(input_device_ptr));
    auto decompress_to_buffer = [&](size_t in_size,
                                    CUdeviceptr out_ptr, size_t out_size) noexcept {
        LUISA_ASSERT(static_cast<size_t>(config.decomp_data_size) <= out_size,
                     "DStorage decompression needs {} byte(s) but the destination "
                     "only holds {} byte(s) (compressed input: {} byte(s)).",
                     config.decomp_data_size, out_size, in_size);
        manager->decompress(reinterpret_cast<uint8_t *>(out_ptr),
                            reinterpret_cast<const uint8_t *>(input_device_ptr), config);
    };

    if (luisa::holds_alternative<DSBufferRequest>(output_request)) {
        auto dst = luisa::get<DSBufferRequest>(output_request);
        auto buffer = reinterpret_cast<const CUDABuffer *>(dst.handle);
        // The window is described by the *uncompressed* request size: checking
        // the compressed `input_size` against the buffer would accept a request
        // whose decompressed payload does not fit.
        LUISA_ASSERT(dst.offset_bytes <= buffer->size_bytes() &&
                         dst.size_bytes <= buffer->size_bytes() - dst.offset_bytes,
                     "DStorageReadCommand out of range: offset {} + size {} exceeds "
                     "the destination buffer ({} byte(s)).",
                     dst.offset_bytes, dst.size_bytes, buffer->size_bytes());
        auto dst_addr = buffer->device_address() + dst.offset_bytes;
        decompress_to_buffer(input_size, dst_addr, dst.size_bytes);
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
        // A compressed texture source holds the pitch-aligned layout
        // (`dstorage_texture_source_size`, 256-byte rows), which is what a
        // caller compresses.  A tightly packed stream is still accepted, but the
        // two footprints must never be mixed: the temporary buffer is sized from
        // the header, and the pitch is only handed to the texture copy when the
        // decompressed rows really are padded.
        auto tight_size = pixel_storage_size(storage, size);
        auto padded_size = dstorage_texture_source_size(storage, size);
        auto decomp_size = static_cast<size_t>(config.decomp_data_size);
        LUISA_ASSERT(decomp_size == tight_size || decomp_size == padded_size,
                     "DStorage texture decompression produces {} byte(s), which is "
                     "neither the tightly packed ({}) nor the pitch-aligned ({}) "
                     "footprint of the {}x{}x{} region at mip {}.",
                     decomp_size, tight_size, padded_size,
                     size.x, size.y, size.z, dst.level);
        auto temp_buffer_size = decomp_size;
        auto src_pitch = (decomp_size >= padded_size && padded_size != tight_size)
                             ? dstorage_texture_row_pitch(storage, size.x)
                             : 0u;
        auto temp_buffer = static_cast<CUdeviceptr>(0ull);
        LUISA_CHECK_CUDA(cuMemAllocAsync(&temp_buffer, temp_buffer_size, stream));
        decompress_to_buffer(input_size, temp_buffer, temp_buffer_size);
        detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
            temp_buffer, 0u, temp_buffer_size,
            array, storage, size, stream,
            src_pitch, temp_buffer_size, offset);
        LUISA_CHECK_CUDA(cuMemFreeAsync(temp_buffer, stream));
} else if (luisa::holds_alternative<DStorageReadCommand::MultiSubresourceTextureRequest>(output_request) ||
           luisa::holds_alternative<DStorageReadCommand::SparseTileRequest>(output_request)) {
    LUISA_ERROR_WITH_LOCATION(
        "CUDA direct storage does not support MultiSubresourceTextureRequest or "
        "SparseTileRequest yet.");
  } else if (luisa::holds_alternative<DSMemoryRequest>(output_request)) {
        auto dst = luisa::get<DSMemoryRequest>(output_request);
        auto decomp_size = static_cast<size_t>(config.decomp_data_size);
        LUISA_ASSERT(decomp_size <= dst.size_bytes,
                     "DStorage decompression needs {} byte(s) but the destination "
                     "memory only holds {} byte(s).",
                     decomp_size, dst.size_bytes);
        auto output_buffer = static_cast<CUdeviceptr>(0u);
        LUISA_CHECK_CUDA(cuMemAllocAsync(&output_buffer, decomp_size, stream));
        decompress_to_buffer(input_size, output_buffer, decomp_size);
        LUISA_CHECK_CUDA(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(dst.data),
                                       output_buffer, decomp_size, stream));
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
    // A gather slice is filled on the CPU and only then handed to an
    // asynchronous HtoD copy, so a small slice lets the DMA of slice k run
    // while slice k + 1 is filled.  At 4 MiB the 4 KiB-fragment case (4 MiB
    // of payload) fitted in exactly one slice and stayed a serial fill + DMA.
    constexpr size_t kGatherChunkSize = 1ull * 1024ull * 1024ull;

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

    // `UnorderedDestinations` promises pairwise disjoint destinations, so the
    // whole scattered batch may go out in one submission: no gather, no
    // monotonic-destination split and no overlap scan.  Copies whose source has
    // no device address (`src_dev == 0`, a host-only source) stay on the
    // per-copy host path below.
    auto all_unordered = count > 1u;
    if (all_unordered) {
        for (auto const &copy : copies) {
            if (!copy.unordered || copy.src_dev == 0u) {
                all_unordered = false;
                break;
            }
        }
    }
    if (all_unordered) {
        // Chunked only so the three descriptor arrays of one submission stay
        // bounded; every chunk is still a single `cuMemcpyBatchAsync`.
        constexpr size_t kMaxUnorderedChunk = 4096u;
        for (auto begin = size_t{0u}; begin < count; begin += kMaxUnorderedChunk) {
            emit_device_copies(begin, std::min(count, begin + kMaxUnorderedChunk));
        }
        return;
    }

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

void CUDACommandEncoder::_retain_dstorage_file(CUDAMappedFile *file) noexcept {
    if (file == nullptr || _dstorage_retained_file == file) { return; }
    _dstorage_retained_file = file;
    file->retain();
    auto *device = _stream->device();
    _deferred.emplace_back(
        CUDADStorageSourceRecycler::create(
            device, file, nullptr));
}

void CUDACommandEncoder::_retain_dstorage_pinned(CUDAPinnedMemory *pinned) noexcept {
    if (pinned == nullptr || _dstorage_retained_pinned == pinned) { return; }
    _dstorage_retained_pinned = pinned;
    pinned->retain();
    auto *device = _stream->device();
    _deferred.emplace_back(
        CUDADStorageSourceRecycler::create(
            device, nullptr, pinned));
}

void CUDACommandEncoder::_encode_dstorage_read(
    const DStorageReadCommand::Source &source,
    const DStorageReadCommand::Request &request,
    DStorageCompression compression, bool compressed,
    size_t source_size, size_t transfer, bool unordered,
    uint64_t cancellation_tag) noexcept {
        auto *dstream = static_cast<CUDADStorageStream *>(_stream);
    // The DStorage extension only ever hands out `CUDADStorageStream`s (see
    // `CUDADStorageExt::create_stream_handle`).
    // ---- Phase 3: flow control -------------------------------------------
    // An active `cancel_requests()` filter drops every matching request before
    // anything is encoded.  Work that already reached the stream is unaffected,
    // exactly like `IDStorageQueue::CancelRequestsWithTag`.
    if (cancellation_tag != 0u && dstream->cancelled(cancellation_tag)) {
        dstream->note_cancelled();
        if (dstream->has_error_handler()) {
            dstream->report_error(DStorageErrorCode::Cancelled, 0, cancellation_tag,
                                  luisa::format("DirectStorage request was cancelled "
                                                "(tag {:#x} matched an active filter).",
                                                cancellation_tag));
        }
        return;
    }
    // ---- Phase 3: deferred source retirement -----------------------------
    // Retain the object this request reads and hand the reference to the stream
    // event of this submission, so the caller may destroy its `DStorageFile` /
    // `DStorageHostMemory` before `synchronize()`.  A contiguous run of copies
    // from the same source takes exactly one reference.
    if (auto *file_source = luisa::get_if<DStorageReadCommand::FileSource>(&source)) {
        if (file_source->handle != invalid_resource_handle) {
            _retain_dstorage_file(reinterpret_cast<CUDAMappedFile *>(file_source->handle));
        }
    } else if (auto *memory_source = luisa::get_if<DStorageReadCommand::MemorySource>(&source)) {
        if (memory_source->handle != 0u) {
            _retain_dstorage_pinned(reinterpret_cast<CUDAPinnedMemory *>(memory_source->handle));
        }
    }
    // device-to-device queue below at all: it is served by positional reads
    // into staging memory.  Everything already queued has to reach the
    // stream first to keep the command order.
    if (compression == DStorageCompression::None) {
        if (auto *file_source = luisa::get_if<DStorageReadCommand::FileSource>(&source);
            file_source != nullptr &&
            file_source->handle != invalid_resource_handle) {
            auto *streaming_file = reinterpret_cast<CUDAMappedFile *>(file_source->handle);
            if (streaming_file->is_streaming()) {
                _flush_dstorage_copies();
                _encode_streaming_file_read(streaming_file, file_source->offset_bytes,
                                            transfer, request, cancellation_tag);
                return;
            }
        }
    }
    auto [device_ptr, host_ptr, size] = luisa::visit(
        [](auto src) noexcept {
            using T = std::remove_cvref_t<decltype(src)>;
            auto request_offset_bytes = src.offset_bytes;
            auto request_size_bytes = src.size_bytes;
            if (std::is_same_v<T, DStorageReadCommand::FileSource>) {
                auto source = reinterpret_cast<CUDAMappedFile *>(src.handle);
                LUISA_ASSERT(request_offset_bytes <= source->size_bytes() &&
                                 request_size_bytes <= source->size_bytes() - request_offset_bytes,
                             "DStorageReadCommand out of range.");
                return std::make_tuple(source->device_address() == 0u ?
                                          CUdeviceptr{0u} :
                                          source->device_address() + request_offset_bytes,
                                       static_cast<const std::byte *>(source->mapped_pointer()) + request_offset_bytes,
                                       request_size_bytes);
            } else if (std::is_same_v<T, DStorageReadCommand::MemorySource>) {
                auto source = reinterpret_cast<CUDAPinnedMemory *>(src.handle);
                LUISA_ASSERT(request_offset_bytes <= source->size_bytes() &&
                                 request_size_bytes <= source->size_bytes() - request_offset_bytes,
                             "DStorageReadCommand out of range.");
                return std::make_tuple(source->device_address() == 0u ?
                                          CUdeviceptr{0u} :
                                          source->device_address() + request_offset_bytes,
                                       static_cast<const std::byte *>(source->host_pointer()) + request_offset_bytes,
                                       request_size_bytes);
            } else {
                LUISA_ERROR_WITH_LOCATION("Unreachable.");
            }
        },
        source);

    // Requests built through `DStorageFileView::copy_to` are clamped to the
    // source size (and, for texture destinations, to the pitch-aligned source
    // layout), so transfer exactly that many bytes.  Compressed requests carry
    // the whole compressed blob on the source, untouched by the clamp.
    size = compressed
               ? source_size
               : transfer;
    // Backlog accounting: `commit()` moves this into a recycler that subtracts
    // it again once the stream event retired the copies.
    _dstorage_backlog_requests += 1u;
    _dstorage_backlog_bytes += size;
    dstream->account_submitted(size);

    // `device_ptr == 0` marks a source without a device-addressable view: a
    // mapped file whose `cuMemHostRegister` was skipped or refused, or a host
    // range the driver would not register.  Those requests are served from
    // `host_ptr` with host-to-device copies instead of the device-to-device
    // batching below (see `cuda_dstorage_detail::file_registration_enabled()`).

    // copy or decompress
    switch (compression) {
        case DStorageCompression::None:
            if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(request)) {
                // Queue the copy so that a run of them becomes one transfer.
                // The range assertions and the size-mismatch warning are the
                // same ones the direct copy path used to run.
                auto dst = luisa::get<DStorageReadCommand::BufferRequest>(request);
                auto dst_addr = CUdeviceptr{0u};
                auto valid_size = size_t{0u};
                if (detail::cuda_command_encoder_detail::resolve_buffer_request_destination(
                        size, dst, dst_addr, valid_size)) {
                    if (device_ptr == 0u) {
                        // Host-only source: the queue below holds device-to-device copies
                        // only, so everything already encoded has to reach the stream first
                        // and this request becomes one host-to-device transfer.
                        _flush_dstorage_copies();
                        LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(
                            dst_addr, host_ptr, valid_size, _stream->handle()));
                        break;
                    }
                    // Fuse adjacent contiguous copies in place, so a sequential
                    // read of a buffer ends up as a single queued copy.
                    if (!_pending_dstorage_copies.empty()) {
                        auto &back = _pending_dstorage_copies.back();
                        if (back.unordered == unordered &&
                            back.src_dev + back.size == device_ptr &&
                            back.dst_dev + back.size == dst_addr &&
                            back.src_host != nullptr && host_ptr != nullptr &&
                            back.src_host + back.size == host_ptr) {
                            back.size += valid_size;
                            break;
                        }
                    }
                    _pending_dstorage_copies.emplace_back(PendingDStorageCopy{
                        .src_host = host_ptr,
                        .src_dev = device_ptr,
                        .dst_dev = dst_addr,
                        .size = valid_size,
                        .unordered = unordered});
                }
            } else {
                // Texture and memory destinations are encoded right away, so
                // everything already queued must reach the stream first.
                _flush_dstorage_copies();
                detail::cuda_command_encoder_detail::dstorage_copy(
                    host_ptr, device_ptr, size,
                    request, _stream->handle());
            }
            break;
#ifdef LUISA_COMPUTE_ENABLE_NVCOMP
        default:
            LUISA_ASSERT(device_ptr != 0u,
                         "Compressed direct-storage reads need a device-addressable "
                         "source, but this one could not be registered with "
                         "cuMemHostRegister (see LUISA_CUDA_DSTORAGE_FILE_REGISTER).");
            // Decompression is not batched; keep it ordered after the queue.
            _flush_dstorage_copies();
            detail::cuda_command_encoder_detail::dstorage_decompress(
                compression, device_ptr, size,
                request, *this);
            break;
#else
        default:
            if (dstream->has_error_handler()) {
                dstream->report_error(
                    DStorageErrorCode::Unsupported,
                    static_cast<int64_t>(luisa::to_underlying(compression)),
                    cancellation_tag,
                    luisa::format("Unsupported DStorage compression method {}.",
                                  to_string(compression)));
                break;
            }
            LUISA_ERROR_WITH_LOCATION(
                "Unsupported DStorage compression method {}.",
                to_string(compression));
#endif
    }
}


void CUDACommandEncoder::visit(DStorageReadCommand *command) noexcept {
    _encode_dstorage_read(command->source(), command->request(),
                          command->compression(), command->is_compressed(),
                          command->source_size_bytes(),
                          command->effective_transfer_size(),
                          /*unordered=*/false,
                          command->cancellation_tag());
}

void CUDACommandEncoder::visit(DStorageReadBatchCommand *command) noexcept {
    // `UnorderedDestinations` lets every copy of the batch join one
    // `cuMemcpyBatchAsync` submission (see `_flush_dstorage_copies`); an ordered
    // batch keeps the per-copy ordering the queue is built on.
    auto unordered = command->unordered_destinations();
    auto tag = command->cancellation_tag();
    for (auto &&desc : command->requests()) {
        _encode_dstorage_read(desc.source, desc.request, desc.compression,
                              desc.is_compressed(), desc.source_size_bytes(),
                              desc.effective_transfer_size(), unordered, tag);
    }
}

void CUDACommandEncoder::_encode_streaming_file_read(
    CUDAMappedFile *file, size_t offset, size_t size,
    const DStorageReadCommand::Request &request,
    uint64_t cancellation_tag) noexcept {
        auto *dstream = static_cast<CUDADStorageStream *>(_stream);
    constexpr size_t kStreamChunk = 4ull * 1024ull * 1024ull;
    auto stream = _stream->handle();
    if (size == 0u) { return; }
    _dstorage_backlog_requests += 1u;
    _dstorage_backlog_bytes += size;
    dstream->account_submitted(size);
    // Reads are issued in `kStreamChunk` slices so a large file never needs one
    // huge staging allocation; each slice becomes one `cuMemcpyHtoDAsync`.
    auto read_into_device = [&](CUdeviceptr dst, size_t bytes) noexcept {
        size_t done = 0u;
        while (done < bytes) {
            auto chunk = std::min(kStreamChunk, bytes - done);
            if (auto *staging = _stream->upload_pool()->allocate(chunk, false)) {
                if (!file->read(offset + done, chunk, staging->address())) [[unlikely]] {
                    // The staging view is reclaimed by the stream event of this
                    // submission either way.
                    _deferred.emplace_back(staging);
                    if (dstream->has_error_handler()) {
                        dstream->report_error(
                            DStorageErrorCode::IoError, 0, cancellation_tag,
                            luisa::format("Failed to read {} byte(s) at offset {} from a "
                                          "streaming direct-storage file.",
                                          chunk, offset + done));
                        return;
                    }
                    LUISA_ERROR_WITH_LOCATION(
                        "Failed to read {} byte(s) at offset {} from a streaming "
                        "direct-storage file.",
                        chunk, offset + done);
                }
                LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(
                    dst + done, staging->address(), chunk, stream));
                // Recycled by the stream event recorded in commit().
                _deferred.emplace_back(staging);
            } else {
                // The pinned pool is exhausted: stage through pageable memory
                // (the driver copies synchronously) instead of failing the read.
                auto *scratch = static_cast<std::byte *>(std::malloc(chunk));
                if (scratch == nullptr) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "Out of memory staging a {} byte(s) streaming "
                        "direct-storage read.",
                        chunk);
                }
                auto ok = file->read(offset + done, chunk, scratch);
                if (!ok) [[unlikely]] {
                    std::free(scratch);
                    if (dstream->has_error_handler()) {
                        dstream->report_error(
                            DStorageErrorCode::IoError, 0, cancellation_tag,
                            luisa::format("Failed to read {} byte(s) at offset {} from a "
                                          "streaming direct-storage file.",
                                          chunk, offset + done));
                        return;
                    }
                    LUISA_ERROR_WITH_LOCATION(
                        "Failed to read {} byte(s) at offset {} from a streaming "
                        "direct-storage file.",
                        chunk, offset + done);
                }
                LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(
                    dst + done, scratch, chunk, stream));
                LUISA_CHECK_CUDA(cuStreamSynchronize(stream));
                std::free(scratch);
            }
            done += chunk;
        }
    };
if (luisa::holds_alternative<DStorageReadCommand::SparseTileRequest>(request)) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "CUDA direct storage does not support SparseTileRequest: sparse (64 KiB "
            "tiled) resources are not implemented by this backend.");
    }

    if (auto *dst = luisa::get_if<DStorageReadCommand::BufferRequest>(&request)) {
        auto *buffer = reinterpret_cast<const CUDABuffer *>(dst->handle);
        LUISA_ASSERT(dst->offset_bytes <= buffer->size_bytes() &&
                         dst->size_bytes <= buffer->size_bytes() - dst->offset_bytes,
                     "DStorageReadCommand out of range.");
        read_into_device(buffer->device_address() + dst->offset_bytes,
                         std::min(dst->size_bytes, size));
    } else if (auto *dst = luisa::get_if<DStorageReadCommand::TextureRequest>(&request)) {
        auto *texture = reinterpret_cast<const CUDATexture *>(dst->handle);
        auto region = make_uint3(dst->size[0], dst->size[1], dst->size[2]);
        auto region_offset = make_uint3(dst->offset[0], dst->offset[1], dst->offset[2]);
        auto mip_size = max(texture->size() >> dst->level, 1u);
        LUISA_ASSERT(all(region_offset + region <= mip_size),
                     "DStorageReadCommand region (offset {} + size {}) exceeds the "
                     "destination mip ({}).",
                     region_offset, region, mip_size);
auto storage = dst->storage;
        // Explicit source layout (see `DStorageTextureLayout`).
        auto tight_row = dstorage_texture_tight_row_pitch(storage, region.x);
        auto eff_row = dstorage_texture_effective_row_pitch(
            storage, region.x, dst->layout, dst->row_pitch_bytes);
        auto eff_slice = dstorage_texture_effective_slice_pitch(
            storage, region.xy(), dst->layout, dst->row_pitch_bytes, dst->slice_pitch_bytes);
        auto src_pitch = eff_row == tight_row ? size_t{0u} : eff_row;
        auto slice_height = size_t{0u};
        if (dst->layout == DStorageTextureLayout::Custom && dst->slice_pitch_bytes != 0u) {
            LUISA_ASSERT(eff_row != 0u && eff_slice % eff_row == 0u,
                         "DStorageTextureLayout::Custom slice pitch ({}) must be a "
                         "multiple of the row pitch ({}).",
                         eff_slice, eff_row);
            slice_height = eff_slice / eff_row;
        }

        auto temp_buffer = static_cast<CUdeviceptr>(0u);
        LUISA_CHECK_CUDA(cuMemAllocAsync(&temp_buffer, size, stream));
        read_into_device(temp_buffer, size);
detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
            temp_buffer, 0u, size,
            texture->level(dst->level), storage, region, stream,
            src_pitch, size, region_offset,
            /*source_is_host=*/false, slice_height);
        LUISA_CHECK_CUDA(cuMemFreeAsync(temp_buffer, stream));
    } else if (auto *dst = luisa::get_if<DStorageReadCommand::MultiSubresourceTextureRequest>(&request)) {
        // One device copy per mip level on the same stream (the chain is packed
        // back to back in the source).
        auto *texture = reinterpret_cast<const CUDATexture *>(dst->handle);
        auto base = make_uint3(dst->base_size[0], dst->base_size[1], dst->base_size[2]);
        auto storage = dst->storage;
        auto temp_buffer = static_cast<CUdeviceptr>(0u);
        LUISA_CHECK_CUDA(cuMemAllocAsync(&temp_buffer, size, stream));
        read_into_device(temp_buffer, size);
        auto consumed = size_t{0u};
        auto const end_level = dst->first_level + dst->level_count;
        for (auto level = dst->first_level; level < end_level; level++) {
            auto shift = level >= 32u ? 31u : level;
            auto mip = max(base >> shift, 1u);
            auto required = dstorage_texture_source_size(storage, mip, dst->layout);
            LUISA_ASSERT(consumed <= size && required <= size - consumed,
                         "DStorage mip chain source is too small for level {} "
                         "(needs {} byte(s) at offset {} of {}).",
                         level, required, consumed, size);
            auto tight_row = dstorage_texture_tight_row_pitch(storage, mip.x);
            auto eff_row = dstorage_texture_effective_row_pitch(
                storage, mip.x, dst->layout);
            auto src_pitch = eff_row == tight_row ? size_t{0u} : eff_row;
            detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
                temp_buffer, consumed, size,
                texture->level(level), storage, mip, stream,
                src_pitch, required, uint3::zero(),
                /*source_is_host=*/false);
            consumed += required;
        }
        LUISA_CHECK_CUDA(cuMemFreeAsync(temp_buffer, stream));
    } else if (auto *dst = luisa::get_if<DStorageReadCommand::MemoryRequest>(&request)) {
        // Host destination: no CUDA work at all.
        auto bytes = std::min(dst->size_bytes, size);
        LUISA_ASSERT(file->read(offset, bytes, dst->data),
                     "Failed to read {} byte(s) at offset {} from a streaming "
                     "direct-storage file.",
                     bytes, offset);
    }

}
}// namespace luisa::compute::cuda
