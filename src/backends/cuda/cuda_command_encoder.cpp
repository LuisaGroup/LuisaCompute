#include <luisa/core/magic_enum.h>
#include <luisa/runtime/command_list.h>
#include <luisa/backends/ext/cuda/lcub/cuda_lcub_command.h>
#include <luisa/backends/ext/cuda_stream_mem_op_cmd.h>
#include <luisa/backends/ext/cuda_memcpy_attrs_cmd.h>

#include "../common/texture_transfer.h"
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

#include <luisa/runtime/dstorage.h>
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

template<typename Command>
static void memcpy_buffer_to_texture_regions(const Command &cmd,
                                             const CUDABuffer *src,
                                             const CUDATexture *dst,
                                             CUstream stream) noexcept {
    CUDA_MEMCPY3D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    transfer::visit_upload(
        cmd, src->size_bytes(), dst->levels(), dst->storage(), dst->size(),
        [&](const BufferToTextureCopyRegion &r, const transfer::CopyLayout &l) noexcept {
            copy.srcDevice = src->device_address() + r.buffer_offset;
            copy.srcPitch = l.row_pitch;
            copy.srcHeight = l.image_rows;
            copy.dstArray = dst->level(r.mip_level);
            copy.dstXInBytes = l.dst_x_bytes;
            copy.dstY = l.dst_y;
            copy.dstZ = r.texture_offset.z;
            copy.WidthInBytes = l.row_bytes;
            copy.Height = l.rows;
            copy.Depth = r.texture_extent.z;
            LUISA_CHECK_CUDA(cuMemcpy3DAsync(&copy, stream));
        });
}

}// namespace cuda_command_encoder_detail
}// namespace detail

void CUDACommandEncoder::visit(BufferToTextureCopyCommand *command) noexcept {
    auto mipmap_array = reinterpret_cast<const CUDATexture *>(command->texture());
    auto buffer = reinterpret_cast<const CUDABuffer *>(command->buffer());
    detail::cuda_command_encoder_detail::memcpy_buffer_to_texture_regions(
        *command, buffer, mipmap_array, _stream->handle());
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

void CUDACommandEncoder::encode_dstorage(const DStorageCommand &command) noexcept {
    // A direct-storage request launches no grid.
    _pdl_predecessor_is_kernel = false;
    auto is_read = luisa::compute::dstorage_command_is_read(command);
    // A read may join the pending-copy queue; anything else has to observe the
    // queued copies in exactly the order they were encoded.
    if (!_pending_dstorage_copies.empty() && !is_read) { _flush_dstorage_copies(); }
    auto &mutable_command = const_cast<DStorageCommand &>(command);
    luisa::visit(
        [this]<typename T>(T &cmd) noexcept {
            if constexpr (luisa::compute::detail::is_dstorage_command_v<T>) { visit(&cmd); }
        },
        mutable_command);
}

namespace {

[[nodiscard]] constexpr size_t cuda_stream_mem_op_access_bytes(CUDAStreamMemOpCommand::Op op) noexcept {
    switch (op) {
        case CUDAStreamMemOpCommand::Op::WRITE_VALUE_64:
        case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_64:
        case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_64:
        case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_64: return 8u;
        default: return 4u;
    }
}

}// namespace

void CUDACommandEncoder::encode_cuda_stream_mem_op(CUDAStreamMemOpCommand *command) noexcept {
    auto entries = command->entries();
    if (entries.empty()) { return; }
    auto *device = _stream->device();
    auto driver_version = device->handle().driver_version();
    if (driver_version < 11070u) {
        LUISA_ERROR_WITH_LOCATION(
            "CUDAStreamMemOpCommand requires CUDA driver >= 11.7 "
            "(cuStreamBatchMemOp_v2); the active driver is {}.",
            driver_version);
    }
    auto needs_atomic_reduction = false;
    for (auto &&entry : entries) {
        switch (entry.op) {
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_32:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_32:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_32:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_64:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_64:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_64:
                needs_atomic_reduction = true;
                break;
            default: break;
        }
    }
    if (needs_atomic_reduction) {
#if CUDA_VERSION >= 13050
        if (driver_version < 13050u) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDAStreamMemOpCommand atomic reduction ops require CUDA 13.5 "
                "headers plus driver >= 13.5 (the active driver is {}).",
                driver_version);
        }
        int supported = 0;
        if (cuDeviceGetAttribute(&supported,
                                 CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED,
                                 device->handle().device()) != CUDA_SUCCESS ||
            supported == 0) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDAStreamMemOpCommand atomic reduction ops are not supported by "
                "this device (CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED is false).");
        }
#else
        LUISA_ERROR_WITH_LOCATION(
            "CUDAStreamMemOpCommand atomic reduction ops require CUDA >= 13.5 headers "
            "(toolkit is {}).", CUDA_VERSION);
#endif
    }
    luisa::vector<CUstreamBatchMemOpParams> params;
    params.resize(entries.size());
    auto resolve_address = [&](const CUDAStreamMemOpCommand::Entry &entry, size_t index) noexcept -> CUdeviceptr {
        if (entry.buffer_handle == invalid_resource_handle || entry.buffer_handle == 0u) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDAStreamMemOpCommand entry {} names no target buffer.", index);
        }
        auto buffer = reinterpret_cast<const CUDABuffer *>(entry.buffer_handle);
        auto access_bytes = cuda_stream_mem_op_access_bytes(entry.op);
        if (entry.byte_offset > buffer->size_bytes() ||
            buffer->size_bytes() - entry.byte_offset < access_bytes) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDAStreamMemOpCommand entry {} range [{}, {}) exceeds the "
                "target buffer size {}.",
                index, entry.byte_offset, entry.byte_offset + access_bytes,
                buffer->size_bytes());
        }
        return buffer->device_address() + entry.byte_offset;
    };
    for (auto i = size_t{0u}; i < entries.size(); i++) {
        auto &&entry = entries[i];
        auto &param = params[i];
        param = CUstreamBatchMemOpParams{};
        switch (entry.op) {
            case CUDAStreamMemOpCommand::Op::WRITE_VALUE_32: {
                param.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
                param.writeValue.address = resolve_address(entry, i);
                param.writeValue.value = static_cast<cuuint32_t>(entry.value);
                param.writeValue.flags = entry.flags;
                break;
            }
            case CUDAStreamMemOpCommand::Op::WRITE_VALUE_64: {
                param.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
                param.writeValue.address = resolve_address(entry, i);
                param.writeValue.value64 = static_cast<cuuint64_t>(entry.value);
                param.writeValue.flags = entry.flags;
                break;
            }
            case CUDAStreamMemOpCommand::Op::WAIT_VALUE_32_GEQ: {
                param.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                param.waitValue.address = resolve_address(entry, i);
                param.waitValue.value = static_cast<cuuint32_t>(entry.value);
                param.waitValue.flags = static_cast<unsigned int>(CU_STREAM_WAIT_VALUE_GEQ) | entry.flags;
                break;
            }
            case CUDAStreamMemOpCommand::Op::WAIT_VALUE_32_EQ: {
                param.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                param.waitValue.address = resolve_address(entry, i);
                param.waitValue.value = static_cast<cuuint32_t>(entry.value);
                param.waitValue.flags = static_cast<unsigned int>(CU_STREAM_WAIT_VALUE_EQ) | entry.flags;
                break;
            }
            case CUDAStreamMemOpCommand::Op::FLUSH_REMOTE_WRITES: {
                param.operation = CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES;
                param.flushRemoteWrites.flags = entry.flags;
                break;
            }
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_32:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_32:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_32:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_64:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_64:
            case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_64: {
#if CUDA_VERSION >= 13050
                param.operation = CU_STREAM_MEM_OP_ATOMIC_REDUCTION;
                param.atomicReduction.flags = entry.flags;
                switch (entry.op) {
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_32:
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_64:
                        param.atomicReduction.reductionOp = CU_STREAM_ATOMIC_REDUCTION_OP_ADD;
                        break;
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_32:
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_64:
                        param.atomicReduction.reductionOp = CU_STREAM_ATOMIC_REDUCTION_OP_OR;
                        break;
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_32:
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_64:
                        param.atomicReduction.reductionOp = CU_STREAM_ATOMIC_REDUCTION_OP_AND;
                        break;
                    default: break;
                }
                switch (entry.op) {
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_ADD_64:
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_OR_64:
                    case CUDAStreamMemOpCommand::Op::ATOMIC_REDUCTION_AND_64:
                        param.atomicReduction.dataType = CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_64;
                        break;
                    default:
                        param.atomicReduction.dataType = CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32;
                        break;
                }
                param.atomicReduction.address = resolve_address(entry, i);
                param.atomicReduction.value = static_cast<cuuint64_t>(entry.value);
                break;
#else
                static_cast<void>(entry);
                LUISA_ERROR_WITH_LOCATION(
                    "CUDAStreamMemOpCommand atomic reduction ops require CUDA >= 13.5 "
                    "headers (toolkit is {}).", CUDA_VERSION);
#endif
            }
        }
    }
    auto result = cuStreamBatchMemOp(
        _stream->handle(), static_cast<unsigned int>(params.size()),
        params.data(), 0u);
    if (result != CUDA_SUCCESS) {
        const char *error_name = nullptr;
        cuGetErrorName(result, &error_name);
        LUISA_ERROR_WITH_LOCATION(
            "cuStreamBatchMemOp failed for CUDAStreamMemOpCommand: {}.",
            error_name == nullptr ? "unknown error" : error_name);
    }
}

void CUDACommandEncoder::encode_cuda_memcpy_with_attrs(CUDAMemcpyWithAttrsCommand *command) noexcept {
#if CUDA_VERSION >= 13050
    auto *device = _stream->device();
    auto driver_version = device->handle().driver_version();
    if (driver_version < 13050u) {
        LUISA_ERROR_WITH_LOCATION(
            "CUDAMemcpyWithAttrsCommand (cuMemcpyWithAttributesAsync) is CUDA-only "
            "and requires CUDA 13.5 headers plus driver >= 13.5 (the active driver is {}).",
            driver_version);
    }
    auto size = command->size();
    if (size == 0u) { return; }
    auto resolve_buffer = [&](uint64_t handle, size_t offset, const char *what) noexcept -> CUdeviceptr {
        if (handle == invalid_resource_handle || handle == 0u) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDAMemcpyWithAttrsCommand: {} buffer handle is invalid.", what);
        }
        auto buffer = reinterpret_cast<const CUDABuffer *>(handle);
        if (offset > buffer->size_bytes() || buffer->size_bytes() - offset < size) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDAMemcpyWithAttrsCommand: {} range [{}, {}) exceeds the "
                "buffer size {}.",
                what, offset, offset + size, buffer->size_bytes());
        }
        return buffer->device_address() + offset;
    };
    auto host_address = [&](void *pointer, const char *what) noexcept -> CUdeviceptr {
        if (pointer == nullptr) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDAMemcpyWithAttrsCommand: {} host pointer is null.", what);
        }
        return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(pointer));
    };
    CUdeviceptr dst{};
    CUdeviceptr src{};
    switch (command->direction()) {
        case CUDAMemcpyWithAttrsCommand::Direction::HOST_TO_BUFFER:
            dst = resolve_buffer(command->dst_buffer(), command->dst_offset(), "destination");
            src = host_address(const_cast<void *>(command->src_host()), "source");
            break;
        case CUDAMemcpyWithAttrsCommand::Direction::BUFFER_TO_HOST:
            src = resolve_buffer(command->src_buffer(), command->src_offset(), "source");
            dst = host_address(command->dst_host(), "destination");
            break;
        case CUDAMemcpyWithAttrsCommand::Direction::BUFFER_TO_BUFFER:
            dst = resolve_buffer(command->dst_buffer(), command->dst_offset(), "destination");
            src = resolve_buffer(command->src_buffer(), command->src_offset(), "source");
            break;
    }
    CUmemcpyAttributes attributes{};
    switch (command->src_access_order()) {
        case CUDAMemcpyWithAttrsCommand::SrcAccessOrder::DEFAULT:
        case CUDAMemcpyWithAttrsCommand::SrcAccessOrder::STREAM:
            attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
            break;
        case CUDAMemcpyWithAttrsCommand::SrcAccessOrder::DURING_API_CALL:
            attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
            break;
        case CUDAMemcpyWithAttrsCommand::SrcAccessOrder::ANY:
            attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_ANY;
            break;
    }
    attributes.flags = command->prefer_overlap_with_compute() ?
                           CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE :
                           CU_MEMCPY_FLAG_DEFAULT;
    auto result = cuMemcpyWithAttributesAsync(
        dst, src, size, &attributes, _stream->handle());
    if (result != CUDA_SUCCESS) {
        const char *error_name = nullptr;
        cuGetErrorName(result, &error_name);
        LUISA_ERROR_WITH_LOCATION(
            "cuMemcpyWithAttributesAsync failed for CUDAMemcpyWithAttrsCommand: {}.",
            error_name == nullptr ? "unknown error" : error_name);
    }
#else
    static_cast<void>(command);
    LUISA_ERROR_WITH_LOCATION(
        "CUDAMemcpyWithAttrsCommand requires CUDA >= 13.5 headers "
        "(toolkit is {}).", CUDA_VERSION);
#endif
}

void CUDACommandEncoder::visit(CustomCommand *command) noexcept {
    // Direct-storage requests never reach this visitor (`encode_dstorage` is
    // their only entry point), so every remaining custom command observes the
    // queued copies first.
    if (!_pending_dstorage_copies.empty()) { _flush_dstorage_copies(); }
    switch (command->custom_cmd_uuid()) {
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
        case to_underlying(CustomCommandUUID::CUDA_STREAM_MEM_OP): {
            encode_cuda_stream_mem_op(
                static_cast<CUDAStreamMemOpCommand *>(command));
            break;
        }
        case to_underlying(CustomCommandUUID::CUDA_MEMCPY_WITH_ATTRS): {
            encode_cuda_memcpy_with_attrs(
                static_cast<CUDAMemcpyWithAttrsCommand *>(command));
            break;
        }
        case to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY): {
            const auto &cmd = *static_cast<const BatchBufferToTextureCopyCommand *>(command);
            if (cmd.regions().empty()) { break; }
            auto mipmap_array = reinterpret_cast<const CUDATexture *>(cmd.texture());
            auto buffer = reinterpret_cast<const CUDABuffer *>(cmd.buffer());
            detail::cuda_command_encoder_detail::memcpy_buffer_to_texture_regions(
                cmd, buffer, mipmap_array, _stream->handle());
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

}// namespace cuda_command_encoder_detail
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
        auto src_pitch = (decomp_size >= padded_size && padded_size != tight_size) ? dstorage_texture_row_pitch(storage, size.x) : 0u;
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

}// namespace cuda_command_encoder_detail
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

namespace {

/// Report a read request that cannot be executed on this stream.
///
/// A request variant the stream's selected upload route cannot serve (nvCOMP input
/// on a forced `HostStaged` stream, a compressed read whose source has no device
/// address, a missing ring) is *rejected explicitly*: it is never silently handed
/// to another route, in particular never to the mapped path behind the
/// caller's back.  Without an error handler the rejection is fatal, which is the
/// documented direct-storage fail-closed contract.
void dstorage_read_reject(CUDADStorageStream *stream, DStorageErrorCode code,
                          uint64_t cancellation_tag, luisa::string message) noexcept {
    if (stream->has_error_handler()) {
        stream->report_error(code, 0, cancellation_tag, std::move(message));
        return;
    }
    LUISA_ERROR_WITH_LOCATION("{}", message);
}

}// namespace

void CUDACommandEncoder::_encode_dstorage_read(
    const DStorageReadCommand::Source &source,
    const DStorageReadCommand::Request &request,
    DStorageCompression compression, bool compressed,
    size_t source_size, size_t transfer, bool unordered,
    uint64_t cancellation_tag) noexcept {
    auto *dstream = static_cast<CUDADStorageStream *>(_stream);
    // ---- direction guard --------------------------------------------------
    // A stream is created as exactly one direction. Validation is optional and
    // DeviceInterface can be called directly, so the wrong direction is rejected
    // here as well, before any byte is encoded.
    if (dstream->is_download()) {
        LUISA_ERROR_WITH_LOCATION(
            "A direct-storage read command was submitted to a Download stream. "
            "Reads require an Upload stream; the two directions use separate "
            "streams and events.");
        return;
    }
    // The device entry point has checked the internal type tag before this cast
    // (see `CUDADevice::create_dstorage_stream` / `dispatch_dstorage`).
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
    // A positional (streaming) file is not part of the device-to-device queue
    // below at all: it is served by positional reads into staging memory.
    // Everything already queued has to reach the stream first to keep the
    // command order.
    if (auto *file_source = luisa::get_if<DStorageReadCommand::FileSource>(&source);
        file_source != nullptr && file_source->handle != invalid_resource_handle) {
        auto *source_file = reinterpret_cast<CUDAMappedFile *>(file_source->handle);
        if (compression != DStorageCompression::None) {
            // nvCOMP decompression reads a *device-addressable* source.  A
            // positional (streaming) file has none, and a forced upload
            // `HostStaged` stream promises never to take the mmap/registration
            // route, so both cases are rejected explicitly instead of being
            // silently served by another route or aborting in the copy path below.
            //
            // Note the limitation this states rather than hides: the bounded
            // positional-read ring is a *plain byte* H2D route, so a compressed
            // request on a forced `HostStaged` stream (or on a positional file) is
            // unsupported in this build - decompression would need the source in
            // device memory, i.e. a staging round trip that this route does not
            // implement.  The request is rejected with that reason; it is never
            // silently served by the mapped path.
            if (dstream->upload_host_staged() || source_file->device_address() == 0u) {
                dstorage_read_reject(
                    dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                    luisa::format(
                        "DStorage upload stream cannot serve a {} compressed file read: "
                        "decompression needs a device-addressable source, and {}. That "
                        "combination is unsupported here (and is not silently re-routed "
                        "to the mmap path): either read the file uncompressed through "
                        "DStorageUploadFileIOMode::HostStaged, or keep the file mapped "
                        "(Auto) so its registration can feed the decompressor.",
                        luisa::to_string(compression),
                        dstream->upload_host_staged() ?
                            "this stream forces DStorageUploadFileIOMode::HostStaged, "
                            "whose ring is a plain host-to-device staging route with no "
                            "device-addressable view" :
                            "this request's source is a positional file without a "
                            "registration"));
                return;
            }
        } else if (source_file->is_streaming() || dstream->upload_host_staged()) {
            // A streaming file has no mapping/registration at all, and a stream
            // that forces `HostStaged` must not use one even when the file has it:
            // both are served by the bounded positional-reader/H2D ring, so neither
            // can exhaust a shared staging pool into pageable memory.
            _flush_dstorage_copies();
            _encode_streaming_file_read(source_file, file_source->offset_bytes,
                                        transfer, request, cancellation_tag);
            return;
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
    size = compressed ? source_size : transfer;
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
                                  luisa::to_string(compression)));
                break;
            }
            LUISA_ERROR_WITH_LOCATION(
                "Unsupported DStorage compression method {}.",
                luisa::to_string(compression));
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

namespace detail {

namespace cuda_command_encoder_detail {

/// One contiguous run of the *external* byte layout of a texture source.
///
/// The run is tightly packed inside itself: `rows_per_slice` rows of `row_bytes`
/// bytes per slice and `slices` slices, so byte `k` of the run lives in block row
/// `(k / row_bytes) % rows_per_slice` of slice `k / (row_bytes * rows_per_slice)`.
/// A tightly packed level is exactly one run; a padded
/// (`RowPitchAligned256`/`Custom`) layout is one run per (block) row, because
/// `cuMemcpy3D` cannot stride host rows of an array copy differently from the
/// array's own pitch.
struct DStorageTextureRun {
    CUarray array{nullptr};
    /// Byte offset of the run inside the source's external layout.
    size_t external_offset{0u};
    size_t bytes{0u};
    size_t src_x_bytes{0u};
    size_t src_y{0u};
    size_t src_z{0u};
    size_t row_bytes{0u};
    size_t rows_per_slice{1u};
    size_t slices{1u};
};

/// One `cuMemcpy3D` piece of a run: `height` rows of `width_bytes` bytes,
/// `depth` slices, starting at `(src_x_bytes, src_y, src_z)` of the array.
struct DStorageTexturePiece {
    CUarray array{nullptr};
    size_t src_x_bytes{0u};
    size_t src_y{0u};
    size_t src_z{0u};
    size_t width_bytes{0u};
    size_t height{1u};
    size_t depth{1u};
    size_t dst_pitch{0u};
};

/// Block size, in bytes, of one block of `storage`.  A horizontal split of a
/// block-compressed row is only expressible on block granularity, so this is the
/// alignment a chunk boundary must respect for such a format.
[[nodiscard]] static size_t dstorage_texture_block_bytes(PixelStorage storage) noexcept {
    auto block = dstorage_texture_block_size(storage);
    return block.x == 1u && block.y == 1u ? size_t{1u} : pixel_storage_size(storage, uint3{1u, 1u, 1u});
}

/// Append the runs of one mip level to `out`.
///
/// The external layout is the one described by `layout`/`row_pitch`/
/// `slice_pitch` (see `dstorage_cmd.h`), which starts at `external_base` of the
/// request's output bytes.
static void append_texture_level_runs(luisa::vector<DStorageTextureRun> &out,
                                      CUarray array, PixelStorage storage,
                                      uint3 size, uint3 offset,
                                      size_t external_base,
                                      DStorageTextureLayout layout,
                                      uint32_t row_pitch,
                                      uint32_t slice_pitch) noexcept {
    auto tight_row = dstorage_texture_tight_row_pitch(storage, size.x);
    auto rows = dstorage_texture_row_count(storage, size.y);
    auto eff_row = dstorage_texture_effective_row_pitch(storage, size.x, layout, row_pitch);
    auto eff_slice = dstorage_texture_effective_slice_pitch(
        storage, size.xy(), layout, row_pitch, slice_pitch);
    auto block = dstorage_texture_block_size(storage);
    // `srcXInBytes` is a byte offset, and a texel offset only converts to one for
    // a format whose block is one texel wide.  `pixel_storage_size` rounds up to
    // whole blocks, so the caller's `offset.x` has to be block aligned for it to
    // describe the same texel (the encoder rejects the other case up front).
    auto src_x_bytes = pixel_storage_size(storage, uint3{offset.x, 1u, 1u});
    auto src_row = offset.y / block.y;
    if (eff_row == tight_row && eff_slice == rows * eff_row) {
        // Tightly packed level: one run whose rows and slices are contiguous.
        // `rows` (not `size.y`) is the number of array rows, i.e. the number of
        // *block* rows for a BC/ASTC format.
        out.emplace_back(DStorageTextureRun{
            .array = array,
            .external_offset = external_base,
            .bytes = eff_slice * size.z,
            .src_x_bytes = src_x_bytes,
            .src_y = src_row,
            .src_z = offset.z,
            .row_bytes = tight_row,
            .rows_per_slice = rows,
            .slices = size.z});
        return;
    }
    // Padded external rows: one run per (block) row, so the gaps between the
    // rows stay visible to the chunk walk and are zeroed with the chunk.
    for (auto z = 0u; z < size.z; ++z) {
        for (auto y = 0u; y < rows; ++y) {
            out.emplace_back(DStorageTextureRun{
                .array = array,
                .external_offset = external_base + z * eff_slice + y * eff_row,
                .bytes = tight_row,
                .src_x_bytes = src_x_bytes,
                .src_y = src_row + y,
                .src_z = offset.z + z,
                .row_bytes = tight_row,
                .rows_per_slice = 1u,
                .slices = 1u});
        }
    }
}

/// Emit one piece into a host destination (`dst` is the piece's first byte).
/// `engine` (non-null) only receives the "one GPU copy was submitted" counter of
/// the download stream; it never changes the copy itself.
static void emit_host_copy(const DStorageTexturePiece &piece, void *dst,
                           CUstream stream,
                           CUDADStorageDownloadEngine *engine) noexcept {
    CUDA_MEMCPY3D memcpy{};
    memcpy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    memcpy.srcArray = piece.array;
    memcpy.srcXInBytes = piece.src_x_bytes;
    memcpy.srcY = piece.src_y;
    memcpy.srcZ = piece.src_z;
    memcpy.dstMemoryType = CU_MEMORYTYPE_HOST;
    memcpy.dstHost = dst;
    memcpy.dstPitch = piece.dst_pitch;
    memcpy.dstHeight = piece.height;
    memcpy.WidthInBytes = piece.width_bytes;
    memcpy.Height = piece.height;
    memcpy.Depth = piece.depth;
    LUISA_CHECK_CUDA(cuMemcpy3DAsync(&memcpy, stream));
    if (engine != nullptr) { engine->note_copy_submission(); }
}

/// Emit the pieces of `run` that fall inside the window `[window_begin,
/// window_end)` (both in external bytes), at their offset inside the window.
///
/// Returns false when the intersection can only start or end inside a block of a
/// block-compressed row, i.e. when it cannot be expressed as a `cuMemcpy3D`
/// without silently copying the wrong bytes.
template<typename Emit>
[[nodiscard]] static bool emit_run_pieces(const DStorageTextureRun &run,
                                          size_t window_begin, size_t window_end,
                                          size_t block_bytes,
                                          Emit &&emit) noexcept {
    auto begin = std::max(window_begin, run.external_offset);
    auto end = std::min(window_end, run.external_offset + run.bytes);
    if (begin >= end) { return true; }
    auto block_aligned = [block_bytes](size_t value) noexcept {
        return block_bytes <= 1u || value % block_bytes == 0u;
    };
    auto skip = begin - run.external_offset;
    auto remaining = end - begin;
    auto dst = begin - window_begin;
    auto slice_bytes = run.row_bytes * run.rows_per_slice;
    auto slice = skip / slice_bytes;
    auto within_slice = skip - slice * slice_bytes;
    auto row = within_slice / run.row_bytes;
    auto x = within_slice - row * run.row_bytes;
    while (remaining != 0u) {
        if (x != 0u) {
            // The window starts (or a previous piece ended) inside this row: one
            // single-row copy for the tail of the row.
            auto piece = std::min(remaining, run.row_bytes - x);
            if (!block_aligned(x) || !block_aligned(piece)) { return false; }
            emit(dst, DStorageTexturePiece{run.array, run.src_x_bytes + x,
                                           run.src_y + row, run.src_z + slice,
                                           piece, 1u, 1u, run.row_bytes});
            remaining -= piece;
            dst += piece;
            x = 0u;
            if (++row == run.rows_per_slice) {
                row = 0u;
                ++slice;
            }
            continue;
        }
        if (remaining < run.row_bytes) {
            // A partial last row.
            if (!block_aligned(remaining)) { return false; }
            emit(dst, DStorageTexturePiece{run.array, run.src_x_bytes,
                                           run.src_y + row, run.src_z + slice,
                                           remaining, 1u, 1u, run.row_bytes});
            return true;
        }
        auto rows_total = remaining / run.row_bytes;
        if (row == 0u && rows_total >= run.rows_per_slice) {
            // Whole slices: one depth copy.
            auto slices = rows_total / run.rows_per_slice;
            auto bytes = slices * slice_bytes;
            emit(dst, DStorageTexturePiece{run.array, run.src_x_bytes,
                                           run.src_y, run.src_z + slice,
                                           run.row_bytes, run.rows_per_slice,
                                           slices, run.row_bytes});
            remaining -= bytes;
            dst += bytes;
            slice += slices;
            continue;
        }
        auto rows_here = std::min(rows_total, run.rows_per_slice - row);
        auto bytes = rows_here * run.row_bytes;
        emit(dst, DStorageTexturePiece{run.array, run.src_x_bytes,
                                       run.src_y + row, run.src_z + slice,
                                       run.row_bytes, rows_here, 1u, run.row_bytes});
        remaining -= bytes;
        dst += bytes;
        row += rows_here;
        if (row == run.rows_per_slice) {
            row = 0u;
            ++slice;
        }
    }
    return true;
}

/// Walk the output of one download in *external byte space* `[0, transfer)`.
///
/// Every chunk is a contiguous window of the external layout, so zeroing the whole
/// window (which each sink does in `begin`) covers the entire output: interior row
/// and slice padding as well as the trailing padding after the last row, even over
/// a destination that already held data.  Window boundaries are snapped down to a
/// row boundary (and, for a block-compressed format, to a block boundary) unless a
/// single row is larger than the ring chunk - then the row itself is split, which
/// needs block-granular splits to be expressible.
///
/// Returns false when the plan cannot be expressed (a block-compressed row that
/// cannot be split at the chunk granularity); nothing is encoded in that case, so
/// the caller can reject the request before it reserves anything.
template<typename BeginChunk, typename EmitPiece, typename EndChunk>
[[nodiscard]] static bool walk_download_chunks(
    size_t transfer, size_t chunk_capacity,
    const luisa::vector<DStorageTextureRun> &runs, size_t block_bytes,
    BeginChunk &&begin_chunk, EmitPiece &&emit_piece,
    EndChunk &&end_chunk) noexcept {

    auto find_run = [&runs](size_t &cursor, size_t position) noexcept -> const DStorageTextureRun * {
        while (cursor < runs.size() &&
               runs[cursor].external_offset + runs[cursor].bytes <= position) { ++cursor; }
        if (cursor < runs.size() && runs[cursor].external_offset <= position) {
            return &runs[cursor];
        }
        return nullptr;
    };
    auto cursor = size_t{0u};
    auto begin = size_t{0u};
    while (begin < transfer) {
        auto end = begin + std::min(chunk_capacity, transfer - begin);
        if (end < transfer) {
            auto probe = cursor;
            if (auto *run = find_run(probe, end); run != nullptr) {
                auto within = end - run->external_offset;
                if (within % run->row_bytes != 0u) {
                    auto row_start = end - within % run->row_bytes;
                    if (row_start > begin) {
                        // Prefer a row boundary: the whole chunk is then made of
                        // whole rows and no piece needs a horizontal split.
                        end = row_start;
                    } else {
                        // The row itself is larger than one chunk: split it, but
                        // only on a boundary the format can express.
                        auto room = std::min(chunk_capacity, run->row_bytes - (begin - row_start));
                        auto length = room - room % std::max<size_t>(block_bytes, 1u);
                        if (length == 0u) { return false; }
                        end = begin + length;
                    }
                }
            }
        }
        auto last = end >= transfer;
        begin_chunk(begin, end - begin, last);
        if (!runs.empty()) {
            auto piece_cursor = cursor;
            while (piece_cursor < runs.size() &&
                   runs[piece_cursor].external_offset < end) {
                if (!emit_run_pieces(runs[piece_cursor], begin, end, block_bytes,
                                     emit_piece)) {
                    return false;
                }
                ++piece_cursor;
            }
        }
        end_chunk(last);
        while (cursor < runs.size() &&
               runs[cursor].external_offset + runs[cursor].bytes <= end) { ++cursor; }
        begin = end;
    }
    return true;
}

}

}// namespace detail::cuda_command_encoder_detail

namespace {

/// Report a write request that cannot be executed.  A wrong direction / invalid
/// layout / illegal growth is a *runtime contract* error (fail loud), while an
/// asynchronous I/O failure keeps the recoverable callback contract.  Both paths
/// are centralized here so no rejection is ever silently dropped.
void dstorage_write_reject(CUDADStorageStream *stream, DStorageErrorCode code,
                           uint64_t cancellation_tag, luisa::string message,
                           bool contract_error) noexcept {
    if (!contract_error && stream->has_error_handler()) {
        stream->report_error(code, 0, cancellation_tag, std::move(message));
        return;
    }
    LUISA_ERROR_WITH_LOCATION("{}", message);
}

}// namespace

void CUDACommandEncoder::visit(DStorageWriteCommand *command) noexcept {
    // One submitted download command with one descriptor (diagnostics only).
    if (auto *dstream = static_cast<CUDADStorageStream *>(_stream);
        dstream->is_download() && dstream->download_engine() != nullptr) {
        dstream->download_engine()->counters().commands.fetch_add(1u, std::memory_order_relaxed);
    }
    _encode_dstorage_write(command->source(), command->destination(),
                           command->flush_on_completion(),
                           command->cancellation_tag());
}
void CUDACommandEncoder::visit(DStorageWriteBatchCommand *command) noexcept {
    auto tag = command->cancellation_tag();
    if (auto *dstream = static_cast<CUDADStorageStream *>(_stream);
        dstream->is_download() && dstream->download_engine() != nullptr) {
        dstream->download_engine()->counters().commands.fetch_add(1u, std::memory_order_relaxed);
    }
    for (auto &&desc : command->requests()) {
        _encode_dstorage_write(desc.source, desc.destination,
                               desc.flush_on_completion(), tag);
    }
}

void CUDACommandEncoder::_encode_dstorage_write(
    const DStorageWriteCommand::Source &source,
    const DStorageWriteCommand::Destination &destination,
    bool flush, uint64_t cancellation_tag) noexcept {

    using namespace detail::cuda_command_encoder_detail;
    using Source = DStorageWriteCommand::Source;
    using Destination = DStorageWriteCommand::Destination;

    auto *dstream = static_cast<CUDADStorageStream *>(_stream);
    auto fail_append_receipt = [&destination] noexcept {
        if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination);
            append != nullptr && append->receipt != nullptr) {
            append->receipt->set_failed();
        }
    };
    // Validation is optional and DeviceInterface can be called directly, so the
    // direction is re-checked here: an upload stream never accepts a
    // write, and a download stream never accepts an upload-source command.
    if (!dstream->is_download()) {
        LUISA_ERROR_WITH_LOCATION(
            "A direct-storage write command was submitted to an Upload stream. "
            "Writes require a Download stream (DStorageStreamType::Download); "
            "uploads and downloads use separate streams and events.");
        return;
    }
    auto *engine = dstream->download_engine();
    if (engine == nullptr || !engine->valid()) {
        dstorage_write_reject(dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                              "The download stream has no usable readback ring.", true);
        return;
    }
    // One encoded download descriptor (diagnostics only): a single write command
    // carries one descriptor, a write batch one per request.
    engine->counters().descriptors.fetch_add(1u, std::memory_order_relaxed);
    // `download_queue_capacity` bounds outstanding download work: apply the
    // backpressure before this request reserves anything, so a caller that
    // queues thousands of writes pays for a bounded ring, not unbounded memory.
    // The wait is served by the download worker's retirement notifications; this
    // thread never runs a host stage.
    dstream->await_download_capacity();
    if (cancellation_tag != 0u && dstream->cancelled(cancellation_tag)) {
        // Same contract as the read path: dropped before any work. An append
        // receipt still needs a terminal state even though no range is reserved.
        fail_append_receipt();
        dstream->note_cancelled();
        if (dstream->has_error_handler()) {
            dstream->report_error(DStorageErrorCode::Cancelled, 0, cancellation_tag,
                                  luisa::format("DirectStorage write was cancelled "
                                                "(tag {:#x} matched an active filter).",
                                                cancellation_tag));
        }
        return;
    }

    // ---- 1. shared plan (pure: no reservation, no zero-fill) --------------
    luisa::shared_ptr<DStorageFileControl> control;
    luisa::shared_ptr<DStorageAppendReceipt> receipt;
    if (auto file = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
        control = file->control;
    } else if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
        control = append->control;
        receipt = append->receipt;
    }
    DStorageWriteDestinationState state{};
    if (control != nullptr) { state = dstorage_write_destination_state(*control); }
    DStorageWritePlan plan{};
    if (auto reject = dstorage_plan_write(source, destination, state, plan);
        reject != DStorageWriteReject::None) {
        dstorage_write_reject(
            dstream, DStorageErrorCode::Unsupported, cancellation_tag,
            luisa::format("DStorage write rejected ({}): {} byte(s) requested.",
                          dstorage_write_reject_name(reject),
                          DStorageWriteCommand::required_source_size_bytes(source)),
            true);
        return;
    }
    // A zero-byte fixed/growing write is a true no-op. A zero-byte append still
    // carries a receipt, so it becomes an ordered completion marker below. The
    // shared pure planner returns before destination resolution for zero bytes,
    // hence supply the append-only mode/frontier here without changing the plan.
    if (plan.no_op) {
        if (receipt == nullptr) { return; }
        plan.grows = true;
        plan.data_offset_bytes = state.reserved_size_bytes;
    }
    if (luisa::holds_alternative<DStorageWriteCommand::SparseTileSource>(source)) {
        // CUDA has no sparse resources, so a sparse-tile download cannot be
        // produced at all: report it as unsupported instead of writing bytes that
        // do not describe a tile.
        fail_append_receipt();
        dstorage_write_reject(
            dstream, DStorageErrorCode::Unsupported, cancellation_tag,
            "CUDA direct storage does not support sparse-tile downloads "
            "(DStorageCapabilities::supports_sparse_download is false).",
            false);
        return;
    }

    // ---- 2. destination handle (never dereference an invalid handle) ------
    auto is_file_destination =
        luisa::holds_alternative<DStorageWriteCommand::FileDestination>(destination) ||
        luisa::holds_alternative<DStorageWriteCommand::AppendFileDestination>(destination);
    CUDAMappedFile *file = nullptr;
    if (auto f = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
        file = f->handle == invalid_resource_handle ? nullptr : reinterpret_cast<CUDAMappedFile *>(f->handle);
    } else if (auto a = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
        file = a->handle == invalid_resource_handle ? nullptr : reinterpret_cast<CUDAMappedFile *>(a->handle);
    }
    if (is_file_destination && (file == nullptr || !file->is_valid() || !file->writable())) {
        dstorage_write_reject(
            dstream, DStorageErrorCode::Unsupported, cancellation_tag,
            "DStorage write destination is not a writable file handle.", true);
        return;
    }
    CUDAPinnedMemory *pinned = nullptr;
    if (auto m = luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination)) {
        pinned = m->handle == invalid_resource_handle ? nullptr : reinterpret_cast<CUDAPinnedMemory *>(m->handle);
        if (pinned == nullptr || pinned->host_pointer() == nullptr || !pinned->writable()) {
            dstorage_write_reject(
                dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                pinned == nullptr ? luisa::string{"DStorage write destination is not a valid host "
                                                  "memory handle."} :
                                    luisa::format("DStorage write destination is not a writable host "
                                                  "range (usage = {}).",
                                                  dstorage_host_memory_usage_name(pinned->usage())),
                true);
            return;
        }
        if (m->offset_bytes > pinned->size_bytes() ||
            plan.data_size_bytes > pinned->size_bytes() - m->offset_bytes) {
            dstorage_write_reject(
                dstream, DStorageErrorCode::OutOfRange, cancellation_tag,
                luisa::format("DStorage write range [{}, {}) exceeds the pinned "
                              "destination of {} byte(s).",
                              m->offset_bytes, m->offset_bytes + plan.data_size_bytes,
                              pinned->size_bytes()),
                true);
            return;
        }
    }
    auto *raw = luisa::get_if<DStorageWriteCommand::RawMemoryDestination>(&destination);
    // `page_aligned_io` is a caller promise ("every native file/device offset and
    // byte count of this stream is 4 KiB aligned", see `DStorageStreamOption`); a
    // violation is an error, never a silent unaligned transfer.
    if (dstream->page_aligned_io()) {
        constexpr auto kPageAlignment = size_t{4096u};
        auto aligned = [](size_t value) noexcept { return value % kPageAlignment == 0u; };
        auto source_offset = size_t{0u};
        if (auto buffer = luisa::get_if<DStorageWriteCommand::BufferSource>(&source)) {
            source_offset = buffer->offset_bytes;
        }
        auto destination_offset = size_t{0u};
        if (pinned != nullptr) {
            destination_offset = luisa::get<DStorageWriteCommand::MemoryDestination>(destination).offset_bytes;
        } else if (luisa::holds_alternative<DStorageWriteCommand::AppendFileDestination>(destination)) {
            // The append's actual offset is the reservation frontier, not the
            // zero-initialized local variable used before reserve_append().
            destination_offset = state.reserved_size_bytes;
        } else if (is_file_destination) {
            destination_offset = luisa::get<DStorageWriteCommand::FileDestination>(destination).offset_bytes;
        }
        if (!aligned(plan.data_size_bytes) || !aligned(source_offset) ||
            !aligned(destination_offset)) {
            dstorage_write_reject(
                dstream, DStorageErrorCode::OutOfRange, cancellation_tag,
                luisa::format("DStorageStreamOption::page_aligned_io promised 4 KiB "
                              "aligned offsets and sizes, but this request uses "
                              "source offset {}, destination offset {} and {} byte(s).",
                              source_offset, destination_offset, plan.data_size_bytes),
                true);
            return;
        }
    }

    // ---- 3. source geometry and chunk plan (fallible, before reserving) ---
    auto transfer = plan.data_size_bytes;
    luisa::vector<DStorageTextureRun> runs;
    CUdeviceptr buffer_source_address{0u};
    // Byte granularity a horizontal split of one texture row has to respect.
    auto block_bytes = size_t{1u};
    if (auto texture = luisa::get_if<DStorageWriteCommand::TextureSource>(&source)) {
        auto *array_texture = reinterpret_cast<const CUDATexture *>(texture->handle);
        // The region has to address the selected mip: the shared plan checks the
        // layout/size, this checks the actual resource.
        auto mip_size = max(array_texture->size() >> texture->level, 1u);
        auto region_offset = uint3{texture->offset[0], texture->offset[1], texture->offset[2]};
        auto region = uint3{texture->size[0], texture->size[1], texture->size[2]};
        LUISA_ASSERT(all(region_offset + region <= mip_size),
                     "DStorageWriteCommand region (offset {} + size {}) exceeds the "
                     "source mip ({}).",
                     region_offset, region, mip_size);
        // A block-compressed region offset is expressed in texels while the copy
        // is expressed in bytes and block rows, so only a block-aligned offset
        // describes the same bytes.  Anything else is rejected instead of being
        // rounded into a different sub-region.
        auto block = dstorage_texture_block_size(texture->storage);
        if (block.x != 1u || block.y != 1u) {
            if (region_offset.x % block.x != 0u || region_offset.y % block.y != 0u) {
                dstorage_write_reject(
                    dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                    luisa::format("DStorage download region offset ({}, {}) of a "
                                  "block-compressed texture must be a multiple of "
                                  "its {}x{} block.",
                                  region_offset.x, region_offset.y, block.x, block.y),
                    true);
                return;
            }
            block_bytes = dstorage_texture_block_bytes(texture->storage);
        }
        append_texture_level_runs(
            runs, array_texture->level(texture->level), texture->storage,
            region, region_offset, 0u, texture->layout,
            texture->row_pitch_bytes, texture->slice_pitch_bytes);
    } else if (auto mips = luisa::get_if<DStorageWriteCommand::MultiSubresourceTextureSource>(&source)) {
        // A mip chain is packed in ascending level order (see
        // `dstorage_multi_subresource_source_size`), so the external offsets the
        // runs record are the packed ones and each level becomes its own runs.
        auto *array_texture = reinterpret_cast<const CUDATexture *>(mips->handle);
        auto base = uint3{mips->base_size[0], mips->base_size[1], mips->base_size[2]};
        auto block = dstorage_texture_block_size(mips->storage);
        if (block.x != 1u || block.y != 1u) {
            block_bytes = dstorage_texture_block_bytes(mips->storage);
        }
        auto consumed = size_t{0u};
        auto end_level = mips->first_level + mips->level_count;
        for (auto level = mips->first_level; level < end_level; ++level) {
            auto shift = level >= 32u ? 31u : level;
            auto mip = max(base >> shift, 1u);
            append_texture_level_runs(
                runs, array_texture->level(level), mips->storage, mip,
                uint3::zero(), consumed, mips->layout, 0u, 0u);
            consumed += dstorage_texture_source_size(mips->storage, mip, mips->layout);
        }
    } else if (auto buffer = luisa::get_if<DStorageWriteCommand::BufferSource>(&source)) {
        auto *source_buffer = reinterpret_cast<const CUDABuffer *>(buffer->handle);
        LUISA_ASSERT(buffer->offset_bytes <= source_buffer->size_bytes() &&
                         transfer <= source_buffer->size_bytes() - buffer->offset_bytes,
                     "DStorageWriteCommand source buffer is too small.");
        buffer_source_address = source_buffer->device_address() + buffer->offset_bytes;
    }
    auto stream = _stream->handle();
    auto capacity = engine->chunk_size();
    // Validate the whole chunk plan *before* anything is reserved: a chunk that
    // cannot be expressed (a block-compressed row that cannot be split at the
    // configured chunk size) must not leave a reservation, a growth entry or a
    // `Reserved` receipt behind.
    if (!walk_download_chunks(
            transfer, capacity, runs, block_bytes,
            [](size_t, size_t, bool) noexcept {},
            [](size_t, const DStorageTexturePiece &) noexcept {},
            [](bool) noexcept {})) {
        dstorage_write_reject(
            dstream, DStorageErrorCode::Unsupported, cancellation_tag,
            luisa::format("DStorage download cannot split a {} byte block row at the "
                          "configured download_chunk_size of {} byte(s); increase "
                          "download_chunk_size.",
                          block_bytes, capacity),
            true);
        return;
    }

    // ---- 4. reservation (submission order, no waiting) --------------------
    auto destination_offset = plan.data_offset_bytes;
    auto frontier = size_t{0u};
    auto growth_sequence = uint64_t{0u};
    auto has_growth = false;
    auto zero_fill_offset = size_t{0u};
    auto zero_fill_size = size_t{0u};
    if (plan.grows) {
        LUISA_ASSERT(file != nullptr,
                     "A growing direct-storage write needs a file destination.");
        DStorageFileControl::Reservation reservation{};
        if (luisa::holds_alternative<DStorageWriteCommand::AppendFileDestination>(destination)) {
            reservation = control->reserve_append(transfer);
        } else {
            reservation = control->reserve_positioned(plan.data_offset_bytes, transfer);
        }
        if (!reservation.ok()) {
            dstorage_write_reject(
                dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                luisa::format("DStorage write reservation failed ({}).",
                              reservation.status == DStorageFileControl::Reservation::Status::GrowthFailed ? "GrowthFailed" : "Overflow"),
                true);
            return;
        }
        destination_offset = reservation.offset_bytes;
        frontier = reservation.frontier_after;
        // Diagnostics: one append reservation was accepted for this stream (the
        // positioned-growth case reserves a range too, but is not an append).
        if (luisa::holds_alternative<DStorageWriteCommand::AppendFileDestination>(destination)) {
            engine->counters().append_reservations.fetch_add(1u, std::memory_order_relaxed);
        }
        // The gap is the leading interval `[previous_reserved, min(offset,
        // frontier))`; the data range is written separately and never overlaps it.
        zero_fill_offset = reservation.previous_reserved_size;
        auto zero_end = std::min(reservation.offset_bytes, reservation.frontier_after);
        zero_fill_size = zero_end > zero_fill_offset ? zero_end - zero_fill_offset : 0u;
        if (reservation.extends_frontier() || (receipt != nullptr && transfer == 0u)) {
            // A zero append reserves no new range, but still needs a sequence
            // marker so its receipt cannot complete ahead of earlier appends.
            // The growth sequence is what lets *this* operation publish its
            // frontier only after every predecessor finished.  A coordinator that
            // is already poisoned fails closed *here*, before any stage exists.
            growth_sequence = file->begin_growth(frontier, control, receipt);
            if (growth_sequence == CUDAMappedFile::invalid_growth_sequence) {
                control->report_growth_failure();
                if (receipt != nullptr) { receipt->set_failed(); }
                dstorage_write_reject(
                    dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                    "DStorage write rejected (GrowthFailed): the file's growth "
                    "coordinator is already poisoned, so this reservation can never "
                    "commit.",
                    true);
                return;
            }
            has_growth = true;
        }
        if (receipt != nullptr && !receipt->set_reserved(destination_offset)) {
            // The plan proved the receipt pending, so only a concurrent reservation
            // of the same receipt can get here: fail closed without publishing.
            file->report_growth_failure();
            control->report_growth_failure();
            receipt->set_failed();
            dstorage_write_reject(
                dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                "DStorage append receipt was already reserved by another request.", true);
            return;
        }
    }

    // ---- 5. encode the chunks --------------------------------------------
    auto operation = luisa::make_shared<CUDADStorageDownloadOperation>(
        plan.grows, control, receipt);
    // A texture output has to be zeroed because its padding is part of the
    // external layout; a buffer source covers every byte of the range.
    auto zero_padding = !runs.empty();
    dstream->account_submitted(transfer);

    // A buffer source is one linear device range, so a chunk is one D2H copy at
    // its external offset; a texture source is served by the pieces below.
    // `direct_copies` counts the GPU copies the slot-less direct route emits, so
    // the retirement entry can publish the real copy count instead of an estimate.
    auto direct_copies = uint32_t{0u};
    auto copy_buffer_chunk = [&](void *chunk_base, size_t begin, size_t bytes) noexcept {
        if (!runs.empty() || bytes == 0u) { return; }
        LUISA_CHECK_CUDA(cuMemcpyDtoHAsync(
            chunk_base, buffer_source_address + begin, bytes, stream));
        direct_copies++;
        engine->note_copy_submission();
    };

    // One ring chunk: acquire a slot, zero the whole window, emit the pieces that
    // fall inside it and queue the stage of the destination kind.
    auto lease = CUDADStorageDownloadEngine::Lease{};
    auto chunk_begin = size_t{0u};
    auto chunk_bytes = size_t{0u};
    auto encode_via_ring = [&](void *destination_host, auto &&make_stage) noexcept {
        return walk_download_chunks(
            transfer, capacity, runs, block_bytes,
            [&](size_t begin, size_t bytes, bool) noexcept {
                chunk_begin = begin;
                chunk_bytes = bytes;
                // Ring pressure is a bounded wait for the download worker to
                // return a credit: the submitting thread never runs a host stage.
                lease = engine->acquire(bytes);
                // The whole staged chunk is zeroed, so every padding byte of the
                // external layout that this window covers is published as zero.
                if (zero_padding) {
                    std::memset(lease.host, 0, bytes);
                    engine->note_zero_fill(bytes);
                }
                copy_buffer_chunk(lease.host, begin, bytes);
            },
            [&](size_t dst_offset, const DStorageTexturePiece &piece) noexcept {
                emit_host_copy(piece, static_cast<std::byte *>(lease.host) + dst_offset,
                               stream, engine);
            },
            [&](bool last) noexcept {
                engine->enqueue(
                    lease,
                    make_stage(static_cast<std::byte *>(destination_host) + chunk_begin,
                               chunk_begin, chunk_bytes, last),
                    chunk_bytes, last ? 1u : 0u, last ? transfer : 0u);
            });
    };

    auto encoded = true;
    if (auto memory = luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination)) {
        LUISA_ASSERT(pinned != nullptr, "A memory destination must have been resolved.");
        // Retain the range so the caller may drop the wrapper right after the
        // dispatch; `_retain_dstorage_pinned` collapses a run on one handle.
        _retain_dstorage_pinned(pinned);
        auto *host = static_cast<std::byte *>(pinned->host_pointer()) + memory->offset_bytes;
        // A later ordinary upload that reads this range must observe the published
        // bytes, exactly like a `BufferDownloadCommand` destination.
        _stream->record_pending_host_download(host, transfer);
        if (pinned->registered()) {
            auto device = pinned->device_address() + memory->offset_bytes;
            // A texture piece is addressed *relative to the window that emitted it*
            // (`emit_run_pieces` reports `dst = begin - window_begin`), so the base
            // of the caller's range has to get that window offset back exactly once:
            // the destination is `host + begin + dst_offset`.  Adding only the
            // piece-relative offset would make every window of a multi-window texture
            // download land on `[0, window_bytes)`, overwriting the previous window's
            // rows while the correctly placed zero fill above leaves the tail stale.
            auto window_begin = size_t{0u};
            encoded = walk_download_chunks(
                transfer, capacity, runs, block_bytes,
                [&](size_t begin, size_t bytes, bool) noexcept {
                    window_begin = begin;
                    if (zero_padding) {
                        // Stream ordered: caller memory is never memset from the
                        // host at encode time (that would race an in-flight copy
                        // into the same range).
                        LUISA_CHECK_CUDA(cuMemsetD8Async(device + begin, 0, bytes, stream));
                        engine->note_zero_fill(bytes);
                    }
                    copy_buffer_chunk(host + begin, begin, bytes);
                },
                [&](size_t dst_offset, const DStorageTexturePiece &piece) noexcept {
                    emit_host_copy(piece, host + window_begin + dst_offset, stream, engine);
                    direct_copies++;
                },
                [](bool) noexcept {});
            if (encoded) {
                // No host stage is needed (the bytes went straight into
                // caller-visible memory), but the request still has to retire after
                // its copies.  The entry carries the real byte count and the real
                // copy count, so this route is *not* reported as a native zero-copy
                // one (that is `native_download_stream_registered`, never a zero
                // here).
                auto event = engine->retire_event();
                LUISA_CHECK_CUDA(cuEventRecord(event, stream));
                engine->counters().events.fetch_add(1u, std::memory_order_relaxed);
                engine->enqueue_without_slot(nullptr, event, transfer, direct_copies,
                                             1u, transfer);
            }
        } else {
            // `cuMemHostRegister` refused this caller range, so it is pageable: a
            // "direct" async D2H would silently be a synchronous pageable copy.
            // Route it through the bounded ring and publish it from the deferred
            // host stage instead.
            engine->counters().staged_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            encoded = encode_via_ring(
                host, [&operation, engine](std::byte *destination_host, size_t,
                                           size_t bytes, bool) noexcept {
                    return cuda_dstorage_make_raw_stage(engine, operation,
                                                        destination_host, bytes);
                });
        }
    } else if (raw != nullptr) {
        auto *host = static_cast<std::byte *>(raw->data);
        _stream->record_pending_host_download(host, transfer);
        // A raw pageable destination is served by the staged ring, which is the
        // documented fallback for a range the device cannot address.
        engine->counters().staged_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        encoded = encode_via_ring(
            host, [&operation, engine](std::byte *destination_host, size_t,
                                       size_t bytes, bool) noexcept {
                return cuda_dstorage_make_raw_stage(engine, operation,
                                                    destination_host, bytes);
            });
    } else {
        LUISA_ASSERT(file != nullptr, "A file destination must have been resolved.");
        // One retained reference for the whole operation; the stages take their own
        // from it (`CUDADStorageFileStage` retains once per stage).
        _retain_dstorage_file(file);
        encoded = encode_via_ring(
            nullptr, [&, stream_ptr = dstream, engine_ptr = engine,
                      file_offset = destination_offset](std::byte *, size_t begin,
                                                        size_t bytes,
                                                        bool last) noexcept {
                return cuda_dstorage_make_file_stage(
                    engine_ptr, stream_ptr, file, operation, file_offset + begin, bytes,
                    /*flush=*/flush && last,
                    /*prepare_capacity=*/begin == 0u && has_growth,
                    /*finalize=*/last, has_growth, frontier,
                    zero_fill_offset, zero_fill_size, growth_sequence);
            });
        if (transfer == 0u) {
            // walk_download_chunks() intentionally emits no chunk for an empty
            // append. Retire its receipt through a stream-ordered marker instead
            // of leaving both the request accounting and receipt pending.
            auto event = engine->retire_event();
            LUISA_CHECK_CUDA(cuEventRecord(event, stream));
            engine->counters().events.fetch_add(1u, std::memory_order_relaxed);
            engine->enqueue_without_slot(
                cuda_dstorage_make_file_stage(
                    engine, dstream, file, operation, destination_offset, 0u, flush,
                    /*prepare_capacity=*/false, /*finalize=*/true, has_growth,
                    frontier, zero_fill_offset, zero_fill_size, growth_sequence),
                event, /*copy_bytes=*/0u, /*copy_count=*/0u, 1u, 0u);
        }
    }
    if (!encoded) {
        // Defensive: the identical walk was validated before the reservation, so a
        // divergence means the plan changed underneath this encode.  Fail the
        // request instead of leaving a half-encoded one - and do it without
        // leaking any of the three pieces of state the encode consumed:
        //
        //  * the ring credit of a lease that will never be queued (`abandon()`;
        //    the next `acquire()` would otherwise trip the
        //    `_leased_not_enqueued` contract assertion),
        //  * the backlog entry of `account_submitted()` (no later chunk carries
        //    the final retire, so `pending_requests` would never return to zero),
        //  * the growth control block / append receipt (poisoned below).
        engine->abandon(lease);
        dstream->account_completed(1u, transfer);
        if (operation->mark_failed()) {
            if (operation->poisons_growth()) {
                if (file != nullptr) { file->report_growth_failure(); }
                operation->poison();
            }
            dstorage_write_reject(
                dstream, DStorageErrorCode::Unsupported, cancellation_tag,
                luisa::format("The DStorage download chunk plan of {} byte(s) changed "
                              "between validation and encoding.",
                              transfer),
                false);
        }
    }
}

void CUDACommandEncoder::_encode_streaming_file_read(
    CUDAMappedFile *file, size_t offset, size_t size,
    const DStorageReadCommand::Request &request,
    uint64_t cancellation_tag) noexcept {
    auto *dstream = static_cast<CUDADStorageStream *>(_stream);
    auto stream = _stream->handle();
    if (size == 0u) { return; }
    // ---- route --------------------------------------------------------------
    // The request is served by this stream's bounded positional-reader/H2D ring:
    // fixed-size pinned slots, positional reads on reader workers and one
    // `cuMemcpyHtoDAsync` per chunk, pipelined so the read of chunk N + 1 overlaps
    // the copy of chunk N.  There is no pageable staging fallback and no
    // stream-wide `cuStreamSynchronize` when the ring is exhausted: ring pressure
    // waits for the oldest in-flight copy of this stream only (see
    // `CUDADStorageUploadEngine`).
    auto *engine = dstream->upload_engine();
    if (engine == nullptr) {
        dstorage_read_reject(
            dstream, DStorageErrorCode::Unsupported, cancellation_tag,
            "The CUDA DStorage upload stream has no positional-read ring, so this "
            "file read cannot be served without pageable staging.");
        return;
    }
    // Only a request that feeds an H2D copy needs the ring: a host-destination read
    // (`MemoryRequest`) is one positional read straight into caller memory, so it
    // must neither pin staging memory nor be rejected by a ring configuration it
    // never uses.  This is decided before any backlog accounting below, so a
    // rejected request never leaves a submission that nothing retires.
    auto const needs_ring =
        !luisa::holds_alternative<DStorageReadCommand::MemoryRequest>(request);
    // The ring is created lazily (`Auto`) so that a stream whose files keep
    // their mapping never pins staging memory nor starts a reader thread.  This is
    // the first point where the ring is actually needed, and the context is current
    // here, so this is where it is created.  A failure is a *request*-level,
    // recoverable error (reported through the stream's error contract, fatal only
    // without a handler): it must not take down the stream, whose mapped reads still
    // work, and it must not dereference a missing ring.
    if (needs_ring && !engine->ensure_ring()) {
        // A rejected geometry is the caller's option (Unsupported); a failed
        // allocation of a usable geometry is a device error.
        auto const geometry_ok = engine->geometry_valid();
        auto const reason = geometry_ok ? engine->ring_error() : engine->geometry_error();
        dstorage_read_reject(
            dstream,
            geometry_ok ? DStorageErrorCode::DeviceError : DStorageErrorCode::Unsupported,
            cancellation_tag,
            luisa::format("The CUDA DStorage upload stream could not create its "
                          "positional-read ring for this request: {}.",
                          reason.empty() ? luisa::string_view{"unknown reason"} : reason));
        return;
    }
    // Backend recheck of the shared source contract: a write-only handle is not a
    // read source, and the request's *fixed* range has to lie inside the file.  The
    // range is taken from the request, never re-derived from a file that another
    // stream may have grown in the meantime, so a request can only ever observe the
    // bytes its own read view covers.
    if (!file->readable()) {
        dstorage_read_reject(
            dstream, DStorageErrorCode::Unsupported, cancellation_tag,
            luisa::format("DStorage read source is not a readable file handle "
                          "(access = {}).",
                          dstorage_file_access_name(file->access())));
        return;
    }
    if (offset > file->size_bytes() || size > file->size_bytes() - offset) {
        dstorage_read_reject(
            dstream, DStorageErrorCode::OutOfRange, cancellation_tag,
            luisa::format("DStorage read range [{}, {}) exceeds the {} byte(s) of a "
                          "direct-storage file source.",
                          offset, offset + size, file->size_bytes()));
        return;
    }
    _dstorage_backlog_requests += 1u;
    _dstorage_backlog_bytes += size;
    dstream->account_submitted(size);
    // One ring pass per device destination.  A failed positional read publishes one
    // error and stops the request: no later chunk is read or copied behind it.
    auto read_into_device = [&](CUdeviceptr dst, size_t bytes) noexcept {
        return engine->read_into_device(file, offset, bytes, dst, stream,
                                        cancellation_tag);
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
        // The linear staging buffer is retained until the 3D copy consumed it: the
        // free below is stream ordered, after every copy of this request.
        if (read_into_device(temp_buffer, size)) {
            detail::cuda_command_encoder_detail::memcpy_buffer_to_texture(
                temp_buffer, 0u, size,
                texture->level(dst->level), storage, region, stream,
                src_pitch, size, region_offset,
                /*source_is_host=*/false, slice_height);
        }
        LUISA_CHECK_CUDA(cuMemFreeAsync(temp_buffer, stream));
    } else if (auto *dst = luisa::get_if<DStorageReadCommand::MultiSubresourceTextureRequest>(&request)) {
        // One device copy per mip level on the same stream (the chain is packed
        // back to back in the source).
        auto *texture = reinterpret_cast<const CUDATexture *>(dst->handle);
        auto base = make_uint3(dst->base_size[0], dst->base_size[1], dst->base_size[2]);
        auto storage = dst->storage;
        auto temp_buffer = static_cast<CUdeviceptr>(0u);
        LUISA_CHECK_CUDA(cuMemAllocAsync(&temp_buffer, size, stream));
        if (read_into_device(temp_buffer, size)) {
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
        }
        LUISA_CHECK_CUDA(cuMemFreeAsync(temp_buffer, stream));
    } else if (auto *dst = luisa::get_if<DStorageReadCommand::MemoryRequest>(&request)) {
        // Host destination: the bytes never touch the device, so this stays one
        // positional read (the ring exists to feed H2D copies, not host memory).  A
        // failure follows the same reporting contract as a failed ring read.
        auto bytes = std::min(dst->size_bytes, size);
        if (!file->read(offset, bytes, dst->data)) {
            dstorage_read_reject(
                dstream, DStorageErrorCode::IoError, cancellation_tag,
                luisa::format("Failed to read {} byte(s) at offset {} from a "
                              "direct-storage file source.",
                              bytes, offset));
        }
    }
}

}// namespace luisa::compute::cuda
