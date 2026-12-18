//
// Created by mike on 1/9/26.
//

#include <cstdlib>
#include <luisa/core/pool.h>

#include "hip_check.h"
#include "../common/texture_transfer.h"
#include "hip_buffer.h"
#include "hip_device.h"
#include "hip_texture_copy_types.h"
#include "hip_texture.h"
#include "hip_bindless_array.h"
#include "hip_command_encoder.h"
#include "hip_mesh.h"
#include "hip_curve.h"
#include "hip_motion_instance.h"
#include "hip_procedural_primitive.h"
#include "hip_accel.h"
#include "hip_shader.h"

#include "luisa/core/logging.h"

namespace luisa::compute::hip {

namespace {

[[nodiscard]] bool hip_mesh_batch_disabled() noexcept {
    static const bool disabled = [] {
        using namespace std::string_view_literals;
        auto env = std::getenv("LUISA_HIP_DISABLE_MESH_BATCH");
        return env != nullptr && std::string_view{env} == "1"sv;
    }();
    return disabled;
}

}// namespace

class UserCallbackContext : public HIPCallbackContext {

public:
    using CallbackContainer = CommandList::CallbackContainer;

private:
    CallbackContainer _functions;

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

void HIPCommandEncoder::_flush_pending_mesh_builds() noexcept {
    if (_pending_mesh_builds.empty()) {
        return;
    }
    auto batch = std::move(_pending_mesh_builds);
    _pending_mesh_builds.clear();
    if (batch.size() == 1u) {
        reinterpret_cast<HIPMesh *>(batch[0]->handle())->build(*this, batch[0]);
    } else {
        HIPMesh::build_batch(*this, batch);
    }
    _stream->mark_hiprt_build_submitted();
}

void HIPCommandEncoder::commit(CommandList::CallbackContainer &&user_callbacks) noexcept {
    _flush_pending_mesh_builds();
    constexpr size_t max_deferred_download_batch = 32u;
    auto flushed_inline = false;
    if (!user_callbacks.empty() ||
        (!_deferred_downloads.empty() &&
         (_stream->deferred_download_count_locked() + _deferred_downloads.size() >=
          max_deferred_download_batch))) {
        auto queued = _stream->take_deferred_downloads_locked();
        if (!queued.empty() || !_deferred_downloads.empty()) {
            queued.insert(queued.end(), _deferred_downloads.begin(), _deferred_downloads.end());
            _deferred_downloads.clear();
            _stream->flush_deferred_downloads_inline_locked(std::move(queued));
            flushed_inline = true;
        }
    } else if (!_deferred_downloads.empty()) {
        _stream->append_deferred_downloads_locked(std::move(_deferred_downloads));
        _deferred_downloads.clear();
    }
    if (!user_callbacks.empty()) {
        _callbacks.emplace_back(
            UserCallbackContext::create(
                std::move(user_callbacks)));
    }
    if (auto callbacks = std::move(_callbacks); !callbacks.empty()) {
        _stream->callback(std::move(callbacks));
    } else if (flushed_inline) {
        static_cast<void>(hipStreamQuery(_stream->handle()));
    }
}

void HIPCommandEncoder::visit(BufferUploadCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_DEBUG_ASSERT(command->handle() != invalid_resource_handle);
    auto buffer = reinterpret_cast<const HIPBuffer *>(command->handle());
    auto binding = buffer->binding(command->offset(), command->size());
    auto data = command->data();
    auto size = command->size();
    _stream->sync_if_overlapping_host_download_locked(
        data, size, _deferred_downloads);
    with_upload_buffer(size, [&](auto upload_buffer) noexcept {
        std::memcpy(upload_buffer->address(), data, size);
        LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
            binding.ptr, upload_buffer->address(),
            size, _stream->handle()));
    });
}

void HIPCommandEncoder::visit(BufferDownloadCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_DEBUG_ASSERT(command->handle() != invalid_resource_handle);
    auto buffer = reinterpret_cast<const HIPBuffer *>(command->handle());
    auto binding = buffer->binding(command->offset(), command->size());
    auto data = command->data();
    auto size = command->size();
    auto *download_buffer = _stream->download_pool()->allocate(size, false);
    if (download_buffer != nullptr) {
        LUISA_CHECK_HIP(hipMemcpyDtoHAsync(
            download_buffer->address(), binding.ptr,
            size, _stream->handle()));
        _deferred_downloads.push_back({data, download_buffer, size});
    } else {
        _stream->sync_if_overlapping_host_download_locked(
            data, size, _deferred_downloads);
        LUISA_CHECK_HIP(hipMemcpyDtoHAsync(
            data, binding.ptr, size, _stream->handle()));
    }
    _stream->record_pending_host_download_locked(data, size);
}

void HIPCommandEncoder::visit(BufferCopyCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_DEBUG_ASSERT(command->src_handle() != invalid_resource_handle);
    LUISA_DEBUG_ASSERT(command->dst_handle() != invalid_resource_handle);
    auto src_buffer = reinterpret_cast<const HIPBuffer *>(command->src_handle());
    auto dst_buffer = reinterpret_cast<const HIPBuffer *>(command->dst_handle());
    auto size = command->size();
    auto src_binding = src_buffer->binding(command->src_offset(), size);
    auto dst_binding = dst_buffer->binding(command->dst_offset(), size);
    LUISA_CHECK_HIP(hipMemcpyDtoDAsync(dst_binding.ptr, src_binding.ptr, size, _stream->handle()));
}

namespace {

// A uniform list of small rectangles can share one grid. Keep the native
// path for isolated copies, mixed mips/layouts, volumes and other formats.
[[nodiscard]] bool try_scatter_upload(HIPCommandEncoder &encoder,
                                      const BatchBufferToTextureCopyCommand &cmd) noexcept {
    const auto regions = cmd.regions();
    constexpr size_t min_regions = 16u;
    if (regions.size() < min_regions || regions.size() > 65535u ||
        cmd.min_mip_level() != cmd.max_mip_level()) { return false; }
    auto texture = reinterpret_cast<HIPTexture *>(cmd.texture());
    auto source = reinterpret_cast<const HIPBuffer *>(cmd.buffer());
    if (texture->dimension() != 2u) { return false; }
    const auto format = texture->format();
    if (!is_block_compressed(format) && format != PixelFormat::RGBA8UInt &&
        format != PixelFormat::RGBA8UNorm) { return false; }
    transfer::validate_batch(cmd, source->size_bytes(), texture->levels(), texture->storage());
    const auto size = texture->size();
    const auto &first = regions.front();
    const auto shape = transfer::layout(cmd, first, size);
    const auto unit = static_cast<uint32_t>(pixel_storage_size(cmd.storage(), make_uint3(1u)));
    if (reinterpret_cast<uintptr_t>(source->handle()) % unit != 0u) { return false; }
    for (auto const &r : regions) {
        if (any(r.texture_extent != first.texture_extent) ||
            r.buffer_row_length != first.buffer_row_length) { return false; }
    }

    auto stream = encoder.stream();
    auto kernel = stream->device()->texture_copy_kernel(unit);
    if (!kernel) { return false; }
    auto surface = texture->upload_surface(first.mip_level);
    if (!surface) { return false; }

    // The stream's existing pinned staging pool keeps the descriptor array
    // alive until this dispatch completes. Never allocate or wait on a miss.
    auto pool = stream->upload_pool();
    void *mapped{};
    if (hipHostGetDevicePointer(&mapped, pool->memory(), 0u) != hipSuccess) { return false; }
    auto upload = pool->allocate(sizeof(TextureCopyTile) * regions.size(), false);
    if (!upload) { return false; }
    auto host = reinterpret_cast<TextureCopyTile *>(upload->address());
    auto device = static_cast<std::byte *>(mapped) + (upload->address() - pool->memory());
    for (auto const &r : regions) {
        const auto copy = transfer::layout(cmd, r, size);
        auto p = source->binding(r.buffer_offset, copy.span_bytes).ptr;
        *host++ = TextureCopyTile{static_cast<const unsigned char *>(p),
                                  static_cast<uint32_t>(copy.dst_x_bytes / unit),
                                  static_cast<uint32_t>(copy.dst_y)};
    }

    auto width = static_cast<uint32_t>(shape.row_bytes / unit);
    auto height = static_cast<uint32_t>(shape.rows);
    auto pitch = shape.row_pitch;
    constexpr uint32_t threads = 256u;
    auto groups = (width * height - 1u) / threads + 1u;
    void *args[]{&device, &surface, &pitch, &width, &height};
    LUISA_CHECK_HIP(hipModuleLaunchKernel(kernel, groups, static_cast<unsigned>(regions.size()), 1u,
                                         threads, 1u, 1u, 0u, stream->handle(), args, nullptr));
    encoder.add_callback(upload);
    return true;
}


template<typename Command>
void memcpy_buffer_to_texture(const Command &cmd, hipStream_t stream) noexcept {
    auto src = reinterpret_cast<const HIPBuffer *>(cmd.buffer());
    auto dst = reinterpret_cast<const HIPTexture *>(cmd.texture());
    // BC arrays contain one element per block. Queue every region on the
    // same stream, with no host waits or intermediate copies.
    HIP_MEMCPY3D copy{};
    copy.srcMemoryType = hipMemoryTypeDevice;
    copy.dstMemoryType = hipMemoryTypeArray;
    transfer::visit_upload(cmd, src->size_bytes(), dst->levels(), dst->storage(), dst->size(),
                           [&](const BufferToTextureCopyRegion &r, const transfer::CopyLayout &l) noexcept {
        copy.srcDevice = src->binding(r.buffer_offset, l.span_bytes).ptr;
        copy.srcPitch = l.row_pitch;
        copy.srcHeight = l.image_rows;
        copy.dstArray = dst->level(r.mip_level);
        copy.dstXInBytes = l.dst_x_bytes;
        copy.dstY = l.dst_y;
        copy.dstZ = r.texture_offset.z;
        copy.WidthInBytes = l.row_bytes;
        copy.Height = l.rows;
        copy.Depth = r.texture_extent.z;
        LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, stream));
    });
}

}// namespace

void HIPCommandEncoder::visit(BufferToTextureCopyCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_ASSERT(command->texture() != invalid_resource_handle);
    LUISA_ASSERT(command->buffer() != invalid_resource_handle);
    memcpy_buffer_to_texture(*command, _stream->handle());
}

void HIPCommandEncoder::visit(ShaderDispatchCommand *command) noexcept {
    _flush_pending_mesh_builds();
    reinterpret_cast<HIPShader *>(command->handle())->launch(*this, command);
}

void HIPCommandEncoder::visit(TextureUploadCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_ASSERT(command->handle() != invalid_resource_handle);
    auto texture = reinterpret_cast<HIPTexture *>(command->handle());
    auto array = texture->level(command->level());
    HIP_MEMCPY3D copy{};
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    auto size_bytes = pixel_storage_size(command->storage(), command->size());
    auto data = command->data();
    _stream->sync_if_overlapping_host_download_locked(
        data, size_bytes, _deferred_downloads);
    with_upload_buffer(size_bytes, [&](auto upload_buffer) noexcept {
        std::memcpy(upload_buffer->address(), data, size_bytes);
        copy.srcMemoryType = hipMemoryTypeHost;
        copy.srcHost = upload_buffer->address();
        copy.srcPitch = pitch;
        copy.srcHeight = height;
        copy.dstMemoryType = hipMemoryTypeArray;
        copy.dstArray = array;
        copy.WidthInBytes = pitch;
        copy.Height = height;
        copy.Depth = command->size().z;
        LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, _stream->handle()));
    });
}

void HIPCommandEncoder::visit(TextureDownloadCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_ASSERT(command->handle() != invalid_resource_handle);
    auto texture = reinterpret_cast<HIPTexture *>(command->handle());
    auto array = texture->level(command->level());
    HIP_MEMCPY3D copy{};
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    auto size_bytes = pixel_storage_size(command->storage(), command->size());
    copy.srcMemoryType = hipMemoryTypeArray;
    copy.srcArray = array;
    copy.WidthInBytes = pitch;
    copy.Height = height;
    copy.Depth = command->size().z;
    copy.dstMemoryType = hipMemoryTypeHost;
    copy.dstPitch = pitch;
    copy.dstHeight = height;
    auto *download_buffer = _stream->download_pool()->allocate(size_bytes, false);
    if (download_buffer != nullptr) {
        copy.dstHost = download_buffer->address();
        LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, _stream->handle()));
        _deferred_downloads.push_back({command->data(), download_buffer, size_bytes});
    } else {
        _stream->sync_if_overlapping_host_download_locked(
            command->data(), size_bytes, _deferred_downloads);
        copy.dstHost = command->data();
        LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, _stream->handle()));
    }
    _stream->record_pending_host_download_locked(command->data(), size_bytes);
}

void HIPCommandEncoder::visit(TextureCopyCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_ASSERT(command->src_handle() != invalid_resource_handle);
    LUISA_ASSERT(command->dst_handle() != invalid_resource_handle);
    auto src_texture = reinterpret_cast<HIPTexture *>(command->src_handle());
    auto dst_texture = reinterpret_cast<HIPTexture *>(command->dst_handle());
    auto src_array = src_texture->level(command->src_level());
    auto dst_array = dst_texture->level(command->dst_level());
    HIP_MEMCPY3D copy{};
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    copy.srcMemoryType = hipMemoryTypeArray;
    copy.srcArray = src_array;
    copy.dstMemoryType = hipMemoryTypeArray;
    copy.dstArray = dst_array;
    copy.WidthInBytes = pitch;
    copy.Height = height;
    copy.Depth = command->size().z;
    LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, _stream->handle()));
}

void HIPCommandEncoder::visit(TextureToBufferCopyCommand *command) noexcept {
    _flush_pending_mesh_builds();
    LUISA_ASSERT(command->texture() != invalid_resource_handle);
    LUISA_ASSERT(command->buffer() != invalid_resource_handle);
    auto texture = reinterpret_cast<HIPTexture *>(command->texture());
    auto buffer = reinterpret_cast<const HIPBuffer *>(command->buffer());
    auto copy_size_bytes = pixel_storage_size(command->storage(), command->size());
    auto buffer_binding = buffer->binding(command->buffer_offset(), copy_size_bytes);
    auto array = texture->level(command->level());
    HIP_MEMCPY3D copy{};
    auto pitch = pixel_storage_size(command->storage(), make_uint3(command->size().x, 1u, 1u));
    auto height = pixel_storage_size(command->storage(), make_uint3(command->size().xy(), 1u)) / pitch;
    copy.srcMemoryType = hipMemoryTypeArray;
    copy.srcArray = array;
    copy.dstMemoryType = hipMemoryTypeDevice;
    copy.dstDevice = buffer_binding.ptr;
    copy.dstPitch = pitch;
    copy.dstHeight = height;
    copy.WidthInBytes = pitch;
    copy.Height = height;
    copy.Depth = command->size().z;
    LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, _stream->handle()));
}

void HIPCommandEncoder::visit(AccelBuildCommand *command) noexcept {
    _flush_pending_mesh_builds();
    auto accel = reinterpret_cast<HIPAccel *>(command->handle());
    accel->build(*this, command);
    if (!command->update_instance_buffer_only()) {
        _stream->mark_hiprt_build_submitted();
    }
}

void HIPCommandEncoder::visit(MeshBuildCommand *command) noexcept {
    auto mesh = reinterpret_cast<HIPMesh *>(command->handle());
    if (!_stream->profiling_enabled() &&
        !mesh->option().motion.is_enabled() &&
        !hip_mesh_batch_disabled()) {
        for (const auto *queued : _pending_mesh_builds) {
            if (queued->handle() == command->handle()) {
                _flush_pending_mesh_builds();
                break;
            }
        }
        _pending_mesh_builds.emplace_back(command);
        return;
    }
    _flush_pending_mesh_builds();
    mesh->build(*this, command);
    _stream->mark_hiprt_build_submitted();
}

void HIPCommandEncoder::visit(CurveBuildCommand *command) noexcept {
    _flush_pending_mesh_builds();
    auto curve = reinterpret_cast<HIPCurve *>(command->handle());
    curve->build(*this, command);
    _stream->mark_hiprt_build_submitted();
}

void HIPCommandEncoder::visit(ProceduralPrimitiveBuildCommand *command) noexcept {
    _flush_pending_mesh_builds();
    auto prim = reinterpret_cast<HIPProceduralPrimitive *>(command->handle());
    prim->build(*this, command);
    _stream->mark_hiprt_build_submitted();
}

void HIPCommandEncoder::visit(MotionInstanceBuildCommand *command) noexcept {
    _flush_pending_mesh_builds();
    auto instance = reinterpret_cast<HIPMotionInstance *>(command->handle());
    instance->build(*this, command);
    _stream->mark_hiprt_build_submitted();
}

void HIPCommandEncoder::visit(BindlessArrayUpdateCommand *command) noexcept {
    _flush_pending_mesh_builds();
    auto array = reinterpret_cast<HIPBindlessArray *>(command->handle());
    array->update(*this, command);
}

void HIPCommandEncoder::visit(CustomCommand *command) noexcept {
    _flush_pending_mesh_builds();
    if (command->custom_cmd_uuid() == to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY)) {
        const auto &cmd = *static_cast<const BatchBufferToTextureCopyCommand *>(command);
        if (cmd.regions().empty()) { return; }
        if (!try_scatter_upload(*this, cmd)) {
            memcpy_buffer_to_texture(cmd, _stream->handle());
        }
    }
}

}// namespace luisa::compute::hip
