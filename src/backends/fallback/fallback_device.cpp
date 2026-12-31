//
// Created by Mike Smith on 2022/5/23.
//

#include <luisa/runtime/rhi/device_execution_info.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#if defined(__linux__)
#include "../common/device_memory_info_linux.h"
#endif
#include <luisa/core/intrin.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <cstring>

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/IR/Verifier.h>
#include <llvm/ExecutionEngine/ExecutionEngine.h>

#include <luisa/core/stl.h>
#include <luisa/core/logging.h>
#include <luisa/core/clock.h>

#include "fallback_stream.h"
#include "fallback_device.h"
#include "fallback_texture.h"
#include "fallback_mesh.h"
#include "fallback_curve.h"
#include "fallback_proc_prim.h"
#include "fallback_motion_instance.h"
#include "fallback_accel.h"
#include "fallback_bindless_array.h"
#include "fallback_shader.h"
#include "fallback_codegen.h"
#include "fallback_buffer.h"
#include "fallback_event.h"
#include "fallback_swapchain.h"

// extensions
#include "fallback_tex_compress.h"
#include "../common/embree_accel_archive.h"
#include "../common/host_pinned_memory.h"

namespace luisa::compute::fallback {

FallbackDevice::FallbackDevice(Context &&ctx, const DeviceConfig *config) noexcept
    : DeviceInterface{std::move(ctx)} {

    if (config == nullptr || config->binary_io == nullptr) {
        auto use_lmdb =
            config != nullptr && config->use_lmdb;
        _default_io =
            luisa::make_unique<DefaultBinaryIO>(
                context(), false, use_lmdb);
        _io = _default_io.get();
    } else {
        _io = config->binary_io;
    }

    // Shader dispatch establishes its FP policy on the executing worker.
    // Creating a device must not change the caller's floating-point state.

    // embree
    _rtc_device = rtcNewDevice(nullptr);
    rtcSetDeviceErrorFunction(
        _rtc_device,
        [](void *, RTCError code, const char *message) {
            if (code != RTC_ERROR_NONE) {
                LUISA_ERROR_WITH_LOCATION("Embree error (code = {}): {}",
                                          luisa::to_underlying(code), message);
            }
        },
        nullptr);
    if (luisa_fallback_bvh_stats_enabled()) {
        rtcSetDeviceMemoryMonitorFunction(
            _rtc_device,
            [](void *, ssize_t bytes, bool) noexcept -> bool {
                luisa_fallback_bvh_stats().record_alloc(bytes);
                return true;
            },
            nullptr);
    }

    // llvm
    static std::once_flag flag;
    std::call_once(flag, [] {
        ::llvm::InitializeNativeTarget();
        ::llvm::InitializeNativeTargetAsmPrinter();
    });
}

namespace api {
void luisa_fallback_dump_api_profile_if_enabled() noexcept;
}

FallbackDevice::~FallbackDevice() noexcept {
    api::luisa_fallback_dump_api_profile_if_enabled();
    if (luisa_fallback_bvh_stats_enabled()) {
        auto &s = luisa_fallback_bvh_stats();
        std::fprintf(
            stdout,
            "[fallback-bvh-stats] peak_bytes=%lld retained_bytes=%lld blas_commits=%llu blas_ms=%.3f tlas_commits=%llu tlas_ms=%.3f direct_meshes=%llu instanced_slots=%llu\n",
            static_cast<long long>(s.peak_bytes.load()),
            static_cast<long long>(s.retained_after_accel_bytes.load()),
            static_cast<unsigned long long>(s.blas_commits.load()),
            static_cast<double>(s.blas_commit_ns.load()) * 1e-6,
            static_cast<unsigned long long>(s.tlas_commits.load()),
            static_cast<double>(s.tlas_commit_ns.load()) * 1e-6,
            static_cast<unsigned long long>(s.last_direct_meshes.load()),
            static_cast<unsigned long long>(s.last_instanced_slots.load()));
        std::fflush(stdout);
    }
    _accel_archive_ext.reset();
    rtcReleaseDevice(_rtc_device);
}

void *FallbackDevice::native_handle() const noexcept {
    return reinterpret_cast<void *>(reinterpret_cast<uint64_t>(this));
}

void FallbackDevice::destroy_buffer(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackBuffer *>(handle));
}

void FallbackDevice::destroy_texture(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackTexture *>(handle));
}

void FallbackDevice::destroy_bindless_array(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackBindlessArray *>(handle));
}

void FallbackDevice::destroy_stream(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackStream *>(handle));
}

void FallbackDevice::synchronize_stream(uint64_t stream_handle) noexcept {
    reinterpret_cast<FallbackStream *>(stream_handle)->synchronize();
}

void FallbackDevice::destroy_shader(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackShader *>(handle));
}

void FallbackDevice::destroy_event(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackEvent *>(handle));
}

void FallbackDevice::destroy_mesh(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackMesh *>(handle));
}

void FallbackDevice::destroy_accel(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackAccel *>(handle));
}

void FallbackDevice::destroy_swapchain(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackSwapchain *>(handle));
}

void FallbackDevice::present_display_in_stream(uint64_t stream_handle,
                                               uint64_t swap_chain_handle,
                                               uint64_t image_handle) noexcept {
    auto stream = reinterpret_cast<FallbackStream *>(stream_handle);
    auto chain = reinterpret_cast<FallbackSwapchain *>(swap_chain_handle);
    auto image = reinterpret_cast<FallbackTexture *>(image_handle);
    chain->present(stream, image);
}

  uint FallbackDevice::compute_warp_size() const noexcept {
      return 1;
  }
    SubgroupCapabilities FallbackDevice::query_subgroup_capabilities() const noexcept {
        return {
            .features = SubgroupFeatureFlags::Basic |
                        SubgroupFeatureFlags::Vote |
                        SubgroupFeatureFlags::Arithmetic |
                        SubgroupFeatureFlags::Ballot |
                        SubgroupFeatureFlags::Shuffle |
                        SubgroupFeatureFlags::ShuffleRelative |
                        SubgroupFeatureFlags::Clustered |
                        SubgroupFeatureFlags::Quad |
                        SubgroupFeatureFlags::QuadVote |
                        SubgroupFeatureFlags::Partitioned |
                        SubgroupFeatureFlags::MultiPrefix |
                        SubgroupFeatureFlags::Rotate |
                        SubgroupFeatureFlags::SubgroupBarrier |
                        SubgroupFeatureFlags::ExtendedTypesInt8 |
                        SubgroupFeatureFlags::ExtendedTypesInt16 |
                        SubgroupFeatureFlags::ExtendedTypesInt64 |
                        SubgroupFeatureFlags::ExtendedTypesFloat16 |
                        SubgroupFeatureFlags::ExtendedTypesFloat64 |
                        SubgroupFeatureFlags::ExtendedTypesBFloat16,
            .default_size = 1u,
            .min_size = 1u,
            .max_size = 1u,
            .supported = true};
    }
  size_t FallbackDevice::compute_max_shared_memory_size() const noexcept {
    return max_shared_memory_size;
}
uint64_t FallbackDevice::memory_granularity() const noexcept {
    return 1;
}

BufferCreationInfo FallbackDevice::create_buffer(const Type *element, size_t elem_count, void *external_memory) noexcept {
    BufferCreationInfo info{};
    if (element == Type::of<IndirectKernelDispatch>()) {
        LUISA_ASSERT(external_memory == nullptr,
                     "Indirect dispatch buffers cannot wrap external memory.");
        info.element_stride = sizeof(FallbackIndirectDispatch);
        info.total_size_bytes = sizeof(FallbackIndirectDispatchHeader) +
                                info.element_stride * elem_count;
    } else if (element == Type::of<void>()) {
        info.element_stride = 1u;
        info.total_size_bytes = info.element_stride * elem_count;
    } else {
        info.element_stride = element->size();
        info.total_size_bytes = info.element_stride * elem_count;
    }
    auto buffer = external_memory == nullptr ?
                      luisa::new_with_allocator<FallbackBuffer>(info.total_size_bytes) :
                      luisa::new_with_allocator<FallbackBuffer>(static_cast<std::byte *>(external_memory), info.total_size_bytes);
    if (element == Type::of<IndirectKernelDispatch>()) {
        std::memset(buffer->data(), 0, sizeof(FallbackIndirectDispatchHeader));
    }
    info.handle = reinterpret_cast<uint64_t>(buffer);
    info.native_handle = reinterpret_cast<void *>(buffer->data());
    return info;
}

ResourceCreationInfo FallbackDevice::create_texture(PixelFormat format, uint dimension,
                                                    uint width, uint height, uint depth,
                                                    uint mipmap_levels, void *external_native_handle,
                                                    bool simultaneous_access, bool allow_raster_target) noexcept {
    if (external_native_handle == nullptr) {
        auto texture = luisa::new_with_allocator<FallbackTexture>(
            pixel_format_to_storage(format), dimension,
            make_uint3(width, height, depth), mipmap_levels);
        return {
            .handle = reinterpret_cast<uint64_t>(texture),
            .native_handle = texture->native_handle(),
        };
    }
    auto texture = luisa::new_with_allocator<FallbackTexture>(
        pixel_format_to_storage(format), dimension,
        make_uint3(width, height, depth), mipmap_levels,
        static_cast<std::byte *>(external_native_handle));
    return {
        .handle = reinterpret_cast<uint64_t>(texture),
        .native_handle = texture->native_handle(),
    };
}

ResourceCreationInfo FallbackDevice::create_stream(StreamTag stream_tag) noexcept {
    auto stream = luisa::new_with_allocator<FallbackStream>();
    return {
        .handle = reinterpret_cast<uint64_t>(stream),
        .native_handle = native_handle(),
    };
}

void FallbackDevice::dispatch(uint64_t stream_handle, CommandList &&list) noexcept {
    auto stream = reinterpret_cast<FallbackStream *>(stream_handle);
    stream->dispatch(std::move(list));
}

void FallbackDevice::set_stream_log_callback(uint64_t stream_handle, const DeviceInterface::StreamLogCallback &callback) noexcept {
    auto stream = reinterpret_cast<FallbackStream *>(stream_handle);
    stream->queue()->set_log_callback(callback);
}

SwapchainCreationInfo FallbackDevice::create_swapchain(const SwapchainOption &option, uint64_t stream_handle) noexcept {
    auto stream = reinterpret_cast<FallbackStream *>(stream_handle);
    auto sc = luisa::new_with_allocator<FallbackSwapchain>(stream, option);
    return {ResourceCreationInfo{.handle = reinterpret_cast<uint64_t>(sc),
                                 .native_handle = nullptr},
            (option.wants_hdr ? PixelStorage::FLOAT4 : PixelStorage::BYTE4)};
}

  ShaderCreationInfo FallbackDevice::create_shader(const ShaderOption &option, Function kernel) noexcept {
      {
          auto config = kernel.subgroup_config();
          auto fits_lane_1 = [&config]() noexcept {
              if (config.is_range()) {
                  return 1u >= config.min_lanes && 1u <= config.max_lanes;
              }
              return (config.min_lanes == 0u || config.min_lanes == 1u) &&
                     (config.max_lanes == 0u || config.max_lanes == 1u) &&
                     (config.preferred_lanes == 0u || config.preferred_lanes == 1u);
          }();
          if (config.mode == SubgroupSizeMode::Required) {
              if (!fits_lane_1) [[unlikely]] {
                  LUISA_ERROR(
                      "Fallback backend only supports subgroup size 1, but the kernel "
                      "requires a subgroup configuration with min={}, max={}, preferred={}.",
                      static_cast<uint32_t>(config.min_lanes),
                      static_cast<uint32_t>(config.max_lanes),
                      static_cast<uint32_t>(config.preferred_lanes));
              }
          } else if (config.mode == SubgroupSizeMode::Hint &&
                     config.has_size_request() && !fits_lane_1) {
              LUISA_WARNING(
                  "Fallback backend only supports subgroup size 1; the kernel's "
                  "requested subgroup configuration (min={}, max={}, preferred={}) "
                  "is treated as a hint and runs at 1.",
                  static_cast<uint32_t>(config.min_lanes),
                  static_cast<uint32_t>(config.max_lanes),
                  static_cast<uint32_t>(config.preferred_lanes));
          }
      }
      Clock clk;
    auto shader = luisa::new_with_allocator<FallbackShader>(this, option, kernel);
    LUISA_VERBOSE("Shader compilation took {} ms.", clk.toc());
    if (option.compile_only) {
        auto compile_ok = shader->valid();
        luisa::delete_with_allocator(shader);
        auto info = ShaderCreationInfo::make_invalid();
        info.compile_ok = compile_ok;
        return info;
    }
    ShaderCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(shader);
    info.native_handle = reinterpret_cast<void *>(shader->native_handle());
    info.block_size = kernel.block_size();
    return info;
}

ShaderCreationInfo FallbackDevice::load_shader(luisa::string_view name, luisa::span<const Type *const> arg_types) noexcept {
    auto shader = luisa::new_with_allocator<FallbackShader>(this, name, arg_types);
    if (!shader->valid()) {
        luisa::delete_with_allocator(shader);
        auto info = ShaderCreationInfo::make_invalid();
        info.compile_ok = false;
        return info;
    }
    ShaderCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(shader);
    info.native_handle = reinterpret_cast<void *>(shader->native_handle());
    info.block_size = shader->block_size();
    return info;
}

Usage FallbackDevice::shader_argument_usage(uint64_t handle, size_t index) noexcept {
    return reinterpret_cast<FallbackShader *>(handle)->argument_usage(index);
}

void FallbackDevice::signal_event(uint64_t handle, uint64_t stream_handle, uint64_t fence_value) noexcept {
    auto event = reinterpret_cast<FallbackEvent *>(handle);
    auto stream = reinterpret_cast<FallbackStream *>(stream_handle);
    stream->queue()->enqueue([event, fence_value] {
        event->signal(fence_value);
    });
}

void FallbackDevice::wait_event(uint64_t handle, uint64_t stream_handle, uint64_t fence_value) noexcept {
    auto event = reinterpret_cast<FallbackEvent *>(handle);
    auto stream = reinterpret_cast<FallbackStream *>(stream_handle);
    stream->queue()->enqueue([event, fence_value] {
        event->wait(fence_value);
    });
}

bool FallbackDevice::is_event_completed(uint64_t handle, uint64_t fence_value) const noexcept {
    auto event = reinterpret_cast<FallbackEvent *>(handle);
    return event->is_completed(fence_value);
}

void FallbackDevice::synchronize_event(uint64_t handle, uint64_t fence_value) noexcept {
    auto event = reinterpret_cast<FallbackEvent *>(handle);
    event->wait(fence_value);
}

ResourceCreationInfo FallbackDevice::create_mesh(const AccelOption &option) noexcept {
    auto mesh = luisa::new_with_allocator<FallbackMesh>(_rtc_device, option);
    return {.handle = reinterpret_cast<uint64_t>(mesh),
            .native_handle = mesh->handle()};
}

ResourceCreationInfo FallbackDevice::create_procedural_primitive(const AccelOption &option) noexcept {
    auto prim = luisa::new_with_allocator<FallbackProceduralPrim>(_rtc_device, option);
    return {.handle = reinterpret_cast<uint64_t>(prim),
            .native_handle = prim->handle()};
}

void FallbackDevice::destroy_procedural_primitive(uint64_t handle) noexcept {
    auto prim = reinterpret_cast<FallbackProceduralPrim *>(handle);
    luisa::delete_with_allocator(prim);
}

ResourceCreationInfo FallbackDevice::create_curve(const AccelOption &option) noexcept {
    auto curve = luisa::new_with_allocator<FallbackCurve>(_rtc_device, option);
    return {.handle = reinterpret_cast<uint64_t>(curve),
            .native_handle = curve->handle()};
}

void FallbackDevice::destroy_curve(uint64_t handle) noexcept {
    auto curve = reinterpret_cast<FallbackCurve *>(handle);
    luisa::delete_with_allocator(curve);
}

ResourceCreationInfo FallbackDevice::create_motion_instance(const AccelMotionOption &option) noexcept {
    auto instance = luisa::new_with_allocator<FallbackMotionInstance>(option);
    return {.handle = reinterpret_cast<uint64_t>(instance), .native_handle = instance};
}

void FallbackDevice::destroy_motion_instance(uint64_t handle) noexcept {
    auto instance = reinterpret_cast<FallbackMotionInstance *>(handle);
    luisa::delete_with_allocator(instance);
}

ResourceCreationInfo FallbackDevice::create_accel(const AccelOption &option) noexcept {
    auto accel = luisa::new_with_allocator<FallbackAccel>(_rtc_device, option);
    return ResourceCreationInfo{.handle = reinterpret_cast<uint64_t>(accel),
                                .native_handle = accel->handle()};
}

string FallbackDevice::query(luisa::string_view property) noexcept {
    using Execution = luisa::compute::DeviceExecutionInfo;
    if (property == Execution::query_name) {
        return Execution{.model = Execution::Model::SCALAR_CPU,
                         .batch_copy_cmd = true,
                         .stream_signal_event_cmd = true}.encode();
    }
#if defined(__linux__)
    if (property == luisa::compute::DeviceMemoryInfo::query_name) {
        luisa::compute::DeviceMemoryInfo info;
        info.system_available_bytes = luisa::compute::detail::query_linux_system_available_bytes();
        info.discrete_host_mapping = 0u;
        return info.encode();
    }
#endif
    return DeviceInterface::query(property);
}

DeviceExtension *FallbackDevice::extension(luisa::string_view name) noexcept {
    if (name == PinnedMemoryExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_pinned_memory_ext == nullptr) {
            _pinned_memory_ext = luisa::make_unique<HostPinnedMemoryExt>(this);
        }
        return _pinned_memory_ext.get();
    }
    if (name == TexCompressExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_tex_compress_ext == nullptr) { _tex_compress_ext = create_fallback_tex_compress_ext(); }
        return _tex_compress_ext.get();
    }
    if (name == AccelArchiveExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_accel_archive_ext == nullptr) {
            struct FallbackEmbreeArchiveTraits {
                using MeshType = FallbackMesh;
                static constexpr const char *mesh_type_name() noexcept { return "FallbackMesh"; }
                static void synchronize_stream(uint64_t stream_handle) noexcept {
                    reinterpret_cast<FallbackStream *>(stream_handle)->synchronize();
                }
                static FallbackMesh *try_cast_mesh(uint64_t mesh_handle) noexcept {
                    auto *base = reinterpret_cast<FallbackPrimBase *>(mesh_handle);
                    if (base->is_motion_instance() || !static_cast<const FallbackPrim *>(base)->is_mesh()) {
                        return nullptr;
                    }
                    return static_cast<FallbackMesh *>(base);
                }
                static void *committed_scene(const FallbackMesh *mesh) noexcept {
                    return static_cast<void *>(mesh->committed_handle());
                }
                static std::pair<const std::byte *, size_t> buffer_span(uint64_t buffer_handle) noexcept {
                    auto *buf = reinterpret_cast<FallbackBuffer *>(buffer_handle);
                    return {static_cast<const std::byte *>(buf->data()), buf->size_bytes()};
                }
            };
            _accel_archive_ext = make_embree_accel_archive_ext<FallbackEmbreeArchiveTraits>(
                AccelArchiveBackendKind::FALLBACK,
                _rtc_device,
                "embree4_fallback_cpu");
        }
        return _accel_archive_ext.get();
    }
    return DeviceInterface::extension(name);
}

void FallbackDevice::set_name(luisa::compute::Resource::Tag resource_tag, uint64_t resource_handle, luisa::string_view name) noexcept {
}

SparseBufferCreationInfo FallbackDevice::create_sparse_buffer(const Type *element, size_t elem_count) noexcept {
    return DeviceInterface::create_sparse_buffer(element, elem_count);
}

ResourceCreationInfo FallbackDevice::allocate_sparse_buffer_heap(size_t byte_size) noexcept {
    return DeviceInterface::allocate_sparse_buffer_heap(byte_size);
}

void FallbackDevice::deallocate_sparse_buffer_heap(uint64_t handle) noexcept {
    DeviceInterface::deallocate_sparse_buffer_heap(handle);
}

void FallbackDevice::update_sparse_resources(uint64_t stream_handle, vector<SparseUpdateTile> &&textures_update) noexcept {
    DeviceInterface::update_sparse_resources(stream_handle, std::move(textures_update));
}

void FallbackDevice::destroy_sparse_buffer(uint64_t handle) noexcept {
    DeviceInterface::destroy_sparse_buffer(handle);
}

ResourceCreationInfo FallbackDevice::allocate_sparse_texture_heap(size_t byte_size) noexcept {
    return DeviceInterface::allocate_sparse_texture_heap(byte_size);
}

void FallbackDevice::deallocate_sparse_texture_heap(uint64_t handle) noexcept {
    DeviceInterface::deallocate_sparse_texture_heap(handle);
}

SparseTextureCreationInfo FallbackDevice::create_sparse_texture(PixelFormat format, uint dimension, uint width, uint height, uint depth, uint mipmap_levels, bool simultaneous_access) noexcept {
    return DeviceInterface::create_sparse_texture(format, dimension, width, height, depth, mipmap_levels, simultaneous_access);
}

void FallbackDevice::destroy_sparse_texture(uint64_t handle) noexcept {
    DeviceInterface::destroy_sparse_texture(handle);
}

ResourceCreationInfo FallbackDevice::create_bindless_array(size_t size, BindlessSlotType type) noexcept {
    LUISA_ASSERT(type == BindlessSlotType::MULTIPLE);
    auto array = luisa::new_with_allocator<FallbackBindlessArray>(size);
    return ResourceCreationInfo{
        .handle = reinterpret_cast<uint64_t>(array),
        .native_handle = array->native_handle(),
    };
}

ResourceCreationInfo FallbackDevice::create_event() noexcept {
    auto event = luisa::new_with_allocator<FallbackEvent>();
    return ResourceCreationInfo{
        .handle = reinterpret_cast<uint64_t>(event),
        .native_handle = event->native_handle(),
    };
}

}// namespace luisa::compute::fallback

LUISA_EXPORT_API luisa::compute::DeviceInterface *create(luisa::compute::Context &&ctx,
                                                         const luisa::compute::DeviceConfig *config) noexcept {
    return luisa::new_with_allocator<
        luisa::compute::fallback::FallbackDevice>(
        std::move(ctx), config);
}

LUISA_EXPORT_API void destroy(luisa::compute::DeviceInterface *device) noexcept {
    luisa::delete_with_allocator(device);
}

LUISA_EXPORT_API void backend_device_names(luisa::vector<luisa::string> &names) noexcept {
    names.clear();
    names.emplace_back(luisa::cpu_name());
}

#include "../common/export_version.inl.h"
