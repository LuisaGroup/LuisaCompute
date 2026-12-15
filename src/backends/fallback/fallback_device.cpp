#include <luisa/runtime/rhi/device_execution_info.h>
#include "fallback_device.h"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>

#if LUISA_COMPUTE_FALLBACK_HAS_TBB_SCHEDULER_HANDLE
#include <oneapi/tbb/global_control.h>
#endif

#include <luisa/ast/type_registry.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/memory.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/backends/ext/fallback_config_ext.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/format.h>

#include "../common/indirect_dispatch_layout.h"
#include "../common/embree_accel_archive.h"
#include "fallback_bindless_array.h"
#include "fallback_accel.h"
#include "fallback_buffer.h"
#include "fallback_curve.h"
#include "fallback_event.h"
#include "fallback_mesh.h"
#include "fallback_motion_instance.h"
#include "fallback_procedural_primitive.h"
#include "fallback_shader.h"
#include "fallback_stream.h"
#include "fallback_swapchain.h"
#include "fallback_tex_compress.h"
#include "fallback_thread_pool.h"
#include "fallback_texture.h"

namespace luisa::compute::fallback {

namespace {

class SharedEmbreeDevice {

private:
    std::mutex _mutex;
    RTCDevice _handle{nullptr};
    size_t _ref_count{0u};
#if !defined(_WIN32) && LUISA_COMPUTE_FALLBACK_HAS_TBB_SCHEDULER_HANDLE
    bool _uses_tbb_tasking{false};
#endif

public:
    SharedEmbreeDevice() noexcept = default;

    [[nodiscard]] RTCDevice acquire() noexcept {
        std::scoped_lock lock{_mutex};
        if (_ref_count++ == 0u) {
            _handle = rtcNewDevice(nullptr);
            LUISA_ASSERT(
                _handle != nullptr,
                "Failed to create the shared Fallback Embree device.");
            rtcSetDeviceErrorFunction(
                _handle,
                [](void *, RTCError code, const char *message) noexcept {
                    if (code != RTC_ERROR_NONE) {
                        LUISA_ERROR_WITH_LOCATION(
                            "Fallback Embree error (code = {}): {}",
                            luisa::to_underlying(code), message);
                    }
                },
                nullptr);
#if !defined(_WIN32) && LUISA_COMPUTE_FALLBACK_HAS_TBB_SCHEDULER_HANDLE
            _uses_tbb_tasking =
                rtcGetDeviceProperty(
                    _handle,
                    RTC_DEVICE_PROPERTY_TASKING_SYSTEM) == 1;
#endif
            LUISA_VERBOSE(
                "Fallback Embree {}.{}.{} native ray packets: W4={}, W8={}, W16={}",
                rtcGetDeviceProperty(
                    _handle, RTC_DEVICE_PROPERTY_VERSION_MAJOR),
                rtcGetDeviceProperty(
                    _handle, RTC_DEVICE_PROPERTY_VERSION_MINOR),
                rtcGetDeviceProperty(
                    _handle, RTC_DEVICE_PROPERTY_VERSION_PATCH),
                rtcGetDeviceProperty(
                    _handle, RTC_DEVICE_PROPERTY_NATIVE_RAY4_SUPPORTED),
                rtcGetDeviceProperty(
                    _handle, RTC_DEVICE_PROPERTY_NATIVE_RAY8_SUPPORTED),
                rtcGetDeviceProperty(
                    _handle, RTC_DEVICE_PROPERTY_NATIVE_RAY16_SUPPORTED));
        }
        return _handle;
    }

    void release() noexcept {
        std::scoped_lock lock{_mutex};
        LUISA_ASSERT(
            _ref_count != 0u && _handle != nullptr,
            "Unbalanced release of shared Fallback Embree device.");
        if (--_ref_count == 0u) {
            rtcReleaseDevice(_handle);
            _handle = nullptr;
        }
    }

    ~SharedEmbreeDevice() noexcept {
#ifdef _WIN32
        // ContextImpl keeps backend DLLs mapped until ExitProcess, so this
        // destructor runs inside DllMain(DLL_PROCESS_DETACH) under the Windows
        // loader lock after worker threads have already been terminated by the
        // OS. Active devices already released _handle in ~FallbackDevice(); never
        // call rtcReleaseDevice or oneapi::tbb::finalize during process exit.
#else
        if (_handle != nullptr) {
            rtcReleaseDevice(_handle);
            _handle = nullptr;
        }
#if LUISA_COMPUTE_FALLBACK_HAS_TBB_SCHEDULER_HANDLE
        if (_uses_tbb_tasking) {
            oneapi::tbb::task_scheduler_handle scheduler{
                oneapi::tbb::attach{}};
            if (!oneapi::tbb::finalize(scheduler, std::nothrow)) {
                LUISA_WARNING_WITH_LOCATION(
                    "Failed to quiesce the Embree TBB scheduler before "
                    "unloading the Fallback backend.");
            }
        }
#endif
#endif
    }
};

[[nodiscard]] SharedEmbreeDevice &shared_embree_device() noexcept {
    static SharedEmbreeDevice device;
    return device;
}

}// namespace

// Every fallback buffer already aliases CPU-accessible memory, so pinning is a
// plain host allocation (or an alias of the caller's pointer) rather than a
// driver registration.
class FallbackPinnedMemoryExt final : public PinnedMemoryExt {
private:
    FallbackDevice *_device;

public:
    explicit FallbackPinnedMemoryExt(FallbackDevice *device) noexcept
        : _device{device} {}
    [[nodiscard]] DeviceInterface *device() const noexcept override { return _device; }

protected:
    [[nodiscard]] BufferCreationInfo _pin_host_memory(
        const Type *elem_type, size_t elem_count,
        void *host_ptr, const PinnedMemoryOption &) noexcept override {
        return _device->create_buffer(elem_type, elem_count, host_ptr);
    }
    [[nodiscard]] BufferCreationInfo _allocate_pinned_memory(
        const Type *elem_type, size_t elem_count,
        const PinnedMemoryOption &) noexcept override {
        return _device->create_buffer(elem_type, elem_count, nullptr);
    }
};

FallbackDevice::FallbackDevice(
    Context &&context, const DeviceConfig *config) noexcept
    : DeviceInterface{std::move(context)} {
    if (config == nullptr || config->binary_io == nullptr) {
        auto use_lmdb = config != nullptr && config->use_lmdb;
        _default_io = luisa::make_unique<DefaultBinaryIO>(
            this->context(), false, use_lmdb);
        _io = _default_io.get();
    } else {
        _io = config->binary_io;
    }
    auto requested_worker_count = uint32_t{0u};
    auto requested_width = uint32_t{0u};
    if (config != nullptr && config->extension != nullptr) {
        // DeviceConfigExt carries no runtime type tag and RTTI is disabled, so
        // validate every field immediately instead of trusting the caller.
        auto *cpu_config = static_cast<const SIMDDeviceConfigExt *>(
            config->extension.get());
        requested_width = cpu_config->warp_width();
        requested_worker_count = cpu_config->worker_count();
        LUISA_ASSERT(
            requested_width == 0u || requested_width == 1u ||
                requested_width == 2u || requested_width == 4u ||
                requested_width == 8u || requested_width == 16u,
            "Invalid fallback warp width {} in FallbackDeviceConfigExt. "
            "Expected 0, 1, 2, 4, 8, or 16.",
            requested_width);
        LUISA_ASSERT(
            requested_worker_count <= 4096u,
            "Invalid fallback worker count {} in FallbackDeviceConfigExt; the CPU "
            "task pool supports at most 4096 workers.",
            requested_worker_count);
    }
    // Warp width: explicit configuration, then the canonical environment variable,
    // then the pre-merge SIMD spelling (one release), then the platform default
    // (8 on x86-64, 1 on AArch64, see the member initializer).
    auto parse_env_u32 = [](const char *name) noexcept -> uint32_t {
        auto *environment = std::getenv(name);
        if (environment == nullptr || environment[0] == '\0') { return 0u; }
        auto text = luisa::string_view{environment};
        auto value = uint32_t{0u};
        auto result = std::from_chars(text.data(), text.data() + text.size(), value);
        LUISA_ASSERT(result.ec == std::errc{} &&
                         result.ptr == text.data() + text.size(),
                     "Invalid {} value '{}'.", name, text);
        return value;
    };
    if (requested_width == 0u) {
        if (auto width = parse_env_u32("LUISA_FALLBACK_WARP_WIDTH"); width != 0u) {
            requested_width = width;
        } else if (auto legacy = parse_env_u32("LUISA_SIMD_WARP_WIDTH"); legacy != 0u) {
            LUISA_WARNING_WITH_LOCATION(
                "LUISA_SIMD_WARP_WIDTH is deprecated; use LUISA_FALLBACK_WARP_WIDTH "
                "instead. The legacy name will be removed in the next release.");
            requested_width = legacy;
        }
    }
    LUISA_ASSERT(
        requested_width == 0u || requested_width == 1u ||
            requested_width == 2u || requested_width == 4u ||
            requested_width == 8u || requested_width == 16u,
        "Invalid fallback warp width {}. Expected 1, 2, 4, 8, or 16.",
        requested_width);
    if (requested_width != 0u) {
        _warp_width = requested_width;
    }
    // Worker count: explicit configuration first, then LUISA_SINGLE_THREADING, then
    // the environment overrides. The task pool runs inline on the calling thread
    // when it owns a single worker.
    if (requested_worker_count == 0u &&
        luisa::string_view{std::getenv("LUISA_SINGLE_THREADING") == nullptr ?
                               "" :
                               std::getenv("LUISA_SINGLE_THREADING")} == "1") {
        requested_worker_count = 1u;
    }
    if (requested_worker_count == 0u) {
        if (auto workers = parse_env_u32("LUISA_FALLBACK_WORKER_COUNT"); workers != 0u) {
            requested_worker_count = workers;
        } else if (auto legacy = parse_env_u32("LUISA_SIMD_WORKER_COUNT"); legacy != 0u) {
            LUISA_WARNING_WITH_LOCATION(
                "LUISA_SIMD_WORKER_COUNT is deprecated; use LUISA_FALLBACK_WORKER_COUNT "
                "instead. The legacy name will be removed in the next release.");
            requested_worker_count = legacy;
        }
    }
    _rtc_device = shared_embree_device().acquire();
    auto hardware_worker_count = static_cast<uint32_t>(
        std::max(std::thread::hardware_concurrency(), 1u));
    _thread_pool = std::make_unique<FallbackThreadPool>(
        requested_worker_count == 0u ?
            hardware_worker_count :
            requested_worker_count);
}

FallbackDevice::~FallbackDevice() noexcept {
    _tex_compress_ext.reset();
    _pinned_memory_ext.reset();
    _accel_archive_ext.reset();
    _thread_pool.reset();
    if (_rtc_device != nullptr) {
        shared_embree_device().release();
        _rtc_device = nullptr;
    }
}

void *FallbackDevice::native_handle() const noexcept {
    return const_cast<FallbackDevice *>(this);
}

luisa::string FallbackDevice::query(luisa::string_view property) noexcept {
    using Execution = luisa::compute::DeviceExecutionInfo;
    if (property == Execution::query_name) {
        return Execution{.model = Execution::Model::VECTOR_CPU}.encode();
    }
    return DeviceInterface::query(property);
}

uint FallbackDevice::compute_warp_size() const noexcept { return _warp_width; }

size_t FallbackDevice::compute_max_shared_memory_size() const noexcept {
    return fallback_max_shared_memory_bytes;
}

uint64_t FallbackDevice::memory_granularity() const noexcept { return 1u; }

BufferCreationInfo FallbackDevice::create_buffer(
    const Type *element, size_t elem_count,
    void *external_memory) noexcept {
    BufferCreationInfo info{};
    if (element != nullptr && element->is_custom()) [[unlikely]] {
        LUISA_ASSERT(
            element == Type::of<IndirectKernelDispatch>(),
            "Unsupported Fallback custom buffer element type '{}'.",
            element->description());
        LUISA_ASSERT(
            external_memory == nullptr,
            "Fallback indirect-dispatch buffers cannot wrap external memory: "
            "their header/record ABI is backend-owned.");
        LUISA_ASSERT(
            elem_count != 0u &&
                elem_count <= std::numeric_limits<uint32_t>::max(),
            "Fallback indirect-dispatch buffer capacity {} is outside the "
            "32-bit record-index ABI.",
            elem_count);
        size_t size_bytes = 0u;
        LUISA_ASSERT(
            lc::IndirectDispatchLayout::try_total_size(
                elem_count, size_bytes),
            "Fallback indirect-dispatch buffer size overflows for capacity {}.",
            elem_count);
        auto *buffer = luisa::new_with_allocator<FallbackBuffer>(
            size_bytes, elem_count);
        std::memset(
            buffer->data(), 0,
            lc::IndirectDispatchLayout::header_size);
        info.handle = reinterpret_cast<uint64_t>(buffer);
        info.native_handle = buffer->data();
        info.element_stride = lc::IndirectDispatchLayout::record_size;
        info.total_size_bytes = size_bytes;
        return info;
    }
    info.element_stride = element == Type::of<void>() ?
                              1u :
                              element->size();
    info.total_size_bytes = info.element_stride * elem_count;
    auto *buffer = external_memory == nullptr ?
                       luisa::new_with_allocator<FallbackBuffer>(info.total_size_bytes) :
                       luisa::new_with_allocator<FallbackBuffer>(
                           static_cast<std::byte *>(external_memory),
                           info.total_size_bytes);
    info.handle = reinterpret_cast<uint64_t>(buffer);
    info.native_handle = buffer->data();
    return info;
}

void FallbackDevice::destroy_buffer(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackBuffer *>(handle));
}

ResourceCreationInfo FallbackDevice::create_texture(
    PixelFormat format, uint dimension,
    uint width, uint height, uint depth, uint mipmap_levels,
    void *external_native_handle, bool, bool) noexcept {
    auto storage = pixel_format_to_storage(format);
    auto size = make_uint3(width, height, depth);
    auto *texture = external_native_handle == nullptr ?
                        luisa::new_with_allocator<FallbackTexture>(
                            storage, dimension, size, mipmap_levels) :
                        luisa::new_with_allocator<FallbackTexture>(
                            storage, dimension, size, mipmap_levels,
                            static_cast<std::byte *>(external_native_handle));
    return {
        .handle = reinterpret_cast<uint64_t>(texture),
        .native_handle = texture->native_handle(),
    };
}

void FallbackDevice::destroy_texture(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackTexture *>(handle));
}

ResourceCreationInfo FallbackDevice::create_bindless_array(
    size_t size, BindlessSlotType type) noexcept {
    auto *array = luisa::new_with_allocator<FallbackBindlessArray>(
        size, type);
    return {
        .handle = reinterpret_cast<uint64_t>(array),
        .native_handle = array->native_handle(),
    };
}

void FallbackDevice::destroy_bindless_array(uint64_t handle) noexcept {
    luisa::delete_with_allocator(
        reinterpret_cast<FallbackBindlessArray *>(handle));
}

ResourceCreationInfo FallbackDevice::create_stream(StreamTag) noexcept {
    auto *stream = luisa::new_with_allocator<FallbackStream>(
        _thread_pool.get());
    return {
        .handle = reinterpret_cast<uint64_t>(stream),
        .native_handle = stream->native_handle(),
    };
}

void FallbackDevice::destroy_stream(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackStream *>(handle));
}

void FallbackDevice::synchronize_stream(uint64_t stream_handle) noexcept {
    reinterpret_cast<FallbackStream *>(stream_handle)->synchronize();
}

void FallbackDevice::dispatch(
    uint64_t stream_handle, CommandList &&list) noexcept {
    reinterpret_cast<FallbackStream *>(stream_handle)->dispatch(std::move(list));
}

void FallbackDevice::set_stream_log_callback(
    uint64_t stream_handle,
    const StreamLogCallback &callback) noexcept {
    reinterpret_cast<FallbackStream *>(stream_handle)->set_log_callback(callback);
}

SwapchainCreationInfo FallbackDevice::create_swapchain(
    const SwapchainOption &option, uint64_t stream_handle) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    auto *stream = reinterpret_cast<FallbackStream *>(stream_handle);
    auto *swapchain = luisa::new_with_allocator<FallbackSwapchain>(stream, option);
    return {ResourceCreationInfo{
                .handle = reinterpret_cast<uint64_t>(swapchain),
                .native_handle = swapchain->native_handle()},
            swapchain->storage()};
#else
    LUISA_WARNING_WITH_LOCATION("Fallback display requires a GUI build with Vulkan swapchain support.");
    SwapchainCreationInfo info{};
    info.invalidate();
    return info;
#endif
}

void FallbackDevice::destroy_swapchain(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackSwapchain *>(handle));
}

void FallbackDevice::present_display_in_stream(
    uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    auto *stream = reinterpret_cast<FallbackStream *>(stream_handle);
    auto *swapchain = reinterpret_cast<FallbackSwapchain *>(swapchain_handle);
    auto *image = reinterpret_cast<FallbackTexture *>(image_handle);
    swapchain->present(stream, image);
#else
    LUISA_ERROR_WITH_LOCATION("Fallback display requires a GUI build with Vulkan swapchain support.");
#endif
}

ShaderCreationInfo FallbackDevice::create_shader(
    const ShaderOption &option, Function kernel) noexcept {
    Clock clock;
    auto block_size = kernel.block_size();
    auto *shader = luisa::new_with_allocator<FallbackShader>(
        option, kernel, _warp_width,
        _thread_pool->worker_count(), _io);
    LUISA_VERBOSE(
        "Fallback shader compilation took {} ms.", clock.toc());
    // AOT: compile_only writes a CPU_AOT package and returns an
    // invalid-but-successful handle because there is no runtime shader
    // object to hand out.
    if (option.compile_only) {
        auto compile_ok = shader->valid();
        luisa::delete_with_allocator(shader);
        auto compiled = ShaderCreationInfo::make_invalid();
        compiled.compile_ok = compile_ok;
        return compiled;
    }
    ShaderCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(shader);
    info.native_handle = reinterpret_cast<void *>(shader->native_handle());
    info.block_size = block_size;
    return info;
}

ShaderCreationInfo FallbackDevice::load_shader(
    luisa::string_view name, luisa::span<const Type *const> arg_types) noexcept {
    auto *shader = luisa::new_with_allocator<FallbackShader>(
        _io, name, arg_types, _warp_width, _thread_pool->worker_count());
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

Usage FallbackDevice::shader_argument_usage(
    uint64_t handle, size_t index) noexcept {
    return reinterpret_cast<FallbackShader *>(handle)->argument_usage(index);
}

void FallbackDevice::destroy_shader(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackShader *>(handle));
}

ResourceCreationInfo FallbackDevice::create_event() noexcept {
    auto *event = luisa::new_with_allocator<FallbackEvent>();
    return {
        .handle = reinterpret_cast<uint64_t>(event),
        .native_handle = event->native_handle(),
    };
}

void FallbackDevice::destroy_event(uint64_t handle) noexcept {
    luisa::delete_with_allocator(reinterpret_cast<FallbackEvent *>(handle));
}

void FallbackDevice::signal_event(
    uint64_t handle, uint64_t, uint64_t fence_value) noexcept {
    reinterpret_cast<FallbackEvent *>(handle)->signal(fence_value);
}

void FallbackDevice::wait_event(
    uint64_t handle, uint64_t, uint64_t fence_value) noexcept {
    reinterpret_cast<FallbackEvent *>(handle)->wait(fence_value);
}

bool FallbackDevice::is_event_completed(
    uint64_t handle, uint64_t fence_value) const noexcept {
    return reinterpret_cast<FallbackEvent *>(handle)->is_completed(fence_value);
}

void FallbackDevice::synchronize_event(
    uint64_t handle, uint64_t fence_value) noexcept {
    reinterpret_cast<FallbackEvent *>(handle)->wait(fence_value);
}

ResourceCreationInfo FallbackDevice::create_mesh(
    const AccelOption &option) noexcept {
    auto *mesh = luisa::new_with_allocator<FallbackMesh>(
        _rtc_device, option);
    auto *primitive = static_cast<FallbackPrimitive *>(mesh);
    return {
        .handle = reinterpret_cast<uint64_t>(primitive),
        .native_handle = mesh->handle(),
    };
}

void FallbackDevice::destroy_mesh(uint64_t handle) noexcept {
    auto *primitive = reinterpret_cast<FallbackPrimitive *>(handle);
    LUISA_ASSERT(
        primitive != nullptr && primitive->kind() == FallbackPrimitive::Kind::mesh,
        "Invalid Fallback mesh handle.");
    luisa::delete_with_allocator(static_cast<FallbackMesh *>(primitive));
}

ResourceCreationInfo FallbackDevice::create_curve(
    const AccelOption &option) noexcept {
    auto *curve = luisa::new_with_allocator<FallbackCurve>(
        _rtc_device, option);
    auto *primitive = static_cast<FallbackPrimitive *>(curve);
    return {
        .handle = reinterpret_cast<uint64_t>(primitive),
        .native_handle = curve->handle(),
    };
}

void FallbackDevice::destroy_curve(uint64_t handle) noexcept {
    auto *primitive = reinterpret_cast<FallbackPrimitive *>(handle);
    LUISA_ASSERT(
        primitive != nullptr &&
            primitive->kind() == FallbackPrimitive::Kind::curve,
        "Invalid Fallback curve handle.");
    luisa::delete_with_allocator(static_cast<FallbackCurve *>(primitive));
}

ResourceCreationInfo FallbackDevice::create_procedural_primitive(
    const AccelOption &option) noexcept {
    auto *procedural = luisa::new_with_allocator<FallbackProceduralPrimitive>(
        _rtc_device, option);
    auto *primitive = static_cast<FallbackPrimitive *>(procedural);
    return {
        .handle = reinterpret_cast<uint64_t>(primitive),
        .native_handle = procedural->handle(),
    };
}

void FallbackDevice::destroy_procedural_primitive(uint64_t handle) noexcept {
    auto *primitive = reinterpret_cast<FallbackPrimitive *>(handle);
    LUISA_ASSERT(
        primitive != nullptr &&
            primitive->kind() == FallbackPrimitive::Kind::procedural,
        "Invalid Fallback procedural-primitive handle.");
    luisa::delete_with_allocator(
        static_cast<FallbackProceduralPrimitive *>(primitive));
}

ResourceCreationInfo FallbackDevice::create_motion_instance(
    const AccelMotionOption &option) noexcept {
    auto *instance = luisa::new_with_allocator<FallbackMotionInstance>(option);
    auto *primitive = static_cast<FallbackPrimitive *>(instance);
    return {
        .handle = reinterpret_cast<uint64_t>(primitive),
        .native_handle = instance,
    };
}

void FallbackDevice::destroy_motion_instance(uint64_t handle) noexcept {
    auto *primitive = reinterpret_cast<FallbackPrimitive *>(handle);
    LUISA_ASSERT(
        primitive != nullptr &&
            primitive->kind() == FallbackPrimitive::Kind::motion_instance,
        "Invalid Fallback motion-instance handle.");
    luisa::delete_with_allocator(
        static_cast<FallbackMotionInstance *>(primitive));
}

ResourceCreationInfo FallbackDevice::create_accel(
    const AccelOption &option) noexcept {
    auto *accel = luisa::new_with_allocator<FallbackAccel>(
        _rtc_device, option, _warp_width);
    return {
        .handle = reinterpret_cast<uint64_t>(accel),
        .native_handle = accel->native_handle(),
    };
}

void FallbackDevice::destroy_accel(uint64_t handle) noexcept {
    luisa::delete_with_allocator(
        reinterpret_cast<FallbackAccel *>(handle));
}

DeviceExtension *FallbackDevice::extension(luisa::string_view name) noexcept {
    if (name == PinnedMemoryExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_pinned_memory_ext == nullptr) {
            _pinned_memory_ext = luisa::make_unique<FallbackPinnedMemoryExt>(this);
        }
        return _pinned_memory_ext.get();
    }
    if (name == TexCompressExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_tex_compress_ext == nullptr) {
            _tex_compress_ext = create_fallback_tex_compress_ext();
        }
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
                    auto *prim = reinterpret_cast<FallbackPrimitive *>(mesh_handle);
                    if (prim->kind() != FallbackPrimitive::Kind::mesh) {
                        return nullptr;
                    }
                    return static_cast<FallbackMesh *>(prim);
                }
                static void *committed_scene(const FallbackMesh *mesh) noexcept {
                    return static_cast<void *>(mesh->handle());
                }
                static std::pair<const std::byte *, size_t> buffer_span(uint64_t buffer_handle) noexcept {
                    auto *buf = reinterpret_cast<FallbackBuffer *>(buffer_handle);
                    return {static_cast<const std::byte *>(buf->data()), buf->size()};
                }
            };
            _accel_archive_ext = make_embree_accel_archive_ext<FallbackEmbreeArchiveTraits>(
                AccelArchiveBackendKind::FALLBACK,
                _rtc_device,
                luisa::format("embree4_fallback_cpu_w{}", _warp_width));
        }
        return _accel_archive_ext.get();
    }
    return DeviceInterface::extension(name);
}

void FallbackDevice::set_name(
    Resource::Tag, uint64_t, luisa::string_view) noexcept {}

}// namespace luisa::compute::fallback

LUISA_EXPORT_API luisa::compute::DeviceInterface *create(
    luisa::compute::Context &&context,
    const luisa::compute::DeviceConfig *config) noexcept {
    return luisa::new_with_allocator<luisa::compute::fallback::FallbackDevice>(
        std::move(context), config);
}

LUISA_EXPORT_API void destroy(
    luisa::compute::DeviceInterface *device) noexcept {
    luisa::delete_with_allocator(device);
}

LUISA_EXPORT_API void backend_device_names(
    luisa::vector<luisa::string> &names) noexcept {
    names.clear();
    names.emplace_back(luisa::cpu_name());
}

#include "../common/export_version.inl.h"
