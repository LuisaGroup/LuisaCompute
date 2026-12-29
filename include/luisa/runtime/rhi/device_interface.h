#pragma once

#include <luisa/core/basic_types.h>
#include <luisa/core/platform.h>
#include <luisa/ast/function.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/rhi/stream_tag.h>
#include <luisa/runtime/rhi/command.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <luisa/runtime/rhi/subgroup_capabilities.h>
#include <luisa/runtime/rhi/tile_modification.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/depth_format.h>

namespace luisa {
class BinaryIO;
}// namespace luisa

namespace luisa::compute {

class Context;

namespace tile {
class Function;
struct CompileOptions;
struct KernelMetadata;
}// namespace tile

namespace detail {
class ContextImpl;
}// namespace detail

class Type;
struct AccelOption;

class DeviceConfigExt {
public:
    virtual ~DeviceConfigExt() noexcept = default;
};

class Profiler {
public:
    virtual ~Profiler() noexcept = default;

public:
    virtual void allocate(
        uint64_t handle,
        uint64_t alignment,
        size_t size,
        luisa::string_view name,
        luisa::vector<TraceItem> &&stacktrace) noexcept = 0;
    virtual void free(
        uint64_t handle) noexcept = 0;
    virtual void before_load_shader_bytecode(
        luisa::string_view shader_name) noexcept = 0;
    virtual void before_load_shader_cache(
        luisa::string_view shader_name,
        luisa::string_view cache_file_name) noexcept = 0;
    virtual void after_load_shader_bytecode(
        luisa::string_view shader_name,
        bool matched) noexcept = 0;
    virtual void after_load_shader_cache(
        luisa::string_view shader_name,
        luisa::string_view cache_file_name,
        bool matched) noexcept = 0;
    virtual void before_compile_shader_bytecode(
        luisa::string_view shader_name) noexcept = 0;
    virtual void after_compile_shader_bytecode(
        luisa::string_view shader_name) noexcept = 0;
    virtual void before_compile_shader_cache(
        luisa::string_view shader_name,
        luisa::string_view cache_file_name) noexcept = 0;
    virtual void after_compile_shader_cache(
        luisa::string_view shader_name,
        luisa::string_view cache_file_name) noexcept = 0;
};

struct DeviceConfig {
    mutable luisa::unique_ptr<DeviceConfigExt> extension;
    const BinaryIO *binary_io{nullptr};
    Profiler *profiler{nullptr};
    size_t device_index{std::numeric_limits<size_t>::max()};
    bool inqueue_buffer_limit{true};
    bool headless{false};
    bool use_lmdb{false};
};

class DeviceExtension {
protected:
    ~DeviceExtension() noexcept = default;
};

enum struct BindlessSlotType {
    MULTIPLE = 0,
    BUFFER_ONLY = 1,
    TEXTURE2D_ONLY = 2,
    TEXTURE3D_ONLY = 3,
};

class LUISA_RUNTIME_API DeviceInterface : public luisa::enable_shared_from_this<DeviceInterface> {

protected:
    friend class Context;
    luisa::string _backend_name;
    luisa::shared_ptr<detail::ContextImpl> _ctx_impl;

public:
    explicit DeviceInterface(Context &&ctx) noexcept;
    virtual ~DeviceInterface() noexcept;
    DeviceInterface(DeviceInterface &&) = delete;
    DeviceInterface(DeviceInterface const &) = delete;

    [[nodiscard]] Context context() const noexcept;
    [[nodiscard]] auto backend_name() const noexcept { return luisa::string_view{_backend_name}; }

    // native handle
    [[nodiscard]] virtual void *native_handle() const noexcept = 0;
    [[nodiscard]] virtual uint compute_warp_size() const noexcept = 0;
    // Backend-neutral subgroup/warp capability query. The default derives the
    // legacy warp size for out-of-tree backends that have not implemented it.
    [[nodiscard]] virtual SubgroupCapabilities query_subgroup_capabilities() const noexcept {
        auto size = compute_warp_size();
        return {.features = SubgroupFeatureFlags::None,
                .default_size = size,
                .min_size = size,
                .max_size = size,
                .supported = size > 0u};
    }
    // Zero means that the backend cannot report a portable static
    // workgroup-memory limit. Callers must not guess a backend limit in that
    // case.
    [[nodiscard]] virtual size_t compute_max_shared_memory_size() const noexcept { return 0u; }
    [[nodiscard]] virtual uint64_t memory_granularity() const noexcept = 0;

public:
    [[nodiscard]] virtual BufferCreationInfo create_buffer(const Type *element,
                                                           size_t elem_count,
                                                           void *external_memory /* nullptr if not imported from external memory */) noexcept = 0;
    virtual void destroy_buffer(uint64_t handle) noexcept = 0;

    // texture
    [[nodiscard]] virtual ResourceCreationInfo create_texture(
        PixelFormat format, uint dimension,
        uint width, uint height, uint depth,
        uint mipmap_levels, void *external_native_handle,
        bool simultaneous_access, bool allow_raster_target) noexcept = 0;
    virtual void destroy_texture(uint64_t handle) noexcept = 0;

    // bindless array
    [[nodiscard]] virtual ResourceCreationInfo create_bindless_array(size_t size, BindlessSlotType type) noexcept = 0;
    virtual void destroy_bindless_array(uint64_t handle) noexcept = 0;

    // stream
    [[nodiscard]] virtual ResourceCreationInfo create_stream(StreamTag stream_tag) noexcept = 0;
    virtual void destroy_stream(uint64_t handle) noexcept = 0;
    virtual void synchronize_stream(uint64_t stream_handle) noexcept = 0;
    virtual void dispatch(uint64_t stream_handle, CommandList &&list) noexcept = 0;

    using StreamLogCallback = luisa::function<void(luisa::string_view)>;
    virtual void set_stream_log_callback(uint64_t stream_handle,
                                         const StreamLogCallback &callback) noexcept;

    // swap chain
    [[nodiscard]] virtual SwapchainCreationInfo create_swapchain(const SwapchainOption &option, uint64_t stream_handle) noexcept = 0;
    virtual void destroy_swapchain(uint64_t handle) noexcept = 0;
    virtual void present_display_in_stream(uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept = 0;

    // kernel
    [[nodiscard]] virtual ShaderCreationInfo create_shader(const ShaderOption &option, Function kernel) noexcept = 0;
    // Optional native Tile compiler. The runtime owns the ordinary shader and
    // dispatch ABI; it does not depend on the Tile compiler or an external IR.
    // Backends without a native Tile compiler may instead realize Tile kernels
    // through the shared XIR->AST fallback helper
    // (src/backends/common/tile_xir_kernel.h): TileIR -> XIR bridge -> xir2ast
    // -> the backend's ordinary create_shader entry.
    [[nodiscard]] virtual ShaderCreationInfo create_tile_kernel(
        const ShaderOption &option, const tile::Function &kernel,
        const tile::CompileOptions &tile_options,
        tile::KernelMetadata &metadata) noexcept;
    [[nodiscard]] virtual ShaderCreationInfo load_shader(luisa::string_view name, luisa::span<const Type *const> arg_types) noexcept = 0;
    virtual Usage shader_argument_usage(uint64_t handle, size_t index) noexcept = 0;
    virtual void destroy_shader(uint64_t handle) noexcept = 0;

    // event
    [[nodiscard]] virtual ResourceCreationInfo create_event() noexcept = 0;
    virtual void destroy_event(uint64_t handle) noexcept = 0;
    // `stream_handle` may name an ordinary stream or a direct-storage stream; both
    // are timeline participants of the same device, so no DStorage-specific event
    // entry point exists.
    virtual void signal_event(uint64_t handle, uint64_t stream_handle, uint64_t fence_value) noexcept = 0;
    virtual void wait_event(uint64_t handle, uint64_t stream_handle, uint64_t fence_value) noexcept = 0;
    virtual bool is_event_completed(uint64_t handle, uint64_t fence_value) const noexcept = 0;
    virtual void synchronize_event(uint64_t handle, uint64_t fence_value) noexcept = 0;

    // accel
    [[nodiscard]] virtual ResourceCreationInfo create_mesh(const AccelOption &option) noexcept = 0;
    virtual void destroy_mesh(uint64_t handle) noexcept = 0;
    // Cluster (mega-geometry) acceleration structures. Optional: the default
    // implementation reports "not implemented" so backends that cannot build
    // cluster ASes fail loudly instead of silently mis-tracing.
    [[nodiscard]] virtual ResourceCreationInfo create_mega_geometry(const AccelOption &option) noexcept;
    virtual void destroy_mega_geometry(uint64_t handle) noexcept;
    // Traceable device address of the cluster BLAS produced by the last dispatched
    // build of the cluster (mega-geometry) mesh `handle`, or 0 when the backend has
    // no such concept or when no build has been dispatched yet.
    [[nodiscard]] virtual uint64_t mega_geometry_device_address(uint64_t handle) noexcept;
    // Device address of the first byte of a buffer, or 0 when the device
    // cannot expose buffer device addresses. Cluster build records carry raw
    // device addresses, so callers need this to fill ClusterBuildInfo.
    [[nodiscard]] virtual uint64_t buffer_device_address(uint64_t buffer_handle) noexcept;

    // Hardware opacity micromaps (VK_KHR/EXT_opacity_micromap, DXR 1.2 OMM).
    // Optional: backends without micromap support keep the default implementation,
    // which reports "not implemented" and hands out an invalid handle, so a mesh
    // can never reference a micromap that this device could not build.
    [[nodiscard]] virtual ResourceCreationInfo create_opacity_micromap(
        const OpacityMicromapOption &option) noexcept;
    virtual void destroy_opacity_micromap(uint64_t handle) noexcept;
    // VkPhysicalDeviceOpacityMicromapPropertiesEXT::maxOpacity{2,4}StateSubdivision
    // Level, or 0 when micromaps are unavailable.
    [[nodiscard]] virtual uint32_t opacity_micromap_max_subdivision_level(bool four_state) noexcept;

    [[nodiscard]] virtual ResourceCreationInfo create_procedural_primitive(const AccelOption &option) noexcept = 0;
    virtual void destroy_procedural_primitive(uint64_t handle) noexcept = 0;

    [[nodiscard]] virtual ResourceCreationInfo create_curve(const AccelOption &option) noexcept;
    virtual void destroy_curve(uint64_t handle) noexcept;

    [[nodiscard]] virtual ResourceCreationInfo create_motion_instance(const AccelMotionOption &option) noexcept;
    virtual void destroy_motion_instance(uint64_t handle) noexcept;

    [[nodiscard]] virtual ResourceCreationInfo create_accel(const AccelOption &option) noexcept = 0;
    virtual void destroy_accel(uint64_t handle) noexcept = 0;

    // ---- direct storage ---------------------------------------------------
    // Direct storage is a runtime feature, not a device extension: every backend
    // inherits a neutral capability report and fail-closed operational defaults
    // (see src/runtime/rhi/device_interface.cpp), so an unsupported backend needs
    // no stub override.  DX, Vulkan, CUDA, Metal and Metal4 implement the subset
    // they can actually serve and report it through `query_dstorage_capabilities`.
    [[nodiscard]] virtual DStorageCapabilities query_dstorage_capabilities() const noexcept;
    [[nodiscard]] virtual bool configure_dstorage(const DStorageConfig &config) noexcept;
    // stream lifecycle and execution
    [[nodiscard]] virtual ResourceCreationInfo create_dstorage_stream(const DStorageStreamOption &option) noexcept;
    virtual void destroy_dstorage_stream(uint64_t stream_handle) noexcept;
    virtual void synchronize_dstorage_stream(uint64_t stream_handle) noexcept;
    virtual void dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept;
    virtual void set_dstorage_stream_log_callback(uint64_t stream_handle, const StreamLogCallback &callback) noexcept;
    // files
    [[nodiscard]] virtual DStorageFileCreationInfo open_dstorage_file(
        luisa::string_view path, const DStorageFileOpenOption &option) noexcept;
    [[nodiscard]] virtual DStorageFileCreationInfo create_dstorage_file(
        luisa::string_view path, size_t initial_size_bytes,
        const DStorageFileCreateOption &option) noexcept;
    virtual void close_dstorage_file(uint64_t file_handle) noexcept;
    [[nodiscard]] virtual DStorageFileInfo query_dstorage_file_info(uint64_t file_handle) const noexcept;
    // pinned and backend-owned host memory
    [[nodiscard]] virtual DStoragePinnedMemoryInfo pin_dstorage_memory(
        void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept;
    virtual void unpin_dstorage_memory(uint64_t handle) noexcept;
    [[nodiscard]] virtual DStorageHostMemoryInfo allocate_dstorage_host_memory(
        size_t size_bytes, const DStorageHostMemoryOption &option) noexcept;
    virtual void free_dstorage_host_memory(uint64_t handle) noexcept;
    // stream error handling, cancellation and reports
    virtual void set_dstorage_stream_error_callback(uint64_t stream_handle, DStorageErrorCallback callback) noexcept;
    [[nodiscard]] virtual DStorageErrorRecord poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept;
    virtual void cancel_dstorage_stream_requests(uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept;
    [[nodiscard]] virtual DStorageQueueStatus query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept;
    [[nodiscard]] virtual DStorageStreamInfo query_dstorage_stream_info(uint64_t stream_handle) const noexcept;
    // configuration, compression and native buffer registration
    virtual void dstorage_compress(const void *data, size_t size_bytes,
                                   DStorageCompression algorithm,
                                   DStorageCompressionQuality quality,
                                   luisa::vector<std::byte> &result) noexcept;
    [[nodiscard]] virtual luisa::unique_ptr<DStorageCompressor> create_dstorage_compressor(
        DStorageCompression algorithm, DStorageCompressionQuality quality,
        uint32_t threads) noexcept;
    [[nodiscard]] virtual ResourceCreationInfo register_dstorage_buffer(
        uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept;
    virtual void unregister_dstorage_buffer(uint64_t registration_handle) noexcept;
    // query
    [[nodiscard]] virtual luisa::string query(luisa::string_view property) noexcept { return {}; }
    [[nodiscard]] virtual DeviceExtension *extension(luisa::string_view name) noexcept { return nullptr; }
    virtual void set_name(luisa::compute::Resource::Tag resource_tag, uint64_t resource_handle, luisa::string_view name) noexcept = 0;
    [[nodiscard]] virtual luisa::string_view get_name(uint64_t resource_handle) const noexcept { return {}; }

    // sparse buffer
    [[nodiscard]] virtual SparseBufferCreationInfo create_sparse_buffer(const Type *element, size_t elem_count) noexcept {
        return SparseBufferCreationInfo::make_invalid();
    }
    [[nodiscard]] virtual ResourceCreationInfo allocate_sparse_buffer_heap(size_t byte_size) noexcept { return ResourceCreationInfo::make_invalid(); }
    virtual void deallocate_sparse_buffer_heap(uint64_t handle) noexcept {}
    virtual void update_sparse_resources(
        uint64_t stream_handle,
        luisa::vector<SparseUpdateTile> &&textures_update) noexcept {}
    virtual void destroy_sparse_buffer(uint64_t handle) noexcept {}

    // sparse texture
    [[nodiscard]] virtual ResourceCreationInfo allocate_sparse_texture_heap(size_t byte_size) noexcept { return ResourceCreationInfo::make_invalid(); }
    virtual void deallocate_sparse_texture_heap(uint64_t handle) noexcept {}
    [[nodiscard]] virtual SparseTextureCreationInfo create_sparse_texture(
        PixelFormat format, uint dimension,
        uint width, uint height, uint depth,
        uint mipmap_levels, bool simultaneous_access) noexcept {
        return SparseTextureCreationInfo::make_invalid();
    }
    virtual void destroy_sparse_texture(uint64_t handle) noexcept {}
};

}// namespace luisa::compute
