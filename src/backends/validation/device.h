#pragma once

#include <luisa/vstl/common.h>
#include <luisa/runtime/rhi/device_interface.h>
#include <luisa/core/magic_enum.h>
#include "stream_func.h"
#include "stats.h"

namespace lc::validation {

using namespace luisa;
using namespace luisa::compute;

namespace detail {

template<typename T>
class ext_deleter {
    vstd::func_ptr_t<void(T *)> _deleter;

public:
    ext_deleter(vstd::func_ptr_t<void(T *)> deleter) : _deleter{deleter} {}
    void operator()(T *ptr) const {
        _deleter(ptr);
    }
};

}// namespace detail

class Device : public DeviceInterface, public vstd::IOperatorNewBase {

private:
    luisa::shared_ptr<DeviceInterface> _native;
    using ExtPtr = vstd::unique_ptr<DeviceExtension, detail::ext_deleter<DeviceExtension>>;
    vstd::unordered_map<vstd::string, ExtPtr> exts;

public:
    DeviceStats *device_stats{nullptr};
    [[nodiscard]] auto underlying_device() const noexcept { return _native.get(); }
    uint compute_warp_size() const noexcept override { return _native->compute_warp_size(); }
    [[nodiscard]] SubgroupCapabilities query_subgroup_capabilities() const noexcept override {
        return _native->query_subgroup_capabilities();
    }
    size_t compute_max_shared_memory_size() const noexcept override {
        return _native->compute_max_shared_memory_size();
    }
    uint64_t memory_granularity() const noexcept override { return _native->memory_granularity(); }
    static void check_stream(uint64_t stream, StreamFunc func, uint64_t custom_cmd_id = 0);
    static void add_custom_stream(uint64_t handle, StreamOption &&opt);
    void *native_handle() const noexcept override;
    Usage shader_argument_usage(uint64_t handle, size_t index) noexcept override;
    Device(Context &&ctx, luisa::shared_ptr<DeviceInterface> &&native) noexcept;
    ~Device() override;
    BufferCreationInfo create_buffer(const Type *element, size_t elem_count, void *external_memory) noexcept override;
    void destroy_buffer(uint64_t handle) noexcept override;

    // texture
    ResourceCreationInfo create_texture(
        PixelFormat format, uint dimension,
        uint width, uint height, uint depth,
        uint mipmap_levels, void *external_native_handle,
        bool simultaneous_access, bool allow_raster_target) noexcept override;
    void destroy_texture(uint64_t handle) noexcept override;

    // bindless array
    ResourceCreationInfo create_bindless_array(size_t size, BindlessSlotType type) noexcept override;
    void destroy_bindless_array(uint64_t handle) noexcept override;

    // stream
    ResourceCreationInfo create_stream(StreamTag stream_tag) noexcept override;
    [[nodiscard]] ResourceCreationInfo create_curve(const AccelOption &option) noexcept override;
    void destroy_curve(uint64_t handle) noexcept override;
    [[nodiscard]] ResourceCreationInfo create_motion_instance(const AccelMotionOption &option) noexcept override;
    void destroy_motion_instance(uint64_t handle) noexcept override;
    // Cluster (mega-geometry) acceleration structures. These are pure
    // pass-throughs: the validation layer has no cluster-mesh resource to track
    // (a cluster mesh binds no vertex/triangle buffer).
    [[nodiscard]] ResourceCreationInfo create_mega_geometry(const AccelOption &option) noexcept override {
        return _native->create_mega_geometry(option);
    }
    void destroy_mega_geometry(uint64_t handle) noexcept override {
        _native->destroy_mega_geometry(handle);
    }
    [[nodiscard]] uint64_t mega_geometry_device_address(uint64_t handle) noexcept override {
        return _native->mega_geometry_device_address(handle);
    }
    [[nodiscard]] uint64_t buffer_device_address(uint64_t handle) noexcept override {
        return _native->buffer_device_address(handle);
    }
    // Opacity micromaps. Pass-through: the packed bits live in ordinary buffers the
    // validation layer already tracks, and the micromap itself is not a texture, so
    // there is no extra state to validate here. The underlying device raises when it
    // cannot build one.
    [[nodiscard]] ResourceCreationInfo create_opacity_micromap(
        const OpacityMicromapOption &option) noexcept override {
        return _native->create_opacity_micromap(option);
    }
    void destroy_opacity_micromap(uint64_t handle) noexcept override {
        _native->destroy_opacity_micromap(handle);
    }
    [[nodiscard]] uint32_t opacity_micromap_max_subdivision_level(bool four_state) noexcept override {
        return _native->opacity_micromap_max_subdivision_level(four_state);
    }
    void destroy_stream(uint64_t handle) noexcept override;
    void synchronize_stream(uint64_t stream_handle) noexcept override;
    void dispatch(
        uint64_t stream_handle, CommandList &&list) noexcept override;
        // ---- direct storage ---------------------------------------------------
        [[nodiscard]] DStorageCapabilities query_dstorage_capabilities() const noexcept override;
        [[nodiscard]] bool configure_dstorage(const DStorageConfig &config) noexcept override;
        [[nodiscard]] ResourceCreationInfo create_dstorage_stream(const DStorageStreamOption &option) noexcept override;
        void destroy_dstorage_stream(uint64_t stream_handle) noexcept override;
        void synchronize_dstorage_stream(uint64_t stream_handle) noexcept override;
        void dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept override;
        void set_dstorage_stream_log_callback(uint64_t stream_handle, const StreamLogCallback &callback) noexcept override;
        [[nodiscard]] DStorageFileCreationInfo open_dstorage_file(
            luisa::string_view path, const DStorageFileOpenOption &option) noexcept override;
        [[nodiscard]] DStorageFileCreationInfo create_dstorage_file(
            luisa::string_view path, size_t initial_size_bytes,
            const DStorageFileCreateOption &option) noexcept override;
        void close_dstorage_file(uint64_t file_handle) noexcept override;
        [[nodiscard]] DStorageFileInfo query_dstorage_file_info(uint64_t file_handle) const noexcept override;
        [[nodiscard]] DStoragePinnedMemoryInfo pin_dstorage_memory(
            void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept override;
        void unpin_dstorage_memory(uint64_t handle) noexcept override;
        [[nodiscard]] DStorageHostMemoryInfo allocate_dstorage_host_memory(
            size_t size_bytes, const DStorageHostMemoryOption &option) noexcept override;
        void free_dstorage_host_memory(uint64_t handle) noexcept override;
        void set_dstorage_stream_error_callback(uint64_t stream_handle, DStorageErrorCallback callback) noexcept override;
        [[nodiscard]] DStorageErrorRecord poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept override;
        void cancel_dstorage_stream_requests(uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept override;
        [[nodiscard]] DStorageQueueStatus query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept override;
        [[nodiscard]] DStorageStreamInfo query_dstorage_stream_info(uint64_t stream_handle) const noexcept override;
        void dstorage_compress(const void *data, size_t size_bytes,
                               DStorageCompression algorithm,
                               DStorageCompressionQuality quality,
                               luisa::vector<std::byte> &result) noexcept override;
        [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_dstorage_compressor(
            DStorageCompression algorithm, DStorageCompressionQuality quality,
            uint32_t threads) noexcept override;
        [[nodiscard]] ResourceCreationInfo register_dstorage_buffer(
            uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept override;
        void unregister_dstorage_buffer(uint64_t registration_handle) noexcept override;
    void set_stream_log_callback(uint64_t stream_handle,
                                 const StreamLogCallback &callback) noexcept override;
    // swap chain
    SwapchainCreationInfo create_swapchain(
        const SwapchainOption &option, uint64_t stream_handle) noexcept override;
    void destroy_swapchain(uint64_t handle) noexcept override;
    void present_display_in_stream(uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept override;

    // kernel
    ShaderCreationInfo create_shader(const ShaderOption &option, Function kernel) noexcept override;
    ShaderCreationInfo create_tile_kernel(const ShaderOption &option, const tile::Function &kernel,
                                         const tile::CompileOptions &tile_options,
                                         tile::KernelMetadata &metadata) noexcept override;
    ShaderCreationInfo load_shader(luisa::string_view name, luisa::span<const Type *const> arg_types) noexcept override;
    void destroy_shader(uint64_t handle) noexcept override;
    // event
    ResourceCreationInfo create_event() noexcept override;
    void destroy_event(uint64_t handle) noexcept override;
    void signal_event(uint64_t handle, uint64_t stream_handle, uint64_t fence) noexcept override;
    void wait_event(uint64_t handle, uint64_t stream_handle, uint64_t fence) noexcept override;
    bool is_event_completed(uint64_t handle, uint64_t fence) const noexcept override;
    void synchronize_event(uint64_t handle, uint64_t fence) noexcept override;

    // accel
    ResourceCreationInfo create_mesh(
        const AccelOption &option) noexcept override;
    void destroy_mesh(uint64_t handle) noexcept override;

    ResourceCreationInfo create_procedural_primitive(
        const AccelOption &option) noexcept override;
    void destroy_procedural_primitive(uint64_t handle) noexcept override;

    ResourceCreationInfo create_accel(const AccelOption &option) noexcept override;
    void destroy_accel(uint64_t handle) noexcept override;

    // query
    luisa::string query(luisa::string_view property) noexcept override;
    DeviceExtension *extension(luisa::string_view name) noexcept override;
    void set_name(luisa::compute::Resource::Tag resource_tag, uint64_t resource_handle, luisa::string_view name) noexcept override;
    luisa::string_view get_name(uint64_t resource_handle) const noexcept override;
    // sparse buffer
    [[nodiscard]] SparseBufferCreationInfo create_sparse_buffer(const Type *element, size_t elem_count) noexcept override;

    void destroy_sparse_buffer(uint64_t handle) noexcept override;

    // sparse texture
    [[nodiscard]] SparseTextureCreationInfo create_sparse_texture(
        PixelFormat format, uint dimension,
        uint width, uint height, uint depth,
        uint mipmap_levels, bool simultaneous_access) noexcept override;
    void destroy_sparse_texture(uint64_t handle) noexcept override;
    void update_sparse_resources(
        uint64_t stream_handle,
        luisa::vector<SparseUpdateTile> &&update_cmds) noexcept override;
    ResourceCreationInfo allocate_sparse_buffer_heap(size_t byte_size) noexcept override;
    void deallocate_sparse_buffer_heap(uint64_t handle) noexcept override;
    ResourceCreationInfo allocate_sparse_texture_heap(size_t byte_size) noexcept override;
    void deallocate_sparse_texture_heap(uint64_t handle) noexcept override;
};

}// namespace lc::validation
