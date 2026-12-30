#pragma once

#include <atomic>
#include <luisa/core/spin_mutex.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/device_interface.h>
#include "../common/default_binary_io.h"
#include "metal_api.h"

namespace luisa::compute::metal {

class MetalCompiler;
class MetalDStorageState;
class MetalDebugCaptureExt;
class MetalPinnedMemoryExt;
class MetalDenoiserExt;
class MetalTexCompressExt;
class MetalRasterExt;
class MetalTimingExt;

class MetalDevice : public DeviceInterface {

public:
    static constexpr auto update_bindless_slots_block_size = 256u;
    static constexpr auto update_accel_instances_block_size = 256u;
    static constexpr auto prepare_indirect_dispatches_block_size = 64u;

private:
    MTL::Device *_handle{nullptr};
    MTL4::Compiler *_metal4_compiler{nullptr};
    MTL::ComputePipelineState *_builtin_update_bindless_slots{nullptr};
    MTL::ComputePipelineState *_builtin_update_accel_instances{nullptr};
    MTL::ComputePipelineState *_builtin_prepare_indirect_dispatches{nullptr};
    MTL::RenderPipelineState *_builtin_swapchain_present_ldr{nullptr};
    MTL::RenderPipelineState *_builtin_swapchain_present_hdr{nullptr};
    luisa::unique_ptr<DefaultBinaryIO> _default_io{nullptr};
    const BinaryIO *_io{nullptr};
    luisa::unique_ptr<MetalCompiler> _compiler{nullptr};
    static constexpr size_t residency_shard_capacity = 2048u;
    static constexpr size_t max_residency_shards = 4u;
    struct ResidencyShard {
        MTL::ResidencySet *set{nullptr};
        size_t count{0u};
        bool dirty{false};
    };
    struct BufferHeapPool {
        struct Chunk {
            MTL::Heap *heap{nullptr};
            size_t live_count{0u};
            size_t allocated_bytes{0u};
            size_t capacity_bytes{0u};
        };
        spin_mutex mutex;
        MTL::StorageMode storage_mode{MTL::StorageModePrivate};
        size_t chunk_size{64ull * 1024ull * 1024ull};
        luisa::vector<Chunk> chunks;
        luisa::unordered_map<const MTL::Heap *, size_t> heap_to_index;
    };
    MTL::ResidencySet *_residency_set{nullptr};
    luisa::vector<ResidencyShard> _residency_shards;
    std::atomic_size_t _residency_shard_count{0u};
    spin_mutex _residency_mutex;
    std::atomic_bool _residency_dirty{false};
    luisa::unordered_map<const MTL::Allocation *, std::pair<size_t, size_t>> _residency_refcounts;
    luisa::vector<const MTL::Allocation *> _pending_residency_releases;
    BufferHeapPool _shared_buffer_heap_pool{};
    BufferHeapPool _private_buffer_heap_pool{};
    BufferHeapPool _accel_heap_pool{};
    bool _inqueue_buffer_limit;

private:
    std::mutex _ext_mutex;
    luisa::unique_ptr<MetalDStorageState> _dstorage{nullptr};
    luisa::unique_ptr<MetalPinnedMemoryExt> _pinned_memory_ext{nullptr};
    luisa::unique_ptr<MetalDebugCaptureExt> _debug_capture_ext{nullptr};
#if LUISA_METAL4_ENABLE_TEX_COMPRESS
    luisa::unique_ptr<MetalTexCompressExt> _tex_compress_ext{nullptr};
#endif
    luisa::unique_ptr<MetalRasterExt> _raster_ext{nullptr};
    luisa::unique_ptr<MetalTimingExt> _timing_ext{nullptr};

#if LUISA_BACKEND_ENABLE_OIDN
    luisa::unique_ptr<MetalDenoiserExt> _denoiser_ext;
#endif

public:
    [[nodiscard]] auto handle() const noexcept { return _handle; }
    [[nodiscard]] auto metal4_compiler() const noexcept { return _metal4_compiler; }
    [[nodiscard]] auto io() const noexcept { return _io; }
    [[nodiscard]] auto builtin_update_bindless_slots() const noexcept { return _builtin_update_bindless_slots; }
    [[nodiscard]] auto builtin_update_accel_instances() const noexcept { return _builtin_update_accel_instances; }
    [[nodiscard]] auto builtin_prepare_indirect_dispatches() const noexcept { return _builtin_prepare_indirect_dispatches; }
    [[nodiscard]] auto builtin_swapchain_present_ldr() const noexcept { return _builtin_swapchain_present_ldr; }
    [[nodiscard]] auto builtin_swapchain_present_hdr() const noexcept { return _builtin_swapchain_present_hdr; }
    [[nodiscard]] auto residency_set() const noexcept { return _residency_set; }
    [[nodiscard]] static const MTL::Allocation *residency_allocation_for(const MTL::Resource *resource) noexcept;
    void register_residency(const MTL::Allocation *allocation) noexcept;
    void register_residency(luisa::span<const MTL::Allocation *const> allocations) noexcept;
    void register_resource_residency(luisa::span<const MTL::Allocation *const> resources) noexcept;
    void unregister_residency(const MTL::Allocation *allocation) noexcept;
    void unregister_residency(luisa::span<const MTL::Allocation *const> allocations) noexcept;
    void unregister_resource_residency(luisa::span<const MTL::Allocation *const> resources) noexcept;
    void commit_residency_if_needed() noexcept;
    void attach_stream_residency(MTL4::CommandQueue *queue, size_t &attached_shards) noexcept;
    void commit_and_sync_residency(MTL4::CommandQueue *queue, size_t &attached_shards) noexcept;
    void detach_stream_residency(MTL4::CommandQueue *queue, size_t &attached_shards) noexcept;
    [[nodiscard]] MTL::AccelerationStructure *allocate_acceleration_structure(size_t size) noexcept;
    void release_acceleration_structure(MTL::AccelerationStructure *accel) noexcept;

private:
    [[nodiscard]] size_t _create_residency_shard_locked() noexcept;
    void _commit_dirty_residency_shards_locked() noexcept;
    [[nodiscard]] MTL::Buffer *_allocate_pooled_buffer(size_t size) noexcept;
    void _release_pooled_buffer_heap(MTL::Heap *heap, MTL::StorageMode storage_mode, size_t allocated_bytes) noexcept;

public:
    MetalDevice(Context &&ctx, const DeviceConfig *config) noexcept;
    ~MetalDevice() noexcept override;
    void *native_handle() const noexcept override;
    uint compute_warp_size() const noexcept override;
    size_t compute_max_shared_memory_size() const noexcept override;
    uint64_t memory_granularity() const noexcept override;
    BufferCreationInfo create_buffer(const Type *element, size_t elem_count, void *external_memory) noexcept override;
    void destroy_buffer(uint64_t handle) noexcept override;
    ResourceCreationInfo create_texture(PixelFormat format, uint dimension,
                                        uint width, uint height, uint depth,
                                        uint mipmap_levels, void *external_native_handle,
                                        bool simultaneous_access, bool allow_raster_target) noexcept override;
    void destroy_texture(uint64_t handle) noexcept override;
    ResourceCreationInfo create_bindless_array(size_t size, BindlessSlotType type) noexcept override;
    void destroy_bindless_array(uint64_t handle) noexcept override;
    ResourceCreationInfo create_stream(StreamTag stream_tag) noexcept override;
    void destroy_stream(uint64_t handle) noexcept override;
    void synchronize_stream(uint64_t stream_handle) noexcept override;
    void set_stream_log_callback(uint64_t stream_handle,
                                 const StreamLogCallback &callback) noexcept override;
    void dispatch(uint64_t stream_handle, CommandList &&list) noexcept override;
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
    /// Device-owned direct-storage state (lazily created).
    [[nodiscard]] MetalDStorageState *dstorage_state() noexcept;
    SwapchainCreationInfo create_swapchain(const SwapchainOption &option, uint64_t stream_handle) noexcept override;
    void destroy_swapchain(uint64_t handle) noexcept override;
    void present_display_in_stream(uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept override;
    ShaderCreationInfo create_shader(const ShaderOption &option, Function kernel) noexcept override;
    ShaderCreationInfo create_tile_kernel(const ShaderOption &option, const tile::Function &kernel,
                                          const tile::CompileOptions &tile_options,
                                          tile::KernelMetadata &metadata) noexcept override;
    ShaderCreationInfo load_shader(luisa::string_view name, luisa::span<const Type *const> arg_types) noexcept override;
    Usage shader_argument_usage(uint64_t handle, size_t index) noexcept override;
    void destroy_shader(uint64_t handle) noexcept override;
    ResourceCreationInfo create_event() noexcept override;
    void destroy_event(uint64_t handle) noexcept override;
    void signal_event(uint64_t handle, uint64_t stream_handle, uint64_t value) noexcept override;
    bool is_event_completed(uint64_t handle, uint64_t value) const noexcept override;
    void wait_event(uint64_t handle, uint64_t stream_handle, uint64_t value) noexcept override;
    void synchronize_event(uint64_t handle, uint64_t value) noexcept override;
    ResourceCreationInfo create_mesh(const AccelOption &option) noexcept override;
    void destroy_mesh(uint64_t handle) noexcept override;
    [[nodiscard]] ResourceCreationInfo create_curve(const AccelOption &option) noexcept override;
    void destroy_curve(uint64_t handle) noexcept override;
    ResourceCreationInfo create_procedural_primitive(const AccelOption &option) noexcept override;
    void destroy_procedural_primitive(uint64_t handle) noexcept override;
    ResourceCreationInfo create_motion_instance(const AccelMotionOption &option) noexcept override;
    void destroy_motion_instance(uint64_t handle) noexcept override;
    ResourceCreationInfo create_accel(const AccelOption &option) noexcept override;
    void destroy_accel(uint64_t handle) noexcept override;
    luisa::string query(luisa::string_view property) noexcept override;
    DeviceExtension *extension(luisa::string_view name) noexcept override;
    void set_name(luisa::compute::Resource::Tag resource_tag, uint64_t resource_handle, luisa::string_view name) noexcept override;
};

}// namespace luisa::compute::metal
