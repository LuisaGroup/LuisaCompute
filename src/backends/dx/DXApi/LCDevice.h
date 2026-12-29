#pragma once
#include <atomic>
#include <luisa/vstl/common.h>
#include <luisa/runtime/device.h>
#include <DXRuntime/Device.h>
#include <DXRuntime/UpdateTileTracker.h>
#include <luisa/backends/ext/command_reorder_ext.h>
#include "../../common/rtx/fallback_rtx.h"
namespace lc::dx {
using namespace luisa;
using namespace luisa::compute;

namespace dx_subgroup_detail {

/// Rounds `raw` to a valid DXIL wave lane count (a power of two in `[4, 128]`).
/// A lower bound is rounded UP so the accepted interval never includes a wave
/// size below what the device reported; an upper bound is rounded DOWN.
/// Returns 0 for a zero/missing report instead of inventing a 32-lane wave, so
/// a device without wave operations stays visibly empty to its caller.
[[nodiscard]] inline uint32_t normalize_wave_lane_count(uint32_t raw, bool round_up) noexcept {
    if (raw == 0u) { return 0u; }
    if (raw <= 4u) { return 4u; }
    if (raw >= 128u) { return 128u; }
    if ((raw & (raw - 1u)) == 0u) { return raw; }
    auto lanes = 4u;
    if (round_up) {
        while (lanes < raw && lanes < 128u) { lanes <<= 1u; }
        return lanes;
    }
    while ((lanes << 1u) <= raw && lanes < 128u) { lanes <<= 1u; }
    return lanes;
}

struct NormalizedWaveBounds {
    uint32_t min_lanes{0u};
    uint32_t max_lanes{0u};
    bool supported{false};
};

/// Normalizes the D3D12 wave-operation capability and lane-count interval.
[[nodiscard]] inline NormalizedWaveBounds query_wave_bounds(FeatureCheck const &feature_check) noexcept {
    if (!feature_check.wave_operation_supported()) { return {}; }
    auto min_lanes = normalize_wave_lane_count(feature_check.wave_lane_count_min(), true);
    auto max_lanes = normalize_wave_lane_count(feature_check.wave_lane_count_max(), false);
    // Some drivers leave WaveLaneCountMin at 0 while setting WaveOps and
    // WaveLaneCountMax; derive the missing bound from the present one.
    if (min_lanes == 0u) { min_lanes = max_lanes; }
    if (max_lanes == 0u) { max_lanes = min_lanes; }
    if (min_lanes == 0u || max_lanes == 0u) { return {}; }
    if (min_lanes > max_lanes) { max_lanes = min_lanes; }
    return {.min_lanes = min_lanes, .max_lanes = max_lanes, .supported = true};
}

[[nodiscard]] inline bool is_valid_dxil_wave_lane_count(uint32_t lanes) noexcept {
    return lanes >= 4u && lanes <= 128u && (lanes & (lanes - 1u)) == 0u;
}

}// namespace dx_subgroup_detail

class DxDStorageState;

class LCDevice : public DeviceInterface, public vstd::IOperatorNewBase {
    struct Ext {
        using Ctor = vstd::func_ptr_t<DeviceExtension *(LCDevice *)>;
        using Dtor = vstd::func_ptr_t<void(DeviceExtension *)>;
        DeviceExtension *ext;
        Ctor ctor;
        Dtor dtor;
        Ext(Ctor ctor, Dtor dtor) : ext{nullptr}, ctor{ctor}, dtor{dtor} {}
        Ext(Ext const &) = delete;
        Ext(Ext &&rhs) : ext{rhs.ext}, ctor{rhs.ctor}, dtor{rhs.dtor} {
            rhs.ext = nullptr;
        }
        ~Ext() {
            if (ext) {
                dtor(ext);
            }
        }
    };
    // Runtime command-reorder control, implemented over the native device's
    // switch. It lives as long as the device does, so `extension()` can hand out
    // its address without registering a factory.
    class CommandReorderExtImpl final : public CommandReorderExt {
        LCDevice *_device;

    public:
        explicit CommandReorderExtImpl(LCDevice *device) noexcept : _device{device} {}
        [[nodiscard]] bool command_reorder_enabled() const noexcept override {
            return _device->native_device.command_reorder_enabled();
        }
        void set_command_reorder_enabled(bool enabled) noexcept override {
            _device->native_device.command_reorder_switch().set_enabled(enabled);
        }
    } _command_reorder_ext{this};

    // ---- software (fallback) ray tracing --------------------------------
    // `_use_fallback_rtx` is decided once, in the constructor: the user may
    // force the fallback through `DirectXDeviceConfigExt::use_fallback_rtx()`,
    // and a device that reports no DXR support (or has no ID3D12Device5) has no
    // hardware path at all.  `_fallback_rtx` is created lazily on the first
    // acceleration-structure request, so a device that does not use the fallback
    // never allocates anything for it.  Everything below is inert when
    // `_use_fallback_rtx` is false: no allocation, no dispatch and no change to
    // the generated shaders or the descriptors.
    bool _use_fallback_rtx{false};

public:
    // The hardware path needs the ID3D12Device5 interfaces every
    // acceleration-structure call goes through, and a device whose DXR tier the
    // backend's own `BottomAccel` / `TopAccel` accept (tier 1.1 or better; a
    // lower tier makes them refuse to build).  Anything else falls back to the
    // software BVH.
    [[nodiscard]] bool hardware_raytracing_available() const noexcept {
        return native_device.device != nullptr &&
               native_device.feature_check.raytracing_supported();
    }
    // Whether this device answers ray tracing with the software fallback.
    [[nodiscard]] bool use_fallback_rtx() const noexcept { return _use_fallback_rtx; }
    // The fallback device, or `nullptr` when the hardware path is in use.  It is
    // created on first use (see the comment above).
    [[nodiscard]] lc::fallback_rtx::FallbackRtxDevice *fallback_rtx() noexcept;
    // Whether `handle` belongs to the fallback, i.e. whether an
    // acceleration-structure command must be routed here instead of into
    // `BottomAccel` / `TopAccel`.
    [[nodiscard]] bool owns_fallback_blas(uint64_t handle) noexcept {
        auto fallback = fallback_rtx();
        return fallback != nullptr && fallback->owns_blas(handle);
    }
    [[nodiscard]] bool owns_fallback_accel(uint64_t handle) noexcept {
        auto fallback = fallback_rtx();
        return fallback != nullptr && fallback->owns_accel(handle);
    }

public:
public:
    Device native_device;
    // Active DebugCaptureExt scope label, prefixed to PIX dispatch events while a
    // capture scope is active (profiling plan A4).
    std::atomic_bool _capture_label_active{false};
    mutable std::mutex _capture_label_mutex;
    luisa::string _capture_label;
    // Declared *after* `native_device`, and therefore destroyed before it:
    // the fallback owns buffers and shaders of that device, so it must not outlive
    // it.
    mutable std::mutex _fallback_rtx_mutex;
    mutable luisa::unique_ptr<lc::fallback_rtx::FallbackRtxDevice> _fallback_rtx;
    std::mutex ext_mtx;
    vstd::unordered_map<vstd::string, Ext> exts;
    /// Device-owned direct-storage state (DirectStorage modules, factory, codec
    /// pools, pinned ranges, IO service).  Declared after `native_device` so it is
    /// destroyed before it: its teardown drains every native queue against a live
    /// D3D12 device.
    luisa::unique_ptr<DxDStorageState> _dstorage;
    //std::numeric_limits<size_t>::max();
    LCDevice(Context &&ctx, DeviceConfig const *settings);
    ~LCDevice() override;
    void *native_handle() const noexcept override;
    // buffer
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

    // IUtil *get_util() noexcept override;
    // stream
    ResourceCreationInfo create_stream(StreamTag stream_tag) noexcept override;

    void destroy_stream(uint64_t handle) noexcept override;
    void synchronize_stream(uint64_t stream_handle) noexcept override;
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
    [[nodiscard]] DxDStorageState *dstorage_state() noexcept;
    void dispatch(uint64_t stream_handle, CommandList &&list) noexcept override;
    void set_stream_log_callback(uint64_t stream_handle,
                                 const StreamLogCallback &callback) noexcept override;
    // kernel
    ShaderCreationInfo create_shader(const ShaderOption &option, Function kernel) noexcept override;
    ShaderCreationInfo create_tile_kernel(const ShaderOption &option, const tile::Function &kernel,
                                          const tile::CompileOptions &tile_options,
                                          tile::KernelMetadata &metadata) noexcept override;
    ShaderCreationInfo load_shader(vstd::string_view file_name, vstd::span<Type const *const> types) noexcept override;
    Usage shader_argument_usage(uint64_t handle, size_t index) noexcept override;
    void destroy_shader(uint64_t handle) noexcept override;

    // event
    ResourceCreationInfo create_event() noexcept override;
    void destroy_event(uint64_t handle) noexcept override;
    void signal_event(uint64_t handle, uint64_t stream_handle, uint64_t fence) noexcept override;
    void wait_event(uint64_t handle, uint64_t stream_handle, uint64_t fence) noexcept override;
    bool is_event_completed(uint64_t handle, uint64_t fence) const noexcept override;
    void synchronize_event(uint64_t handle, uint64_t fence) noexcept override;
    // accel
    ResourceCreationInfo create_mesh(const AccelOption &option) noexcept override;

    void destroy_mesh(uint64_t handle) noexcept override;
    ResourceCreationInfo create_mega_geometry(const AccelOption &option) noexcept override;
    void destroy_mega_geometry(uint64_t handle) noexcept override;
    [[nodiscard]] uint64_t mega_geometry_device_address(uint64_t handle) noexcept override;
    [[nodiscard]] uint64_t buffer_device_address(uint64_t buffer_handle) noexcept override;

    ResourceCreationInfo create_accel(const AccelOption &option) noexcept override;

    void destroy_accel(uint64_t handle) noexcept override;
    // swap chain
    SwapchainCreationInfo create_swapchain(const SwapchainOption &option, uint64_t stream_handle) noexcept override;
    void destroy_swapchain(uint64_t handle) noexcept override;
    void present_display_in_stream(uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept override;
    [[nodiscard]] ResourceCreationInfo create_procedural_primitive(
        const AccelOption &option) noexcept override;
    void destroy_procedural_primitive(uint64_t handle) noexcept override;
    DeviceExtension *extension(string_view name) noexcept override;
    // Active capture scope label used by the PIX dispatch event marker.
    void set_capture_scope_label(luisa::string_view label) noexcept;
    [[nodiscard]] bool capture_scope_label_active() const noexcept;
    [[nodiscard]] luisa::string capture_scope_label() const noexcept;
    void set_name(luisa::compute::Resource::Tag resource_tag, uint64_t resource_handle, luisa::string_view name) noexcept override;
    ResourceCreationInfo allocate_sparse_buffer_heap(size_t byte_size) noexcept override;
    void deallocate_sparse_buffer_heap(uint64_t handle) noexcept override;
    ResourceCreationInfo allocate_sparse_texture_heap(size_t byte_size) noexcept override;
    void deallocate_sparse_texture_heap(uint64_t handle) noexcept override;
    [[nodiscard]] SparseBufferCreationInfo create_sparse_buffer(const Type *element, size_t elem_count) noexcept override;
    void destroy_sparse_buffer(uint64_t handle) noexcept override;

    [[nodiscard]] SparseTextureCreationInfo create_sparse_texture(
        PixelFormat format, uint dimension,
        uint width, uint height, uint depth,
        uint mipmap_levels, bool simultaneous_access) noexcept override;
    void destroy_sparse_texture(uint64_t handle) noexcept override;
    void update_sparse_resources(
        uint64_t stream_handle,
        luisa::vector<SparseUpdateTile> &&update_cmds) noexcept override;
    uint compute_warp_size() const noexcept override;
    [[nodiscard]] SubgroupCapabilities query_subgroup_capabilities() const noexcept override;
    uint64_t memory_granularity() const noexcept override;
    luisa::string query(luisa::string_view property) noexcept override;
};
}// namespace lc::dx
