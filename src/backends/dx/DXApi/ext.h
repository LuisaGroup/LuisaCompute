#pragma once
#include <luisa/vstl/common.h>
#include <luisa/vstl/spin_mutex.h>
#include <luisa/backends/ext/tex_compress_ext.h>
#include <luisa/backends/ext/native_resource_ext_interface.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/backends/ext/raster_ext_interface.h>
#include <luisa/backends/ext/dx_cuda_interop.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/core/dynamic_module.h>
#include <luisa/core/stl/filesystem.h>
#include <dstorage/dstorage.h>
#include "../d3dx12.h"
#ifdef LCDX_ENABLE_CUDA
#include <cuda.h>
#endif

using Microsoft::WRL::ComPtr;

namespace lc::dx {
class LCDevice;
using namespace luisa::compute;
class Device;
class DxTexCompressExt final : public TexCompressExt, public vstd::IOperatorNewBase {
public:
    static constexpr size_t BLOCK_SIZE = 16;
    Device *device;
    DxTexCompressExt(Device *device);
    ~DxTexCompressExt() = default;
    Result compress_bc6h(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result) noexcept override;
    Result compress_bc7(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result, float alphaImportance) noexcept override;
    Result check_builtin_shader() noexcept override;
};
struct NativeTextureDesc {
    D3D12_RESOURCE_STATES initState;
    // custom_format only for LC's non-supported format, like DXGI_FORMAT_R10G10B10A2_UNORM
    // DXGI_FORMAT_UNKNOWN for default
    DXGI_FORMAT custom_format;
    bool allowUav;
};
class DxNativeResourceExt final : public NativeResourceExt, public vstd::IOperatorNewBase {
public:
    Device *dx_device;

    DxNativeResourceExt(DeviceInterface *lc_device, Device *dx_device);
    ~DxNativeResourceExt() = default;
    BufferCreationInfo register_external_buffer(
        void *external_ptr,
        const Type *element,
        size_t elem_count,
        // D3D12_RESOURCE_STATES const*
        void *custom_data) noexcept override;
    ResourceCreationInfo register_external_texture(
        void *external_ptr,
        PixelFormat format, uint dimension,
        uint width, uint height, uint depth,
        uint mipmap_levels,
        // NativeTextureDesc const*
        void *custom_data) noexcept override;
    ResourceCreationInfo register_external_depth_buffer(
        void *external_ptr,
        DepthFormat format,
        uint width,
        uint height,
        // D3D12_RESOURCE_STATES const*
        void *custom_data) noexcept override;
    SwapchainCreationInfo register_external_swapchain(
        void *swapchain_ptr,
        bool vsync) noexcept override;
    uint64_t get_native_resource_device_address(
        void *native_handle) noexcept override;
    static PixelFormat ToPixelFormat(GFXFormat f) {
        switch (f) {
            case GFXFormat_R8_SInt:
                return PixelFormat::R8SInt;
            case GFXFormat_R8_UInt:
                return PixelFormat::R8UInt;
            case GFXFormat_R8_UNorm:
                return PixelFormat::R8UNorm;
            case GFXFormat_R8G8_SInt:
                return PixelFormat::RG8SInt;
            case GFXFormat_R8G8_UInt:
                return PixelFormat::RG8UInt;
            case GFXFormat_R8G8_UNorm:
                return PixelFormat::RG8UNorm;
            case GFXFormat_R8G8B8A8_SInt:
                return PixelFormat::RGBA8SInt;
            case GFXFormat_R8G8B8A8_UInt:
                return PixelFormat::RGBA8UInt;
            case GFXFormat_R8G8B8A8_UNorm:
                return PixelFormat::RGBA8UNorm;
            case GFXFormat_R16_SInt:
                return PixelFormat::R16SInt;
            case GFXFormat_R16_UInt:
                return PixelFormat::R16UInt;
            case GFXFormat_R16_UNorm:
                return PixelFormat::R16UNorm;
            case GFXFormat_R16G16_SInt:
                return PixelFormat::RG16SInt;
            case GFXFormat_R16G16_UInt:
                return PixelFormat::RG16UInt;
            case GFXFormat_R16G16_UNorm:
                return PixelFormat::RG16UNorm;
            case GFXFormat_R16G16B16A16_SInt:
                return PixelFormat::RGBA16SInt;
            case GFXFormat_R16G16B16A16_UInt:
                return PixelFormat::RGBA16UInt;
            case GFXFormat_R16G16B16A16_UNorm:
                return PixelFormat::RGBA16UNorm;
            case GFXFormat_R32_SInt:
                return PixelFormat::R32SInt;
            case GFXFormat_R32_UInt:
                return PixelFormat::R32UInt;
            case GFXFormat_R32G32_SInt:
                return PixelFormat::RG32SInt;
            case GFXFormat_R32G32_UInt:
                return PixelFormat::RG32UInt;
            case GFXFormat_R32G32B32A32_SInt:
                return PixelFormat::RGBA32SInt;
            case GFXFormat_R32G32B32A32_UInt:
                return PixelFormat::RGBA32UInt;
            case GFXFormat_R16_Float:
                return PixelFormat::R16F;
            case GFXFormat_R16G16_Float:
                return PixelFormat::RG16F;
            case GFXFormat_R16G16B16A16_Float:
                return PixelFormat::RGBA16F;
            case GFXFormat_R32_Float:
                return PixelFormat::R32F;
            case GFXFormat_R32G32_Float:
                return PixelFormat::RG32F;
            case GFXFormat_R32G32B32A32_Float:
                return PixelFormat::RGBA32F;
            case GFXFormat_BC6H_UF16:
                return PixelFormat::BC6HUF16;
            case GFXFormat_BC7_UNorm:
                return PixelFormat::BC7UNorm;
            case GFXFormat_BC5_UNorm:
                return PixelFormat::BC5UNorm;
            case GFXFormat_BC4_UNorm:
                return PixelFormat::BC4UNorm;
            default:
                return static_cast<PixelFormat>(-1);
        }
    }
};
class Device;
class DxRasterExt final : public RasterExt, public vstd::IOperatorNewBase {
    Device &_native_device;
    // Whether the owning device answers ray tracing with the software fallback
    // (see DirectXDeviceConfigExt::use_fallback_rtx()): a raster shader that
    // traces has to be generated for the fallback ABI as well, even though the
    // raster path itself is untouched.
    bool _fallback_rtx{false};

public:
    DxRasterExt(Device &native_device, bool fallback_rtx) noexcept
        : _native_device{native_device}, _fallback_rtx{fallback_rtx} {}
    ResourceCreationInfo create_raster_shader(
        const MeshFormat &mesh_format,
        Function vert,
        Function pixel,
        const ShaderOption &cache_option) noexcept override;
    [[nodiscard]] ResourceCreationInfo load_raster_shader(
        luisa::span<Type const *const> types,
        luisa::string_view ser_path) noexcept override;
    void destroy_raster_shader(uint64_t handle) noexcept override;
    ResourceCreationInfo create_depth_buffer(DepthFormat format, uint width, uint height) noexcept override;
    void destroy_depth_buffer(uint64_t handle) noexcept override;
};
#ifdef LCDX_ENABLE_CUDA

// see implementation in cuda_interop.cpp
[[nodiscard]] int get_cuda_device_for_d3d12_device(ID3D12Device *d3d12Device) noexcept;

class DxCudaInteropImpl : public luisa::compute::DxCudaInterop {

    CUcontext _cu_context{};
    CUdevice _cu_device{};
    LCDevice &_device;
    int _cuda_device{-1};

public:
    DxCudaInteropImpl(LCDevice &device) noexcept;
    ~DxCudaInteropImpl() noexcept override;
    BufferCreationInfo create_interop_buffer(const Type *element, size_t elem_count) noexcept override;
    ResourceCreationInfo create_interop_texture(
        PixelFormat format, uint dimension,
        uint width, uint height, uint depth,
        uint mipmap_levels, bool simultaneous_access, bool allow_raster_target) noexcept override;
    void cuda_buffer(uint64_t dx_buffer, uint64_t *cuda_ptr, uint64_t *cuda_handle) noexcept override;
    uint64_t cuda_texture(uint64_t dx_texture) noexcept override;
    void *cuda_event(uint64_t dx_event_handle) noexcept override;
    void destroy_cuda_event(void *cuda_event_handle) noexcept override;
    void cuda_signal(uint64_t stream_handle, void *event_handle, uint64_t fence) noexcept override;
    void cuda_signal(/*CUStream*/ void *cu_stream_ptr, void *event_handle, uint64_t fence) noexcept override;
    void cuda_wait(uint64_t stream_handle, void *event_handle, uint64_t fence) noexcept override;
    void cuda_wait(/*CUStream*/ void *cu_stream_ptr, void *event_handle, uint64_t fence) noexcept override;
    ResourceCreationInfo create_interop_event() noexcept override;
    DeviceInterface *device() noexcept override;
    void unmap(void *cuda_ptr, void *cuda_handle) noexcept override;
    int cuda_device_index() const noexcept override {
        return _cuda_device;
    }
};
#endif
class DStorageExtImpl final : public DStorageExt, public vstd::IOperatorNewBase {
    luisa::DynamicModule _dstorage_core_module;
    luisa::DynamicModule _dstorage_module;
    ComPtr<IDStorageFactory> _factory;
    ComPtr<IDStorageCompressionCodec> _compression_codec;
    vstd::spin_mutex _spin_mtx;
    std::mutex _mtx;
    LCDevice *_mdevice;
    // DirectStorage configuration and staging-buffer size are process-global
    // and latched at first use (see the `IDStorageFactory` docs in
    // `dstorage/dstorage.h`).  They are recorded here so later, conflicting
    // requests can be reported instead of silently ignored.
    bool _config_set{false};
    bool _is_hdd = false;
    bool _staging_applied{false};
    bool _dll_warning_issued{false};
    size_t _staging_buffer_size = DStorageStreamOption::default_staging_buffer_size;
    // Ranges registered through `pin_host_memory`, keyed by the opaque handle
    // (the raw host pointer).  Used to validate memory-sourced requests.
    // Guarded by `_pinned_mtx` (not `_mtx`) so the per-request validation does
    // not contend with factory/codec initialisation.
    vstd::unordered_map<uint64_t, size_t> _pinned_ranges;
    luisa::spin_mutex _pinned_mtx;
    [[nodiscard]] bool _init_factory();
    [[nodiscard]] bool _init_factory_nolock() noexcept;
    void _set_config(bool hdd) noexcept;

public:
    auto factory() const { return _factory.Get(); }
    DeviceInterface *device() const noexcept override;
    DStorageExtImpl(luisa::filesystem::path const &runtime_dir, LCDevice *device) noexcept;
    ~DStorageExtImpl() noexcept;
    ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept override;
    FileCreationInfo open_file_handle(luisa::string_view path) noexcept override;
    void close_file_handle(uint64_t handle) noexcept override;
    PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept override;
    void unpin_host_memory(uint64_t handle) noexcept override;
    [[nodiscard]] bool supports_compression(Compression algorithm) const noexcept override {
        return algorithm == Compression::None ||
               algorithm == Compression::GDeflate;
    }
    /// Size in bytes of a previously pinned host range, or 0 when the handle
    /// is unknown (memory-sourced requests are then not range-checked).
    [[nodiscard]] size_t pinned_memory_size(uint64_t handle) noexcept;
    void compress(
        const void *data, size_t size_bytes,
        Compression algorithm, CompressionQuality quality,
        luisa::vector<std::byte> &result) noexcept override;
};
class DxPinnedMemoryExt : public PinnedMemoryExt {
    LCDevice *_device;
protected:
    [[nodiscard]] BufferCreationInfo _pin_host_memory(
        const Type *elem_type, size_t elem_count,
        void *host_ptr, const PinnedMemoryOption &option) noexcept override;

    [[nodiscard]] BufferCreationInfo _allocate_pinned_memory(
        const Type *elem_type, size_t elem_count,
        const PinnedMemoryOption &option) noexcept override;
public:
    explicit DxPinnedMemoryExt(LCDevice *device) : _device(device) {}
    [[nodiscard]] DeviceInterface *device() const noexcept override;
};
}// namespace lc::dx
