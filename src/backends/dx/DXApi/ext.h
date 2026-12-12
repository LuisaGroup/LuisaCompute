#pragma once
#include <cstring>
#include <mutex>
#include <luisa/core/stl/vector.h>
#include <luisa/vstl/common.h>
#include <luisa/vstl/spin_mutex.h>
#include <luisa/backends/ext/tex_compress_ext.h>
#include <luisa/backends/ext/native_resource_ext_interface.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/backends/ext/raster_ext_interface.h>
#include <luisa/backends/ext/dx_cuda_interop.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/core/dynamic_module.h>
#include <luisa/core/stl/filesystem.h>
#include <DXRuntime/DxFileIoService.h>
#include <dstorage/dstorage.h>
#include "../d3dx12.h"
#ifdef LCDX_ENABLE_CUDA
#include <cuda.h>
#endif

using Microsoft::WRL::ComPtr;

namespace lc::dx {

class LCDevice;
class DxNativeTexCompressor;

using namespace luisa::compute;

class Device;

// Texture compression (`TexCompressExt`).
//
// The two profiles compile their kernels differently but expose the same surface:
// * `LUISA_ENABLE_XIR`: the BC6H/BC7 encoders are native XIR -> DXIL compute
//   kernels owned by `DxNativeTexCompressor`, compiled on demand through
//   `Device::compile`. Nothing here reads HLSL source, a precompiled `.dxil` blob
//   or `dxcompiler`.
// * legacy profile: the seven-pass HLSL builtins of `BuiltinKernel` drive the
//   `LCCmdBuffer::CompressBC` hardware path.
class DxTexCompressExt final : public TexCompressExt, public vstd::IOperatorNewBase {

public:
    static constexpr size_t BLOCK_SIZE = 16;

#ifdef LUISA_ENABLE_XIR
    explicit DxTexCompressExt(LCDevice *device);
    // Defined in the translation unit: the owned compressor is an incomplete type
    // here, so the destructor has to be out of line.
    ~DxTexCompressExt() noexcept;
    DxTexCompressExt(DxTexCompressExt const &) = delete;
    DxTexCompressExt &operator=(DxTexCompressExt const &) = delete;

    Result compress_bc6h(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result) noexcept override;
    Result compress_bc7(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result, float alphaImportance) noexcept override;
    Result check_builtin_shader() noexcept override;

private:
    LCDevice *_device;
    luisa::unique_ptr<DxNativeTexCompressor> _native;
#else
    Device *device;
    DxTexCompressExt(Device *device);
    ~DxTexCompressExt() = default;

    Result compress_bc6h(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result) noexcept override;
    Result compress_bc7(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result, float alphaImportance) noexcept override;
    Result check_builtin_shader() noexcept override;
#endif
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

    /// One imported D3D12 fence (a `CUexternalSemaphore`) and the timeline event it
    /// was imported from.
    struct CudaEventEntry {
        void *semaphore{nullptr};
        class LCEvent *event{nullptr};
    };
    /// Semaphore -> event mapping of `cuda_event`.
    /// @details A CUDA `cuda_signal` publishes a value on the **public** fence of the
    /// event (that is the fence the semaphore was imported from) and never on the
    /// event's completion mirror, which the DX backend keeps to itself.  Without
    /// this mapping the DX side could not tell a natively published value from a
    /// host-deferred one, and its wait would be routed to a mirror nothing will ever
    /// signal.  The entry holds a reference on the event, so a signal that races the
    /// destruction of the frontend handle cannot dereference a freed timeline.
    mutable std::mutex _cuda_event_mtx;
    luisa::vector<CudaEventEntry> _cuda_events;
    /// Remember the timeline of one freshly imported semaphore (takes a reference).
    void note_cuda_event(void *semaphore, uint64_t dx_event_handle) noexcept;
    /// Forget a semaphore (drops the reference taken by `note_cuda_event`).
    void forget_cuda_event(void *semaphore) noexcept;
    /// Record `value` as published on the *public* fence of the event behind
    /// `semaphore` (called right before the CUDA signal is enqueued).
    void note_external_publication(void *semaphore, uint64_t value) noexcept;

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
/// `DStorageCompression::None`: a plain in-place copy.  Every backend hands one
/// of these out for `None` so `create_compressor()` never returns `nullptr` for
/// a supported algorithm.
class DxCopyCompressor final : public DStorageCompressor {
public:
    [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept override {
        return input_size_bytes;
    }
    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept override {
        if (dst == nullptr || (src == nullptr && src_bytes != 0u) ||
            src_bytes > dst_capacity) {
            return 0u;
        }
        if (src_bytes != 0u) { std::memmove(dst, src, src_bytes); }
        return src_bytes;
    }
};

/// Stateful GDeflate compressor owning one dedicated
/// `IDStorageCompressionCodec`.
///
/// `IDStorageCompressionCodec` is documented as *not* thread-safe, so the
/// instance is exclusively owned (one thread at a time, no internal lock) and
/// `CompressBuffer` writes straight into the caller's buffer, which makes a
/// repeated compression loop allocation free.
class DxDStorageCompressor final : public DStorageCompressor {
private:
    ComPtr<IDStorageCompressionCodec> _codec;
    DSTORAGE_COMPRESSION _quality;
public:
    DxDStorageCompressor(ComPtr<IDStorageCompressionCodec> codec,
                         DStorageCompressionQuality quality) noexcept
        : _codec{std::move(codec)},
          _quality{[quality]() noexcept {
              switch (quality) {
                  case DStorageCompressionQuality::Fastest: return DSTORAGE_COMPRESSION_FASTEST;
                  case DStorageCompressionQuality::Best: return DSTORAGE_COMPRESSION_BEST_RATIO;
                  case DStorageCompressionQuality::Default:
                  default: return DSTORAGE_COMPRESSION_DEFAULT;
              }
          }()} {}
    DxDStorageCompressor(DxDStorageCompressor const &) = delete;
    DxDStorageCompressor &operator=(DxDStorageCompressor const &) = delete;
    DxDStorageCompressor(DxDStorageCompressor &&) = delete;
    DxDStorageCompressor &operator=(DxDStorageCompressor &&) = delete;
    [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept override;
    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept override;
};

/// Resolved destination range of a download write into a registered host range.
///
/// `ptr` is the CPU address of the first byte; `zero_copy` means the range is
/// backed by a real READBACK-heap resource the GPU copies into directly
/// (backend-owned `Download` memory), while every other range is a ring slot
/// plus a host `memcpy` after the copy fence.
struct DxDownloadHostRange {
    void *ptr{nullptr};
    size_t size_bytes{0u};
    DStorageHostMemoryUsage usage{DStorageHostMemoryUsage::Upload};
    bool zero_copy{false};
    ID3D12Resource *readback{nullptr};
    size_t readback_size_bytes{0u};
    /// Opaque handle to retain until the publication consumed the range.
    uint64_t handle{0u};
    bool owned{false};
    /// Set when *this* resolution already took the reference the caller has to
    /// give back through `release_host_alloc(handle)` exactly once.  The retain
    /// happens under `_pinned_mtx`, in the same critical section that resolves the
    /// pointer/resource, so there is no window in which a concurrent
    /// `free_host_memory_handle()` could free the block between "resolve" and
    /// "retain".
    bool retained{false};
};

class DxDStorageState final : public vstd::IOperatorNewBase {
  public:
      using Compression = DStorageCompression;
      using CompressionQuality = DStorageCompressionQuality;
      using FileCreationInfo = DStorageFileCreationInfo;
      using PinnedMemoryInfo = DStoragePinnedMemoryInfo;
      using HostMemoryInfo = DStorageHostMemoryInfo;

    /// Runtime directory the (lazily loaded) DirectStorage modules live in.
    luisa::filesystem::path _runtime_dir;
    /// The DirectStorage modules are loaded on first *upload* use only: a
    /// download-only stream/file must not require (or even load) them.
    luisa::DynamicModule _dstorage_core_module;
    luisa::DynamicModule _dstorage_module;
    ComPtr<IDStorageFactory> _factory;
    // Free list of GDeflate codecs.  `IDStorageCompressionCodec` is documented
    // as *not* thread-safe (`dstorage.h`, IDStorageCompressionCodec), so a
    // single shared codec would corrupt the output of two concurrent
    // `compress()` calls.  A caller pops one under `_mtx`, uses it with no lock
    // held, and pushes it back afterwards.
    vstd::vector<ComPtr<IDStorageCompressionCodec>> _codec_pool;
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
    // Values latched by `configure()` (see `DStorageConfig`).  DirectStorage's
    // configuration is process-global and can only be set before the factory
    // exists, so a later, conflicting request is reported instead of silently
    // taking effect.
    bool _configured{false};
    uint32_t _io_threads{0u};
    bool _disable_gpu_decompression{false};
    /// A registered host range: a caller pin (`pin_host_memory`) or a
    /// backend-owned allocation (`allocate_host_memory_handle`).  The recorded
    /// usage is what keeps a const-originated pin upload-only: a download
    /// destination must be `Download`/`Bidirectional`, which a const pin never is.
    struct PinnedRange {
        size_t size{0u};
        DStorageHostMemoryUsage usage{DStorageHostMemoryUsage::Upload};
        void *ptr{nullptr};
    };
    // Ranges registered through `pin_host_memory`, keyed by the opaque handle
    // (the raw host pointer).  Used to validate memory-sourced requests.
    // Guarded by `_pinned_mtx` (not `_mtx`) so the per-request validation does
    // not contend with factory/codec initialisation.
    vstd::unordered_map<uint64_t, PinnedRange> _pinned_ranges;
    /// A backend-owned host allocation (`allocate_host_memory_handle()`).
    ///
    /// `ref_count` is what makes "destroy the `DStorageHostMemory` right after the
    /// dispatch" safe: the frontend handle owns one reference, every submission
    /// that reads or writes the range retains one more, and the block is only
    /// released when the last one is gone - which is always after the copy/host
    /// stage of that submission retired.
    struct OwnedHostAlloc {
        enum class Kind : uint8_t {
            /// `_aligned_malloc` block (upload / bidirectional / external route).
            AlignedMalloc = 0,
            /// Real READBACK-heap resource: the GPU copies straight into it and
            /// the CPU reads the mapped range after the copy fence retired.
            Readback = 1,
        };
        void *ptr{nullptr};
        size_t size{0u};
        uint32_t ref_count{1u};
        DStorageHostMemoryUsage usage{DStorageHostMemoryUsage::Upload};
        Kind kind{Kind::AlignedMalloc};
        ComPtr<ID3D12Resource> readback;
    };
    // Host allocations handed out by `allocate_host_memory_handle()`, keyed by
    // the same opaque handle (the mapped host pointer).  Guarded by
    // `_pinned_mtx`, released by `free_host_memory_handle()` and cleaned up by
    // the destructor so a caller that forgets to free cannot leak the block.
    vstd::unordered_map<uint64_t, OwnedHostAlloc> _owned_host_allocs;
    luisa::spin_mutex _pinned_mtx;
/// Shared asynchronous file-I/O service (one IOCP plus
      /// `DStorageConfig::io_threads` host workers) of every download engine and
      /// every writable file of this extension.  Created lazily: an upload-only
      /// process never spawns I/O workers.  It is *shared-owned*: every engine and
      /// every associated file holds its own reference, so tearing the extension
      /// down first can never leave a file (or a late publication) with a
      /// dangling service pointer.
      mutable std::mutex _io_service_mtx;
      std::shared_ptr<DxFileIoService> _io_service;
    /// Deterministic 1-based creation ordinal of a writable file, used by the
    /// test-only delay hook (`LUISA_DX_DSTORAGE_IO_DELAY_FILE`).
    std::atomic_uint32_t _file_ordinal{0u};
    /// Load `dstorage.dll` / `dstoragecore.dll` if they are not loaded yet.
    /// Never called by a download stream or a download-created file.
    void _load_modules() noexcept;
    void _ensure_modules() noexcept;
    [[nodiscard]] bool _init_factory();
    [[nodiscard]] bool _init_factory_nolock() noexcept;
    void _set_config(bool hdd) noexcept;

public:
    auto factory() const { return _factory.Get(); }
    /// Lazily initialise the DirectStorage factory (upload-side read handle of a
    /// `ReadWrite` file).  Never called by a download stream.
    [[nodiscard]] bool ensure_dstorage_factory() noexcept { return _init_factory(); }
    [[nodiscard]] IDStorageFactory *dstorage_factory() noexcept { return _factory.Get(); }
/// Shared completion-record file I/O service of the download engines.  The
      /// worker count is the resolved `DStorageConfig::io_threads` budget, so the
      /// value a stream reports as `effective_io_threads` is the real pool.
      /// The returned `shared_ptr` is a *strong* reference: a file that keeps it
      /// keeps the service (and its workers) alive past the extension.
      [[nodiscard]] std::shared_ptr<DxFileIoService> ensure_io_service() noexcept;
    /// Worker count of the shared service, or 0 when it was never created.
    [[nodiscard]] uint32_t effective_io_threads() const noexcept;
    /// Next deterministic creation ordinal of a writable file (test hooks only).
    [[nodiscard]] uint32_t next_file_ordinal() noexcept {
        return _file_ordinal.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    }
    DeviceInterface *device() const noexcept;
    DxDStorageState(luisa::filesystem::path const &runtime_dir, LCDevice *device) noexcept;
    ~DxDStorageState() noexcept;
    ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept;
    [[nodiscard]] bool configure(const DStorageConfig &config) noexcept;
    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept;
    FileCreationInfo open_file_handle(luisa::string_view path) noexcept;
    FileCreationInfo open_file_handle(luisa::string_view path,
                                      const DStorageFileOpenOption &option) noexcept;
    FileCreationInfo create_file_handle(luisa::string_view path, size_t initial_size_bytes,
                                        const DStorageFileCreateOption &option) noexcept;
    void close_file_handle(uint64_t handle) noexcept;
    PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept;
    PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes,
                                     DStorageHostMemoryUsage usage) noexcept;
    void unpin_host_memory(uint64_t handle) noexcept;
    HostMemoryInfo allocate_host_memory_handle(size_t size_bytes,
                                               const DStorageHostMemoryOption &option) noexcept;
    void free_host_memory_handle(uint64_t handle) noexcept;
    // ---- Phase 3: error reporting & flow control --------------------------
    // The handle of a DStorage stream is its `DStorageCommandQueue` (see
    // `create_stream_handle`), so every one of these is one cast plus a forward.
    void set_stream_error_callback(uint64_t stream_handle,
                                   DStorageErrorCallback callback) noexcept;
    [[nodiscard]] DStorageErrorRecord poll_stream_last_error(
        uint64_t stream_handle) noexcept;
    void cancel_stream_requests(uint64_t stream_handle,
                                uint64_t mask, uint64_t value) noexcept;
    [[nodiscard]] DStorageQueueStatus query_stream_queue_status(
        uint64_t stream_handle) const noexcept;
    [[nodiscard]] DStorageStreamInfo query_stream_info_handle(
        uint64_t stream_handle) const noexcept;
    [[nodiscard]] DStorageFileInfo query_file_info_handle(
        uint64_t file_handle) const noexcept;
    /// Resolve the host range a download write names.  Returns false (fail
    /// closed) when the handle is unknown, the range is out of bounds, or the
    /// recorded usage is not a CPU-readable download destination.
    [[nodiscard]] bool resolve_download_host_range(
        uint64_t handle, size_t offset_bytes, size_t size_bytes,
        DxDownloadHostRange &out) noexcept;
    /// Current process-wide configuration snapshot (latched values).
    [[nodiscard]] DStorageConfig config_snapshot() const noexcept;
    [[nodiscard]] bool supports_compression(Compression algorithm) const noexcept {
        return algorithm == Compression::None ||
               algorithm == Compression::GDeflate;
    }
    /// Size in bytes of a previously pinned host range, or 0 when the handle
    /// is unknown (memory-sourced requests are then not range-checked).
    [[nodiscard]] size_t pinned_memory_size(uint64_t handle) noexcept;
    /// Retain one reference on a *backend-owned* host allocation.  Returns false
    /// (and does nothing) when `handle` is a caller-pinned range, which keeps the
    /// plain `pin_memory()` contract: the caller owns the bytes.
    [[nodiscard]] bool retain_host_alloc(uint64_t handle) noexcept;
    /// Give one reference back; the last one frees the block.
    void release_host_alloc(uint64_t handle) noexcept;
    void compress(
        const void *data, size_t size_bytes,
        Compression algorithm, CompressionQuality quality,
        luisa::vector<std::byte> &result) noexcept;
    /// One dedicated `IDStorageCompressionCodec` per compressor (see
    /// `DxDStorageCompressor`), created with `threads` workers (0 = one per
    /// hardware thread).
    [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_compressor(
        Compression algorithm,
        CompressionQuality quality = CompressionQuality::Default,
        uint32_t threads = 0u) noexcept;
    /// Create a GDeflate codec through `dstorage.dll`, or null when the runtime
    /// is unavailable.
    [[nodiscard]] ComPtr<IDStorageCompressionCodec> create_codec(uint32_t threads) noexcept;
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
