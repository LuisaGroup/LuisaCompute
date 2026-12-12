#include "ext.h"
#ifdef LUISA_ENABLE_XIR
#include "dx_tex_compress_native.h"
#endif
#include <DXApi/LCDevice.h>
#include <DXRuntime/Device.h>
#include <Resource/RenderTexture.h>
#include <DXApi/LCCmdBuffer.h>
#include <luisa/runtime/stream.h>
#include <Resource/ExternalBuffer.h>
#include <Resource/ExternalTexture.h>
#include <Resource/ExternalDepth.h>
#include <Resource/UploadBuffer.h>
#include <Resource/ReadbackBuffer.h>
#include <DXApi/LCEvent.h>
#include <DXApi/LCSwapChain.h>
#include <DXRuntime/DStorageCommandQueue.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage_write_plan.h>
#include <DXApi/TypeCheck.h>
#include <luisa/runtime/image.h>
#include <luisa/core/blob.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/magic_enum.h>
#include <algorithm>
#include <cstring>
#include <malloc.h>
namespace lc::dx {

namespace {
/// UTF-8 -> UTF-16 conversion for the Win32 download/file routes.  Returns an
/// empty string for invalid UTF-8 or an empty input, so a caller can reject the
/// path instead of passing a malformed name to the API.
[[nodiscard]] luisa::wstring dstorage_utf8_to_wide(luisa::string_view path) noexcept {
    if (path.empty() || path.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return {};
    }
    auto length = static_cast<int>(path.size());
    auto needed = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                       path.data(), length, nullptr, 0);
    if (needed <= 0) { return {}; }
    luisa::wstring result(static_cast<size_t>(needed), L'\0');
    if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), length,
                              result.data(), needed) != needed) {
        return {};
    }
    return result;
}
}// namespace
// IUtil *LCDevice::get_util() noexcept {
//     if (!util) {
//         util = vstd::create_unique(new DxTexCompressExt(&native_device));
//     }
//     return util.get();
// }
#ifdef LUISA_ENABLE_XIR

// Native XIR -> DXIL profile: the extension owns the encoder kernels.
DxTexCompressExt::DxTexCompressExt(LCDevice *device)
    : _device{device},
      _native{luisa::make_unique<DxNativeTexCompressor>(device)} {
}

DxTexCompressExt::~DxTexCompressExt() noexcept = default;

TexCompressExt::Result DxTexCompressExt::compress_bc6h(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result) noexcept {
    return _native->compress_bc6h(stream, src, result);
}

TexCompressExt::Result DxTexCompressExt::compress_bc7(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result, float alphaImportance) noexcept {
    return _native->compress_bc7(stream, src, result, alphaImportance);
}

TexCompressExt::Result DxTexCompressExt::check_builtin_shader() noexcept {
    // Both encoders are native kernels, so "builtin shader available" means both
    // of them compiled (or were loaded from the native `XIR_DXIL` cache).
    return _native->check_builtin_shader();
}

#else// LUISA_ENABLE_XIR

DxTexCompressExt::DxTexCompressExt(Device *device)
    : device(device) {
}

TexCompressExt::Result DxTexCompressExt::compress_bc6h(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result) noexcept {
    auto cmdBuffer = reinterpret_cast<LCCmdBuffer *>(stream.handle());

    auto srcTex = reinterpret_cast<TextureBase *>(src.handle());
    cmdBuffer->CompressBC(
        srcTex,
        src.level(),
        result,
        true,
        0,
        device->default_allocator.get(),
        2);
    return Result::Success;
}

TexCompressExt::Result DxTexCompressExt::compress_bc7(Stream &stream, ImageView<float> const &src, luisa::compute::BufferView<uint> const &result, float alphaImportance) noexcept {
    auto cmdBuffer = reinterpret_cast<LCCmdBuffer *>(stream.handle());
    cmdBuffer->CompressBC(
        reinterpret_cast<TextureBase *>(src.handle()),
        src.level(),
        result,
        false,
        alphaImportance,
        device->default_allocator.get(),
        2);
    return Result::Success;
}

TexCompressExt::Result DxTexCompressExt::check_builtin_shader() noexcept {
    LUISA_VERBOSE("start try compile set_accel_kernel");
    if (!device->set_accel_kernel.check(device)) return Result::Failed;
    LUISA_VERBOSE("start try compile bc6_try_mode_g10");
    if (!device->bc6_try_mode_g10.check(device)) return Result::Failed;
    LUISA_VERBOSE("start try compile bc6_try_mode_le10");
    if (!device->bc6_try_mode_le10.check(device)) return Result::Failed;
    LUISA_VERBOSE("start try compile bc6_encode_block");
    if (!device->bc6_encode_block.check(device)) return Result::Failed;
    LUISA_VERBOSE("start try compile bc7_try_mode_456");
    if (!device->bc7_try_mode_456.check(device)) return Result::Failed;
    LUISA_VERBOSE("start try compile bc7_try_mode_137");
    if (!device->bc7_try_mode_137.check(device)) return Result::Failed;
    LUISA_VERBOSE("start try compile bc7_try_mode_02");
    if (!device->bc7_try_mode_02.check(device)) return Result::Failed;
    LUISA_VERBOSE("start try compile bc7_encode_block");
    if (!device->bc7_encode_block.check(device)) return Result::Failed;
    return Result::Success;
}

#endif// LUISA_ENABLE_XIR

DxNativeResourceExt::DxNativeResourceExt(DeviceInterface *lc_device, Device *dx_device)
    : NativeResourceExt{lc_device}, dx_device{dx_device} {
}
uint64_t DxNativeResourceExt::get_native_resource_device_address(
    void *native_handle) noexcept {
    return reinterpret_cast<ID3D12Resource *>(native_handle)->GetGPUVirtualAddress();
}
BufferCreationInfo DxNativeResourceExt::register_external_buffer(
    void *external_ptr,
    const Type *element,
    size_t elem_count,
    void *custom_data) noexcept {
    auto res = static_cast<Buffer *>(new ExternalBuffer(
        dx_device,
        reinterpret_cast<ID3D12Resource *>(external_ptr),
        custom_data ? *reinterpret_cast<D3D12_RESOURCE_STATES const *>(custom_data) : D3D12_RESOURCE_STATE_COMMON));
    BufferCreationInfo info{};
    info.handle = resource_to_handle(res);
    info.native_handle = res->GetResource();
    info.element_stride = element->size();
    info.total_size_bytes = element->size() * elem_count;
    return info;
}
ResourceCreationInfo DxNativeResourceExt::register_external_texture(
    void *external_ptr,
    PixelFormat format, uint dimension,
    uint width, uint height, uint depth,
    uint mipmap_levels,
    void *custom_data) noexcept {
    auto desc = reinterpret_cast<NativeTextureDesc const *>(custom_data);
    GFXFormat gfxFormat;
    if (!desc || desc->custom_format == DXGI_FORMAT_UNKNOWN) {
        gfxFormat = TextureBase::ToGFXFormat(format);
    } else {
        gfxFormat = static_cast<GFXFormat>(desc->custom_format);
    }
    auto res = static_cast<TextureBase *>(new ExternalTexture(
        dx_device,
        reinterpret_cast<ID3D12Resource *>(external_ptr),
        desc ? desc->initState : D3D12_RESOURCE_STATE_COMMON,
        width,
        height,
        gfxFormat,
        (TextureDimension)dimension,
        depth,
        mipmap_levels,
        desc ? desc->allowUav : true));
    return {
        reinterpret_cast<uint64_t>(res),
        external_ptr};
}
ResourceCreationInfo DxNativeResourceExt::register_external_depth_buffer(
    void *external_ptr,
    DepthFormat format,
    uint width,
    uint height,
    // custom data see backends' header
    void *custom_data) noexcept {
    auto res = static_cast<TextureBase *>(new ExternalDepth(
        reinterpret_cast<ID3D12Resource *>(external_ptr),
        dx_device,
        width,
        height,
        format,
        *reinterpret_cast<D3D12_RESOURCE_STATES const *>(custom_data)));
    return {
        reinterpret_cast<uint64_t>(res),
        external_ptr};
}
SwapchainCreationInfo DxNativeResourceExt::register_external_swapchain(
    void *swapchain_ptr,
    bool vsync) noexcept {
    SwapchainCreationInfo info{};
    auto res = new LCSwapChain(
        info.storage,
        dx_device,
        reinterpret_cast<IDXGISwapChain1 *>(swapchain_ptr),
        vsync);
    info.handle = reinterpret_cast<uint64_t>(res);
    info.native_handle = swapchain_ptr;
    return info;
}
void DxDStorageState::_load_modules() noexcept {
    if (!_dstorage_core_module) {
        _dstorage_core_module = DynamicModule::load(_runtime_dir, "dstoragecore");
    }
    if (!_dstorage_module) {
        _dstorage_module = DynamicModule::load(_runtime_dir, "dstorage");
    }
}

void DxDStorageState::_ensure_modules() noexcept {
    if (_dstorage_module && _dstorage_core_module) { return; }
    std::lock_guard lck{_mtx};
    _load_modules();
}

bool DxDStorageState::_init_factory_nolock() noexcept {
    _load_modules();
    if (_factory) [[likely]] {
        return true;
    }
    if (!_dstorage_module || !_dstorage_core_module) {
        if (!_dll_warning_issued) {
            _dll_warning_issued = true;
            LUISA_WARNING("DirectStorage runtime (dstorage.dll / dstoragecore.dll) was "
                          "not found next to the application; DirectStorage is "
                          "unavailable on this machine.");
        }
        return false;
    }
    // Take the exact function type (including the calling convention) from the
    // in-tree DirectStorage header instead of re-spelling it.
    using DStorageGetFactoryFn = std::remove_pointer_t<decltype(&DStorageGetFactory)>;
    auto get_factory = _dstorage_module.function<DStorageGetFactoryFn>("DStorageGetFactory");
    if (get_factory == nullptr) [[unlikely]] {
        LUISA_WARNING("dstorage.dll does not export DStorageGetFactory; DirectStorage is unavailable.");
        return false;
    }
    if (FAILED(get_factory(IID_PPV_ARGS(_factory.GetAddressOf()))) || !_factory) [[unlikely]] {
        LUISA_WARNING("DStorageGetFactory failed; DirectStorage is unavailable.");
        return false;
    }
    return true;
}
bool DxDStorageState::_init_factory() {
    {
        std::lock_guard lck{_spin_mtx};
        if (_factory) [[likely]] {
            return true;
        }
    }
    std::lock_guard lck{_mtx};
    if (_factory) [[unlikely]] {
        return true;
    }
    return _init_factory_nolock();
}
DxDStorageState::DxDStorageState(luisa::filesystem::path const &runtime_dir, LCDevice *device) noexcept
    : _runtime_dir{runtime_dir}, _mdevice{device} {
    // Deliberately no module load here: a download-only stream/file must work
    // without dstorage.dll/dstoragecore.dll.  `_init_factory_nolock()` and the
    // codec/compression paths load them on first upload use.
}

std::shared_ptr<DxFileIoService> DxDStorageState::ensure_io_service() noexcept {
    std::lock_guard lck{_io_service_mtx};
    if (_io_service != nullptr) {
        return _io_service->valid() ? _io_service : nullptr;
    }
    auto service = std::make_shared<DxFileIoService>(_io_threads);
    if (!service->valid()) { return nullptr; }
    _io_service = std::move(service);
    return _io_service;
}

uint32_t DxDStorageState::effective_io_threads() const noexcept {
    std::lock_guard lck{_io_service_mtx};
    return _io_service != nullptr ? _io_service->worker_count() : 0u;
}

DxDStorageState::~DxDStorageState() noexcept {
    // The I/O service is destroyed before the factory/allocations below: every
    // stream (and therefore every download engine, which drains its own
    // completion records) is already gone, so no record can still reference a
    // file of this extension.
    {
        std::lock_guard lck{_io_service_mtx};
        _io_service.reset();
    }
    // Streams own the native queues and release them through
    // `LCDevice::destroy_stream`, which must have happened before the device
    // (and therefore this extension) is destroyed.  Release the codecs before
    // the factory so a late `close_file_handle` can never touch a dead factory.
    {
        std::lock_guard lck{_mtx};
        _codec_pool.clear();
        _factory.Reset();
    }
    // The pinned-range table has its own lock (see `_pinned_mtx`), so it must be
    // cleared under that lock rather than `_mtx`.  Every host allocation that is
    // still registered here was never handed back to `free_host_memory_handle`
    // (a caller may simply drop the `DStorageHostMemory`), so it is released now
    // instead of being leaked.
    std::lock_guard lck{_pinned_mtx};
    _pinned_ranges.clear();
    // Every stream (and therefore every native queue and every in-flight DMA) is
    // destroyed before the extension, so whatever is still registered here was
    // simply never freed by its owner and can be released now.
    for (auto &&iter : _owned_host_allocs) {
        if (iter.second.kind == OwnedHostAlloc::Kind::Readback) {
            if (iter.second.readback) {
                iter.second.readback->Unmap(0u, nullptr);
                iter.second.readback.Reset();
            }
        } else {
            ::_aligned_free(iter.second.ptr);
        }
    }
    _owned_host_allocs.clear();
}
ResourceCreationInfo DxDStorageState::create_stream_handle(const DStorageStreamOption &option) noexcept {
    // ---- Download: branch *before* any DirectStorage initialisation ---------
    // A download-only stream is a D3D12 COPY queue plus Win32 output; it must
    // not require dstorage.dll/dstoragecore.dll, must not create an
    // IDStorageQueue and must not latch the process-global staging
    // configuration (`_set_config` / `SetStagingBufferSize`).  The factory is
    // therefore never touched on this path.
    if (option.type == DStorageStreamType::Download) {
        auto config = config_snapshot();
        if (auto error = dx_download_option_error(option, config); !error.empty()) {
            LUISA_WARNING_WITH_LOCATION(
                "DirectStorage download stream rejected: {}.", error);
            return ResourceCreationInfo::make_invalid();
        }
        ResourceCreationInfo r{};
        auto ptr = new DStorageCommandQueue{this, &_mdevice->native_device, option, config};
        if (!ptr->is_download()) {
            delete ptr;
            return ResourceCreationInfo::make_invalid();
        }
        r.handle = reinterpret_cast<uint64_t>(ptr);
        r.native_handle = nullptr;
        return r;
    }
    // DX upload has exactly one documented route: the native DirectStorage
    // reader.  A forced `HostStaged` upload (positional reads feeding a host
    // staging ring) is not implemented, so it is rejected here instead of being
    // served by the native queue: a forced mode must never silently take another
    // path.  The generic capability guard rejects it before this point as well;
    // this check is the backend's own fail-closed repeat.
    if (option.type == DStorageStreamType::Upload &&
        option.upload_file_io_mode == DStorageUploadFileIOMode::HostStaged) {
        LUISA_WARNING_WITH_LOCATION(
            "DirectStorage on DX has no upload HostStaged route; the request is "
            "rejected instead of being served by the native reader.");
        return ResourceCreationInfo::make_invalid();
    }
    if (!dstorage_is_known_stream_type(option.type)) {
        LUISA_WARNING_WITH_LOCATION(
            "DirectStorage stream rejected: unknown stream direction.");
        return ResourceCreationInfo::make_invalid();
    }
    _set_config(option.supports_hdd);
    if (!_init_factory()) {
        return ResourceCreationInfo::make_invalid();
    }
    // `SetStagingBufferSize` is process-global and must be applied before the
    // first queue is created; later requests must be consistent.  A value
    // latched by `configure()` wins over the per-stream option (the stream
    // option is the legacy way of setting it).
    if (!_staging_applied) {
        auto staging = _configured ? _staging_buffer_size : option.staging_buffer_size;
        _factory->SetStagingBufferSize(static_cast<UINT32>(staging));
        _staging_buffer_size = staging;
        _staging_applied = true;
    } else if (option.staging_buffer_size != _staging_buffer_size) {
        LUISA_WARNING(
            "DirectStorage's staging buffer size is process-global and was already "
            "set to {} byte(s); ignoring the request for {} byte(s).",
            _staging_buffer_size, option.staging_buffer_size);
    }
    if (option.source == DStorageStreamSource::AnySource) {
        LUISA_INFO("DirectStorage stream created with AnySource: one native queue "
                   "per source type (file + memory).");
    }
    ResourceCreationInfo r{};
    auto ptr = new DStorageCommandQueue{
        this, _factory.Get(), &_mdevice->native_device,
        option.source, _staging_buffer_size,
        option.priority, option.queue_capacity};
    r.handle = reinterpret_cast<uint64_t>(ptr);
    r.native_handle = nullptr;
    return r;
}
bool DxDStorageState::configure(const DStorageConfig &config) noexcept {
    std::lock_guard lck{_mtx};
    _load_modules();
    if (_config_set) {
        // Already latched (by an earlier `configure()`, or by the first stream /
        // open_file()).  Only an identical request is a no-op: changing any of
        // these would require the process-global state to be reset, which
        // DirectStorage does not allow after the factory exists.
        auto consistent = _is_hdd == config.supports_hdd &&
                          _staging_buffer_size == config.staging_buffer_size &&
                          _io_threads == config.io_threads &&
                          _disable_gpu_decompression == config.disable_gpu_decompression;
        // Only a *conflicting* re-configuration is rejected; repeating the
        // values that are already latched is a no-op that reports success (the
        // process-global state is what it asked for).
        if (!consistent) {
            LUISA_WARNING(
                "DirectStorage configuration is process-global and is already latched "
                "(supports_hdd={}, staging_buffer_size={}, io_threads={}, "
                "disable_gpu_decompression={}); ignoring the request for "
                "(supports_hdd={}, staging_buffer_size={}, io_threads={}, "
                "disable_gpu_decompression={}).",
                _is_hdd, _staging_buffer_size, _io_threads, _disable_gpu_decompression,
                config.supports_hdd, config.staging_buffer_size, config.io_threads,
                config.disable_gpu_decompression);
            return false;
        }
        return true;
    }
    if (_factory) [[unlikely]] {
        // The factory was already created (e.g. `open_file()` was called before
        // `configure()`), so `DStorageSetConfiguration1` can no longer change
        // process-global settings.  Accept only if every pre-factory setting
        // matches the defaults already in effect (staging size can still be
        // applied if no queue exists yet).
        auto pre_factory_ok = !config.supports_hdd &&
                              config.io_threads == 0u &&
                              !config.disable_gpu_decompression;
        auto staging_ok = !_staging_applied || _staging_buffer_size == config.staging_buffer_size;
        if (!pre_factory_ok || !staging_ok) {
            LUISA_WARNING(
                "DirectStorage factory already exists (e.g. open_file() was called "
                "before configure()); pre-factory configuration cannot be changed.");
            return false;
        }
        _config_set = true;
        _configured = true;
        if (!_staging_applied) {
            _staging_buffer_size = config.staging_buffer_size;
        }
        return true;
    }
    // Latch the values, then apply `DStorageSetConfiguration1` *before* the
    // factory can be created (it is documented as a process-global, pre-factory
    // call; the staging-buffer size is applied by `create_stream_handle()`
    // before the first queue is created).
    _config_set = true;
    _configured = true;
    _is_hdd = config.supports_hdd;
    _staging_buffer_size = config.staging_buffer_size;
    _io_threads = config.io_threads;
    _disable_gpu_decompression = config.disable_gpu_decompression;
    if (_dstorage_module) {
        using DStorageSetConfiguration1Fn =
            std::remove_pointer_t<decltype(&DStorageSetConfiguration1)>;
        auto set_configuration = _dstorage_module.function<DStorageSetConfiguration1Fn>(
            "DStorageSetConfiguration1");
        if (set_configuration != nullptr) {
            DSTORAGE_CONFIGURATION1 cfg{
                .NumSubmitThreads = config.io_threads,
                .DisableBypassIO = config.supports_hdd ? TRUE : FALSE,
                .DisableTelemetry = TRUE,
                .DisableGpuDecompression = config.disable_gpu_decompression ? TRUE : FALSE,
                .ForceFileBuffering = config.supports_hdd ? TRUE : FALSE};
            set_configuration(&cfg);
        } else {
            LUISA_WARNING("dstorage.dll does not export DStorageSetConfiguration1; "
                          "the requested DirectStorage configuration is ignored.");
        }
    }
    _init_factory_nolock();
    return true;
}

DStorageCapabilities DxDStorageState::query_capabilities() const noexcept {
    DStorageCapabilities caps{};
    caps.supported_compressions =
        (1u << luisa::to_underlying(DStorageCompression::None)) |
        (supports_compression(DStorageCompression::GDeflate)
             ? (1u << luisa::to_underlying(DStorageCompression::GDeflate))
             : 0u);
    caps.effective_staging_buffer_size = _staging_buffer_size;
    // DirectStorage requires one request to fit into the staging buffer.
    caps.max_compressed_request_bytes = _staging_buffer_size;
    caps.max_queue_capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
    // BypassIO is sector agnostic from the caller's point of view.
    caps.file_offset_alignment = 1u;
    caps.host_memory_alignment = 4096u;
    caps.preferred_texture_row_pitch = 256u;
    caps.hardware_direct_io = !_is_hdd;
    caps.gpu_decompression = !_disable_gpu_decompression &&
                             supports_compression(DStorageCompression::GDeflate);
    caps.supports_sparse_texture = true;
    caps.supports_multi_subresource = true;
    caps.supports_host_allocation = true;
    // ---- download direction --------------------------------------------------
    // A Download stream is a D3D12 COPY queue + Win32 output; it needs no
    // DirectStorage runtime and makes no native/hardware-direct claim.
    // The upload direction is an explicit capability now; the compression mask
    // above is its only codec source.
    caps.supports_upload = true;
    caps.supports_download = true;
    caps.supports_sparse_download = true;
    // Only a backend-owned Download host allocation is written by the copy
    // itself (a real readback resource); every external/raw range is staged
    // through the ring plus a host memcpy.
    caps.supports_zero_copy_host_download = true;
    caps.supports_external_host_download = true;
    caps.supports_native_file_upload = false;
    caps.supports_native_file_download = false;
    caps.upload_hardware_direct_io = false;
    caps.download_hardware_direct_io = false;
    caps.supports_device_registration = false;
    caps.supports_multi_subresource_download = true;
    caps.supports_host_image_copy = false;
    caps.download_staging_buffer_size = dx_download_default_budget;
    caps.upload_file_offset_alignment = 1u;
    // D3D12 buffer copies address bytes, but the readback copies are recorded at
    // 4-byte multiples; textures are addressed in texels.
    // The Win32 writer is byte-granular; `page_aligned_io` is an opt-in caller
    // promise (a 4 KiB request-offset/size check), not a file alignment.
    caps.download_file_offset_alignment = 1u;
    caps.download_file_size_alignment = 1u;
    // D3D12 copies address buffers by byte (this backend never needs a
    // device-side offset granularity; the 256/512-byte rules are per placed
    // footprint and are validated per request).  Reporting 4 would claim an
    // alignment this backend neither requires nor enforces.
    caps.download_device_offset_alignment = 1u;
    // DX has no staged upload ring: a forced upload HostStaged request must fail
    // closed instead of being served by the native reader.
    caps.supports_upload_host_staged_io = false;
    return caps;
}

DxDStorageState::FileCreationInfo DxDStorageState::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    if (option.access == DStorageFileAccess::ReadOnly) {
        // The legacy read-only route is unchanged: DirectStorage drives the NVMe
        // queue itself and the factory is initialised exactly as before.
        if (option.bypass_os_cache && _config_set && _is_hdd) {
            LUISA_WARNING(
                "open_file('{}'): bypass_os_cache was requested, but this process is "
                "configured with supports_hdd=true (BypassIO disabled, OS file "
                "buffering forced). The read uses the buffered DirectStorage path.",
                path);
        }
                  if (option.growth_quantum_bytes != 0u) {
                      LUISA_VERBOSE(
                          "open_file('{}'): growth_quantum_bytes is ignored for a "
                          "read-only file (nothing can grow it).",
                          path);
                  }
                  return open_file_handle(path);
    }
    // ---- writable/non-destructive open: no DirectStorage, no factory ---------
    // A WriteOnly/ReadWrite handle is a Win32 handle with positional access.  It
    // deliberately does not call `_init_factory()`, so opening a download target
    // works without dstorage.dll.  A ReadWrite handle opens the DirectStorage
    // read handle lazily on its first upload read (`DStorageFileImpl::
    // ensure_dstorage_file`), i.e. only when the upload side is actually used.
    if (option.access != DStorageFileAccess::WriteOnly &&
        option.access != DStorageFileAccess::ReadWrite) {
        LUISA_WARNING("open_file('{}'): unknown access {}.", path,
                      static_cast<uint32_t>(option.access));
        return FileCreationInfo::make_invalid();
    }
    if (option.bypass_os_cache) {
        LUISA_WARNING(
            "open_file('{}'): bypass_os_cache is not supported by the Win32 "
            "download route; the buffered positional write path is used.",
            path);
    }
    auto wide = dstorage_utf8_to_wide(path);
    if (wide.empty()) {
        LUISA_WARNING("open_file('{}'): the path is not valid UTF-8.", path);
        return FileCreationInfo::make_invalid();
    }
DWORD desired = option.access == DStorageFileAccess::ReadWrite
                          ? GENERIC_READ | GENERIC_WRITE
                          : GENERIC_WRITE;
      // A writable/download handle is a real *overlapped* handle: every write is
      // a positional `WriteFile` whose completion is drained through the shared
      // IOCP, so an append never touches the shared OS file pointer and a slow
      // write never blocks the publication coordinator.
      DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
      if (option.sequential_access) { flags |= FILE_FLAG_SEQUENTIAL_SCAN; }
      auto os_handle = ::CreateFileW(wide.c_str(), desired,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, flags, nullptr);
      if (os_handle == INVALID_HANDLE_VALUE) {
          LUISA_WARNING("open_file('{}') failed to open a writable handle "
                        "(GetLastError = {}).",
                        path, static_cast<uint32_t>(::GetLastError()));
          return FileCreationInfo::make_invalid();
      }
      LARGE_INTEGER file_size{};
      if (!::GetFileSizeEx(os_handle, &file_size) || file_size.QuadPart < 0) {
          ::CloseHandle(os_handle);
          return FileCreationInfo::make_invalid();
      }
      auto size = static_cast<size_t>(file_size.QuadPart);
      DxDStorageState::FileCreationInfo f{};
      auto *impl = new DStorageFileImpl{
          os_handle, size, size, option.access, std::move(wide),
          option.growth_quantum_bytes, false};
      impl->owner = this;
      impl->overlapped_handle = true;
      impl->configure_io_hooks(next_file_ordinal());
      f.handle = reinterpret_cast<uint64_t>(impl);
      f.size_bytes = size;
      f.access = option.access;
      f.native_handle = os_handle;
      return f;
  }

DxDStorageState::FileCreationInfo DxDStorageState::create_file_handle(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    // Creation is also a Win32-only route: it never initialises DirectStorage.
    if (option.bypass_os_cache) {
        LUISA_WARNING(
            "create_file('{}'): bypass_os_cache is not supported by the Win32 "
            "download route; the buffered positional write path is used.",
            path);
    }
    auto wide = dstorage_utf8_to_wide(path);
    if (wide.empty()) {
        LUISA_WARNING("create_file('{}'): the path is not valid UTF-8.", path);
        return FileCreationInfo::make_invalid();
    }
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
    if (option.sequential_access) { flags |= FILE_FLAG_SEQUENTIAL_SCAN; }
    auto os_handle = ::CreateFileW(wide.c_str(), GENERIC_READ | GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, CREATE_ALWAYS, flags, nullptr);
    if (os_handle == INVALID_HANDLE_VALUE) {
        LUISA_WARNING("create_file('{}') failed (GetLastError = {}).",
                      path, static_cast<uint32_t>(::GetLastError()));
        return FileCreationInfo::make_invalid();
    }
    // Set the logical size even for an empty file (truncation).
    LARGE_INTEGER position{};
    position.QuadPart = static_cast<LONGLONG>(initial_size_bytes);
    if (!::SetFilePointerEx(os_handle, position, nullptr, FILE_BEGIN) ||
        !::SetEndOfFile(os_handle)) {
        LUISA_WARNING("create_file('{}') failed to set the logical size {} "
                      "(GetLastError = {}).",
                      path, initial_size_bytes, static_cast<uint32_t>(::GetLastError()));
        ::CloseHandle(os_handle);
        return FileCreationInfo::make_invalid();
    }
    // Optional physical preallocation.  `SetFileValidData` is privileged and is
    // never required: allocation information (or a zero fill fallback) is enough.
    if (option.preallocate && initial_size_bytes != 0u) {
        FILE_ALLOCATION_INFO info{};
        info.AllocationSize.QuadPart = static_cast<LONGLONG>(initial_size_bytes);
        (void)::SetFileInformationByHandle(os_handle, FileAllocationInfo,
                                           &info, sizeof(info));
    }
    DxDStorageState::FileCreationInfo f{};
    auto *impl = new DStorageFileImpl{
        os_handle, initial_size_bytes, initial_size_bytes,
        DStorageFileAccess::WriteOnly, std::move(wide),
        option.growth_quantum_bytes, true};
    impl->owner = this;
    impl->overlapped_handle = true;
    impl->configure_io_hooks(next_file_ordinal());
    f.handle = reinterpret_cast<uint64_t>(impl);
    f.size_bytes = initial_size_bytes;
    // A created output is a write-only destination: nothing may read it back
    // through the upload route, so the grant is not widened to ReadWrite.
    f.access = DStorageFileAccess::WriteOnly;
    f.native_handle = os_handle;
    return f;
}

DxDStorageState::HostMemoryInfo DxDStorageState::allocate_host_memory_handle(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    if (size_bytes == 0u) [[unlikely]] {
        LUISA_WARNING("Cannot allocate an empty host memory range.");
        return HostMemoryInfo::make_invalid();
    }
    auto usage = option.usage;
    if (usage == DStorageHostMemoryUsage::Download) {
        // Backend-owned download memory is a real READBACK-heap resource: the
        // GPU copies straight into it and the CPU reads the mapped range only
        // after that copy's fence retired.  It is never a write-combined range
        // (the CPU reads it), so `write_combined` is rejected instead of being
        // silently ignored.
        if (option.write_combined) [[unlikely]] {
            LUISA_WARNING("A Download host allocation cannot be write-combined: the "
                          "CPU reads the downloaded bytes. The request is rejected.");
            return HostMemoryInfo::make_invalid();
        }
        auto desc = CD3DX12_RESOURCE_DESC::Buffer(size_bytes);
        auto prop = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
        ComPtr<ID3D12Resource> resource;
        if (FAILED(_mdevice->native_device.device->CreateCommittedResource(
                &prop, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                IID_PPV_ARGS(resource.GetAddressOf())))) {
            LUISA_WARNING("Cannot allocate a {} byte readback resource for a "
                          "Download host range.", size_bytes);
            return HostMemoryInfo::make_invalid();
        }
        void *ptr = nullptr;
        if (FAILED(resource->Map(0u, nullptr, &ptr)) || ptr == nullptr) {
            LUISA_WARNING("Cannot map the Download host readback resource.");
            return HostMemoryInfo::make_invalid();
        }
        auto handle = reinterpret_cast<uint64_t>(ptr);
        {
            std::lock_guard lck{_pinned_mtx};
            _pinned_ranges[handle] = PinnedRange{size_bytes, usage, ptr};
            OwnedHostAlloc alloc{};
            alloc.ptr = ptr;
            alloc.size = size_bytes;
            alloc.usage = usage;
            alloc.kind = OwnedHostAlloc::Kind::Readback;
            alloc.readback = std::move(resource);
            _owned_host_allocs[handle] = std::move(alloc);
        }
        HostMemoryInfo info{};
        info.handle = handle;
        info.native_handle = ptr;
        info.host_ptr = ptr;
        info.size_bytes = size_bytes;
        return info;
    }
    // Upload (and bidirectional) ranges stay plain 4 KiB-aligned host memory: the
    // upload path reads them and a bidirectional range is also CPU-writable, so
    // one readback resource could not legally serve both roles.
    auto *ptr = static_cast<std::byte *>(::_aligned_malloc(size_bytes, 4096u));
    if (ptr == nullptr) [[unlikely]] {
        LUISA_WARNING("Cannot allocate {} byte(s) of aligned host memory.",
                      size_bytes);
        return HostMemoryInfo::make_invalid();
    }
    auto handle = reinterpret_cast<uint64_t>(ptr);
    {
        std::lock_guard lck{_pinned_mtx};
        _pinned_ranges[handle] = PinnedRange{size_bytes, usage, ptr};
        OwnedHostAlloc alloc{};
        alloc.ptr = ptr;
        alloc.size = size_bytes;
        alloc.usage = usage;
        alloc.kind = OwnedHostAlloc::Kind::AlignedMalloc;
        _owned_host_allocs[handle] = std::move(alloc);
    }
    HostMemoryInfo info{};
    info.handle = handle;
    info.native_handle = ptr;
    info.host_ptr = ptr;
    info.size_bytes = size_bytes;
    return info;
}

void DxDStorageState::free_host_memory_handle(uint64_t handle) noexcept {
    // The range stops being a destination/source immediately (a later dispatch
    // must not use it), but the bytes may only be freed once every in-flight
    // copy or host stage that references them has retired - that is what the
    // reference count tracks.
    {
        std::lock_guard lck{_pinned_mtx};
        _pinned_ranges.erase(handle);
    }
    release_host_alloc(handle);
}

bool DxDStorageState::retain_host_alloc(uint64_t handle) noexcept {
    std::lock_guard lck{_pinned_mtx};
    auto iter = _owned_host_allocs.find(handle);
    if (iter == _owned_host_allocs.end()) { return false; }
    iter->second.ref_count++;
    return true;
}

void DxDStorageState::release_host_alloc(uint64_t handle) noexcept {
    OwnedHostAlloc released{};
    bool free_block = false;
    {
        std::lock_guard lck{_pinned_mtx};
        auto iter = _owned_host_allocs.find(handle);
        if (iter == _owned_host_allocs.end()) { return; }
        if (--iter->second.ref_count == 0u) {
            released = std::move(iter->second);
            _owned_host_allocs.erase(iter);
            free_block = true;
        }
    }
    if (free_block) {
        if (released.kind == OwnedHostAlloc::Kind::Readback) {
            if (released.readback) {
                released.readback->Unmap(0u, nullptr);
                released.readback.Reset();
            }
        } else if (released.ptr != nullptr) {
            ::_aligned_free(released.ptr);
        }
    }
}

DxDStorageState::FileCreationInfo DxDStorageState::open_file_handle(luisa::string_view path) noexcept {
    if (!_init_factory()) {
        return FileCreationInfo::make_invalid();
    }
    ComPtr<IDStorageFile> file;
    // `OpenFile` takes a UTF-16 name, and the frontend hands us UTF-8 bytes, so
    // the name has to be converted -- reinterpreting the bytes one-by-one
    // (`wstr[i] = path[i]`) corrupts every non-ASCII name (e.g. 测试_αβ.bin).
    // The wide name is at most a few hundred characters, so the inline (stack)
    // blob serves it without touching the heap at all; only a pathological path
    // falls back to an owning blob.
    constexpr auto inline_wide_capacity = 512u * sizeof(wchar_t);
    luisa::FixedBlob<inline_wide_capacity, alignof(wchar_t)> wstr_inline;
    luisa::DefaultBlob<alignof(wchar_t)> wstr_heap;
    auto *wstr = [&]() noexcept -> wchar_t * {
        // `MultiByteToWideChar` reports 0 both for an empty input (nothing to
        // convert) and for bytes that are not valid UTF-8 (`MB_ERR_INVALID_CHARS`);
        // both are handled as "cannot open" below instead of being passed to the
        // API as a null/empty name.
        if (path.empty() ||
            path.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return nullptr;
        }
        auto length = static_cast<int>(path.size());
        auto needed = ::MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), length, nullptr, 0);
        if (needed <= 0) { return nullptr; }
        auto wide_bytes = (static_cast<size_t>(needed) + 1u) * sizeof(wchar_t);
        wchar_t *buffer = nullptr;
        if (wide_bytes <= inline_wide_capacity) {
            wstr_inline.resize(wide_bytes);
            buffer = wstr_inline.as_span<wchar_t>().data();
        } else {
            wstr_heap.resize(wide_bytes);
            buffer = wstr_heap.as_span<wchar_t>().data();
        }
        if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                 path.data(), length, buffer, needed) != needed) {
            return nullptr;
        }
        buffer[needed] = L'\0';
        return buffer;
    }();
    FileCreationInfo f{};
    if (wstr == nullptr) [[unlikely]] {
        f.invalidate();
        return f;
    }
    HRESULT hr = _factory->OpenFile(wstr, IID_PPV_ARGS(file.GetAddressOf()));
    if (FAILED(hr)) {
        f.invalidate();
        return f;
    }
    size_t length;
    BY_HANDLE_FILE_INFORMATION info{};
    ThrowIfFailed(file->GetFileInformation(&info));
    if constexpr (sizeof(size_t) > sizeof(DWORD)) {
        length = info.nFileSizeHigh;
        length <<= (sizeof(DWORD) * 8);
        length |= info.nFileSizeLow;
    } else {
        length = info.nFileSizeLow;
    }
    if (length == 0) {
        f.invalidate();
        return f;
    }
    f.native_handle = file.Get();
    // Keep the UTF-16 name: the only path that ever re-reads the file on the
    // CPU is the non-256B-aligned `Tight`/`Custom` texture repack, so copying
    // a few dozen characters is cheaper than reopening the file later.
    luisa::wstring wide_path{wstr};
    auto *impl = new DStorageFileImpl{std::move(file), length, std::move(wide_path)};
    impl->owner = this;
    f.handle = reinterpret_cast<uint64_t>(impl);
    f.size_bytes = length;
    return f;
}
DeviceInterface *DxDStorageState::device() const noexcept {
    return _mdevice;
}
void DxDStorageState::close_file_handle(uint64_t handle) noexcept {
    // Give back the *frontend* reference only.  Every submission that reads the
    // file holds one of its own until its native queue fence retires, so closing
    // a file never stalls the queue and never races an in-flight DMA (call
    // `synchronize()` first if the file is to be deleted from disk: Windows keeps
    // the OS handle open until the last reference is released).
    auto *file = reinterpret_cast<DStorageFileImpl *>(handle);
    if (file != nullptr) { file->release(); }
}
size_t DxDStorageState::pinned_memory_size(uint64_t handle) noexcept {
    std::lock_guard lck{_pinned_mtx};
    auto iter = _pinned_ranges.find(handle);
    return iter == _pinned_ranges.end() ? 0u : iter->second.size;
}
DxDStorageState::PinnedMemoryInfo DxDStorageState::pin_host_memory(
    void *ptr, size_t size_bytes) noexcept {
    // The legacy entry point is upload-only, exactly as before.
    return pin_host_memory(ptr, size_bytes, DStorageHostMemoryUsage::Upload);
}
DxDStorageState::PinnedMemoryInfo DxDStorageState::pin_host_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    // There is no device-side pinning in DX: the raw host pointer *is* the handle
    // (see the handle contract in luisa/runtime/rhi/device_interface.h).  The range is
    // recorded with its usage so memory-sourced requests can be validated and a
    // const-originated pin stays upload-only (a download destination requires
    // Download/Bidirectional usage).
    if (ptr == nullptr || size_bytes == 0u) [[unlikely]] {
        LUISA_WARNING("Cannot pin a null or empty host range "
                      "(pointer = {}, size = {} byte(s)).",
                      ptr, size_bytes);
        return PinnedMemoryInfo::make_invalid();
    }
    auto handle = reinterpret_cast<uint64_t>(ptr);
    {
        std::lock_guard lck{_pinned_mtx};
        auto iter = _pinned_ranges.try_emplace(
            handle, PinnedRange{size_bytes, usage, ptr});
        if (!iter.second) {
            // Overlapping/re-pinned range: keep the widest window so a range check
            // never rejects valid requests.  A widest window must not downgrade a
            // writable usage to a read-only one.
            iter.first->second.size = std::max(iter.first->second.size, size_bytes);
            if (dstorage_host_memory_is_cpu_readable(usage)) {
                iter.first->second.usage = usage;
            }
        }
    }
    PinnedMemoryInfo info;
    info.handle = handle;
    info.native_handle = ptr;
    info.size_bytes = size_bytes;
    return info;
}
void DxDStorageState::unpin_host_memory(uint64_t handle) noexcept {
    {
        std::lock_guard lck{_pinned_mtx};
        _pinned_ranges.erase(handle);
    }
}
bool DxDStorageState::resolve_download_host_range(
    uint64_t handle, size_t offset_bytes, size_t size_bytes,
    DxDownloadHostRange &out) noexcept {
    out = DxDownloadHostRange{};
    {
        std::unique_lock lck{_pinned_mtx};
        auto range = _pinned_ranges.find(handle);
        if (range == _pinned_ranges.end()) { return false; }
        auto const &pinned = range->second;
        if (!dstorage_host_memory_is_cpu_readable(pinned.usage) ||
            pinned.usage == DStorageHostMemoryUsage::Upload) {
            return false;
        }
        size_t end = 0u;
        if (!dstorage_checked_add(offset_bytes, size_bytes, end) ||
            end > pinned.size) {
            return false;
        }
        out.ptr = static_cast<std::byte *>(pinned.ptr) + offset_bytes;
        out.size_bytes = size_bytes;
        out.usage = pinned.usage;
        out.handle = handle;
        auto owned = _owned_host_allocs.find(handle);
        if (owned != _owned_host_allocs.end()) {
            // Retain *here*, still holding `_pinned_mtx`: the range was just
            // resolved, so a concurrent `free_host_memory_handle()` either erased
            // the range before this lookup (and resolution fails above) or is
            // blocked until the reference below is recorded.  There is no
            // resolve -> unlock -> retain window in which the block could be
            // freed and its handle value reused by an unrelated allocation.
            auto readback_size = owned->second.size;
            auto kind = owned->second.kind;
            if (kind == OwnedHostAlloc::Kind::Readback &&
                end > readback_size) {
                // The GPU writes at `offset_bytes + chunk_offset`, so the whole
                // routed range has to stay inside the readback resource.
                out = DxDownloadHostRange{};
                return false;
            }
            owned->second.ref_count++;
            out.owned = true;
            out.retained = true;
            if (kind == OwnedHostAlloc::Kind::Readback) {
                // Zero-copy route: the GPU copies straight into the readback
                // resource.  The mapped pointer stays CPU-read-only.
                out.zero_copy = true;
                out.readback = owned->second.readback.Get();
                out.readback_size_bytes = readback_size;
            }
        }
    }
    return true;
}
DStorageConfig DxDStorageState::config_snapshot() const noexcept {
    DStorageConfig config{};
    config.staging_buffer_size = _staging_buffer_size;
    config.supports_hdd = _is_hdd;
    config.io_threads = _io_threads;
    config.disable_gpu_decompression = _disable_gpu_decompression;
    return config;
}
DStorageStreamInfo DxDStorageState::query_stream_info_handle(
    uint64_t stream_handle) const noexcept {
    auto *queue = reinterpret_cast<DStorageCommandQueue *>(stream_handle);
    if (queue != nullptr && queue->is_download()) {
        return queue->download_engine()->info();
    }
    return DStorageStreamInfo{};
}
DStorageFileInfo DxDStorageState::query_file_info_handle(
    uint64_t file_handle) const noexcept {
    auto *file = reinterpret_cast<DStorageFileImpl *>(file_handle);
    DStorageFileInfo info{};
    if (file == nullptr) { return info; }
    info.access = file->access;
    size_t committed = 0u;
    size_t reserved = 0u;
    bool failed = false;
    if (file->writable()) {
        file->growth_snapshot(committed, reserved, failed);
    } else {
        committed = file->size_bytes;
        reserved = file->size_bytes;
    }
    info.committed_logical_size = committed;
    info.reserved_size = reserved;
    info.growth_failed = failed;
    // Uploads use the backend-selected DirectStorage route, reported as `Auto`.
    // This does not change the public capability contract:
    // `supports_native_file_upload` remains false, and DX has no host-staged upload
    // path.
    info.selected_upload_mode = DStorageUploadFileIOMode::Auto;
    // DirectStorage has no GPU-to-file write API: every writable handle's
    // download route is the readback + positional host writer.  Read-only handles
    // cannot be destinations and keep the neutral Auto value.
    info.selected_download_mode = file->writable()
                                      ? DStorageFileIOMode::HostStaged
                                      : DStorageFileIOMode::Auto;
    info.hardware_direct_upload = false;
    info.hardware_direct_download = false;
    info.physical_preallocation_completed =
        file->physical_preallocation_done.load(std::memory_order_acquire);
    info.route_limited_by_mapping_coherence = false;
    info.upload_file_offset_alignment = 1u;
    info.download_file_offset_alignment = 1u;
    info.download_file_size_alignment = 1u;
    return info;
}
void DxDStorageState::set_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    auto *queue = reinterpret_cast<DStorageCommandQueue *>(stream_handle);
    if (queue != nullptr) { queue->set_error_callback(std::move(callback)); }
}

DStorageErrorRecord DxDStorageState::poll_stream_last_error(uint64_t stream_handle) noexcept {
    auto *queue = reinterpret_cast<DStorageCommandQueue *>(stream_handle);
    return queue == nullptr ? DStorageErrorRecord{} : queue->poll_last_error();
}

void DxDStorageState::cancel_stream_requests(uint64_t stream_handle,
                                            uint64_t mask, uint64_t value) noexcept {
    auto *queue = reinterpret_cast<DStorageCommandQueue *>(stream_handle);
    if (queue != nullptr) { queue->cancel_requests(mask, value); }
}

DStorageQueueStatus DxDStorageState::query_stream_queue_status(uint64_t stream_handle) const noexcept {
    auto *queue = reinterpret_cast<DStorageCommandQueue *>(stream_handle);
    return queue == nullptr ? DStorageQueueStatus{} : queue->query_status();
}

void DxDStorageState::compress(
    const void *data, size_t size_bytes,
    Compression algorithm, CompressionQuality quality,
    luisa::vector<std::byte> &result) noexcept {
    if (algorithm == Compression::None) {
        luisa::vector_resize(result, size_bytes);
        if (size_bytes != 0u) {
            std::memcpy(result.data(), data, size_bytes);
        }
        return;
    }
    if (algorithm != Compression::GDeflate) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "Unsupported DirectStorage compression format {}: the DX backend "
            "only provides GDeflate (use DStorageCompression::None for a plain copy).",
            to_string(algorithm));
    }
    _ensure_modules();
    if (!_dstorage_module) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "DirectStorage runtime is unavailable; cannot GDeflate-compress. "
            "Use DStorageCompression::None or compress offline.");
    }
    constexpr DSTORAGE_COMPRESSION qua[] = {
        DSTORAGE_COMPRESSION_FASTEST,
        DSTORAGE_COMPRESSION_DEFAULT,
        DSTORAGE_COMPRESSION_BEST_RATIO};

    result.clear();
    size_t out_size{};
    // Take a codec out of the pool (`IDStorageCompressionCodec` is documented as
    // non-thread-safe, see `_codec_pool`), use it with no lock held, then hand it
    // back.  An empty pool means this call creates a codec, which is expensive
    // (it allocates the GDeflate working set), so the pool is kept per extension
    // instance and normally grows to at most the number of concurrent callers.
    ComPtr<IDStorageCompressionCodec> codec;
    {
        std::lock_guard lck{_mtx};
        if (!_codec_pool.empty()) {
            codec = std::move(_codec_pool.back());
            _codec_pool.pop_back();
        }
    }
    if (!codec) {
        codec = create_codec(0u);
        if (!codec) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "dstorage.dll does not provide a GDeflate compression codec; "
                "cannot GDeflate-compress. Use DStorageCompression::None or "
                "compress offline.");
        }
    }
    luisa::enlarge_by(result, codec->CompressBufferBound(size_bytes));
    ThrowIfFailed(codec->CompressBuffer(
        data,
        size_bytes,
        qua[luisa::to_underlying(quality)],
        result.data(),
        result.size(),
        &out_size));
    luisa::vector_resize(result, out_size);
    // Return the codec to the free list, even if it saw an error above (the
    // handle itself stays valid; a failed `CompressBuffer` is reported through
    // the HRESULT, which already terminated the call).
    {
        std::lock_guard lck{_mtx};
        _codec_pool.emplace_back(std::move(codec));
    }
}
ComPtr<IDStorageCompressionCodec> DxDStorageState::create_codec(uint32_t threads) noexcept {
    _ensure_modules();
    if (!_dstorage_module) { return nullptr; }
    using DStorageCreateCompressionCodecFn =
        std::remove_pointer_t<decltype(&DStorageCreateCompressionCodec)>;
    auto create_codec_fn = _dstorage_module.function<DStorageCreateCompressionCodecFn>(
        "DStorageCreateCompressionCodec");
    if (create_codec_fn == nullptr) { return nullptr; }
    auto workers = threads == 0u ? std::thread::hardware_concurrency() : threads;
    if (workers == 0u) { workers = 1u; }
    ComPtr<IDStorageCompressionCodec> codec;
    if (FAILED(create_codec_fn(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, workers,
                               IID_PPV_ARGS(codec.GetAddressOf()))) ||
        !codec) {
        return nullptr;
    }
    return codec;
}

size_t DxDStorageCompressor::compress_bound(size_t input_size_bytes) const noexcept {
    if (!_codec) { return 0u; }
    return _codec->CompressBufferBound(input_size_bytes);
}

size_t DxDStorageCompressor::compress(const void *src, size_t src_bytes,
                                      void *dst, size_t dst_capacity) noexcept {
    if (!_codec || dst == nullptr || (src == nullptr && src_bytes != 0u)) { return 0u; }
    if (src_bytes == 0u) { return 0u; }
    size_t written = 0u;
    // Writes straight into the caller's buffer: no temporary vector, no lock.
    if (FAILED(_codec->CompressBuffer(src, src_bytes, _quality,
                                      dst, dst_capacity, &written))) {
        return 0u;
    }
    // `CompressBuffer` reports success with a *short* stream when the destination
    // cannot hold the result, so never claim more than the caller's buffer.
    return written <= dst_capacity ? written : 0u;
}

luisa::unique_ptr<DStorageCompressor> DxDStorageState::create_compressor(
    Compression algorithm, CompressionQuality quality, uint32_t threads) noexcept {
    switch (algorithm) {
        case Compression::None:
            return luisa::make_unique<DxCopyCompressor>();
        case Compression::GDeflate: {
            auto codec = create_codec(threads);
            if (!codec) [[unlikely]] {
                LUISA_WARNING_WITH_LOCATION(
                    "Failed to create a GDeflate compression codec; "
                    "create_compressor() returns null.");
                return nullptr;
            }
            return luisa::make_unique<DxDStorageCompressor>(std::move(codec), quality);
        }
        default:
            return nullptr;
    }
}

void DxDStorageState::_set_config(bool hdd) noexcept {
    std::lock_guard lck{_mtx};
    if (!_config_set) {
        // First use decides the process-global configuration.  DirectStorage
        // requires it to be set before the factory exists, so an app that
        // called `open_file()` first cannot influence it any more.
        _config_set = true;
        _is_hdd = hdd;
        if (_factory) [[unlikely]] {
            LUISA_WARNING(
                "DirectStorage configuration can no longer be changed: the "
                "factory already exists (open_file() was called before "
                "create_stream()). Ignoring supports_hdd={}.",
                hdd);
        } else if (_dstorage_module) {
            using DStorageSetConfiguration1Fn =
                std::remove_pointer_t<decltype(&DStorageSetConfiguration1)>;
            auto set_configuration = _dstorage_module.function<DStorageSetConfiguration1Fn>(
                "DStorageSetConfiguration1");
            if (set_configuration != nullptr) {
                if (hdd) {
                    DSTORAGE_CONFIGURATION1 cfg{
                        .DisableBypassIO = true,
                        .DisableTelemetry = TRUE,
                        .ForceFileBuffering = true};
                    set_configuration(&cfg);
                } else {
                    DSTORAGE_CONFIGURATION1 cfg{
                        .DisableTelemetry = TRUE};
                    set_configuration(&cfg);
                }
            } else {
                LUISA_WARNING("dstorage.dll does not export DStorageSetConfiguration1; "
                              "ignoring supports_hdd={}.",
                              hdd);
            }
        }
        _init_factory_nolock();
        return;
    }
    if (hdd != _is_hdd) [[unlikely]] {
        // Fixes the "first stream silently pins the process to non-HDD" trap:
        // the mismatch is reported instead of being fatal or silent.
        LUISA_WARNING(
            "DirectStorage configuration is process-global and was already "
            "latched with supports_hdd={}; ignoring supports_hdd={}.",
            _is_hdd, hdd);
    }
    _init_factory_nolock();
}
BufferCreationInfo DxPinnedMemoryExt::_pin_host_memory(
    const Type *elem_type, size_t elem_count,
    void *host_ptr, const PinnedMemoryOption &option) noexcept {
    LUISA_ERROR("DX backend can not pin host memory.");
    return BufferCreationInfo::make_invalid();
}

DeviceInterface *DxPinnedMemoryExt::device() const noexcept {
    return _device;
}

BufferCreationInfo DxPinnedMemoryExt::_allocate_pinned_memory(
    const Type *elem_type, size_t elem_count,
    const PinnedMemoryOption &option) noexcept {
    BufferCreationInfo info{};
    if (elem_type == Type::of<void>()) {
        info.total_size_bytes = elem_count;
        info.element_stride = 1u;
    } else {
        LUISA_ASSERT(!elem_type->is_custom(), "Custom type not allowed.");
        info.element_stride = elem_type->size();
        info.total_size_bytes = info.element_stride * elem_count;
    }
    if (option.write_combined) {
        auto res = new UploadBuffer(
            &_device->native_device,
            info.total_size_bytes,
            _device->native_device.default_allocator.get());
        info.handle = resource_to_handle(res);
        info.native_handle = res->MappedPtr();
    } else {
        auto res = new ReadbackBuffer(
            &_device->native_device,
            info.total_size_bytes,
            _device->native_device.default_allocator.get());
        info.handle = resource_to_handle(res);
        info.native_handle = res->MappedPtr();
    }
    return info;
}

DxDStorageState *LCDevice::dstorage_state() noexcept {
    if (!_dstorage) {
        _dstorage = luisa::make_unique<DxDStorageState>(
            context().runtime_directory(), this);
    }
    return _dstorage.get();
}

DStorageCapabilities LCDevice::query_dstorage_capabilities() const noexcept {
    return const_cast<LCDevice *>(this)->dstorage_state()->query_capabilities();
}

bool LCDevice::configure_dstorage(const DStorageConfig &config) noexcept {
    return dstorage_state()->configure(config);
}

ResourceCreationInfo LCDevice::create_dstorage_stream(const DStorageStreamOption &option) noexcept {
    return dstorage_state()->create_stream_handle(option);
}

void LCDevice::destroy_dstorage_stream(uint64_t stream_handle) noexcept {
    if (stream_handle == 0u) { return; }
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    LUISA_ASSERT(queue->tag() == CmdQueueTag::DStorage,
                 "destroy_dstorage_stream(0x{:x}): not a DirectStorage queue.",
                 stream_handle);
    delete static_cast<DStorageCommandQueue *>(queue);
}

void LCDevice::synchronize_dstorage_stream(uint64_t stream_handle) noexcept {
    static_cast<DStorageCommandQueue *>(reinterpret_cast<CmdQueueBase *>(stream_handle))
        ->Complete();
}

void LCDevice::dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept {
    auto queue = static_cast<DStorageCommandQueue *>(
        reinterpret_cast<CmdQueueBase *>(stream_handle));
    auto commands = list.steal_commands();
    auto callbacks = list.steal_callbacks();
    queue->Execute(commands, std::move(callbacks));
}

void LCDevice::set_dstorage_stream_log_callback(
    uint64_t stream_handle, const StreamLogCallback &callback) noexcept {
    reinterpret_cast<CmdQueueBase *>(stream_handle)->log_callback = callback;
}

DStorageFileCreationInfo LCDevice::open_dstorage_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    return dstorage_state()->open_file_handle(path, option);
}

DStorageFileCreationInfo LCDevice::create_dstorage_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    return dstorage_state()->create_file_handle(path, initial_size_bytes, option);
}

void LCDevice::close_dstorage_file(uint64_t file_handle) noexcept {
    dstorage_state()->close_file_handle(file_handle);
}

DStorageFileInfo LCDevice::query_dstorage_file_info(uint64_t file_handle) const noexcept {
    return const_cast<LCDevice *>(this)->dstorage_state()->query_file_info_handle(file_handle);
}

DStoragePinnedMemoryInfo LCDevice::pin_dstorage_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    return dstorage_state()->pin_host_memory(ptr, size_bytes, usage);
}

void LCDevice::unpin_dstorage_memory(uint64_t handle) noexcept {
    dstorage_state()->unpin_host_memory(handle);
}

DStorageHostMemoryInfo LCDevice::allocate_dstorage_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    return dstorage_state()->allocate_host_memory_handle(size_bytes, option);
}

void LCDevice::free_dstorage_host_memory(uint64_t handle) noexcept {
    dstorage_state()->free_host_memory_handle(handle);
}

void LCDevice::set_dstorage_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    static_cast<DStorageCommandQueue *>(reinterpret_cast<CmdQueueBase *>(stream_handle))
        ->set_error_callback(std::move(callback));
}

DStorageErrorRecord LCDevice::poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept {
    return static_cast<DStorageCommandQueue *>(reinterpret_cast<CmdQueueBase *>(stream_handle))
        ->poll_last_error();
}

void LCDevice::cancel_dstorage_stream_requests(
    uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept {
    static_cast<DStorageCommandQueue *>(reinterpret_cast<CmdQueueBase *>(stream_handle))
        ->cancel_requests(mask, value);
}

DStorageQueueStatus LCDevice::query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept {
    return static_cast<DStorageCommandQueue *>(reinterpret_cast<CmdQueueBase *>(stream_handle))
        ->query_status();
}

DStorageStreamInfo LCDevice::query_dstorage_stream_info(uint64_t stream_handle) const noexcept {
    return const_cast<LCDevice *>(this)->dstorage_state()->query_stream_info_handle(stream_handle);
}

void LCDevice::dstorage_compress(const void *data, size_t size_bytes,
                                 DStorageCompression algorithm,
                                 DStorageCompressionQuality quality,
                                 luisa::vector<std::byte> &result) noexcept {
    dstorage_state()->compress(data, size_bytes, algorithm, quality, result);
}

luisa::unique_ptr<DStorageCompressor> LCDevice::create_dstorage_compressor(
    DStorageCompression algorithm, DStorageCompressionQuality quality,
    uint32_t threads) noexcept {
    return dstorage_state()->create_compressor(algorithm, quality, threads);
}

ResourceCreationInfo LCDevice::register_dstorage_buffer(
    uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
    (void)buffer_handle;
    (void)size_bytes;
    (void)type;
    LUISA_NOT_IMPLEMENTED("DirectX register_dstorage_buffer");
    return ResourceCreationInfo::make_invalid();
}

void LCDevice::unregister_dstorage_buffer(uint64_t registration_handle) noexcept {
    (void)registration_handle;
    LUISA_NOT_IMPLEMENTED("DirectX unregister_dstorage_buffer");
}

}// namespace lc::dx
#ifdef LUISA_BACKEND_ENABLE_OIDN
#include <DXApi/dx_oidn_denoiser_ext.h>
namespace lc::dx {
auto DXOidnDenoiser::get_buffer(const DenoiserExt::Image &img, bool read) noexcept -> oidn::BufferRef {
    // TODO: fix this
    // TODO: don't create shared buffer if given buffer is already shared
    auto interop_buffer = _interop->create_interop_buffer(nullptr, img.size_bytes);
    auto buffer = static_cast<DefaultBuffer *>(reinterpret_cast<Buffer *>(interop_buffer.handle));
    uint64_t cuda_device_ptr, cuda_handle;
    _interop->cuda_buffer(interop_buffer.handle, &cuda_device_ptr, &cuda_handle);
    auto oidn_buffer = _oidn_device.newBuffer(
        reinterpret_cast<void *>(cuda_device_ptr),
        buffer->GetByteSize());
    LUISA_ASSERT(oidn_buffer, "OIDN buffer creation failed.");
    _interop_images.push_back(InteropImage{.img = img, .shared_buffer = interop_buffer, .read = read});
    return oidn_buffer;
}
void DXOidnDenoiser::reset() noexcept {
    OidnDenoiser::reset();
    for (auto &&img : _interop_images) {
        _device->destroy_buffer(img.shared_buffer.handle);
    }
    _interop_images.clear();
}

void DXOidnDenoiser::prepare() noexcept {
    auto cmd_list = CommandList{};
    for (auto &&img : _interop_images) {
        if (img.read) {
            cmd_list.append(
                luisa::make_unique<BufferCopyCommand>(
                    img.img.buffer_handle,
                    img.shared_buffer.handle,
                    img.img.offset,
                    0ull,
                    img.img.size_bytes
                )
            );
        }
    }

    _device->dispatch(_stream, std::move(cmd_list.commit()).command_list());
}
void DXOidnDenoiser::post_sync() noexcept {
    auto cmd_list = CommandList{};
    for (auto &&img : _interop_images) {
        if (!img.read) {
            cmd_list.append(
                luisa::make_unique<BufferCopyCommand>(
                    img.shared_buffer.handle,
                    img.img.buffer_handle,
                    0ull,
                    img.img.offset,
                    img.img.size_bytes
                )
            );
        }
    }

    _device->dispatch(_stream, std::move(cmd_list.commit()).command_list());
}
void DXOidnDenoiser::execute(bool async) noexcept {
    if (async) {
        LUISA_WARNING_WITH_LOCATION("Async execution not implemented due to lacking cuda/dx event interop");
    }
    prepare();
    _device->synchronize_stream(_stream);
    exec_filters();
    _oidn_device.sync();
    post_sync();
    _device->synchronize_stream(_stream);
}
DXOidnDenoiser::DXOidnDenoiser(LCDevice *_device, oidn::DeviceRef &&oidn_device, uint64_t stream)
    : OidnDenoiser(static_cast<DeviceInterface *>(_device), std::move(oidn_device), stream) {
    _interop = static_cast<DxCudaInterop *>(_device->extension(DxCudaInterop::name));
    if (_interop == nullptr) {
        LUISA_ERROR_WITH_LOCATION("DxCudaInterop not found. Cannot use OIDN denoiser.");
    }
}
DXOidnDenoiserExt::DXOidnDenoiserExt(LCDevice *device) noexcept
    : _device{device} {}
luisa::shared_ptr<DenoiserExt::Denoiser> DXOidnDenoiserExt::create(uint64_t stream) noexcept {
    auto d3d12_device = _device->native_device.device.Get();
    auto cuda_device = get_cuda_device_for_d3d12_device(d3d12_device);
    return luisa::make_shared<DXOidnDenoiser>(_device, oidn::newCUDADevice(cuda_device, nullptr), stream);
}
luisa::shared_ptr<DenoiserExt::Denoiser> DXOidnDenoiserExt::create(Stream &stream) noexcept {
    return create(stream.handle());
}

}// namespace lc::dx
#endif
