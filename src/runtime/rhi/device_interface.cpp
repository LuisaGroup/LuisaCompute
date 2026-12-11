#include <luisa/runtime/rhi/device_interface.h>
#include <luisa/runtime/context.h>
#include <luisa/core/logging.h>

namespace luisa::compute {

DeviceInterface::DeviceInterface(Context &&ctx) noexcept
    : _ctx_impl{std::move(ctx).impl()} {}

DeviceInterface::~DeviceInterface() noexcept = default;

ShaderCreationInfo DeviceInterface::create_tile_kernel(
    const ShaderOption &, const tile::Function &,
    const tile::CompileOptions &, tile::KernelMetadata &) noexcept {
    return ShaderCreationInfo::make_invalid();
}

Context DeviceInterface::context() const noexcept {
    return Context{_ctx_impl};
}

void DeviceInterface::set_stream_log_callback(uint64_t stream_handle,
                                              const StreamLogCallback &callback) noexcept {
    LUISA_WARNING_WITH_LOCATION("DeviceInterface::set_stream_log_callback() is not "
                                "implemented. Calls to this method are ignored.");
}

ResourceCreationInfo DeviceInterface::create_curve(const AccelOption &option) noexcept {
    LUISA_NOT_IMPLEMENTED();
    return {};
}

void DeviceInterface::destroy_curve(uint64_t handle) noexcept {
    LUISA_NOT_IMPLEMENTED();
}

ResourceCreationInfo DeviceInterface::create_motion_instance(const AccelMotionOption &option) noexcept {
    LUISA_NOT_IMPLEMENTED();
    return {};
}

void DeviceInterface::destroy_motion_instance(uint64_t handle) noexcept {
    LUISA_NOT_IMPLEMENTED();
}

ResourceCreationInfo DeviceInterface::create_mega_geometry(const AccelOption &option) noexcept {
    LUISA_NOT_IMPLEMENTED();
    return {};
}

void DeviceInterface::destroy_mega_geometry(uint64_t handle) noexcept {
    // Backends that do not distinguish cluster meshes created them through
    // create_mesh, so the ordinary destructor is the correct fallback.
    this->destroy_mesh(handle);
}

uint64_t DeviceInterface::mega_geometry_device_address(uint64_t handle) noexcept {
    return 0u;
}

uint64_t DeviceInterface::buffer_device_address(uint64_t buffer_handle) noexcept {
    return 0u;
}

ResourceCreationInfo DeviceInterface::create_opacity_micromap(
    const OpacityMicromapOption &option) noexcept {
    LUISA_ERROR_WITH_LOCATION(
        "Opacity micromaps are not supported by the '{}' backend, so this device "
        "cannot build one (requested {} triangles at subdivision level {}{}).",
        backend_name(), option.triangle_count, option.subdivision_level,
        option.format == 1u ? ", four-state" : ", two-state");
    return ResourceCreationInfo::make_invalid();
}

void DeviceInterface::destroy_opacity_micromap(uint64_t handle) noexcept {
    // Unreachable for a backend that never created one, but a handle this base
    // class did not create must not be silently ignored either.
    LUISA_ERROR_WITH_LOCATION(
        "destroy_opacity_micromap(0x{:x}) was called on the '{}' backend, which "
        "cannot create opacity micromaps.",
        handle, backend_name());
}

uint32_t DeviceInterface::opacity_micromap_max_subdivision_level(bool four_state) noexcept {
    return 0u;
}
// ---------------------------------------------------------------------------
// Direct storage
//
// Direct storage is a runtime feature with an out-of-line base contract: a
// backend without an engine inherits a neutral capability report (no direction,
// no codec) and fail-closed operational entry points, so nothing here is
// reachable through correct frontend capability checks and a direct backend call
// fails loudly instead of pretending success.
// ---------------------------------------------------------------------------

DStorageCapabilities DeviceInterface::query_dstorage_capabilities() const noexcept {
    // Conservative and nonfatal: capability probes must stay safe on fallback,
    // SIMD, HIP, remote and every other backend without a DStorage engine.
    return DStorageCapabilities{};
}

bool DeviceInterface::configure_dstorage(const DStorageConfig &config) noexcept {
    // A backend without direct storage must never report that a configuration was
    // applied.
    (void)config;
    return false;
}

ResourceCreationInfo DeviceInterface::create_dstorage_stream(const DStorageStreamOption &option) noexcept {
    (void)option;
    LUISA_NOT_IMPLEMENTED("create_dstorage_stream");
    return ResourceCreationInfo::make_invalid();
}

void DeviceInterface::destroy_dstorage_stream(uint64_t stream_handle) noexcept {
    (void)stream_handle;
    LUISA_NOT_IMPLEMENTED("destroy_dstorage_stream");
}

void DeviceInterface::synchronize_dstorage_stream(uint64_t stream_handle) noexcept {
    (void)stream_handle;
    LUISA_NOT_IMPLEMENTED("synchronize_dstorage_stream");
}

void DeviceInterface::dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept {
    (void)stream_handle;
    (void)list;
    LUISA_NOT_IMPLEMENTED("dispatch_dstorage");
}

void DeviceInterface::set_dstorage_stream_log_callback(
    uint64_t stream_handle, const StreamLogCallback &callback) noexcept {
    (void)stream_handle;
    (void)callback;
    LUISA_NOT_IMPLEMENTED("set_dstorage_stream_log_callback");
}

DStorageFileCreationInfo DeviceInterface::open_dstorage_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    (void)path;
    (void)option;
    LUISA_NOT_IMPLEMENTED("open_dstorage_file");
    return DStorageFileCreationInfo::make_invalid();
}

DStorageFileCreationInfo DeviceInterface::create_dstorage_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    (void)path;
    (void)initial_size_bytes;
    (void)option;
    LUISA_NOT_IMPLEMENTED("create_dstorage_file");
    return DStorageFileCreationInfo::make_invalid();
}

void DeviceInterface::close_dstorage_file(uint64_t file_handle) noexcept {
    (void)file_handle;
    LUISA_NOT_IMPLEMENTED("close_dstorage_file");
}

DStorageFileInfo DeviceInterface::query_dstorage_file_info(uint64_t file_handle) const noexcept {
    // Conservative empty report; a zero cannot be mistaken for a native route.
    (void)file_handle;
    return {};
}

DStoragePinnedMemoryInfo DeviceInterface::pin_dstorage_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    (void)ptr;
    (void)size_bytes;
    (void)usage;
    LUISA_NOT_IMPLEMENTED("pin_dstorage_memory");
    return DStoragePinnedMemoryInfo::make_invalid();
}

void DeviceInterface::unpin_dstorage_memory(uint64_t handle) noexcept {
    (void)handle;
    LUISA_NOT_IMPLEMENTED("unpin_dstorage_memory");
}

DStorageHostMemoryInfo DeviceInterface::allocate_dstorage_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    (void)size_bytes;
    (void)option;
    LUISA_NOT_IMPLEMENTED("allocate_dstorage_host_memory");
    return DStorageHostMemoryInfo::make_invalid();
}

void DeviceInterface::free_dstorage_host_memory(uint64_t handle) noexcept {
    (void)handle;
    LUISA_NOT_IMPLEMENTED("free_dstorage_host_memory");
}

void DeviceInterface::set_dstorage_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    (void)stream_handle;
    (void)callback;
    LUISA_NOT_IMPLEMENTED("set_dstorage_stream_error_callback");
}

DStorageErrorRecord DeviceInterface::poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept {
    (void)stream_handle;
    return {};
}

void DeviceInterface::cancel_dstorage_stream_requests(
    uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept {
    (void)stream_handle;
    (void)mask;
    (void)value;
    LUISA_NOT_IMPLEMENTED("cancel_dstorage_stream_requests");
}

DStorageQueueStatus DeviceInterface::query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept {
    (void)stream_handle;
    return {};
}

DStorageStreamInfo DeviceInterface::query_dstorage_stream_info(uint64_t stream_handle) const noexcept {
    (void)stream_handle;
    return {};
}

void DeviceInterface::dstorage_compress(const void *data, size_t size_bytes,
                                        DStorageCompression algorithm,
                                        DStorageCompressionQuality quality,
                                        luisa::vector<std::byte> &result) noexcept {
    (void)data;
    (void)size_bytes;
    (void)algorithm;
    (void)quality;
    result.clear();
    LUISA_NOT_IMPLEMENTED("dstorage_compress");
}

luisa::unique_ptr<DStorageCompressor> DeviceInterface::create_dstorage_compressor(
    DStorageCompression algorithm, DStorageCompressionQuality quality,
    uint32_t threads) noexcept {
    auto index = to_underlying(algorithm);
    if (index >= 32u ||
        (query_dstorage_capabilities().supported_compressions & (1u << index)) == 0u) {
        // Fail closed for an algorithm this backend does not advertise.
        return nullptr;
    }
    (void)threads;
    return luisa::make_unique<DefaultDStorageCompressor>(this, algorithm, quality);
}

ResourceCreationInfo DeviceInterface::register_dstorage_buffer(
    uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
    (void)buffer_handle;
    (void)size_bytes;
    (void)type;
    LUISA_NOT_IMPLEMENTED("register_dstorage_buffer");
    return ResourceCreationInfo::make_invalid();
}

void DeviceInterface::unregister_dstorage_buffer(uint64_t registration_handle) noexcept {
    (void)registration_handle;
    LUISA_NOT_IMPLEMENTED("unregister_dstorage_buffer");
}

}// namespace luisa::compute
