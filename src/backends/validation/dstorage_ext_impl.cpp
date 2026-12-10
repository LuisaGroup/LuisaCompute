#include "dstorage_ext_impl.h"
#include "rw_resource.h"
#include "device.h"
#include "stream.h"
#include <luisa/runtime/rhi/command.h>
#include <luisa/backends/ext/registry.h>

namespace lc::validation {

DStorageExtImpl::FileCreationInfo DStorageExtImpl::open_file_handle(luisa::string_view path) noexcept {
    auto file = _impl->open_file_handle(path);
    if (file.valid()) {
        // The backend retains the file for every in-flight request (see
        // `RWResource::_deferred_retire`), so destroying the `DStorageFile`
        // right after a dispatch is legal and non-blocking.  The legacy open is
        // read-only by contract, whatever a backend leaves in `file.access`.
        auto *res = new RWResource(file.handle, RWResource::Tag::DSTORAGE_FILE, false);
        res->set_deferred_retire(true);
        res->set_dstorage_access(DStorageFileAccess::ReadOnly);
    }
    return file;
}

DStorageExtImpl::FileCreationInfo DStorageExtImpl::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    auto file = _impl->open_file_handle(path, option);
    if (file.valid()) {
        auto *res = new RWResource(file.handle, RWResource::Tag::DSTORAGE_FILE, false);
        res->set_deferred_retire(true);
        // The *granted* access is authoritative, never the requested one: a
        // backend that cannot honour a writable open returns an invalid handle
        // in the first place, and one that grants something narrower than the
        // request is rejected by `DStorageExt::open_file()`.  Recording the grant
        // keeps validation from depending on a backend's interpretation of an
        // opaque handle without ever widening it.
        res->set_dstorage_access(file.access);
    }
    return file;
}

DStorageExtImpl::FileCreationInfo DStorageExtImpl::create_file_handle(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    auto file = _impl->create_file_handle(path, initial_size_bytes, option);
    if (file.valid()) {
        auto *res = new RWResource(file.handle, RWResource::Tag::DSTORAGE_FILE, false);
        res->set_deferred_retire(true);
        // Same rule as `DStorageExt::create_file()`: the granted access wins and
        // is never widened.  A created handle must be writable, so recording a
        // non-writable grant makes every later write validation fail closed
        // instead of pretending the file can grow.
        res->set_dstorage_access(file.access);
    }
    return file;
}

void DStorageExtImpl::close_file_handle(uint64_t handle) noexcept {
    _impl->close_file_handle(handle);
    RWResource::dispose(handle);
}

Device *DStorageExtImpl::device() const noexcept { return _self; }

ResourceCreationInfo DStorageExtImpl::create_stream_handle(const DStorageStreamOption &option) noexcept {
    // Repeat the generic direction guard of `DStorageExt::create_stream()`:
    // this wrapper calls the backend's `create_stream_handle()` directly, so
    // without the check here a `DStorageStreamType::Download` request would slip
    // past the public guard and be built as an upload stream whenever the
    // validation layer is enabled.
    if (!_impl->supports_stream_type(option.type)) {
        LUISA_ERROR_WITH_LOCATION(
            "A DirectStorage stream of type {} cannot be created: the wrapped "
            "backend reports DStorageCapabilities::supports_download = {}.",
            dstorage_stream_type_name(option.type),
            _impl->query_capabilities().supports_download);
    }
    // Repeat the generic option/capability guard as well: `native`, strict
    // hardware-direct and contradictory mode requests must fail closed here too,
    // because this path calls the backend directly.
    if (auto error = dstorage_stream_option_error(option, _impl->query_capabilities());
        !error.empty()) {
        LUISA_ERROR_WITH_LOCATION(
            "Cannot create a DirectStorage {} stream: {}.",
            dstorage_stream_type_name(option.type), error);
    }
    auto p = _impl->create_stream_handle(option);
    if (!p.valid()) return p;
    auto *stream = new Stream(_self, p.handle, StreamTag::CUSTOM);
    // A stream carries data in exactly one direction, so it registers exactly
    // that direction's commands: an upload stream accepts the read commands and a
    // download stream the write commands.  Anything else is rejected before it
    // reaches a backend that would have to guess what an opaque command means
    // (the backend still re-checks the UUID, because validation is optional).
    stream->set_dstorage_type(option.type);
    StreamOption opt;
    opt.func = static_cast<StreamFunc>(
        luisa::to_underlying(StreamFunc::Custom) |
        luisa::to_underlying(StreamFunc::Signal) |
        luisa::to_underlying(StreamFunc::Wait) |
        luisa::to_underlying(StreamFunc::Sync));
    if (option.type == DStorageStreamType::Download) {
        opt.supported_custom.emplace(to_underlying(CustomCommandUUID::DSTORAGE_WRITE));
        opt.supported_custom.emplace(to_underlying(CustomCommandUUID::DSTORAGE_WRITE_BATCH));
    } else {
        opt.supported_custom.emplace(to_underlying(CustomCommandUUID::DSTORAGE_READ));
        opt.supported_custom.emplace(to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH));
    }
    Device::add_custom_stream(p.handle, std::move(opt));
    return p;
}

DStorageExtImpl::DStorageExtImpl(DStorageExt *ext, Device *self) : _impl{ext}, _self{self} {}

DStorageExt::PinnedMemoryInfo DStorageExtImpl::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
    // Legacy entry point: the caller did not say what the range is for, and the
    // only role this signature ever had is "upload source", so record exactly
    // that.  `pin_memory()` itself always goes through the usage-aware overload
    // below.
    return pin_host_memory(ptr, size_bytes, DStorageHostMemoryUsage::Upload);
}

DStorageExt::PinnedMemoryInfo DStorageExtImpl::pin_host_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    // Forward the usage too: a backend may pin differently per role, and its
    // default (no override) forwards to the legacy `pin_host_memory` above, so
    // no backend has to implement a new pure virtual.
    auto p = _impl->pin_host_memory(ptr, size_bytes, usage);
    if (p.valid()) {
        auto *res = new RWResource(p.handle, RWResource::Tag::DSTORAGE_PINNED_MEMORY, false);
        // The usage mirrors `DStorageExt::pin_memory()`: a mutable pin is
        // Bidirectional/ReadWrite (it may be a download destination) and a
        // const-originated pin is Upload/ReadOnly (upload-only).  Recording it
        // here is what keeps the const/mutable distinction alive through
        // validation.
        res->set_dstorage_usage(usage);
        res->set_dstorage_access(dstorage_host_memory_access(usage));
        // The recorded size is what a write destination's range is checked
        // against; a backend handle cannot be asked without widening the
        // validation/backend boundary.
        res->set_dstorage_host_size(size_bytes);
        res->set_dstorage_host_ptr(ptr);
    }
    return p;
}

void DStorageExtImpl::unpin_host_memory(uint64_t handle) noexcept {
    _impl->unpin_host_memory(handle);
    RWResource::dispose(handle);
}

DStorageExt::HostMemoryInfo DStorageExtImpl::allocate_host_memory_handle(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    auto info = _impl->allocate_host_memory_handle(size_bytes, option);
    if (info.valid()) {
        // Same deferred-retirement contract as `open_file()`: the backend owns
        // the backing allocation, so the frontend handle may be dropped before
        // `synchronize()`.
        auto *res = new RWResource(info.handle, RWResource::Tag::DSTORAGE_PINNED_MEMORY, false);
        res->set_deferred_retire(true);
        res->set_dstorage_usage(option.usage);
        res->set_dstorage_access(dstorage_host_memory_access(option.usage));
        res->set_dstorage_host_size(size_bytes);
        res->set_dstorage_host_ptr(info.host_ptr);
    }
    return info;
}

void DStorageExtImpl::free_host_memory_handle(uint64_t handle) noexcept {
    _impl->free_host_memory_handle(handle);
    RWResource::dispose(handle);
}
void DStorageExtImpl::set_stream_error_callback(uint64_t stream_handle,
                                                DStorageErrorCallback callback) noexcept {
    _impl->set_stream_error_callback(stream_handle, std::move(callback));
}

DStorageErrorRecord DStorageExtImpl::poll_stream_last_error(uint64_t stream_handle) noexcept {
    return _impl->poll_stream_last_error(stream_handle);
}

void DStorageExtImpl::cancel_stream_requests(uint64_t stream_handle,
                                            uint64_t mask, uint64_t value) noexcept {
    _impl->cancel_stream_requests(stream_handle, mask, value);
}

DStorageQueueStatus DStorageExtImpl::query_stream_queue_status(uint64_t stream_handle) const noexcept {
    return _impl->query_stream_queue_status(stream_handle);
}

DStorageStreamInfo DStorageExtImpl::query_stream_info_handle(uint64_t stream_handle) const noexcept {
    return _impl->query_stream_info_handle(stream_handle);
}

DStorageFileInfo DStorageExtImpl::query_file_info_handle(uint64_t file_handle) const noexcept {
    return _impl->query_file_info_handle(file_handle);
}

ResourceCreationInfo DStorageExtImpl::register_buffer_handle(
    uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
    return _impl->register_buffer_handle(buffer_handle, size_bytes, type);
}

void DStorageExtImpl::unregister_buffer_handle(uint64_t registration_handle) noexcept {
    _impl->unregister_buffer_handle(registration_handle);
}

void DStorageExtImpl::compress(const void *data, size_t size_bytes,
                               DStorageExt::Compression algorithm,
                               DStorageExt::CompressionQuality quality,
                               vector<std::byte> &result) noexcept {
    _impl->compress(data, size_bytes, algorithm, quality, result);
}

}// namespace lc::validation
