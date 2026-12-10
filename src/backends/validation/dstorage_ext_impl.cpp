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
        // right after a dispatch is legal and non-blocking.
        auto *res = new RWResource(file.handle, RWResource::Tag::DSTORAGE_FILE, false);
        res->set_deferred_retire(true);
    }
    return file;
}

DStorageExtImpl::FileCreationInfo DStorageExtImpl::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    auto file = _impl->open_file_handle(path, option);
    if (file.valid()) {
        auto *res = new RWResource(file.handle, RWResource::Tag::DSTORAGE_FILE, false);
        res->set_deferred_retire(true);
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
    auto p = _impl->create_stream_handle(option);
    if (!p.valid()) return p;
    new Stream(_self, p.handle, StreamTag::CUSTOM);
    StreamOption opt;
    opt.func = static_cast<StreamFunc>(
        luisa::to_underlying(StreamFunc::Custom) |
        luisa::to_underlying(StreamFunc::Signal) |
        luisa::to_underlying(StreamFunc::Wait) |
        luisa::to_underlying(StreamFunc::Sync));
    opt.supported_custom.emplace(to_underlying(CustomCommandUUID::DSTORAGE_READ));
    opt.supported_custom.emplace(to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH));
    Device::add_custom_stream(p.handle, std::move(opt));
    return p;
}

DStorageExtImpl::DStorageExtImpl(DStorageExt *ext, Device *self) : _impl{ext}, _self{self} {}

DStorageExt::PinnedMemoryInfo DStorageExtImpl::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
    auto p = _impl->pin_host_memory(ptr, size_bytes);
    if (p.valid()) {
        new RWResource(p.handle, RWResource::Tag::DSTORAGE_PINNED_MEMORY, false);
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

void DStorageExtImpl::compress(const void *data, size_t size_bytes,
                               DStorageExt::Compression algorithm,
                               DStorageExt::CompressionQuality quality,
                               vector<std::byte> &result) noexcept {
    _impl->compress(data, size_bytes, algorithm, quality, result);
}

}// namespace lc::validation
