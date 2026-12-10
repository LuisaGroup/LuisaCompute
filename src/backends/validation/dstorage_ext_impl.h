#pragma once

#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/vstl/common.h>

#include "device.h"

namespace lc::validation {

using namespace luisa::compute;

class DStorageExtImpl final : public DStorageExt, public vstd::IOperatorNewBase {
    DStorageExt *_impl;
    Device *_self;

protected:
    friend class Device;
    ~DStorageExtImpl() noexcept = default;

public:
    Device *device() const noexcept override;
    [[nodiscard]] bool configure(const DStorageConfig &config) noexcept override {
        return _impl->configure(config);
    }
    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept override {
        return _impl->query_capabilities();
    }
    FileCreationInfo open_file_handle(luisa::string_view path) noexcept override;
    FileCreationInfo open_file_handle(luisa::string_view path,
                                      const DStorageFileOpenOption &option) noexcept override;
    FileCreationInfo create_file_handle(luisa::string_view path,
                                        size_t initial_size_bytes,
                                        const DStorageFileCreateOption &option) noexcept override;
    void close_file_handle(uint64_t handle) noexcept override;
    PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept override;
    /// Usage-aware pin forwarding: a mutable `pin_memory()` is Bidirectional and
    /// a const one is Upload, and validation records that role.  The wrapped
    /// backend's default forwards to its legacy `pin_host_memory`, so no backend
    /// needs a new pure virtual.
    PinnedMemoryInfo pin_host_memory(
        void *ptr, size_t size_bytes,
        DStorageHostMemoryUsage usage) noexcept override;
    void unpin_host_memory(uint64_t handle) noexcept override;
    HostMemoryInfo allocate_host_memory_handle(size_t size_bytes,
                                               const DStorageHostMemoryOption &option) noexcept override;
    void free_host_memory_handle(uint64_t handle) noexcept override;
    ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept override;
    // Phase 3: asynchronous error reporting & flow control.  Pure forwarding -
    // the validation layer has no per-stream state of its own here, and the
    // handles it hands out are exactly the backend's (see
    // `create_stream_handle`), so the wrapped extension resolves them directly.
    void set_stream_error_callback(uint64_t stream_handle,
                                   DStorageErrorCallback callback) noexcept override;
    [[nodiscard]] DStorageErrorRecord poll_stream_last_error(
        uint64_t stream_handle) noexcept override;
    void cancel_stream_requests(uint64_t stream_handle,
                                uint64_t mask, uint64_t value) noexcept override;
    [[nodiscard]] DStorageQueueStatus query_stream_queue_status(
        uint64_t stream_handle) const noexcept override;
    // ---- download phase: route reporting & native registration ------------
    // Pure forwarding; the frontend overlays the file control block's logical
    // values on `query_file_info()`, so nothing has to be cached here.
    [[nodiscard]] DStorageStreamInfo query_stream_info_handle(
        uint64_t stream_handle) const noexcept override;
    [[nodiscard]] DStorageFileInfo query_file_info_handle(
        uint64_t file_handle) const noexcept override;
    [[nodiscard]] ResourceCreationInfo register_buffer_handle(
        uint64_t buffer_handle, size_t size_bytes,
        DStorageStreamType type) noexcept override;
    void unregister_buffer_handle(uint64_t registration_handle) noexcept override;
    DStorageExtImpl(DStorageExt *ext, Device *self);
    /// Forward the backend's capability probe so callers behind the validation
    /// layer see the real answer (the base class only knows about `None`).
    [[nodiscard]] bool supports_compression(Compression algorithm) const noexcept override {
        return _impl->supports_compression(algorithm);
    }
    void compress(const void *data, size_t size_bytes,
                  Compression algorithm,
                  CompressionQuality quality,
                  luisa::vector<std::byte> &result) noexcept override;
    /// Forward to the wrapped backend so a caller behind the validation layer gets
    /// the same stateful compressor (and the same `nullptr` for an unsupported
    /// algorithm) as on the real extension.
    [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_compressor(
        Compression algorithm,
        CompressionQuality quality = CompressionQuality::Default,
        uint32_t threads = 0u) noexcept override {
        return _impl->create_compressor(algorithm, quality, threads);
    }
};

}// namespace lc::validation

