#pragma once

#include "resource.h"
#include <luisa/core/logging.h>
#include <luisa/ast/usage.h>
#include <luisa/runtime/rhi/dstorage.h>
#include "range.h"

namespace lc::validation {

class Stream;

using namespace luisa::compute;

struct RWInfo {
    Usage usage{Usage::NONE};
    uint64_t last_frame{0};
    /// Usage kinds in the latest frame.  A frame containing both an ordinary
    /// command and a backend-retained DStorage command remains strict: the
    /// deferred use must not hide a different pending ordinary use.
    bool strict_use{false};
    bool deferred_use{false};
};

class RWResource : public Resource {
    friend struct ResMap;
    vstd::unordered_map<uint64_t, RWInfo> _info;
    bool _non_simultaneous;
    uint64_t _handle;
    /// Set for the handles whose backend retires them defer*, i.e. that may
    /// legally be destroyed while the stream that last used them is still
    /// running (`DStorageFile` from `open_file()` and `DStorageHostMemory` from
    /// `allocate_host_memory()`: both retain themselves for every in-flight
    /// request, so the destructor is only the *frontend* reference going away).
    /// Every other resource - a `pin_memory()` range whose backing memory the
    /// caller owns, a destination buffer or texture - keeps the strict
    /// "destroyed while a stream is still using it" check.
    bool _deferred_retire{false};
    /// Direct-storage role recorded at creation time, so the validation layer
    /// never has to ask a backend what an opaque DStorage handle means.  It is
    /// the *caller's* contract (requested access / intended usage); the backend
    /// rejects a request it cannot honour, it never widens these.
    DStorageFileAccess _dstorage_access{DStorageFileAccess::ReadOnly};
    DStorageHostMemoryUsage _dstorage_usage{DStorageHostMemoryUsage::Upload};
    /// Size in bytes of a direct-storage host range (`pin_memory()` /
    /// `allocate_host_memory()`), so a write destination can be range-checked
    /// without asking the backend.  0 means "not recorded" and never widens a
    /// check.
    size_t _dstorage_host_size_bytes{0u};
    /// CPU base address of a pinned/allocated host range, when known.  This lets
    /// unordered validation detect overlap between registered and raw host views
    /// of the same allocation instead of treating handle and pointer as unrelated.
    void *_dstorage_host_ptr{nullptr};

protected:
    virtual ~RWResource();
    static RWResource *_get(uint64_t handle);

public:
    auto handle() const noexcept { return _handle; }
    /// Mark this resource as safely deferrable (see `_deferred_retire`).
    void set_deferred_retire(bool v) noexcept { _deferred_retire = v; }
    [[nodiscard]] auto deferred_retire() const noexcept { return _deferred_retire; }
    /// Record a use whose backend retains the native resource after the
    /// frontend wrapper is released (DX DStorage sparse-download proofs).
    void set_deferred(Stream *stream, Usage usage, Range range) noexcept;
    /// Access a `DStorageFile` handle was opened/created with.
    void set_dstorage_access(DStorageFileAccess access) noexcept { _dstorage_access = access; }
    [[nodiscard]] auto dstorage_access() const noexcept { return _dstorage_access; }
    [[nodiscard]] bool dstorage_readable() const noexcept {
        return dstorage_file_access_readable(_dstorage_access);
    }
    [[nodiscard]] bool dstorage_writable() const noexcept {
        return dstorage_file_access_writable(_dstorage_access);
    }
    /// Intended role of a `DStorageHostMemory` / pinned DStorage handle.
    void set_dstorage_usage(DStorageHostMemoryUsage usage) noexcept { _dstorage_usage = usage; }
    [[nodiscard]] auto dstorage_usage() const noexcept { return _dstorage_usage; }
    /// Byte size of the host range behind this handle (0 = not recorded).
    void set_dstorage_host_size(size_t size_bytes) noexcept { _dstorage_host_size_bytes = size_bytes; }
    [[nodiscard]] auto dstorage_host_size() const noexcept { return _dstorage_host_size_bytes; }
    void set_dstorage_host_ptr(void *ptr) noexcept { _dstorage_host_ptr = ptr; }
    [[nodiscard]] auto dstorage_host_ptr() const noexcept { return _dstorage_host_ptr; }
    static void set_usage(Stream *stream, RWResource *res, Usage usage, Range range,
                          bool deferred = false) noexcept;
    virtual void set(Stream *stream, Usage usage, Range range) {
        set_usage(stream, this, usage, range);
    }
    auto non_simultaneous() const noexcept { return _non_simultaneous; }
    auto const &info() const noexcept { return _info; }
    RWResource(RWResource &&) = delete;
    RWResource(RWResource const &) = delete;
    RWResource(uint64_t handle, Tag tag, bool non_simultaneous);
    static void dispose(uint64_t handle);
    /// Forget a retired stream in every resource usage history.  Handles are
    /// backend-owned and may be reused; keeping the old entry would either
    /// diagnose a dead stream or attribute its old frames to a new stream that
    /// happens to receive the same handle.
    static void retire_stream(uint64_t stream_handle) noexcept;
    /// Erase every recorded reference to `stream` from the synchronization state
    /// of the surviving resources (waiter lists and event signaller maps).  A
    /// stream may be destroyed while another stream still remembers it from an
    /// earlier `wait_event`; dereferencing that stale pointer later would be a
    /// use-after-free.
    static void forget_stream(Stream *stream) noexcept;
    template<typename T>
        requires(std::is_same_v<T, RWResource> || std::is_base_of_v<RWResource, T>)
    static T *get(uint64_t handle) {
        auto ptr = static_cast<T *>(_get(handle));
        if (ptr == nullptr) [[unlikely]] {
            LUISA_ERROR("Type {} instance not found.", T::validation_res_name);
        }
        return ptr;
    }
    template<typename T>
        requires(std::is_same_v<T, RWResource> || std::is_base_of_v<RWResource, T>)
    static T *get(uint64_t handle, luisa::string_view type_name) {
        auto ptr = static_cast<T *>(_get(handle));
        if (ptr == nullptr) [[unlikely]] {
            LUISA_ERROR("Type {} instance not found.", type_name);
        }
        return ptr;
    }
    template<typename T>
        requires(std::is_same_v<T, RWResource> || std::is_base_of_v<RWResource, T>)
    static T *try_get(uint64_t handle) {
        return static_cast<T *>(_get(handle));
    }
    static constexpr luisa::string_view validation_res_name{"Resource"};
};

}// namespace lc::validation
