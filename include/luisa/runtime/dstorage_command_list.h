// Direct-storage command list.
//
// A `DStorageCommandList` is an independent record/commit container: it never
// holds a generic `Command`, is never submitted through `DeviceInterface::
// dispatch()`, and cannot be recorded into an ordinary `Stream`.  Its closed
// command variant contains exactly the four direct-storage request values.

#pragma once

#include <type_traits>

#include <luisa/core/concepts.h>
#include <luisa/core/dll_export.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/variant.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/dstorage_command.h>

namespace luisa::compute {

class DeviceInterface;
class DStorageStream;

/// Closed command variant of a direct-storage list.
using DStorageCommand = luisa::variant<
    DStorageReadCommand,
    DStorageReadBatchCommand,
    DStorageWriteCommand,
    DStorageWriteBatchCommand>;

namespace detail {

template<typename T>
inline constexpr bool is_dstorage_command_v =
    std::is_same_v<std::remove_cvref_t<T>, DStorageReadCommand> ||
    std::is_same_v<std::remove_cvref_t<T>, DStorageReadBatchCommand> ||
    std::is_same_v<std::remove_cvref_t<T>, DStorageWriteCommand> ||
    std::is_same_v<std::remove_cvref_t<T>, DStorageWriteBatchCommand>;

}// namespace detail

/// Upload streams accept read requests only; download streams accept writes.
[[nodiscard]] LUISA_RUNTIME_API bool
dstorage_command_is_read(const DStorageCommand &command) noexcept;

/// Kind of the request value held by `command`.
[[nodiscard]] LUISA_RUNTIME_API DStorageCommandKind
dstorage_command_kind(const DStorageCommand &command) noexcept;

struct DStorageCommandListCommit;

/// Move-only list of direct-storage requests and completion callbacks.
class LUISA_RUNTIME_API DStorageCommandList : concepts::Noncopyable {

    friend struct DStorageCommandListCommit;
    friend class DStorageStream;

public:
    using CommandContainer = luisa::vector<DStorageCommand>;
    using CallbackContainer = luisa::vector<luisa::move_only_function<void()>>;

private:
    CommandContainer _commands;
    CallbackContainer _callbacks;
    bool _committed{false};

private:
    void _check_not_committed() const noexcept;

public:
    DStorageCommandList() noexcept = default;
    ~DStorageCommandList() noexcept;
    DStorageCommandList(DStorageCommandList &&another) noexcept = default;
    DStorageCommandList &operator=(DStorageCommandList &&) noexcept = default;
    DStorageCommandList &operator=(const DStorageCommandList &) = delete;

    void reserve(size_t command_size, size_t callback_size = 0u) noexcept;

    /// Append one request value, consuming the owning pointer the factories of
    /// `luisa/runtime/dstorage.h` return.  A null command is a no-op.
    template<typename T>
        requires detail::is_dstorage_command_v<T>
    DStorageCommandList &operator<<(luisa::unique_ptr<T> &&cmd) noexcept {
        _check_not_committed();
        if (cmd != nullptr) { _commands.emplace_back(std::move(*cmd)); }
        return *this;
    }

    /// Append an already-built variant value.
    DStorageCommandList &operator<<(DStorageCommand &&cmd) noexcept;

    /// Register a host callback that runs after the native completion of the
    /// list.  A callback always closes the preceding submission: recording a
    /// request after it starts a fresh batch.
    DStorageCommandList &add_callback(luisa::move_only_function<void()> &&callback) noexcept;
    /// Register a host callback that runs *before* every callback recorded so far
    /// (and before any recorded later).
    ///
    /// This is the slot for runtime-internal completion bookkeeping - the layer /
    /// statistics callback that has to observe the native completion before a user
    /// callback can retire or destroy the stream - without giving the runtime a
    /// second submission path: it stays one list, one submission, and the user
    /// callback order is preserved behind it.  The callback still runs only after
    /// the whole list completed, so prepending never reorders requests.
    ///
    /// Unlike the recording members this one is accepted on an already committed
    /// list: the commit token carries the list to the device, and that is exactly
    /// where the runtime prepends its bookkeeping.  Recording a *request* into a
    /// committed list stays an error.
    DStorageCommandList &prepend_callback(luisa::move_only_function<void()> &&callback) noexcept;

    /// Move every command and callback of `cmdlist` into this list.  The
    /// variants own non-trivial state, so they are moved one by one.
    DStorageCommandList &add_range(DStorageCommandList &&cmdlist) noexcept;
    DStorageCommandList &operator<<(DStorageCommandList &&cmdlist) noexcept {
        return add_range(std::move(cmdlist));
    }

    void clear() noexcept;

    [[nodiscard]] auto commands() const noexcept { return luisa::span{_commands}; }
    [[nodiscard]] auto callbacks() const noexcept { return luisa::span{_callbacks}; }
    [[nodiscard]] auto size() const noexcept { return _commands.size(); }
    [[nodiscard]] auto callback_count() const noexcept { return _callbacks.size(); }
    [[nodiscard]] bool empty() const noexcept { return _commands.empty() && _callbacks.empty(); }
    [[nodiscard]] bool committed() const noexcept { return _committed; }

    /// Ownership transfer for a backend encoder.  The list stays alive through
    /// synchronous command encoding; native engines retain the referenced
    /// files/allocations/control blocks, never a pointer into this list.
    [[nodiscard]] CommandContainer steal_commands() noexcept;
    [[nodiscard]] CallbackContainer steal_callbacks() noexcept;

    [[nodiscard]] DStorageCommandListCommit commit() noexcept;
};

/// Owning commit token: submitting it to a `DStorageStream` is the only way a
/// recorded list reaches a device.  It is deliberately *not* registered as a
/// generic stream event type, so it cannot be submitted to a normal `Stream`.
struct LUISA_RUNTIME_API DStorageCommandListCommit {
    DStorageCommandList cmd_list;
    void operator()(DeviceInterface *device, uint64_t stream_handle) noexcept;
};

}// namespace luisa::compute
