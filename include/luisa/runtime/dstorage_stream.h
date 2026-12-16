// Direct-storage stream.
//
// An independent runtime resource with the same architectural status as a normal
// `Stream` - shared handle, recording delegate, synchronization and event
// operators - but a different command surface: it only ever accepts the closed
// `DStorageCommand` variant of a `DStorageCommandList`, and it is never
// convertible to `Stream`.
//
// Event operations go through the existing `DeviceInterface::signal_event()` /
// `wait_event()` entry points with this stream's handle, i.e. exactly like a
// normal stream.  Those entry points accept both kinds of stream handle; no
// DStorage-specific event virtual exists.

#pragma once

#include <type_traits>
#include <utility>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/memory.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/device_interface.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/stream_event.h>

namespace luisa::compute {

class Device;

class LUISA_RUNTIME_API DStorageStream final : public Resource {

public:
    /// Reuse the ordinary stream's commit/synchronize tokens: they are trivial
    /// tags, and sharing them keeps `<< synchronize()` spelling identical without
    /// making a `DStorageStream` convertible to a `Stream`.
    using Commit = Stream::Commit;
    using Synchronize = Stream::Synchronize;

    class LUISA_RUNTIME_API Delegate {

    private:
        DStorageStream *_stream;
        DStorageCommandList _command_list;

    private:
        void _commit() noexcept;

    private:
        friend class DStorageStream;
        explicit Delegate(DStorageStream *s) noexcept;
        Delegate(Delegate &&) noexcept;

    public:
        ~Delegate() noexcept;
        Delegate(const Delegate &) noexcept = delete;
        Delegate &operator=(Delegate &&) noexcept = delete;
        Delegate &operator=(const Delegate &) noexcept = delete;

        /// Record one request value.  A pending completion callback closes the
        /// preceding submission before a later command is recorded, so a
        /// callback always observes exactly the requests recorded before it.
        template<typename T>
            requires detail::is_dstorage_command_v<T>
        Delegate operator<<(luisa::unique_ptr<T> &&cmd) && noexcept;

        Delegate operator<<(luisa::move_only_function<void()> &&f) && noexcept;

        template<typename T>
            requires std::is_rvalue_reference_v<T &&> && is_stream_event_v<T>
        DStorageStream &operator<<(T &&t) && noexcept;

        DStorageStream &operator<<(DStorageCommandListCommit &&commit) && noexcept;
        DStorageStream &operator<<(Synchronize &&) && noexcept;
        DStorageStream &operator<<(Commit &&) && noexcept;

        template<typename... T>
        decltype(auto) operator<<(std::tuple<T...> args) && noexcept;
    };


private:
    friend class Device;
    DStorageStreamType _type{DStorageStreamType::Upload};

private:
    explicit DStorageStream(DeviceInterface *device,
                            const DStorageStreamOption &option) noexcept;
    explicit DStorageStream(DeviceInterface *device,
                            const DStorageStreamOption &option,
                            const ResourceCreationInfo &handle) noexcept;
    void _dispatch(DStorageCommandList &&list) noexcept;
    void _synchronize() noexcept;

public:
    DStorageStream() noexcept = default;
    ~DStorageStream() noexcept override;
    DStorageStream(DStorageStream &&) noexcept = default;
    DStorageStream(const DStorageStream &) noexcept = default;
    DStorageStream &operator=(DStorageStream &&rhs) noexcept = default;
    DStorageStream &operator=(const DStorageStream &rhs) noexcept = default;
    using Resource::operator bool;
    using Resource::release;

    Delegate operator<<(luisa::unique_ptr<DStorageReadCommand> &&cmd) noexcept;
    Delegate operator<<(luisa::unique_ptr<DStorageReadBatchCommand> &&cmd) noexcept;
    Delegate operator<<(luisa::unique_ptr<DStorageWriteCommand> &&cmd) noexcept;
    Delegate operator<<(luisa::unique_ptr<DStorageWriteBatchCommand> &&cmd) noexcept;
    Delegate operator<<(luisa::move_only_function<void()> &&f) noexcept;
    DStorageStream &operator<<(DStorageCommandListCommit &&commit) noexcept;
    DStorageStream &operator<<(Synchronize &&) noexcept;
    /// `<< commit()` is a no-op tag on a stream: recording is implicit, exactly like
    /// an ordinary `Stream`.
    DStorageStream &operator<<(Commit &&) noexcept;

    template<typename T>
        requires std::is_rvalue_reference_v<T &&> && is_stream_event_v<T>
    DStorageStream &operator<<(T &&t) noexcept;

    /// Flush any recorded work and wait for the whole stream on the host.
    void synchronize() noexcept;

    /// Transfer direction this stream was created with.
    [[nodiscard]] DStorageStreamType type() const noexcept;

    template<typename... T>
    decltype(auto) operator<<(std::tuple<T...> &&args) noexcept;

    using LogCallback = DeviceInterface::StreamLogCallback;
    void set_log_callback(const LogCallback &callback) noexcept;
    void set_error_callback(DStorageErrorCallback callback) noexcept;
    [[nodiscard]] DStorageErrorRecord poll_last_error() noexcept;
    void cancel_requests(uint64_t mask, uint64_t value) noexcept;
    [[nodiscard]] DStorageQueueStatus query_queue_status() const noexcept;
    [[nodiscard]] DStorageStreamInfo query_info() const noexcept;

protected:
    void destroy() noexcept override;
};

template<typename T>
    requires std::is_rvalue_reference_v<T &&> && is_stream_event_v<T>
DStorageStream &DStorageStream::operator<<(T &&t) noexcept {
    luisa::invoke(std::forward<T>(t), device(), handle());
    return *this;
}

template<typename... T>
decltype(auto) DStorageStream::operator<<(std::tuple<T...> &&args) noexcept {
    Delegate delegate{this};
    return std::move(delegate) << std::move(args);
}

// The recording templates of `DStorageStream::Delegate` stay in the header (they
// are only instantiated for the caller's request/event type) but are defined out of
// the class bodies, at namespace scope.
template<typename T>
    requires detail::is_dstorage_command_v<T>
DStorageStream::Delegate DStorageStream::Delegate::operator<<(luisa::unique_ptr<T> &&cmd) && noexcept {
    if (!_command_list.callbacks().empty()) { _commit(); }
    _command_list << std::move(cmd);
    return std::move(*this);
}

template<typename T>
    requires std::is_rvalue_reference_v<T &&> && is_stream_event_v<T>
DStorageStream &DStorageStream::Delegate::operator<<(T &&t) && noexcept {
    _commit();
    luisa::invoke(std::forward<T>(t), _stream->device(), _stream->handle());
    return *_stream;
}

template<typename... T>
decltype(auto) DStorageStream::Delegate::operator<<(std::tuple<T...> args) && noexcept {
    auto encode = [&]<size_t... i>(std::index_sequence<i...>) noexcept -> decltype(auto) {
        return (std::move(*this) << ... << std::move(std::get<i>(args)));
    };
    return encode(std::index_sequence_for<T...>{});
}

}// namespace luisa::compute
