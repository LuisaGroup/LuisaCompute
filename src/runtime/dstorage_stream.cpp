#include <utility>

#include <luisa/core/logging.h>
#include <luisa/runtime/dstorage_stream.h>

namespace luisa::compute {

namespace {

void _check_direction(DStorageStreamType type,
                      const DStorageCommandList &list) noexcept {
    auto is_upload = type == DStorageStreamType::Upload;
    for (auto const &command : list.commands()) {
        auto is_read = dstorage_command_is_read(command);
        if (is_read != is_upload) {
            LUISA_ERROR_WITH_LOCATION(
                "A DirectStorage {} stream accepts {} requests only; a {} "
                "request was recorded.",
                dstorage_stream_type_name(type),
                is_upload ? "read/read-batch" : "write/write-batch",
                is_read ? "read" : "write");
        }
    }
}

}// namespace

DStorageStream::DStorageStream(DeviceInterface *device,
                               const DStorageStreamOption &option) noexcept
    : DStorageStream{device, option, [&] {
                         auto info = device->create_dstorage_stream(option);
#ifdef LUISA_ENABLE_SAFE_MODE
                         if (!info.valid()) {
                             LUISA_ERROR("Failed to create a DirectStorage {} stream.",
                                         dstorage_stream_type_name(option.type));
                         }
#endif
                         return info;
                     }()} {
}

DStorageStream::DStorageStream(DeviceInterface *device,
                               const DStorageStreamOption &option,
                               const ResourceCreationInfo &handle) noexcept
    : Resource{device, Tag::STREAM, handle},
      _type{option.type} {}

DStorageStream::~DStorageStream() noexcept { _release(); }

DStorageStream::Delegate::Delegate(DStorageStream *s) noexcept : _stream{s} {}

DStorageStream::Delegate::Delegate(Delegate &&s) noexcept
    : _stream{s._stream},
      _command_list{std::move(s._command_list)} {
    s._stream = nullptr;
}

DStorageStream::Delegate::~Delegate() noexcept {
    _commit();
}

void DStorageStream::Delegate::_commit() noexcept {
    if (_stream != nullptr && !_command_list.empty()) {
        *_stream << _command_list.commit();
    }
}

DStorageStream::Delegate DStorageStream::operator<<(luisa::unique_ptr<DStorageReadCommand> &&cmd) noexcept {
    Delegate delegate{this};
    return std::move(delegate) << std::move(cmd);
}

DStorageStream::Delegate DStorageStream::operator<<(luisa::unique_ptr<DStorageReadBatchCommand> &&cmd) noexcept {
    Delegate delegate{this};
    return std::move(delegate) << std::move(cmd);
}

DStorageStream::Delegate DStorageStream::operator<<(luisa::unique_ptr<DStorageWriteCommand> &&cmd) noexcept {
    Delegate delegate{this};
    return std::move(delegate) << std::move(cmd);
}

DStorageStream::Delegate DStorageStream::operator<<(luisa::unique_ptr<DStorageWriteBatchCommand> &&cmd) noexcept {
    Delegate delegate{this};
    return std::move(delegate) << std::move(cmd);
}

DStorageStream::Delegate DStorageStream::operator<<(luisa::move_only_function<void()> &&f) noexcept {
    Delegate delegate{this};
    return std::move(delegate) << std::move(f);
}

DStorageStream::Delegate DStorageStream::Delegate::operator<<(luisa::move_only_function<void()> &&f) && noexcept {
    _command_list.add_callback(std::move(f));
    return std::move(*this);
}

DStorageStream &DStorageStream::Delegate::operator<<(DStorageCommandListCommit &&commit) && noexcept {
    _commit();
    return *_stream << std::move(commit);
}

DStorageStream &DStorageStream::Delegate::operator<<(Synchronize &&) && noexcept {
    _commit();
    return *_stream << Synchronize{};
}

DStorageStream &DStorageStream::Delegate::operator<<(Commit &&) && noexcept {
    _commit();
    return *_stream;
}

DStorageStream &DStorageStream::operator<<(DStorageCommandListCommit &&commit) noexcept {
    _dispatch(std::move(commit.cmd_list));
    return *this;
}

DStorageStream &DStorageStream::operator<<(Synchronize &&) noexcept {
    _synchronize();
    return *this;
}

DStorageStream &DStorageStream::operator<<(Commit &&) noexcept { return *this; }

void DStorageStream::synchronize() noexcept { _synchronize(); }

DStorageStreamType DStorageStream::type() const noexcept { return _type; }

void DStorageStream::_dispatch(DStorageCommandList &&list) noexcept {
    _check_is_valid();
    if (list.empty()) { return; }
    _check_direction(_type, list);
    device()->dispatch_dstorage(handle(), std::move(list));
}

void DStorageStream::_synchronize() noexcept {
    _check_is_valid();
    device()->synchronize_dstorage_stream(handle());
}

void DStorageStream::set_log_callback(const LogCallback &callback) noexcept {
    _check_is_valid();
    device()->set_dstorage_stream_log_callback(handle(), callback);
}

void DStorageStream::set_error_callback(DStorageErrorCallback callback) noexcept {
    _check_is_valid();
    device()->set_dstorage_stream_error_callback(handle(), std::move(callback));
}

DStorageErrorRecord DStorageStream::poll_last_error() noexcept {
    _check_is_valid();
    return device()->poll_dstorage_stream_last_error(handle());
}

void DStorageStream::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    _check_is_valid();
    device()->cancel_dstorage_stream_requests(handle(), mask, value);
}

DStorageQueueStatus DStorageStream::query_queue_status() const noexcept {
    _check_is_valid();
    return device()->query_dstorage_stream_queue_status(handle());
}

DStorageStreamInfo DStorageStream::query_info() const noexcept {
    _check_is_valid();
    return device()->query_dstorage_stream_info(handle());
}

void DStorageStream::destroy() noexcept {
    if (*this) { device()->destroy_dstorage_stream(handle()); }
}

}// namespace luisa::compute
