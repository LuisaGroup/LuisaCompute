#include <utility>

#include <luisa/core/logging.h>
#include <luisa/core/magic_enum.h>
#include <luisa/core/host_profiler.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include "rtx/accel_build_interface.h"

namespace luisa::compute {

Stream Device::create_stream(StreamTag stream_tag) noexcept {
    auto _hp = host_profiler::zone("luisa.device.create_stream");
    return _create<Stream>(stream_tag);
}

void Stream::_dispatch(CommandList &&list) noexcept {
    auto _hp = host_profiler::zone("luisa.stream.submit");
    host_profiler::plot_int("luisa.stream.batch_commands",
                            static_cast<std::int64_t>(list.commands().size()));
    _check_is_valid();
    if (!list.empty()) {
#ifndef NDEBUG
        for (auto &&i : list.commands()) {
            auto cmd_tag = luisa::to_underlying(i->stream_tag());
            auto s_tag = luisa::to_underlying(_stream_tag);
            LUISA_ASSERT(cmd_tag >= s_tag,
                         "Command of type {} in stream of type {} not allowed!",
                         to_string(i->stream_tag()), to_string(_stream_tag));
        }
#endif
        if (list._has_placed_accel) [[unlikely]] {
            // The native builder consumes a complete command synchronously.
            // Flush the prefix first (its BLAS builds may produce addresses
            // we need). Callbacks and presents stay with the final suffix.
            auto commands = list.steal_commands();
            list._has_placed_accel = false;
            for (auto &cmd : commands) {
                auto *build = cmd->tag() == Command::Tag::EAccelBuildCommand ?
                                  static_cast<AccelBuildCommand *>(cmd.get()) : nullptr;
                if (!build || !build->placement()) {
                    list.append(std::move(cmd));
                    continue;
                }
                if (!list._commands.empty()) {
                    CommandList prefix;
                    prefix._commands.swap(list._commands);
                    device()->dispatch(handle(), std::move(prefix.commit()).command_list());
                }
                _synchronize();
                auto *state = build->placement();
                auto *builder = static_cast<AccelBuildInterface *>(
                    device()->extension(AccelBuildInterface::name));
                if (builder && state->owner == device() && _stream_tag != StreamTag::COPY &&
                    build->instance_count() < (1u << 24u)) {
                    const auto local = state->storage == AccelOption::Storage::PREFER_DEVICE;
                    auto mods = build->modifications();
                    state->result->info = builder->build(handle(), build->handle(),
                                                 {mods.data(), mods.size()}, local ? UINT64_MAX : 0u);
                }
                if (!state->result->info.host_bytes && !state->result->info.local_bytes) {
                    LUISA_ASSERT(&cmd == &commands.back() && list.empty(),
                                 "Failed TLAS placement with dependent commands. "
                                 "Check storage_info() before submitting dependent work.");
                    LUISA_WARNING("Failed to place TLAS with {} instances.", build->instance_count());
                }
            }
            if (list.empty()) { return; }
        }
        device()->dispatch(handle(), std::move(list));
    }
}

Stream::Delegate Stream::operator<<(luisa::unique_ptr<Command> &&cmd) noexcept {
    // No Delegate{this}<< here, may boom GCC
    Delegate delegate{this};
    return std::move(delegate) << std::move(cmd);
}

void Stream::_synchronize() noexcept {
    auto _hp = host_profiler::zone("luisa.stream.synchronize");
    _check_is_valid();
    device()->synchronize_stream(handle());
}

Stream::Stream(DeviceInterface *device, StreamTag stream_tag) noexcept
    : Stream{device, stream_tag, [&] {
                 auto info = device->create_stream(stream_tag);
#ifdef LUISA_ENABLE_SAFE_MODE
                 if (!info.valid()) {
                     LUISA_ERROR("Failed to create stream.");
                 }
#endif
                 return info;
             }()} {}

Stream::Stream(DeviceInterface *device, StreamTag stream_tag, const ResourceCreationInfo &handle) noexcept
    : Resource{device, Tag::STREAM, handle},
      _stream_tag(stream_tag) {}

Stream::Delegate::Delegate(Stream *s) noexcept : _stream{s} {}

Stream::Delegate::~Delegate() noexcept {
    _commit();
}

void Stream::Delegate::_commit() noexcept {
    auto _hp = host_profiler::zone("luisa.stream.delegate_commit");
    if (_stream != nullptr && !_command_list.empty()) {
        *_stream << _command_list.commit();
    }
}

Stream::Delegate::Delegate(Stream::Delegate &&s) noexcept
    : _stream{s._stream},
      _command_list{std::move(s._command_list)} {
    s._stream = nullptr;
}

Stream::Delegate Stream::Delegate::operator<<(luisa::unique_ptr<Command> &&cmd) && noexcept {
    if (!_command_list.callbacks().empty()) { _commit(); }
    _command_list.append(std::move(cmd));
    return std::move(*this);
}

Stream &Stream::Delegate::operator<<(CommandList::Commit &&commit) && noexcept {
    _commit();
    return *_stream << std::move(commit);
}

Stream::Delegate Stream::Delegate::operator<<(luisa::move_only_function<void()> &&f) && noexcept {
    _command_list.add_callback(std::move(f));
    return std::move(*this);
}

Stream &Stream::Delegate::operator<<(Stream::Synchronize &&) && noexcept {
    _commit();
    return *_stream << Stream::Synchronize{};
}

Stream &Stream::Delegate::operator<<(Stream::Commit &&) && noexcept {
    _commit();
    return *_stream;
}

Stream::Delegate Stream::operator<<(luisa::move_only_function<void()> &&f) noexcept {
    // No Delegate{this}<< here, may boom GCC
    Delegate delegate{this};
    return std::move(delegate) << std::move(f);
}

Stream &Stream::operator<<(CommandList::Commit &&commit) noexcept {
    _dispatch(std::move(commit).command_list());
    return *this;
}

Stream &Stream::operator<<(Stream::Synchronize &&) noexcept {
    _synchronize();
    return *this;
}

void Stream::set_log_callback(const LogCallback &callback) noexcept {
    device()->set_stream_log_callback(handle(), callback);
}

void Stream::destroy() noexcept {
    if (*this) { device()->destroy_stream(handle()); }
}

}// namespace luisa::compute
