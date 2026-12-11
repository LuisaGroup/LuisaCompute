#include <utility>

#include <luisa/core/logging.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/device_interface.h>

namespace luisa::compute {

bool dstorage_command_is_read(const DStorageCommand &command) noexcept {
    return luisa::holds_alternative<DStorageReadCommand>(command) ||
           luisa::holds_alternative<DStorageReadBatchCommand>(command);
}

DStorageCommandKind dstorage_command_kind(const DStorageCommand &command) noexcept {
    return luisa::visit(
        []<typename T>(T const &) noexcept {
            if constexpr (std::is_same_v<T, DStorageReadCommand>) {
                return DStorageCommandKind::Read;
            } else if constexpr (std::is_same_v<T, DStorageReadBatchCommand>) {
                return DStorageCommandKind::ReadBatch;
            } else if constexpr (std::is_same_v<T, DStorageWriteCommand>) {
                return DStorageCommandKind::Write;
            } else {
                static_assert(std::is_same_v<T, DStorageWriteBatchCommand>);
                return DStorageCommandKind::WriteBatch;
            }
        },
        command);
}


void DStorageCommandList::_check_not_committed() const noexcept {
    LUISA_ASSERT(!_committed,
                 "Recording into a committed DStorage command list. A commit "
                 "consumes the list; create a new one instead of appending to it.");
}

DStorageCommandList::~DStorageCommandList() noexcept {
    LUISA_ASSERT(_commands.empty() && _callbacks.empty(),
                 "Destructing non-empty DStorage command list "
                 "({} command(s), {} callback(s)). Did you forget to commit?",
                 _commands.size(), _callbacks.size());
}

void DStorageCommandList::reserve(size_t command_size, size_t callback_size) noexcept {
    _commands.reserve(command_size);
    _callbacks.reserve(callback_size);
}

DStorageCommandList &DStorageCommandList::operator<<(DStorageCommand &&cmd) noexcept {
    _check_not_committed();
    _commands.emplace_back(std::move(cmd));
    return *this;
}

DStorageCommandList &DStorageCommandList::add_callback(
    luisa::move_only_function<void()> &&callback) noexcept {
    _check_not_committed();
    _callbacks.emplace_back(std::move(callback));
    return *this;
}

DStorageCommandList &DStorageCommandList::prepend_callback(
    luisa::move_only_function<void()> &&callback) noexcept {
    // No `_check_not_committed()` here on purpose: the only caller is the
    // runtime, and it inserts its bookkeeping into the list the frontend has
    // already committed (the commit token is what carries the list to the
    // device).  Recording *requests* after a commit stays an error.
    _callbacks.emplace(_callbacks.begin(), std::move(callback));
    return *this;
}

DStorageCommandList &DStorageCommandList::add_range(DStorageCommandList &&cmdlist) noexcept {
    if (cmdlist.empty()) { return *this; }
    _check_not_committed();
    cmdlist._check_not_committed();
    _commands.reserve(_commands.size() + cmdlist._commands.size());
    for (auto &command : cmdlist._commands) {
        _commands.emplace_back(std::move(command));
    }
    _callbacks.reserve(_callbacks.size() + cmdlist._callbacks.size());
    for (auto &callback : cmdlist._callbacks) {
        _callbacks.emplace_back(std::move(callback));
    }
    cmdlist._commands.clear();
    cmdlist._callbacks.clear();
    return *this;
}

void DStorageCommandList::clear() noexcept {
    _commands.clear();
    _callbacks.clear();
    _committed = false;
}

DStorageCommandList::CommandContainer DStorageCommandList::steal_commands() noexcept {
    auto commands = std::move(_commands);
    _commands.clear();
    return commands;
}

DStorageCommandList::CallbackContainer DStorageCommandList::steal_callbacks() noexcept {
    auto callbacks = std::move(_callbacks);
    _callbacks.clear();
    return callbacks;
}

DStorageCommandListCommit DStorageCommandList::commit() noexcept {
    _check_not_committed();
    _committed = true;
    return DStorageCommandListCommit{std::move(*this)};
}

void DStorageCommandListCommit::operator()(DeviceInterface *device,
                                           uint64_t stream_handle) noexcept {
    device->dispatch_dstorage(stream_handle, std::move(cmd_list));
    // The backend consumed the list; a commit token never keeps ownership.
    cmd_list._commands.clear();
    cmd_list._callbacks.clear();
}

}// namespace luisa::compute
