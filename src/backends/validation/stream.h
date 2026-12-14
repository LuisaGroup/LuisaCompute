#pragma once

#include "rw_resource.h"
#include <luisa/ast/usage.h>
#include <luisa/vstl/common.h>
#include <luisa/runtime/rhi/command.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage_write_plan.h>
#include "range.h"

namespace lc::validation {

using namespace luisa::compute;

class Event;
class RWResource;
class Stream;
class Device;

struct CompeteResource {
    Usage usage{Usage::NONE};
    vstd::vector<Range> ranges;
};

class CustomDispatchArgumentVisitor;

class Stream : public RWResource {

    friend class CustomDispatchArgumentVisitor;

private:
    Device *_device{nullptr};
    StreamTag _stream_tag;
    uint64_t _executed_layer{0};
    uint64_t _synced_layer{0};
    // other streams waiting for this stream
    vstd::unordered_map<Stream *, uint64_t> _waited_stream;
    vstd::unordered_map<uint64_t, vstd::vector<Range>> _dstorage_range_check;
    /// Direction of a direct-storage stream, recorded when the stream is
    /// created.  A `DStorageReadCommand` is only legal on `Upload` and a
    /// `DStorageWriteCommand` only on `Download`; the frontend direction guards
    /// already enforce that, and this record lets the diagnostic name the
    /// direction again at dispatch time.
    DStorageStreamType _dstorage_type{DStorageStreamType::Upload};
    bool _has_dstorage_type{false};
    /// Tentative per-file reservation frontiers of the current dispatch, in stream
    /// record order.  Same-stream reservation order spans commands, so one cursor
    /// serves the whole dispatch and is cleared per dispatch; it never mutates a
    /// real `DStorageFileControl` (see `DStorageWriteReservationCursor`).
    DStorageWriteReservationCursor _dstorage_write_cursor;
    uint64_t stream_synced_frame(Stream *stream) const noexcept;
    void check_align(uint64_t offset, uint64_t align = 16) const noexcept;
    void mark_handle(uint64_t v, Usage usage, Range range);
    void mark_deferred_handle(uint64_t v, Usage usage, Range range);
    void custom(DeviceInterface *dev, Command *cmd);
    /// Direction/resource/usage checks of one direct-storage dispatch.
    void _validate_dstorage_dispatch(DStorageCommandList const &list) noexcept;
    void mark_shader_dispatch(DeviceInterface *dev, ShaderDispatchCommandBase *cmd, bool contain_bindings);

public:
    vstd::unordered_map<RWResource *, CompeteResource> res_usages;
    auto executed_layer() const noexcept { return _executed_layer; }
    auto synced_layer() const noexcept { return _synced_layer; }
    auto tag_value() const noexcept { return _stream_tag; }
    vstd::string stream_tag() const;
    /// Record the direct-storage direction this stream was created with.
    void set_dstorage_type(DStorageStreamType type) noexcept;
    /// Validate one direct-storage list and account its layer.
    ///
    /// Returns the layer the list was recorded at, so the caller (`Device::
    /// dispatch_dstorage`) can order the completion bookkeeping exactly like the
    /// generic `Device::dispatch` path does.  Validation never submits: the
    /// backend call stays at the device boundary.
    uint64_t validate_dstorage_dispatch(DStorageCommandList const &list) noexcept;
    [[nodiscard]] bool is_dstorage_stream() const noexcept { return _has_dstorage_type; }
    [[nodiscard]] auto dstorage_type() const noexcept { return _dstorage_type; }
    Stream(Device *device, uint64_t handle, StreamTag stream_tag);
    ~Stream() override;
    void dispatch();
    void dispatch(DeviceInterface *dev, CommandList &cmd_list);
    void sync();
    /// Erase a destroyed stream from resource histories under the same global
    /// lock used by dispatch and conflict checks.
    static void retire(uint64_t handle) noexcept;
    void sync_layer(uint64_t layer);
    /// Lock that serializes layer accounting with stream reclamation: a
    /// completion callback may enter `sync_layer` on a worker thread while
    /// the owning thread destroys the stream, so the destroy path holds this
    /// lock across retire + dispose (see `Device::destroy_stream`).
    [[nodiscard]] static std::recursive_mutex &global_lock() noexcept;
    /// `sync_layer(layer)` by handle, resolved *under* `global_lock`, so a
    /// callback that outlives its stream finds nothing instead of a stale
    /// pointer.
    static void sync_layer_by_handle(uint64_t stream_handle, uint64_t layer) noexcept;
    /// Drop every waiter entry that refers to a destroyed stream; called
    /// from `retire` under `global_lock()`.
    void erase_waiter(Stream *stream) noexcept;
    void signal(Event *evt, uint64_t fence);
    void wait(Event *evt, uint64_t fence);
    void check_compete();
    static constexpr luisa::string_view validation_res_name{"Stream"};
};

}// namespace lc::validation
