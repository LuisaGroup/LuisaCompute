// Out-of-line non-template methods of the direct-storage command values.
//
// A write command keeps a `luisa::shared_ptr<DStorageFileControl>`, i.e. the
// frontend state block of the destination handle, so these predicates can only be
// defined where that block is complete.

#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/dstorage.h>

namespace luisa::compute {

bool DStorageWriteCommand::has_file_control() const noexcept {
    if (auto file = file_destination()) {
        return file->control != nullptr && file->control->handle() == file->handle;
    }
    if (auto append = append_destination()) {
        return append->control != nullptr && append->control->handle() == append->handle;
    }
    // A memory/raw destination has no file control to verify.
    return true;
}

bool DStorageWriteDesc::has_file_control() const noexcept {
    if (auto file = file_destination()) {
        return file->control != nullptr && file->control->handle() == file->handle;
    }
    if (auto append = append_destination()) {
        return append->control != nullptr && append->control->handle() == append->handle;
    }
    return true;
}

}// namespace luisa::compute

// ---------------------------------------------------------------------------
// Out-of-line definitions of the non-template frontend values declared in
// `include/luisa/runtime/rhi/dstorage_command.h`.
// ---------------------------------------------------------------------------

namespace luisa::compute {

luisa::compute::DStorageReadCommand::DStorageReadCommand(Source source,
                                                         Request request,
                                                         Compression compression,
                                                         uint64_t cancellation_tag) noexcept
    : _source{source},
      _request{request},
      _compression{compression},
      _cancellation_tag{cancellation_tag} {}

[[nodiscard]] luisa::compute::DStorageReadCommand::Source const &luisa::compute::DStorageReadCommand::source() const noexcept { return _source; }

[[nodiscard]] luisa::compute::DStorageReadCommand::Request const &luisa::compute::DStorageReadCommand::request() const noexcept { return _request; }

[[nodiscard]] luisa::compute::DStorageReadCommand::Compression luisa::compute::DStorageReadCommand::compression() const noexcept { return _compression; }

[[nodiscard]] bool luisa::compute::DStorageReadCommand::is_compressed() const noexcept { return _compression != Compression::None; }

[[nodiscard]] uint64_t luisa::compute::DStorageReadCommand::cancellation_tag() const noexcept { return _cancellation_tag; }

void luisa::compute::DStorageReadCommand::set_cancellation_tag(uint64_t tag) noexcept { _cancellation_tag = tag; }

[[nodiscard]] size_t luisa::compute::DStorageReadCommand::source_size_bytes() const noexcept {
    return luisa::visit(
        [](auto const &s) noexcept { return s.size_bytes; },
        _source);
}

[[nodiscard]] size_t luisa::compute::DStorageReadCommand::destination_size_bytes() const noexcept {
    return luisa::visit(
        []<typename T>(T const &r) noexcept -> size_t {
            if constexpr (std::is_same_v<T, TextureRequest>) {
                return pixel_storage_size(
                    r.storage, uint3{r.size[0], r.size[1], r.size[2]});
            } else if constexpr (std::is_same_v<T, MultiSubresourceTextureRequest>) {
                size_t total = 0u;
                for (auto i = 0u; i < r.level_count; i++) {
                    auto level = r.first_level + i;
                    auto w = level >= 32u ? 1u : r.base_size[0] >> level;
                    auto h = level >= 32u ? 1u : r.base_size[1] >> level;
                    auto d = level >= 32u ? 1u : r.base_size[2] >> level;
                    total += pixel_storage_size(
                        r.storage, uint3{w == 0u ? 1u : w,
                                         h == 0u ? 1u : h,
                                         d == 0u ? 1u : d});
                }
                return total;
            } else if constexpr (std::is_same_v<T, SparseTileRequest>) {
                return dstorage_sparse_tile_size *
                       static_cast<size_t>(r.tile_count[0]) *
                       static_cast<size_t>(r.tile_count[1]) *
                       static_cast<size_t>(r.tile_count[2]);
            } else {
                return r.size_bytes;
            }
        },
        _request);
}

[[nodiscard]] size_t luisa::compute::DStorageReadCommand::required_source_size_bytes() const noexcept {
    return luisa::visit(
        []<typename T>(T const &r) noexcept -> size_t {
            if constexpr (std::is_same_v<T, TextureRequest>) {
                return dstorage_texture_source_size(
                    r.storage, uint3{r.size[0], r.size[1], r.size[2]},
                    r.layout, r.row_pitch_bytes, r.slice_pitch_bytes);
            } else if constexpr (std::is_same_v<T, MultiSubresourceTextureRequest>) {
                return dstorage_multi_subresource_source_size(
                    r.storage,
                    uint3{r.base_size[0], r.base_size[1], r.base_size[2]},
                    r.first_level, r.level_count, r.layout);
            } else if constexpr (std::is_same_v<T, SparseTileRequest>) {
                return dstorage_sparse_tile_size *
                       static_cast<size_t>(r.tile_count[0]) *
                       static_cast<size_t>(r.tile_count[1]) *
                       static_cast<size_t>(r.tile_count[2]);
            } else {
                return r.size_bytes;
            }
        },
        _request);
}

[[nodiscard]] size_t luisa::compute::DStorageReadCommand::effective_transfer_size() const noexcept {
    auto s = source_size_bytes();
    auto r = required_source_size_bytes();
    return s < r ? s : r;
}

[[nodiscard]] bool luisa::compute::DStorageReadDesc::is_compressed() const noexcept {
    return compression != DStorageCompression::None;
}

luisa::compute::DStorageReadBatchCommand::DStorageReadBatchCommand(luisa::vector<DStorageReadDesc> requests,
                                                                   DStorageBatchFlags flags,
                                                                   uint64_t cancellation_tag) noexcept
    : _requests{std::move(requests)},
      _flags{flags},
      _cancellation_tag{cancellation_tag} {}

[[nodiscard]] luisa::span<const DStorageReadDesc> luisa::compute::DStorageReadBatchCommand::requests() const noexcept {
    return luisa::span<const DStorageReadDesc>{_requests.data(), _requests.size()};
}

[[nodiscard]] DStorageBatchFlags luisa::compute::DStorageReadBatchCommand::flags() const noexcept { return _flags; }

[[nodiscard]] bool luisa::compute::DStorageReadBatchCommand::unordered_destinations() const noexcept {
    // Deliberately no free `operator&` on `DStorageBatchFlags`: a
    // namespace-scope bitwise operator in `luisa::compute` would break the
    // DSL's ADL-only operator lookup for `Expr<T>`.
    return (to_underlying(_flags) &
            to_underlying(DStorageBatchFlags::UnorderedDestinations)) != 0u;
}

[[nodiscard]] uint64_t luisa::compute::DStorageReadBatchCommand::cancellation_tag() const noexcept { return _cancellation_tag; }

[[nodiscard]] size_t luisa::compute::DStorageReadBatchCommand::size() const noexcept { return _requests.size(); }

[[nodiscard]] bool luisa::compute::DStorageReadBatchCommand::empty() const noexcept { return _requests.empty(); }

[[nodiscard]] bool luisa::compute::DStorageSparseTileLayout::empty() const noexcept {
    return tile_count.x == 0u || tile_count.y == 0u || tile_count.z == 0u;
}

[[nodiscard]] bool luisa::compute::DStorageSparseTileLayout::checked_output_size_bytes(size_t &out) const noexcept {
    size_t total = 1u;
    if (!dstorage_checked_mul(total, static_cast<size_t>(tile_count.x), total) ||
        !dstorage_checked_mul(total, static_cast<size_t>(tile_count.y), total) ||
        !dstorage_checked_mul(total, static_cast<size_t>(tile_count.z), total) ||
        !dstorage_checked_mul(total, tile_size_bytes, total)) {
        return false;
    }
    out = total;
    return true;
}

[[nodiscard]] size_t luisa::compute::DStorageSparseTileLayout::output_size_bytes() const noexcept {
    size_t total = 0u;
    return checked_output_size_bytes(total) ? total : 0u;
}

[[nodiscard]] bool luisa::compute::DStorageSparseTileLayout::output_size_overflow() const noexcept {
    size_t total = 0u;
    return !checked_output_size_bytes(total);
}

luisa::compute::DStorageAppendReceipt::TransitionGuard::TransitionGuard(std::atomic_flag &l) noexcept : lock{l} {
    while (lock.test_and_set(std::memory_order_acquire)) {}
}

luisa::compute::DStorageAppendReceipt::TransitionGuard::~TransitionGuard() noexcept { lock.clear(std::memory_order_release); }

luisa::compute::DStorageAppendReceipt::DStorageAppendReceipt(size_t size_bytes) noexcept
    : _size_bytes{size_bytes} {}

[[nodiscard]] size_t luisa::compute::DStorageAppendReceipt::size_bytes() const noexcept { return _size_bytes; }

[[nodiscard]] luisa::compute::DStorageAppendReceipt::State luisa::compute::DStorageAppendReceipt::state() const noexcept {
    return _state.load(std::memory_order_acquire);
}

[[nodiscard]] bool luisa::compute::DStorageAppendReceipt::pending() const noexcept { return state() == State::Pending; }

[[nodiscard]] bool luisa::compute::DStorageAppendReceipt::reserved() const noexcept {
    auto s = state();
    return s == State::Reserved || s == State::Complete;
}

[[nodiscard]] bool luisa::compute::DStorageAppendReceipt::complete() const noexcept { return state() == State::Complete; }

[[nodiscard]] bool luisa::compute::DStorageAppendReceipt::failed() const noexcept { return state() == State::Failed; }

[[nodiscard]] bool luisa::compute::DStorageAppendReceipt::offset_assigned() const noexcept {
    return _offset_assigned.load(std::memory_order_acquire);
}

[[nodiscard]] size_t luisa::compute::DStorageAppendReceipt::offset_bytes() const noexcept {
    LUISA_ASSERT(_offset_assigned.load(std::memory_order_acquire),
                 "DStorageAppendReceipt::offset_bytes() needs a reservation; "
                 "the value is only known after submission.");
    return _offset_bytes.load(std::memory_order_relaxed);
}

[[nodiscard]] size_t luisa::compute::DStorageAppendReceipt::committed_size() const noexcept {
    LUISA_ASSERT(complete(),
                 "DStorageAppendReceipt::committed_size() is only valid after "
                 "the append completed (observe the ordered event or "
                 "synchronize() first).");
    return _committed_size.load(std::memory_order_acquire);
}

bool luisa::compute::DStorageAppendReceipt::set_reserved(size_t offset_bytes) noexcept {
    TransitionGuard guard{_transition_lock};
    if (_state.load(std::memory_order_relaxed) != State::Pending) {
        return false;
    }
    _offset_bytes.store(offset_bytes, std::memory_order_relaxed);
    _offset_assigned.store(true, std::memory_order_release);
    _state.store(State::Reserved, std::memory_order_release);
    return true;
}

bool luisa::compute::DStorageAppendReceipt::set_completed(size_t committed_size) noexcept {
    TransitionGuard guard{_transition_lock};
    if (_state.load(std::memory_order_relaxed) != State::Reserved) {
        return false;
    }
    _committed_size.store(committed_size, std::memory_order_relaxed);
    _state.store(State::Complete, std::memory_order_release);
    return true;
}

bool luisa::compute::DStorageAppendReceipt::set_failed() noexcept {
    TransitionGuard guard{_transition_lock};
    auto s = _state.load(std::memory_order_relaxed);
    if (s == State::Pending || s == State::Reserved) {
        _state.store(State::Failed, std::memory_order_release);
        return true;
    }
    return false;
}

luisa::compute::DStorageWriteCommand::DStorageWriteCommand(Source source, Destination destination,
                                                           TextureDownloadMode texture_download_mode,
                                                           DStorageWriteFlags flags,
                                                           uint64_t cancellation_tag) noexcept
    : _source{std::move(source)},
      _destination{std::move(destination)},
      _texture_download_mode{texture_download_mode},
      _flags{flags},
      _cancellation_tag{cancellation_tag} {}

[[nodiscard]] luisa::compute::DStorageWriteCommand::Source const &luisa::compute::DStorageWriteCommand::source() const noexcept { return _source; }

[[nodiscard]] luisa::compute::DStorageWriteCommand::Destination const &luisa::compute::DStorageWriteCommand::destination() const noexcept { return _destination; }

[[nodiscard]] DStorageTextureDownloadMode luisa::compute::DStorageWriteCommand::texture_download_mode() const noexcept { return _texture_download_mode; }

[[nodiscard]] DStorageWriteFlags luisa::compute::DStorageWriteCommand::flags() const noexcept { return _flags; }

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::flush_on_completion() const noexcept {
    // Deliberately no free `operator&` on the flags enum: a namespace-scope
    // bitwise operator in `luisa::compute` would break the DSL's ADL-only
    // operator lookup for `Expr<T>`.
    return (to_underlying(_flags) &
            to_underlying(DStorageWriteFlags::FlushOnCompletion)) != 0u;
}

[[nodiscard]] uint64_t luisa::compute::DStorageWriteCommand::cancellation_tag() const noexcept { return _cancellation_tag; }

void luisa::compute::DStorageWriteCommand::set_cancellation_tag(uint64_t tag) noexcept { _cancellation_tag = tag; }

[[nodiscard]] size_t luisa::compute::DStorageWriteCommand::required_source_size_bytes(Source const &source) noexcept {
    return luisa::visit(
        []<typename T>(T const &s) noexcept -> size_t {
            if constexpr (std::is_same_v<T, TextureSource>) {
                return dstorage_texture_source_size(
                    s.storage, uint3{s.size[0], s.size[1], s.size[2]},
                    s.layout, s.row_pitch_bytes, s.slice_pitch_bytes);
            } else if constexpr (std::is_same_v<T, MultiSubresourceTextureSource>) {
                return dstorage_multi_subresource_source_size(
                    s.storage,
                    uint3{s.base_size[0], s.base_size[1], s.base_size[2]},
                    s.first_level, s.level_count, s.layout);
            } else if constexpr (std::is_same_v<T, SparseTileSource>) {
                size_t total = 0u;
                return checked_sparse_source_size(s, total) ? total : 0u;
            } else {
                return s.size_bytes;
            }
        },
        source);
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::checked_sparse_source_size(
    SparseTileSource const &source, size_t &out) noexcept {
    // The source carries its own stride (0 = the existing 64 KiB sparse
    // contract), so a backend whose native sparse block is larger is not
    // silently mis-sized.
    auto stride = source.tile_size_bytes != 0u ? source.tile_size_bytes : dstorage_sparse_tile_size;
    size_t total = 1u;
    if (!dstorage_checked_mul(total, stride, total) ||
        !dstorage_checked_mul(total, static_cast<size_t>(source.request.tile_count[0]), total) ||
        !dstorage_checked_mul(total, static_cast<size_t>(source.request.tile_count[1]), total) ||
        !dstorage_checked_mul(total, static_cast<size_t>(source.request.tile_count[2]), total)) {
        return false;
    }
    out = total;
    return true;
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::source_size_overflow(Source const &source) noexcept {
    return luisa::visit(
        []<typename T>(T const &s) noexcept -> bool {
            if constexpr (std::is_same_v<T, SparseTileSource>) {
                size_t total = 0u;
                return !checked_sparse_source_size(s, total);
            } else {
                return false;
            }
        },
        source);
}

[[nodiscard]] size_t luisa::compute::DStorageWriteCommand::destination_capacity_bytes(
    Destination const &destination) noexcept {
    return luisa::visit(
        []<typename T>(T const &d) noexcept -> size_t {
            if constexpr (std::is_same_v<T, FileDestination>) {
                return d.mode == FileWriteMode::Fixed ? d.size_bytes : std::numeric_limits<size_t>::max();
            } else if constexpr (std::is_same_v<T, AppendFileDestination>) {
                return std::numeric_limits<size_t>::max();
            } else {
                return d.size_bytes;
            }
        },
        destination);
}

[[nodiscard]] size_t luisa::compute::DStorageWriteCommand::required_destination_size_bytes() const noexcept {
    return required_source_size_bytes(_source);
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::source_size_overflow() const noexcept {
    return source_size_overflow(_source);
}

[[nodiscard]] size_t luisa::compute::DStorageWriteCommand::destination_capacity() const noexcept {
    return destination_capacity_bytes(_destination);
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::destination_too_small() const noexcept {
    return source_size_overflow() ||
           required_destination_size_bytes() > destination_capacity();
}

[[nodiscard]] size_t luisa::compute::DStorageWriteCommand::effective_transfer_size() const noexcept {
    auto required = required_destination_size_bytes();
    auto capacity = destination_capacity();
    return required < capacity ? required : capacity;
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::is_file_destination() const noexcept {
    return luisa::holds_alternative<FileDestination>(_destination) ||
           luisa::holds_alternative<AppendFileDestination>(_destination);
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::is_append() const noexcept {
    return luisa::holds_alternative<AppendFileDestination>(_destination);
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::is_growing() const noexcept {
    if (auto f = luisa::get_if<FileDestination>(&_destination)) {
        return f->mode == FileWriteMode::Grow;
    }
    return is_append();
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::is_fixed() const noexcept {
    if (auto f = luisa::get_if<FileDestination>(&_destination)) {
        return f->mode == FileWriteMode::Fixed;
    }
    return false;
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::is_memory_destination() const noexcept {
    return luisa::holds_alternative<MemoryDestination>(_destination);
}

[[nodiscard]] bool luisa::compute::DStorageWriteCommand::is_raw_memory_destination() const noexcept {
    return luisa::holds_alternative<RawMemoryDestination>(_destination);
}

[[nodiscard]] luisa::compute::DStorageWriteCommand::FileDestination const *luisa::compute::DStorageWriteCommand::file_destination() const noexcept {
    return luisa::get_if<FileDestination>(&_destination);
}

[[nodiscard]] luisa::compute::DStorageWriteCommand::AppendFileDestination const *luisa::compute::DStorageWriteCommand::append_destination() const noexcept {
    return luisa::get_if<AppendFileDestination>(&_destination);
}

[[nodiscard]] luisa::compute::DStorageWriteCommand::MemoryDestination const *luisa::compute::DStorageWriteCommand::memory_destination() const noexcept {
    return luisa::get_if<MemoryDestination>(&_destination);
}

[[nodiscard]] luisa::compute::DStorageWriteCommand::RawMemoryDestination const *luisa::compute::DStorageWriteCommand::raw_memory_destination() const noexcept {
    return luisa::get_if<RawMemoryDestination>(&_destination);
}

luisa::compute::DStorageWriteBatchCommand::DStorageWriteBatchCommand(luisa::vector<DStorageWriteDesc> requests,
                                                                     DStorageWriteBatchFlags flags,
                                                                     uint64_t cancellation_tag) noexcept
    : _requests{std::move(requests)},
      _flags{flags},
      _cancellation_tag{cancellation_tag} {}

[[nodiscard]] luisa::span<const DStorageWriteDesc> luisa::compute::DStorageWriteBatchCommand::requests() const noexcept {
    return luisa::span<const DStorageWriteDesc>{_requests.data(), _requests.size()};
}

[[nodiscard]] DStorageWriteBatchFlags luisa::compute::DStorageWriteBatchCommand::flags() const noexcept { return _flags; }

[[nodiscard]] bool luisa::compute::DStorageWriteBatchCommand::unordered_destinations() const noexcept {
    return (to_underlying(_flags) &
            to_underlying(DStorageWriteBatchFlags::UnorderedDestinations)) != 0u;
}

[[nodiscard]] bool luisa::compute::DStorageWriteBatchCommand::flush_on_completion() const noexcept {
    return (to_underlying(_flags) &
            to_underlying(DStorageWriteBatchFlags::FlushOnCompletion)) != 0u;
}

[[nodiscard]] uint64_t luisa::compute::DStorageWriteBatchCommand::cancellation_tag() const noexcept { return _cancellation_tag; }

[[nodiscard]] size_t luisa::compute::DStorageWriteBatchCommand::size() const noexcept { return _requests.size(); }

[[nodiscard]] bool luisa::compute::DStorageWriteBatchCommand::empty() const noexcept { return _requests.empty(); }

size_t DStorageReadDesc::source_size_bytes() const noexcept {
    return luisa::visit(
        [](auto const &s) noexcept { return s.size_bytes; },
        source);
}

size_t DStorageReadDesc::destination_size_bytes() const noexcept {
    return luisa::visit(
        []<typename T>(T const &r) noexcept -> size_t {
            using namespace luisa::compute;
            if constexpr (std::is_same_v<T, DStorageReadCommand::TextureRequest>) {
                return pixel_storage_size(
                    r.storage, uint3{r.size[0], r.size[1], r.size[2]});
            } else if constexpr (std::is_same_v<T, DStorageReadCommand::MultiSubresourceTextureRequest>) {
                size_t total = 0u;
                for (auto i = 0u; i < r.level_count; i++) {
                    auto level = r.first_level + i;
                    auto w = level >= 32u ? 1u : r.base_size[0] >> level;
                    auto h = level >= 32u ? 1u : r.base_size[1] >> level;
                    auto d = level >= 32u ? 1u : r.base_size[2] >> level;
                    total += pixel_storage_size(
                        r.storage, uint3{w == 0u ? 1u : w,
                                         h == 0u ? 1u : h,
                                         d == 0u ? 1u : d});
                }
                return total;
            } else if constexpr (std::is_same_v<T, DStorageReadCommand::SparseTileRequest>) {
                return dstorage_sparse_tile_size *
                       static_cast<size_t>(r.tile_count[0]) *
                       static_cast<size_t>(r.tile_count[1]) *
                       static_cast<size_t>(r.tile_count[2]);
            } else {
                return r.size_bytes;
            }
        },
        request);
}

size_t DStorageReadDesc::required_source_size_bytes() const noexcept {
    return luisa::visit(
        []<typename T>(T const &r) noexcept -> size_t {
            using namespace luisa::compute;
            if constexpr (std::is_same_v<T, DStorageReadCommand::TextureRequest>) {
                return dstorage_texture_source_size(
                    r.storage, uint3{r.size[0], r.size[1], r.size[2]},
                    r.layout, r.row_pitch_bytes, r.slice_pitch_bytes);
            } else if constexpr (std::is_same_v<T, DStorageReadCommand::MultiSubresourceTextureRequest>) {
                return dstorage_multi_subresource_source_size(
                    r.storage,
                    uint3{r.base_size[0], r.base_size[1], r.base_size[2]},
                    r.first_level, r.level_count, r.layout);
            } else if constexpr (std::is_same_v<T, DStorageReadCommand::SparseTileRequest>) {
                return dstorage_sparse_tile_size *
                       static_cast<size_t>(r.tile_count[0]) *
                       static_cast<size_t>(r.tile_count[1]) *
                       static_cast<size_t>(r.tile_count[2]);
            } else {
                return r.size_bytes;
            }
        },
        request);
}

size_t DStorageReadDesc::effective_transfer_size() const noexcept {
    auto s = source_size_bytes();
    auto r = required_source_size_bytes();
    return s < r ? s : r;
}

DStorageReadCommand::FileSource const *
DStorageReadDesc::file_source() const noexcept {
    return luisa::get_if<DStorageReadCommand::FileSource>(&source);
}

DStorageReadCommand::BufferRequest const *
DStorageReadDesc::buffer_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::BufferRequest>(&request);
}

DStorageReadCommand::TextureRequest const *
DStorageReadDesc::texture_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::TextureRequest>(&request);
}

DStorageReadCommand::MemoryRequest const *
DStorageReadDesc::memory_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::MemoryRequest>(&request);
}

DStorageReadCommand::MultiSubresourceTextureRequest const *
DStorageReadDesc::multi_subresource_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::MultiSubresourceTextureRequest>(&request);
}

DStorageReadCommand::SparseTileRequest const *
DStorageReadDesc::sparse_tile_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::SparseTileRequest>(&request);
}

size_t DStorageWriteDesc::required_destination_size_bytes() const noexcept {
    return DStorageWriteCommand::required_source_size_bytes(source);
}

bool DStorageWriteDesc::source_size_overflow() const noexcept {
    return DStorageWriteCommand::source_size_overflow(source);
}

size_t DStorageWriteDesc::destination_capacity_bytes() const noexcept {
    return DStorageWriteCommand::destination_capacity_bytes(destination);
}

size_t DStorageWriteDesc::effective_transfer_size() const noexcept {
    auto required = required_destination_size_bytes();
    auto capacity = destination_capacity_bytes();
    return required < capacity ? required : capacity;
}

bool DStorageWriteDesc::destination_too_small() const noexcept {
    return source_size_overflow() ||
           required_destination_size_bytes() > destination_capacity_bytes();
}

bool DStorageWriteDesc::flush_on_completion() const noexcept {
    return (to_underlying(flags) &
            to_underlying(DStorageWriteFlags::FlushOnCompletion)) != 0u;
}

DStorageWriteCommand::FileDestination const *
DStorageWriteDesc::file_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::FileDestination>(&destination);
}

DStorageWriteCommand::AppendFileDestination const *
DStorageWriteDesc::append_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination);
}

DStorageWriteCommand::MemoryDestination const *
DStorageWriteDesc::memory_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination);
}

DStorageWriteCommand::RawMemoryDestination const *
DStorageWriteDesc::raw_memory_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::RawMemoryDestination>(&destination);
}
}// namespace luisa::compute

// ---------------------------------------------------------------------------
// Out-of-line definitions of the non-template frontend values declared in
// `include/luisa/runtime/rhi/dstorage.h`.
// ---------------------------------------------------------------------------

namespace luisa::compute {

[[nodiscard]] luisa::compute::DStorageErrorRecord::operator bool() const noexcept {
    return code != DStorageErrorCode::Ok;
}

[[nodiscard]] DStorageFileCreationInfo luisa::compute::DStorageFileCreationInfo::make_invalid() noexcept {
    return DStorageFileCreationInfo{ResourceCreationInfo::make_invalid(), 0u};
}

[[nodiscard]] DStoragePinnedMemoryInfo luisa::compute::DStoragePinnedMemoryInfo::make_invalid() noexcept {
    return DStoragePinnedMemoryInfo{ResourceCreationInfo::make_invalid(), 0u};
}

[[nodiscard]] DStorageHostMemoryInfo luisa::compute::DStorageHostMemoryInfo::make_invalid() noexcept {
    return DStorageHostMemoryInfo{ResourceCreationInfo::make_invalid(), nullptr, 0u};
}
}// namespace luisa::compute
