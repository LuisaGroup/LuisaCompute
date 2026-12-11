// High-level direct-storage runtime entry points.
//
// Everything here is device-agnostic frontend logic: capability-guarded stream
// creation, the "granted access is authoritative" rules of the file factories,
// host-memory usage selection, the allocating default compressor, file-info
// overlaying and typed native buffer registration.  The native work is reached
// through `DeviceInterface`.

#include <cstring>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/dstorage.h>

namespace luisa::compute {

luisa::compute::DStorageFileView::DStorageFileView(const DStorageFile &file) noexcept
    : DStorageFileView{file.handle(), 0u, file.size_bytes(),
                       file.tag() == Resource::Tag::DSTORAGE_PINNED_MEMORY,
                       file.access(), file.control()} {}

luisa::compute::DStorageFileView::DStorageFileView(const DStorageFile &file, size_t offset_bytes, size_t size_bytes) noexcept
    : DStorageFileView{file.handle(), offset_bytes, size_bytes,
                       file.tag() == Resource::Tag::DSTORAGE_PINNED_MEMORY,
                       file.access(), file.control()} {
    LUISA_ASSERT(offset_bytes <= file.size_bytes() &&
                     size_bytes <= file.size_bytes() - offset_bytes,
                 "Offset exceeds file size.");
}

luisa::compute::DStorageFileView::DStorageFileView(const DStorageHostMemory &mem) noexcept
    : DStorageFileView{mem.view(0u, mem.size_bytes())} {}

luisa::compute::DStorageFileView::DStorageFileView(const DStorageHostMemory &mem,
                                                   size_t offset_bytes, size_t size_bytes) noexcept
    : DStorageFileView{mem.view(offset_bytes, size_bytes)} {}

DefaultDStorageCompressor::DefaultDStorageCompressor(
    DeviceInterface *device, DStorageCompression algorithm,
    DStorageCompressionQuality quality) noexcept
    : _device{device}, _algorithm{algorithm}, _quality{quality} {}

size_t DefaultDStorageCompressor::compress_bound(size_t input_size_bytes) const noexcept {
    // GDeflate's worst case is bounded by the input size plus per-tile headers;
    // a 1/8 expansion plus one 64 KiB tile of slack covers every tile size the
    // backend codecs use, so an output buffer of this size always suffices.
    return input_size_bytes + (input_size_bytes >> 3u) + 65536u;
}

size_t DefaultDStorageCompressor::compress(const void *src, size_t src_bytes,
                                           void *dst, size_t dst_capacity) noexcept {
    if (dst == nullptr || (src == nullptr && src_bytes != 0u)) { return 0u; }
    luisa::vector<std::byte> compressed;
    _device->dstorage_compress(src, src_bytes, _algorithm, _quality, compressed);
    if (compressed.empty() || compressed.size() > dst_capacity) { return 0u; }
    std::memcpy(dst, compressed.data(), compressed.size());
    return compressed.size();
}

bool Device::configure_dstorage(const DStorageConfig &config) noexcept {
    return _impl->configure_dstorage(config);
}

DStorageCapabilities Device::query_dstorage_capabilities() const noexcept {
    return _impl->query_dstorage_capabilities();
}

DStorageStream Device::create_dstorage_stream(const DStorageStreamOption &option) noexcept {
    auto capabilities = _impl->query_dstorage_capabilities();
    if (!dstorage_is_known_stream_type(option.type)) {
        LUISA_ERROR_WITH_LOCATION(
            "Cannot create a DirectStorage stream of unknown direction ({}).",
            to_underlying(option.type));
    }
    auto supported = option.type == DStorageStreamType::Upload ?
                         capabilities.supports_upload :
                         capabilities.supports_download;
    if (!supported) {
        LUISA_ERROR_WITH_LOCATION(
            "A DirectStorage {} stream cannot be created: the '{}' backend "
            "reports supports_upload = {} and supports_download = {}.",
            dstorage_stream_type_name(option.type), backend_name(),
            capabilities.supports_upload, capabilities.supports_download);
    }
    if (auto error = dstorage_stream_option_error(option, capabilities); !error.empty()) {
        LUISA_ERROR_WITH_LOCATION(
            "Cannot create a DirectStorage {} stream: {}.",
            dstorage_stream_type_name(option.type), error);
    }
    return _create<DStorageStream>(option);
}

DStorageFile Device::open_dstorage_file(luisa::string_view path) noexcept {
    // The legacy overload is exactly what it always was: read-only, an existing
    // file, and an empty file yields an invalid handle.  The option-aware
    // virtual is the only backend entry point, so the historical empty-file rule
    // is applied here in common frontend code instead of in every backend.
    DStorageFileOpenOption option{};
    option.access = DStorageFileAccess::ReadOnly;
    auto info = _impl->open_dstorage_file(path, option);
    if (info.valid() && info.size_bytes == 0u) {
        _impl->close_dstorage_file(info.handle);
        info.invalidate();
    }
    return DStorageFile{_impl.get(), info, DStorageFileAccess::ReadOnly};
}

DStorageFile Device::open_dstorage_file(luisa::string_view path,
                                        const DStorageFileOpenOption &option) noexcept {
    auto info = _impl->open_dstorage_file(path, option);
    if (!info.valid()) {
        return DStorageFile{_impl.get(), info, DStorageFileAccess::ReadOnly};
    }
    // The *granted* access is authoritative: the control block (and every view
    // derived from it) records what the backend really did, never what the caller
    // asked for.  A grant that does not cover the request is rejected here instead
    // of being widened or mislabeled, and the handle is closed because no
    // `DStorageFile` will ever own it.
    auto grant = detail::dstorage_apply_access_grant(info.access, option.access);
    if (!grant.accepted) {
        LUISA_WARNING_WITH_LOCATION(
            "open_dstorage_file('{}') requested {} access but the backend granted "
            "{}; the handle is closed instead of being used with an access it does "
            "not have.",
            path, dstorage_file_access_name(option.access),
            dstorage_file_access_name(info.access));
        _impl->close_dstorage_file(info.handle);
        return DStorageFile{_impl.get(), DStorageFileCreationInfo::make_invalid(),
                            DStorageFileAccess::ReadOnly};
    }
    return DStorageFile{_impl.get(), info, grant.access};
}

DStorageFile Device::create_dstorage_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    auto info = _impl->create_dstorage_file(path, initial_size_bytes, option);
    if (!info.valid()) {
        return DStorageFile{_impl.get(), info, DStorageFileAccess::ReadWrite};
    }
    // Creation implies a writable handle; the *granted* access is authoritative
    // and is never widened.  A backend that answers with a narrower grant (e.g. a
    // real ReadOnly handle) is rejected instead of being relabelled ReadWrite,
    // because growing/append writes would otherwise be accepted for a file that
    // cannot be written.  A zero-length result is valid here (only the legacy
    // read-only open rejects empty files).
    if (!dstorage_file_access_writable(info.access)) {
        LUISA_WARNING_WITH_LOCATION(
            "create_dstorage_file('{}', {}) was granted {} access; a created file "
            "must be writable (WriteOnly or ReadWrite), so the handle is closed "
            "instead of being widened to ReadWrite.",
            path, initial_size_bytes,
            dstorage_file_access_name(info.access));
        _impl->close_dstorage_file(info.handle);
        return DStorageFile{_impl.get(), DStorageFileCreationInfo::make_invalid(),
                            DStorageFileAccess::ReadWrite};
    }
    return DStorageFile{_impl.get(), info, info.access};
}

DStorageFile Device::pin_dstorage_memory(void *ptr, size_t size_bytes) noexcept {
    // A mutable pin may be a download destination, so its view is writable and
    // the usage is Bidirectional; the `const void *` overload below stays
    // upload-only.
    return DStorageFile{
        _impl.get(),
        _impl->pin_dstorage_memory(ptr, size_bytes,
                                   DStorageHostMemoryUsage::Bidirectional),
        DStorageFileAccess::ReadWrite};
}

DStorageFile Device::pin_dstorage_memory(const void *ptr, size_t size_bytes) noexcept {
    // A const-originated pin is upload-only: it may be a `MemorySource` but never
    // a download destination.  The backend entry point keeps its `void *`
    // signature (all backends implement it), the constness is dropped here, and
    // the Upload/ReadOnly usage is what validation records, so the contract
    // survives the `const_cast` in front of a backend that only knows addresses.
    return DStorageFile{
        _impl.get(),
        _impl->pin_dstorage_memory(const_cast<void *>(ptr), size_bytes,
                                   DStorageHostMemoryUsage::Upload),
        DStorageFileAccess::ReadOnly};
}

DStorageHostMemory Device::allocate_dstorage_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    auto info = _impl->allocate_dstorage_host_memory(size_bytes, option);
    return DStorageHostMemory{_impl.get(), info, option.usage};
}

bool Device::supports_dstorage_compression(DStorageCompression algorithm) const noexcept {
    auto index = to_underlying(algorithm);
    if (index >= 32u) { return false; }
    return (_impl->query_dstorage_capabilities().supported_compressions &
            (1u << index)) != 0u;
}

void Device::dstorage_compress(const void *data, size_t size_bytes,
                               DStorageCompression algorithm,
                               DStorageCompressionQuality quality,
                               luisa::vector<std::byte> &result) noexcept {
    _impl->dstorage_compress(data, size_bytes, algorithm, quality, result);
}

luisa::unique_ptr<DStorageCompressor> Device::create_dstorage_compressor(
    DStorageCompression algorithm, DStorageCompressionQuality quality,
    uint32_t threads) noexcept {
    return _impl->create_dstorage_compressor(algorithm, quality, threads);
}

DStorageFileInfo Device::query_dstorage_file_info(const DStorageFile &file) const noexcept {
    if (!file) { return {}; }
    auto info = _impl->query_dstorage_file_info(file.handle());
    // The frontend's shared control block is authoritative for the logical
    // values, so every wrapper copy of one handle reports the same access, size
    // and growth state on every backend.
    info.access = file.access();
    info.committed_logical_size = file.size_bytes();
    info.reserved_size = file.reserved_size_bytes();
    info.growth_failed = file.growth_failed();
    return info;
}

}// namespace luisa::compute

// ---------------------------------------------------------------------------
// Out-of-line definitions of the non-template frontend values declared in
// `include/luisa/runtime/dstorage.h`.
// ---------------------------------------------------------------------------

namespace luisa::compute {

[[nodiscard]] bool luisa::compute::DStorageFileControl::Reservation::ok() const noexcept { return status == Status::Ok; }

[[nodiscard]] bool luisa::compute::DStorageFileControl::Reservation::extends_frontier() const noexcept {
    return frontier_after > previous_reserved_size;
}

[[nodiscard]] size_t luisa::compute::DStorageFileControl::Reservation::fill_begin_bytes() const noexcept {
    return previous_reserved_size;
}

[[nodiscard]] size_t luisa::compute::DStorageFileControl::Reservation::fill_end_bytes() const noexcept { return frontier_after; }

[[nodiscard]] size_t luisa::compute::DStorageFileControl::Reservation::fill_size_bytes() const noexcept {
    if (!extends_frontier()) { return 0u; }
    auto begin = fill_begin_bytes();
    auto end = fill_end_bytes();
    // The data range covers [offset_bytes, data_end_bytes), which may sit
    // inside, before or after the gap; subtract the overlap.
    auto overlap_begin = offset_bytes > begin ? offset_bytes : begin;
    auto overlap_end = data_end_bytes < end ? data_end_bytes : end;
    auto overlap = overlap_end > overlap_begin ? overlap_end - overlap_begin : 0u;
    return (end - begin) - overlap;
}

luisa::compute::DStorageFileControl::DStorageFileControl(uint64_t handle, DStorageFileAccess access,
                                                         size_t committed_size) noexcept
    : _handle{handle}, _access{access},
      _committed_size{committed_size}, _reserved_size{committed_size} {}

[[nodiscard]] uint64_t luisa::compute::DStorageFileControl::handle() const noexcept { return _handle; }

[[nodiscard]] DStorageFileAccess luisa::compute::DStorageFileControl::access() const noexcept { return _access; }

[[nodiscard]] bool luisa::compute::DStorageFileControl::readable() const noexcept {
    return dstorage_file_access_readable(_access);
}

[[nodiscard]] bool luisa::compute::DStorageFileControl::writable() const noexcept {
    return dstorage_file_access_writable(_access);
}

[[nodiscard]] size_t luisa::compute::DStorageFileControl::committed_size() const noexcept {
    return _committed_size.load(std::memory_order_acquire);
}

[[nodiscard]] size_t luisa::compute::DStorageFileControl::reserved_size() const noexcept {
    return _reserved_size.load(std::memory_order_acquire);
}

[[nodiscard]] bool luisa::compute::DStorageFileControl::growth_failed() const noexcept {
    return _growth_failed.load(std::memory_order_acquire);
}

[[nodiscard]] luisa::compute::DStorageFileControl::Reservation luisa::compute::DStorageFileControl::reserve_positioned(
    size_t offset_bytes, size_t required_bytes) noexcept {
    return _reserve(offset_bytes, required_bytes, false);
}

[[nodiscard]] luisa::compute::DStorageFileControl::Reservation luisa::compute::DStorageFileControl::reserve_append(size_t required_bytes) noexcept {
    return _reserve(0u, required_bytes, true);
}

[[nodiscard]] bool luisa::compute::DStorageFileControl::commit(size_t frontier_after) noexcept {
    LUISA_ASSERT(frontier_after <= reserved_size(),
                 "DStorage growth commit of {} byte(s) exceeds the reserved "
                 "frontier of {} byte(s).",
                 frontier_after, reserved_size());
    auto current = _committed_size.load(std::memory_order_acquire);
    while (current < frontier_after) {
        if (_committed_size.compare_exchange_weak(current, frontier_after,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

void luisa::compute::DStorageFileControl::report_growth_failure() noexcept {
    _growth_failed.store(true, std::memory_order_release);
}

[[nodiscard]] luisa::compute::DStorageFileControl::Reservation luisa::compute::DStorageFileControl::_reserve(size_t offset_bytes, size_t required_bytes,
                                                                                                             bool append) noexcept {
    Reservation reservation{};
    if (growth_failed()) {
        reservation.status = Reservation::Status::GrowthFailed;
        return reservation;
    }
    auto old = _reserved_size.load(std::memory_order_acquire);
    while (true) {
        // An append writes at the current frontier, so its data range starts
        // there; a positioned grow keeps the caller's offset.
        auto begin = append ? old : offset_bytes;
        if (begin > std::numeric_limits<size_t>::max() - required_bytes) {
            reservation.status = Reservation::Status::Overflow;
            return reservation;
        }
        auto data_end = begin + required_bytes;
        auto frontier = old > data_end ? old : data_end;
        if (_reserved_size.compare_exchange_weak(old, frontier,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
            reservation.status = Reservation::Status::Ok;
            reservation.offset_bytes = begin;
            reservation.previous_reserved_size = old;
            reservation.frontier_after = frontier;
            reservation.data_end_bytes = data_end;
            return reservation;
        }
    }
}

luisa::compute::DStorageFileView::DStorageFileView(uint64_t handle,
                                                   size_t offset_bytes,
                                                   size_t size_bytes,
                                                   bool is_pinned_memory,
                                                   DStorageFileAccess access,
                                                   luisa::shared_ptr<DStorageFileControl> file_control) noexcept
    : _handle{handle},
      _offset_bytes{offset_bytes},
      _size_bytes{size_bytes},
      _is_pinned_memory{is_pinned_memory},
      _access{access},
      _file_control{std::move(file_control)} {}

[[nodiscard]] uint64_t luisa::compute::DStorageFileView::handle() const noexcept { return _handle; }

[[nodiscard]] size_t luisa::compute::DStorageFileView::offset_bytes() const noexcept { return _offset_bytes; }

[[nodiscard]] size_t luisa::compute::DStorageFileView::size_bytes() const noexcept { return _size_bytes; }

[[nodiscard]] bool luisa::compute::DStorageFileView::is_pinned_memory() const noexcept { return _is_pinned_memory; }

[[nodiscard]] DStorageFileAccess luisa::compute::DStorageFileView::access() const noexcept { return _access; }

[[nodiscard]] bool luisa::compute::DStorageFileView::is_writable() const noexcept {
    return dstorage_file_access_writable(_access);
}

[[nodiscard]] luisa::shared_ptr<DStorageFileControl> const &luisa::compute::DStorageFileView::file_control() const noexcept { return _file_control; }

[[nodiscard]] DStorageFileView luisa::compute::DStorageFileView::subview(size_t offset_bytes, size_t size_bytes) const noexcept {
    LUISA_ASSERT(offset_bytes <= _size_bytes, "Offset out of range.");
    LUISA_ASSERT(size_bytes <= _size_bytes - offset_bytes, "Size out of range.");
    return DStorageFileView{_handle, _offset_bytes + offset_bytes,
                            size_bytes, _is_pinned_memory, _access,
                            _file_control};
}

[[nodiscard]] DStorageReadCommand::Source luisa::compute::DStorageFileView::_dstorage_source() const noexcept {
    DStorageReadCommand::Source source;
    if (_is_pinned_memory) {
        source = DStorageReadCommand::MemorySource{
            .handle = handle(),
            .offset_bytes = offset_bytes(),
            .size_bytes = size_bytes(),
        };
    } else {
        source = DStorageReadCommand::FileSource{
            .handle = handle(),
            .offset_bytes = offset_bytes(),
            .size_bytes = size_bytes(),
        };
    }
    return source;
}

[[nodiscard]] size_t luisa::compute::DStorageFileView::_clamp_destination_size(size_t destination_bytes,
                                                                               DStorageCompression compression) const noexcept {
    if (compression != DStorageCompression::None) { return destination_bytes; }
    auto source = size_bytes();
    return destination_bytes < source ? destination_bytes : source;
}

[[nodiscard]] DStorageReadCommand::Request luisa::compute::DStorageFileView::request_for(void *data, size_t size,
                                                                                         DStorageCompression compression) const noexcept {
    return DStorageReadCommand::Request{DStorageReadCommand::MemoryRequest{
        .data = data,
        .size_bytes = _clamp_destination_size(size, compression)}};
}

[[nodiscard]] luisa::unique_ptr<DStorageReadCommand> luisa::compute::DStorageFileView::copy_to(void *data, size_t size,
                                                                                               DStorageCompression compression) const noexcept {
    return luisa::make_unique<DStorageReadCommand>(
        _dstorage_source(),
        request_for(data, size, compression),
        compression);
}

[[nodiscard]] DStorageReadCommand::Source luisa::compute::DStorageFileView::dstorage_source() const noexcept { return _dstorage_source(); }

[[nodiscard]] DStorageReadCommand::Request luisa::compute::DStorageFileView::_make_texture_request(
    uint64_t handle, uint32_t level, PixelStorage storage,
    uint3 offset, uint3 size, DStorageTextureLayout layout,
    uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes) noexcept {
    return DStorageReadCommand::Request{DStorageReadCommand::TextureRequest{
        .handle = handle,
        .level = level,
        .storage = storage,
        .offset = {offset.x, offset.y, offset.z},
        .size = {size.x, size.y, size.z},
        .layout = layout,
        .row_pitch_bytes = row_pitch_bytes,
        .slice_pitch_bytes = slice_pitch_bytes}};
}

void luisa::compute::DStorageFileView::_check_texture_source(PixelStorage storage, uint3 size,
                                                             DStorageCompression compression) const noexcept {
    _check_texture_source(storage, size, DStorageTextureLayout::RowPitchAligned256,
                          0u, 0u, compression);
}

void luisa::compute::DStorageFileView::_check_texture_source(PixelStorage storage, uint3 size,
                                                             DStorageTextureLayout layout,
                                                             uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes,
                                                             DStorageCompression compression) const noexcept {
    if (compression != DStorageCompression::None) { return; }// source is compressed
    auto required = dstorage_texture_source_size(
        storage, size, layout, row_pitch_bytes, slice_pitch_bytes);
    if (size_bytes() < required) [[unlikely]] {
        LUISA_WARNING(
            "DStorage texture request: source view of {} byte(s) is smaller "
            "than the {} source layout of {} byte(s); the transfer will be "
            "truncated. Lay out texture sources with "
            "dstorage_texture_row_pitch()/dstorage_texture_source_size().",
            size_bytes(),
            layout == DStorageTextureLayout::Tight  ? "tight" :
            layout == DStorageTextureLayout::Custom ? "custom-pitch" :
                                                      "256-byte-pitch-aligned",
            required);
    }
}

void luisa::compute::DStorageDeviceView::_set_source(DStorageWriteCommand::Source source) noexcept {
    _source = std::move(source);
    // The same checked size/layout contract the write plan applies: a tile/mip
    // or pitch product that does not fit in `size_t`, or a layout that cannot
    // describe the bytes, must never become a small, believable `_required_bytes`
    // before validation/dispatch sees it.  A manually built command reports the
    // same conditions through `DStorageWriteCommand::source_size_overflow()` and
    // the plan's own reject.
    size_t required = 0u;
    if (auto reject = dstorage_check_write_source(_source, required);
        reject != DStorageWriteReject::None) [[unlikely]] {
        LUISA_ERROR("DStorage device view source is invalid: {}.",
                    dstorage_write_reject_name(reject));
    }
    _required_bytes = required;
}

[[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> luisa::compute::DStorageDeviceView::_make(
    DStorageWriteCommand::Destination destination) const noexcept {
    return luisa::make_unique<DStorageWriteCommand>(
        _source, std::move(destination), _texture_download_mode, _flags);
}

luisa::compute::DStorageDeviceView::DStorageDeviceView() noexcept
    : _source{DStorageWriteCommand::BufferSource{}} {}

[[nodiscard]] DStorageWriteCommand::Source const &luisa::compute::DStorageDeviceView::source() const noexcept { return _source; }

[[nodiscard]] size_t luisa::compute::DStorageDeviceView::required_destination_size_bytes() const noexcept {
    return _required_bytes;
}

[[nodiscard]] bool luisa::compute::DStorageDeviceView::is_sparse_tiles() const noexcept {
    return luisa::holds_alternative<DStorageWriteCommand::SparseTileSource>(_source);
}

[[nodiscard]] DStorageSparseTileLayout const &luisa::compute::DStorageDeviceView::sparse_layout() const noexcept {
    return _sparse_layout;
}

[[nodiscard]] DStorageTextureDownloadMode luisa::compute::DStorageDeviceView::texture_download_mode() const noexcept {
    return _texture_download_mode;
}

void luisa::compute::DStorageDeviceView::set_texture_download_mode(DStorageTextureDownloadMode mode) noexcept {
    _texture_download_mode = mode;
}

[[nodiscard]] DStorageWriteFlags luisa::compute::DStorageDeviceView::flags() const noexcept { return _flags; }

void luisa::compute::DStorageDeviceView::set_flags(DStorageWriteFlags flags) noexcept { _flags = flags; }

void luisa::compute::DStorageDeviceView::set_flush_on_completion(bool flush) noexcept {
    auto bits = to_underlying(_flags);
    auto bit = to_underlying(DStorageWriteFlags::FlushOnCompletion);
    _flags = static_cast<DStorageWriteFlags>(flush ? (bits | bit) : (bits & ~bit));
}

[[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> luisa::compute::DStorageDeviceView::copy_to(
    DStorageHostMemory &memory) const noexcept {
    return copy_to(static_cast<DStorageHostMemory const &>(memory));
}

[[nodiscard]] DStorageWriteCommand::Source luisa::compute::DStorageDeviceView::_make_texture_region_source(
    uint64_t handle, uint32_t level, PixelStorage storage, uint3 offset,
    uint3 size, DStorageTextureLayout layout, uint32_t row_pitch_bytes,
    uint32_t slice_pitch_bytes) noexcept {
    LUISA_ASSERT(!(layout != DStorageTextureLayout::Custom &&
                   (row_pitch_bytes != 0u || slice_pitch_bytes != 0u)),
                 "Explicit pitches are only meaningful for "
                 "DStorageTextureLayout::Custom.");
    return DStorageWriteCommand::TextureSource{
        .handle = handle,
        .level = level,
        .storage = storage,
        .offset = {offset.x, offset.y, offset.z},
        .size = {size.x, size.y, size.z},
        .layout = layout,
        .row_pitch_bytes = row_pitch_bytes,
        .slice_pitch_bytes = slice_pitch_bytes};
}

void luisa::compute::DStorageDeviceView::_set_sparse_source(DStorageReadCommand::SparseTileRequest request,
                                                            uint3 tile_shape, size_t tile_size_bytes) noexcept {
    // The output stride of one tile is the *resource's own* tile size, which the
    // caller reads from `SparseImage::tile_size_bytes()` /
    // `SparseVolume::tile_size_bytes()`: 64 KiB on DX and the driver-reported
    // sparse block size on Vulkan.  A resource that reports no tile size cannot
    // describe a packed output, so the historical 64 KiB contract is kept (and
    // the backend then has to match it or reject the request).
    if (tile_size_bytes == 0u) { tile_size_bytes = dstorage_sparse_tile_size; }
    _set_source(DStorageWriteCommand::SparseTileSource{
        .request = request,
        .tile_shape = {tile_shape.x, tile_shape.y, tile_shape.z},
        .tile_size_bytes = tile_size_bytes});
    _sparse_layout = DStorageSparseTileLayout{
        .storage = request.storage,
        .mip_level = request.level,
        .tile_shape = tile_shape,
        .tile_size_bytes = tile_size_bytes,
        .tile_offset = {request.tile_offset[0], request.tile_offset[1],
                        request.tile_offset[2]},
        .tile_count = {request.tile_count[0], request.tile_count[1],
                       request.tile_count[2]}};
}

luisa::compute::DStorageFile::DStorageFile(DStorageFile &&file,
                                           luisa::shared_ptr<DStorageFileControl> control) noexcept
    : Resource{std::move(file)},
      _control{std::move(control)} {}

luisa::compute::DStorageFile::DStorageFile(DeviceInterface *device,
                                           const DStorageFileCreationInfo &info) noexcept
    : Resource{device, Tag::DSTORAGE_FILE, info},
      _control{luisa::make_shared<DStorageFileControl>(
          info.handle, info.access, info.size_bytes)} {}

luisa::compute::DStorageFile::DStorageFile(DeviceInterface *device,
                                           const DStorageFileCreationInfo &info,
                                           DStorageFileAccess access) noexcept
    : Resource{device, Tag::DSTORAGE_FILE, info},
      _control{luisa::make_shared<DStorageFileControl>(
          info.handle, access, info.size_bytes)} {}

luisa::compute::DStorageFile::DStorageFile(DeviceInterface *device,
                                           const DStoragePinnedMemoryInfo &info) noexcept
    : Resource{device, Tag::DSTORAGE_PINNED_MEMORY, info},
      _control{luisa::make_shared<DStorageFileControl>(
          info.handle, DStorageFileAccess::ReadOnly, info.size_bytes)} {}

luisa::compute::DStorageFile::DStorageFile(DeviceInterface *device,
                                           const DStoragePinnedMemoryInfo &info,
                                           DStorageFileAccess access) noexcept
    : Resource{device, Tag::DSTORAGE_PINNED_MEMORY, info},
      _control{luisa::make_shared<DStorageFileControl>(
          info.handle, access, info.size_bytes)} {}

luisa::compute::DStorageFile::DStorageFile(const DStorageFile &rhs) noexcept
    : Resource{rhs}, _control{rhs._control} {}

luisa::compute::DStorageFile::DStorageFile(DStorageFile &&rhs) noexcept
    : DStorageFile{std::move(rhs), rhs._control} {}

DStorageFile &luisa::compute::DStorageFile::operator=(DStorageFile const &rhs) noexcept {
    if (this != &rhs) [[likely]] {
        Resource::operator=(rhs);
        _control = rhs._control;
    }
    return *this;
}

DStorageFile &luisa::compute::DStorageFile::operator=(DStorageFile &&rhs) noexcept {
    if (this != &rhs) [[likely]] {
        // the proxy move constructor above keeps the payload of `rhs` readable
        // until it has been handed over, so read it before the base assignment
        auto control = rhs._control;
        Resource::operator=(std::move(rhs));
        _control = std::move(control);
    }
    return *this;
}

luisa::compute::DStorageFile::~DStorageFile() noexcept { _release(); }

[[nodiscard]] size_t luisa::compute::DStorageFile::size_bytes() const noexcept {
    return _control->committed_size();
}

[[nodiscard]] size_t luisa::compute::DStorageFile::reserved_size_bytes() const noexcept {
    return _control->reserved_size();
}

[[nodiscard]] DStorageFileAccess luisa::compute::DStorageFile::access() const noexcept { return _control->access(); }

[[nodiscard]] bool luisa::compute::DStorageFile::is_writable() const noexcept { return _control->writable(); }

[[nodiscard]] bool luisa::compute::DStorageFile::is_readable() const noexcept { return _control->readable(); }

[[nodiscard]] bool luisa::compute::DStorageFile::growth_failed() const noexcept { return _control->growth_failed(); }

[[nodiscard]] bool luisa::compute::DStorageFile::is_pinned_memory() const noexcept {
    return tag() == Tag::DSTORAGE_PINNED_MEMORY;
}

[[nodiscard]] luisa::shared_ptr<DStorageFileControl> const &luisa::compute::DStorageFile::control() const noexcept { return _control; }

[[nodiscard]] DStorageFileView luisa::compute::DStorageFile::view(size_t offset_bytes) const noexcept {
    auto committed = size_bytes();
    LUISA_ASSERT(offset_bytes <= committed, "Offset exceeds file size.");
    return DStorageFileView{*this}.subview(offset_bytes, committed - offset_bytes);
}

[[nodiscard]] DStorageFileView luisa::compute::DStorageFile::view(size_t offset_bytes, size_t size_bytes) const noexcept {
    return DStorageFileView{*this}.subview(offset_bytes, size_bytes);
}

[[nodiscard]] luisa::unique_ptr<DStorageReadCommand> luisa::compute::DStorageFile::copy_to(void *data, size_t size,
                                                                                           DStorageCompression compression) const noexcept {
    return view().copy_to(data, size, compression);
}

[[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> luisa::compute::DStorageFile::copy_from(
    DStorageDeviceView const &source) const noexcept {
    return source.copy_to(*this);
}

void luisa::compute::DStorageFile::destroy() noexcept {
    if (handle() != invalid_resource_handle) {
        if (tag() == Tag::DSTORAGE_FILE) {
            device()->close_dstorage_file(handle());
        } else {
            device()->unpin_dstorage_memory(handle());
        }
    }
}

luisa::compute::DStorageHostMemory::DStorageHostMemory(DStorageHostMemory &&mem,
                                                       void *host_ptr,
                                                       size_t size_bytes,
                                                       DStorageHostMemoryUsage usage) noexcept
    : Resource{std::move(mem)},
      _host_ptr{host_ptr}, _size_bytes{size_bytes},
      _usage{usage} {}

luisa::compute::DStorageHostMemory::DStorageHostMemory(DeviceInterface *device,
                                                       const DStorageHostMemoryInfo &info) noexcept
    : Resource{device, Tag::DSTORAGE_PINNED_MEMORY, info},
      _host_ptr{info.host_ptr}, _size_bytes{info.size_bytes} {}

luisa::compute::DStorageHostMemory::DStorageHostMemory(DeviceInterface *device,
                                                       const DStorageHostMemoryInfo &info,
                                                       DStorageHostMemoryUsage usage) noexcept
    : Resource{device, Tag::DSTORAGE_PINNED_MEMORY, info},
      _host_ptr{info.host_ptr}, _size_bytes{info.size_bytes},
      _usage{usage} {}

luisa::compute::DStorageHostMemory::DStorageHostMemory(const DStorageHostMemory &rhs) noexcept
    : Resource{rhs}, _host_ptr{rhs._host_ptr}, _size_bytes{rhs._size_bytes},
      _usage{rhs._usage} {}

luisa::compute::DStorageHostMemory::DStorageHostMemory(DStorageHostMemory &&rhs) noexcept
    : DStorageHostMemory{std::move(rhs), rhs._host_ptr,
                         rhs._size_bytes, rhs._usage} {}

DStorageHostMemory &luisa::compute::DStorageHostMemory::operator=(DStorageHostMemory const &rhs) noexcept {
    if (this != &rhs) [[likely]] {
        Resource::operator=(rhs);
        _host_ptr = rhs._host_ptr;
        _size_bytes = rhs._size_bytes;
        _usage = rhs._usage;
    }
    return *this;
}

DStorageHostMemory &luisa::compute::DStorageHostMemory::operator=(DStorageHostMemory &&rhs) noexcept {
    if (this != &rhs) [[likely]] {
        auto host_ptr = rhs._host_ptr;
        auto size_bytes = rhs._size_bytes;
        auto usage = rhs._usage;
        Resource::operator=(std::move(rhs));
        _host_ptr = host_ptr;
        _size_bytes = size_bytes;
        _usage = usage;
    }
    return *this;
}

luisa::compute::DStorageHostMemory::~DStorageHostMemory() noexcept { _release(); }

[[nodiscard]] void *luisa::compute::DStorageHostMemory::data() noexcept { return _host_ptr; }

[[nodiscard]] const void *luisa::compute::DStorageHostMemory::data() const noexcept { return _host_ptr; }

[[nodiscard]] size_t luisa::compute::DStorageHostMemory::size_bytes() const noexcept { return _size_bytes; }

[[nodiscard]] DStorageHostMemoryUsage luisa::compute::DStorageHostMemory::usage() const noexcept { return _usage; }

[[nodiscard]] bool luisa::compute::DStorageHostMemory::is_upload_source() const noexcept {
    return dstorage_host_memory_is_upload_source(_usage);
}

[[nodiscard]] bool luisa::compute::DStorageHostMemory::is_download_destination() const noexcept {
    return dstorage_host_memory_is_cpu_readable(_usage);
}

[[nodiscard]] DStorageFileAccess luisa::compute::DStorageHostMemory::access() const noexcept {
    return dstorage_host_memory_access(_usage);
}

[[nodiscard]] luisa::span<std::byte> luisa::compute::DStorageHostMemory::span() noexcept {
    return luisa::span<std::byte>{static_cast<std::byte *>(_host_ptr), _size_bytes};
}

[[nodiscard]] luisa::span<const std::byte> luisa::compute::DStorageHostMemory::span() const noexcept {
    return luisa::span<const std::byte>{static_cast<const std::byte *>(_host_ptr), _size_bytes};
}

[[nodiscard]] DStorageFileView luisa::compute::DStorageHostMemory::view(size_t offset_bytes) const noexcept {
    _check_upload_source();
    LUISA_ASSERT(offset_bytes <= _size_bytes, "Offset exceeds host memory size.");
    return view(offset_bytes, _size_bytes - offset_bytes);
}

[[nodiscard]] DStorageFileView luisa::compute::DStorageHostMemory::view(size_t offset_bytes, size_t size_bytes) const noexcept {
    _check_upload_source();
    LUISA_ASSERT(offset_bytes <= _size_bytes &&
                     size_bytes <= _size_bytes - offset_bytes,
                 "Offset exceeds host memory size.");
    // `DStorageHostMemory` is a friend of `DStorageFileView`, so the private
    // (handle, offset, size, is_pinned_memory, access) constructor is reachable
    // here; the access records whether the range may also be a destination.
    return DStorageFileView{handle(), offset_bytes, size_bytes, true, access()};
}

[[nodiscard]] luisa::unique_ptr<DStorageReadCommand> luisa::compute::DStorageHostMemory::copy_to(void *data, size_t size,
                                                                                                 DStorageCompression compression) const noexcept {
    _check_upload_source();
    return view().copy_to(data, size, compression);
}

[[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> luisa::compute::DStorageHostMemory::copy_from(
    DStorageDeviceView const &source) const noexcept {
    return source.copy_to(*this);
}

void luisa::compute::DStorageHostMemory::_check_upload_source() const noexcept {
    LUISA_ASSERT(is_upload_source(),
                 "DStorageHostMemory of {} usage cannot be a MemorySource; only "
                 "Upload and Bidirectional ranges may be read.",
                 dstorage_host_memory_usage_name(_usage));
}

void luisa::compute::DStorageHostMemory::destroy() noexcept {
    if (handle() != invalid_resource_handle) {
        device()->free_dstorage_host_memory(handle());
    }
}

void luisa::compute::DStorageReadBatchBuilder::_push(const DStorageFileView &view,
                                                     DStorageReadCommand::Request request,
                                                     DStorageCompression compression) {
    _requests.emplace_back(DStorageReadDesc{
        view.dstorage_source(), std::move(request), compression});
}

void luisa::compute::DStorageReadBatchBuilder::reserve(size_t n) { _requests.reserve(n); }

void luisa::compute::DStorageReadBatchBuilder::set_unordered(bool unordered) noexcept {
    auto bits = to_underlying(_flags);
    auto bit = to_underlying(DStorageBatchFlags::UnorderedDestinations);
    _flags = static_cast<DStorageBatchFlags>(unordered ? (bits | bit) : (bits & ~bit));
}

void luisa::compute::DStorageReadBatchBuilder::set_flags(DStorageBatchFlags flags) noexcept { _flags = flags; }

void luisa::compute::DStorageReadBatchBuilder::set_tag(uint64_t tag) noexcept { _tag = tag; }

[[nodiscard]] DStorageBatchFlags luisa::compute::DStorageReadBatchBuilder::flags() const noexcept { return _flags; }

[[nodiscard]] uint64_t luisa::compute::DStorageReadBatchBuilder::tag() const noexcept { return _tag; }

[[nodiscard]] size_t luisa::compute::DStorageReadBatchBuilder::size() const noexcept { return _requests.size(); }

[[nodiscard]] bool luisa::compute::DStorageReadBatchBuilder::empty() const noexcept { return _requests.empty(); }

void luisa::compute::DStorageReadBatchBuilder::clear() noexcept { _requests.clear(); }

[[nodiscard]] luisa::unique_ptr<DStorageReadBatchCommand> luisa::compute::DStorageReadBatchBuilder::build() noexcept {
    auto requests = std::move(_requests);
    _requests.clear();
    return luisa::make_unique<DStorageReadBatchCommand>(
        std::move(requests), _flags, _tag);
}

void luisa::compute::DStorageWriteBatchBuilder::_push(DStorageDeviceView const &source,
                                                      DStorageWriteCommand::Destination destination) {
    _requests.emplace_back(DStorageWriteDesc{
        source.source(), std::move(destination),
        source.texture_download_mode(), source.flags()});
}

void luisa::compute::DStorageWriteBatchBuilder::reserve(size_t n) { _requests.reserve(n); }

void luisa::compute::DStorageWriteBatchBuilder::clear() noexcept { _requests.clear(); }

void luisa::compute::DStorageWriteBatchBuilder::set_tag(uint64_t tag) noexcept { _tag = tag; }

void luisa::compute::DStorageWriteBatchBuilder::set_flags(DStorageWriteBatchFlags flags) noexcept { _flags = flags; }

void luisa::compute::DStorageWriteBatchBuilder::set_unordered(bool unordered) noexcept {
    auto bits = to_underlying(_flags);
    auto bit = to_underlying(DStorageWriteBatchFlags::UnorderedDestinations);
    _flags = static_cast<DStorageWriteBatchFlags>(unordered ? (bits | bit) : (bits & ~bit));
}

void luisa::compute::DStorageWriteBatchBuilder::set_flush_on_completion(bool flush) noexcept {
    auto bits = to_underlying(_flags);
    auto bit = to_underlying(DStorageWriteBatchFlags::FlushOnCompletion);
    _flags = static_cast<DStorageWriteBatchFlags>(flush ? (bits | bit) : (bits & ~bit));
}

[[nodiscard]] DStorageWriteBatchFlags luisa::compute::DStorageWriteBatchBuilder::flags() const noexcept { return _flags; }

[[nodiscard]] uint64_t luisa::compute::DStorageWriteBatchBuilder::tag() const noexcept { return _tag; }

[[nodiscard]] size_t luisa::compute::DStorageWriteBatchBuilder::size() const noexcept { return _requests.size(); }

[[nodiscard]] bool luisa::compute::DStorageWriteBatchBuilder::empty() const noexcept { return _requests.empty(); }

void luisa::compute::DStorageWriteBatchBuilder::add_positioned(size_t offset_bytes, DStorageDeviceView const &source,
                                                               DStorageFile const &file) {
    LUISA_ASSERT(!file.is_pinned_memory(),
                 "Positioned growth applies only to OS files; a pinned-memory "
                 "DStorageFile is a fixed memory destination.");
    _push(source, detail::dstorage_growing_file_destination(
                      file, offset_bytes,
                      source.required_destination_size_bytes()));
}

void luisa::compute::DStorageWriteBatchBuilder::add(DStorageDeviceView const &source, DStorageFile const &file) {
    add_positioned(0u, source, file);
}

void luisa::compute::DStorageWriteBatchBuilder::add_fixed(DStorageDeviceView const &source, DStorageFileView const &view) {
    _push(source, detail::dstorage_fixed_file_destination(
                      view, source.required_destination_size_bytes()));
}

void luisa::compute::DStorageWriteBatchBuilder::add_memory(DStorageDeviceView const &source, DStorageHostMemory const &memory) {
    _push(source, detail::dstorage_host_memory_destination(
                      memory, source.required_destination_size_bytes()));
}

void luisa::compute::DStorageWriteBatchBuilder::add_raw(DStorageDeviceView const &source, void *data, size_t size_bytes) {
    _push(source, detail::dstorage_raw_memory_destination(
                      data, size_bytes, source.required_destination_size_bytes()));
}

[[nodiscard]] luisa::shared_ptr<DStorageAppendReceipt> luisa::compute::DStorageWriteBatchBuilder::add_append(
    DStorageDeviceView const &source, DStorageFile const &file) {
    LUISA_ASSERT(file.is_writable(),
                 "DStorage append destination was opened {}; appending needs "
                 "WriteOnly or ReadWrite access.",
                 dstorage_file_access_name(file.access()));
    LUISA_ASSERT(!file.is_pinned_memory(),
                 "Append applies only to OS files; a pinned-memory DStorageFile "
                 "is a fixed memory destination.");
    // Same growth-failure gate as `DStorageFile::append_from()`: a poisoned
    // handle must not accept another append through the batch path either.
    LUISA_ASSERT(!file.growth_failed(),
                 "Growth of this DStorageFile already failed; recreate it with "
                 "create_file() before appending again.");
    auto receipt = luisa::make_shared<DStorageAppendReceipt>(
        source.required_destination_size_bytes());
    _push(source, DStorageWriteCommand::Destination{
                      DStorageWriteCommand::AppendFileDestination{
                          .handle = file.handle(),
                          .size_bytes = receipt->size_bytes(),
                          .receipt = receipt,
                          .control = file.control()}});
    return receipt;
}

[[nodiscard]] luisa::unique_ptr<DStorageWriteBatchCommand> luisa::compute::DStorageWriteBatchBuilder::build() noexcept {
    auto requests = std::move(_requests);
    _requests.clear();
    return luisa::make_unique<DStorageWriteBatchCommand>(
        std::move(requests), _flags, _tag);
}

luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
    DStorageFile const &file) const noexcept {
    if (file.is_pinned_memory()) {
        // A pinned handle is always a fixed memory destination; growth on it is
        // rejected (see `DStorageFile::copy_from(offset, ...)` / `append_from`).
        return _make(detail::dstorage_host_memory_destination_from_file(
            file, required_destination_size_bytes()));
    }
    return _make(detail::dstorage_growing_file_destination(
        file, 0u, required_destination_size_bytes()));
}

luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
    DStorageFileView const &view) const noexcept {
    return _make(detail::dstorage_fixed_file_destination(
        view, required_destination_size_bytes()));
}

luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
    DStorageHostMemory const &memory) const noexcept {
    return _make(detail::dstorage_host_memory_destination(
        memory, required_destination_size_bytes()));
}

luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
    void *data, size_t size_bytes) const noexcept {
    return _make(detail::dstorage_raw_memory_destination(
        data, size_bytes, required_destination_size_bytes()));
}

luisa::unique_ptr<DStorageWriteCommand> DStorageFileView::copy_from(
    DStorageDeviceView const &source) const noexcept {
    return source.copy_to(*this);
}

luisa::unique_ptr<DStorageWriteCommand> DStorageFile::copy_from(
    size_t offset_bytes, DStorageDeviceView const &source) const noexcept {
    LUISA_ASSERT(!is_pinned_memory(),
                 "Positioned growth applies only to OS files; a pinned-memory "
                 "DStorageFile is a fixed memory destination.");
    return luisa::make_unique<DStorageWriteCommand>(
        source.source(),
        detail::dstorage_growing_file_destination(
            *this, offset_bytes, source.required_destination_size_bytes()),
        source.texture_download_mode(), source.flags());
}

DStorageAppendRequest DStorageFile::append_from(
    DStorageDeviceView const &source) const noexcept {
    LUISA_ASSERT(is_writable(),
                 "DStorage append destination was opened {}; appending needs "
                 "WriteOnly or ReadWrite access.",
                 dstorage_file_access_name(access()));
    LUISA_ASSERT(!is_pinned_memory(),
                 "Append applies only to OS files; a pinned-memory DStorageFile is "
                 "a fixed memory destination.");
    LUISA_ASSERT(!growth_failed(),
                 "Growth of this DStorageFile already failed; recreate it with "
                 "create_file() before appending again.");
    auto receipt = luisa::make_shared<DStorageAppendReceipt>(
        source.required_destination_size_bytes());
    auto command = luisa::make_unique<DStorageWriteCommand>(
        source.source(),
        DStorageWriteCommand::Destination{
            DStorageWriteCommand::AppendFileDestination{
                .handle = handle(),
                .size_bytes = receipt->size_bytes(),
                .receipt = receipt,
                // Keep the frontend control block (growth/commit state) alive
                // through backend completion, independently of the wrappers.
                .control = control()}},
        source.texture_download_mode(), source.flags());
    return DStorageAppendRequest{std::move(command), std::move(receipt)};
}
}// namespace luisa::compute
