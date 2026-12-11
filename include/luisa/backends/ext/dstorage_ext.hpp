#pragma once

#include <atomic>
#include <limits>

#include <luisa/core/logging.h>

#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/sparse_image.h>
#include <luisa/runtime/sparse_volume.h>
#include <luisa/runtime/buffer.h>

#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/backends/ext/dstorage_cmd.h>
#include <luisa/backends/ext/dstorage_write_plan.h>

namespace luisa::compute {

class DStorageHostMemory;
class DStorageReadBatchBuilder;
class DStorageDeviceView;
class DStorageWriteBatchBuilder;

/// Mutable, shared state of one direct-storage file handle.
///
/// Access, the committed logical size, the reservation frontier and the growth
/// failure flag live here - not in a single `DStorageFile` wrapper - so every
/// wrapper copy of one handle observes the same growth, and a view continues to
/// mean the immutable snapshot it was created as.
///
/// The frontend owns these *logical* values; the backend owns the physical side
/// (preallocation, the file descriptor, the actual writes) and drives the two
/// transitions below at submission/commit time:
///
///   * `reserve_positioned()` / `reserve_append()` perform the short, atomic
///     reservation transaction of one growing operation.  It never waits for GPU
///     or file I/O and never zero-fills anything; it only advances the frontier
///     and reports the range that the operation now owns.
///   * `commit()` advances the *committed* watermark, which is what
///     `DStorageFile::size_bytes()` and new views expose.  It is a *primitive*,
///     not a scheduler: it does not wait for, observe or order other growth
///     sequences.  A backend calls it only after the operation's data, its
///     zero-fill gap and every predecessor growth sequence have finished; given
///     that call order, the watermark never exposes a byte that is not readable
///     yet.  Enforcing that predecessor order is the backend/coordinator's job
///     (phase 02); the monotone `max()` in `commit()` only prevents the watermark
///     from shrinking, it does not make a premature or out-of-order commit
///     safe.
///
/// Reservation is atomic with respect to other handles/streams sharing this
/// control block, but their relative order is submission scheduling order.
///
/// The block owns *frontend logical state only*: it does not own the OS file and
/// it does not keep a closed handle usable.  Retaining the native file through
/// the final in-flight request stays the backend's contract (see the lifetime
/// notes in `dstorage_ext_interface.h`), so a command keeps this block alive for
/// its growth/commit state, not as a substitute for the backend's handle
/// retention.
class DStorageFileControl {

public:
    /// Outcome of one reservation transaction.
    struct Reservation {
        enum class ResultCode : uint8_t {
            Ok = 0,
            /// A previous growth/append operation of this handle failed; the
            /// handle is poisoned for further growth (fixed overwrites below the
            /// committed size are still allowed).
            GrowthFailed = 1,
            /// `offset + required_bytes` overflowed; nothing was reserved.
            Overflow = 2,
        };

        ResultCode status{ResultCode::Ok};
        /// Data offset the operation writes to (the assigned offset for an
        /// append).
        size_t offset_bytes{0u};
        /// Frontier immediately before this reservation.
        size_t previous_reserved_size{0u};
        /// Frontier after it: `max(previous_reserved_size, offset + bytes)`.
        size_t frontier_after{0u};
        /// End of the actual data range (`offset + required bytes`).
        size_t data_end_bytes{0u};

        [[nodiscard]] bool ok() const noexcept { return status == ResultCode::Ok; }
        /// Whether this reservation exposed new bytes (and therefore owns a
        /// zero-fill gap).
        [[nodiscard]] bool extends_frontier() const noexcept {
            return frontier_after > previous_reserved_size;
        }
        /// First byte of the newly exposed gap (`[fill_begin, fill_end)`); always
        /// at or above the previous frontier, so an earlier reservation's bytes
        /// are never rewritten.
        [[nodiscard]] size_t fill_begin_bytes() const noexcept {
            return previous_reserved_size;
        }
        /// End of the newly exposed gap.
        [[nodiscard]] size_t fill_end_bytes() const noexcept { return frontier_after; }
        /// Bytes the reservation newly exposed (the gap minus the data range when
        /// the data lies inside it).
        [[nodiscard]] size_t fill_size_bytes() const noexcept {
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
    };

private:
    uint64_t _handle;
    DStorageFileAccess _access;
    std::atomic<size_t> _committed_size;
    std::atomic<size_t> _reserved_size;
    std::atomic<bool> _growth_failed{false};

public:
    DStorageFileControl(uint64_t handle, DStorageFileAccess access,
                        size_t committed_size) noexcept
        : _handle{handle}, _access{access},
          _committed_size{committed_size}, _reserved_size{committed_size} {}
    DStorageFileControl(DStorageFileControl const &) = delete;
    DStorageFileControl &operator=(DStorageFileControl const &) = delete;

    [[nodiscard]] uint64_t handle() const noexcept { return _handle; }
    [[nodiscard]] DStorageFileAccess access() const noexcept { return _access; }
    [[nodiscard]] bool readable() const noexcept {
        return dstorage_file_access_readable(_access);
    }
    [[nodiscard]] bool writable() const noexcept {
        return dstorage_file_access_writable(_access);
    }
    /// Committed logical size, i.e. the value `DStorageFile::size_bytes()`
    /// returns and the bound a new view may address.
    [[nodiscard]] size_t committed_size() const noexcept {
        return _committed_size.load(std::memory_order_acquire);
    }
    /// Reservation frontier, for diagnostics only: reserved bytes are not
    /// readable through a view until they commit.
    [[nodiscard]] size_t reserved_size() const noexcept {
        return _reserved_size.load(std::memory_order_acquire);
    }
    /// True once a growth/append operation of this handle failed.
    [[nodiscard]] bool growth_failed() const noexcept {
        return _growth_failed.load(std::memory_order_acquire);
    }

    /// Reserve `required_bytes` for a positioned grow at `offset_bytes`.
    [[nodiscard]] Reservation reserve_positioned(
        size_t offset_bytes, size_t required_bytes) noexcept {
        return _reserve(offset_bytes, required_bytes, false);
    }
    /// Reserve `required_bytes` at the frontier and report the assigned offset.
    [[nodiscard]] Reservation reserve_append(size_t required_bytes) noexcept {
        return _reserve(0u, required_bytes, true);
    }

    /// Advance the committed watermark to at least `frontier_after`.
    ///
    /// Monotone (`committed = max(committed, frontier)`), so an out-of-order
    /// completion never shrinks the file; `frontier_after` must already have been
    /// reserved.  This is a backend primitive, not a scheduler: it neither waits
    /// for nor sequences other growth sequences, so a backend must call it only
    /// for a growth sequence whose data, gap fill and *every predecessor* have
    /// finished.  Calling it for a later sequence whose predecessor is still in
    /// flight would expose EOF beyond an unfinished range; that ordering is plan
    /// 02's coordinator responsibility, not something this function can detect.
    /// Returns true when the watermark advanced.
    [[nodiscard]] bool commit(size_t frontier_after) noexcept {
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

    /// Poison further growth on this handle.  Already committed prefixes stay
    /// valid; the physical tail is not rolled back (there is no implicit repair).
    void report_growth_failure() noexcept {
        _growth_failed.store(true, std::memory_order_release);
    }

private:
    [[nodiscard]] Reservation _reserve(size_t offset_bytes, size_t required_bytes,
                                       bool append) noexcept {
        Reservation reservation{};
        if (growth_failed()) {
            reservation.status = Reservation::ResultCode::GrowthFailed;
            return reservation;
        }
        auto old = _reserved_size.load(std::memory_order_acquire);
        while (true) {
            // An append writes at the current frontier, so its data range starts
            // there; a positioned grow keeps the caller's offset.
            auto begin = append ? old : offset_bytes;
            if (begin > std::numeric_limits<size_t>::max() - required_bytes) {
                reservation.status = Reservation::ResultCode::Overflow;
                return reservation;
            }
            auto data_end = begin + required_bytes;
            auto frontier = old > data_end ? old : data_end;
            if (_reserved_size.compare_exchange_weak(old, frontier,
                                                     std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
                reservation.status = Reservation::ResultCode::Ok;
                reservation.offset_bytes = begin;
                reservation.previous_reserved_size = old;
                reservation.frontier_after = frontier;
                reservation.data_end_bytes = data_end;
                return reservation;
            }
        }
    }
};

/// A view into a `DStorageFile` (a file or a pinned-memory range).
///
/// `copy_to` manufactures a `DStorageReadCommand`.  For buffer and raw-memory
/// destinations the request size is clamped to the view size, so a short view
/// can never read past the end of the source.  For texture destinations the
/// source must follow the pitch-aligned layout described in
/// `luisa/backends/ext/dstorage_cmd.h` (use `dstorage_texture_row_pitch` /
/// `dstorage_texture_source_size` to lay out such data).
class DStorageFileView {

private:
    friend class DStorageHostMemory;
    friend class DStorageReadBatchBuilder;

    uint64_t _handle;
    size_t _offset_bytes;
    size_t _size_bytes;
    bool _is_pinned_memory;
    DStorageFileAccess _access{DStorageFileAccess::ReadOnly};
    /// Frontend control block of the underlying `DStorageFile` handle, or null
    /// for a host-memory view (which has no growth state).  A fixed write
    /// destination copies it, so the command keeps the access/growth state alive
    /// after every `DStorageFile` wrapper is gone.
    luisa::shared_ptr<DStorageFileControl> _file_control;

private:
    DStorageFileView(uint64_t handle,
                     size_t offset_bytes,
                     size_t size_bytes,
                     bool is_pinned_memory,
                     DStorageFileAccess access = DStorageFileAccess::ReadOnly,
                     luisa::shared_ptr<DStorageFileControl> file_control = nullptr) noexcept
        : _handle{handle},
          _offset_bytes{offset_bytes},
          _size_bytes{size_bytes},
          _is_pinned_memory{is_pinned_memory},
          _access{access},
          _file_control{std::move(file_control)} {}

public:
    explicit DStorageFileView(const DStorageFile &file) noexcept;
    DStorageFileView(const DStorageFile &file, size_t offset_bytes, size_t size_bytes) noexcept;
    /// A view over backend-allocated host memory (`allocate_host_memory()`):
    /// the handle is a pinned-memory source, so the bytes reach a backend
    /// without a caller-side copy.
    explicit DStorageFileView(const DStorageHostMemory &mem) noexcept;
    DStorageFileView(const DStorageHostMemory &mem, size_t offset_bytes, size_t size_bytes) noexcept;
    [[nodiscard]] auto handle() const noexcept { return _handle; }
    [[nodiscard]] auto offset_bytes() const noexcept { return _offset_bytes; }
    [[nodiscard]] auto size_bytes() const noexcept { return _size_bytes; }
    /// True when the range behind this view is a pinned/owned host range
    /// (`pin_memory()` / `allocate_host_memory()`) rather than an OS file.
    [[nodiscard]] bool is_pinned_memory() const noexcept { return _is_pinned_memory; }

    /// Access the underlying range was created with.  A legacy `open_file(path)`
    /// (and every legacy read-only open) yields `ReadOnly`, so existing read
    /// views keep their exact former meaning.
    [[nodiscard]] auto access() const noexcept { return _access; }
    /// Whether this view may be a write destination.  The view's offset/size are
    /// an immutable snapshot either way: a writable view never grows, only a
    /// whole `DStorageFile::copy_from()`/`append_from()` may extend EOF.
    [[nodiscard]] bool is_writable() const noexcept {
        return dstorage_file_access_writable(_access);
    }
    /// Shared frontend control block of the underlying file handle, or null for
    /// a host-memory view.  A write destination copies it so a command retains
    /// the access/growth state beyond the life of every `DStorageFile` wrapper.
    [[nodiscard]] auto const &file_control() const noexcept { return _file_control; }
    /// A zero-length subview at the very end is legal (`offset == size`).
    [[nodiscard]] auto subview(size_t offset_bytes, size_t size_bytes) const noexcept {
        LUISA_ASSERT(offset_bytes <= _size_bytes, "Offset out of range.");
        LUISA_ASSERT(size_bytes <= _size_bytes - offset_bytes, "Size out of range.");
        return DStorageFileView{_handle, _offset_bytes + offset_bytes,
                                size_bytes, _is_pinned_memory, _access,
                                _file_control};
    }

private:
    [[nodiscard]] auto _dstorage_source() const noexcept {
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

    // Compressed requests carry the compressed byte count on the source and the
    // uncompressed byte count on the destination, so their sizes must not be
    // clamped against each other.
    [[nodiscard]] size_t _clamp_destination_size(size_t destination_bytes,
                                                 DStorageCompression compression) const noexcept {
        if (compression != DStorageCompression::None) { return destination_bytes; }
        auto source = size_bytes();
        return destination_bytes < source ? destination_bytes : source;
    }

public:
    /// Build the destination half of a read request for a buffer.
    ///
    /// `copy_to()` wraps this in a `DStorageReadCommand`;
    /// `DStorageReadBatchBuilder` appends it to a batch.  The clamping and the
    /// texture-layout validation live here so both paths behave identically.
    template<typename BufferOrView>
        requires is_buffer_or_view_v<BufferOrView>
    [[nodiscard]] auto request_for(BufferOrView &&buffer,
                                   DStorageCompression compression = DStorageCompression::None) const noexcept {
        BufferView view{buffer};
        return DStorageReadCommand::Request{DStorageReadCommand::BufferRequest{
            .handle = view.handle(),
            .offset_bytes = view.offset_bytes(),
            .size_bytes = _clamp_destination_size(view.size_bytes(), compression)}};
    }

    template<typename ImageOrView>
        requires is_image_or_view_v<ImageOrView>
    [[nodiscard]] auto request_for(ImageOrView &&image,
                                   DStorageCompression compression = DStorageCompression::None) const noexcept {
        ImageView view{image};
        auto size = view.size();
        auto storage = view.storage();
        _check_texture_source(storage, uint3{size.x, size.y, 1u}, compression);
        return DStorageReadCommand::Request{DStorageReadCommand::TextureRequest{
            .handle = view.handle(),
            .level = view.level(),
            .storage = storage,
            .size = {size.x, size.y, 1u}}};
    }

    // Takes the volume by forwarding reference (like the image overload) so an
    // lvalue `Volume<T>` can be passed without copying the resource handle.
    template<typename VolumeOrView>
        requires is_volume_or_view_v<VolumeOrView>
    [[nodiscard]] auto request_for(VolumeOrView &&volume,
                                   DStorageCompression compression = DStorageCompression::None) const noexcept {
        VolumeView view{volume};
        auto size = view.size();
        auto storage = view.storage();
        _check_texture_source(storage, uint3{size.x, size.y, size.z}, compression);
        return DStorageReadCommand::Request{DStorageReadCommand::TextureRequest{
            .handle = view.handle(),
            .level = view.level(),
            .storage = storage,
            .size = {size.x, size.y, size.z}}};
    }

    template<typename Image>
        requires is_sparse_image_v<Image> || is_image_v<Image>
    [[nodiscard]] auto request_for(
        Image &&image,
        uint2 start_coord, uint2 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        LUISA_ASSERT(mip_level < image.mip_levels(),
                     "Mip level {} is out of range (the image has {} level(s)).",
                     mip_level, image.mip_levels());
        // The region is addressed on `mip_level`, not on level 0, so it has to be
        // validated against that level's extent.
        auto mip_size = luisa::max(image.size() >> mip_level, 1u);
        LUISA_ASSERT(all(start_coord + size <= mip_size), "Out of range.");
        auto storage = image.storage();
        _check_texture_source(storage, uint3{size.x, size.y, 1u}, compression);
        return DStorageReadCommand::Request{DStorageReadCommand::TextureRequest{
            .handle = image.handle(),
            .level = mip_level,
            .storage = storage,
            .offset = {start_coord.x, start_coord.y, 0u},
            .size = {size.x, size.y, 1u}}};
    }

    template<typename Volume>
        requires is_sparse_volume_v<Volume> || is_volume_v<Volume>
    [[nodiscard]] auto request_for(
        Volume &&volume,
        uint3 start_coord, uint3 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        LUISA_ASSERT(mip_level < volume.mip_levels(),
                     "Mip level {} is out of range (the volume has {} level(s)).",
                     mip_level, volume.mip_levels());
        auto mip_size = luisa::max(volume.size() >> mip_level, 1u);
        LUISA_ASSERT(all(start_coord + size <= mip_size), "Out of range.");
        auto storage = volume.storage();
        _check_texture_source(storage, size, compression);
        return DStorageReadCommand::Request{DStorageReadCommand::TextureRequest{
            .handle = volume.handle(),
            .level = mip_level,
            .storage = storage,
            .offset = {start_coord.x, start_coord.y, start_coord.z},
            .size = {size.x, size.y, size.z}}};
    }

    [[nodiscard]] auto request_for(void *data, size_t size,
                                   DStorageCompression compression = DStorageCompression::None) const noexcept {
        return DStorageReadCommand::Request{DStorageReadCommand::MemoryRequest{
            .data = data,
            .size_bytes = _clamp_destination_size(size, compression)}};
    }

    template<typename T>
    [[nodiscard]] auto request_for(luisa::span<T> data,
                                   DStorageCompression compression = DStorageCompression::None) const noexcept {
        return request_for(static_cast<void *>(data.data()), data.size_bytes(), compression);
    }

public:// ---------------------------------------------------------------------
    // Explicit texture source layout (`Tight` / `RowPitchAligned256` / `Custom`)
    // ---------------------------------------------------------------------
    // Every overload below has an extra leading `DStorageTextureLayout` right
    // after the destination, so the historical signatures (which take
    // `DStorageCompression` there) stay completely unchanged.

    /// Whole 2D image destination with an explicit source layout.
    template<typename ImageOrView>
        requires is_image_or_view_v<ImageOrView>
    [[nodiscard]] auto request_for(ImageOrView &&image,
                                   DStorageTextureLayout layout,
                                   DStorageCompression compression = DStorageCompression::None,
                                   uint32_t row_pitch_bytes = 0u,
                                   uint32_t slice_pitch_bytes = 0u) const noexcept {
        ImageView view{image};
        auto size = view.size();
        auto storage = view.storage();
        auto region = uint3{size.x, size.y, 1u};
        _check_texture_source(storage, region, layout, row_pitch_bytes,
                              slice_pitch_bytes, compression);
        return _make_texture_request(view.handle(), view.level(), storage,
                                     uint3{}, region, layout,
                                     row_pitch_bytes, slice_pitch_bytes);
    }

    /// Whole volume destination with an explicit source layout.
    template<typename VolumeOrView>
        requires is_volume_or_view_v<VolumeOrView>
    [[nodiscard]] auto request_for(VolumeOrView &&volume,
                                   DStorageTextureLayout layout,
                                   DStorageCompression compression = DStorageCompression::None,
                                   uint32_t row_pitch_bytes = 0u,
                                   uint32_t slice_pitch_bytes = 0u) const noexcept {
        VolumeView view{volume};
        auto size = view.size();
        auto storage = view.storage();
        auto region = uint3{size.x, size.y, size.z};
        _check_texture_source(storage, region, layout, row_pitch_bytes,
                              slice_pitch_bytes, compression);
        return _make_texture_request(view.handle(), view.level(), storage,
                                     uint3{}, region, layout,
                                     row_pitch_bytes, slice_pitch_bytes);
    }

    /// Sub-region of a 2D image (or sparse image) at `mip_level`, explicit layout.
    template<typename Image>
        requires is_sparse_image_v<Image> || is_image_v<Image>
    [[nodiscard]] auto request_for(
        Image &&image, uint2 start_coord, uint2 size, uint mip_level,
        DStorageTextureLayout layout,
        DStorageCompression compression = DStorageCompression::None,
        uint32_t row_pitch_bytes = 0u,
        uint32_t slice_pitch_bytes = 0u) const noexcept {
        LUISA_ASSERT(mip_level < image.mip_levels(),
                     "Mip level {} is out of range (the image has {} level(s)).",
                     mip_level, image.mip_levels());
        auto mip_size = luisa::max(image.size() >> mip_level, 1u);
        LUISA_ASSERT(all(start_coord + size <= mip_size), "Out of range.");
        auto storage = image.storage();
        auto region = uint3{size.x, size.y, 1u};
        _check_texture_source(storage, region, layout, row_pitch_bytes,
                              slice_pitch_bytes, compression);
        return _make_texture_request(image.handle(), mip_level, storage,
                                     uint3{start_coord.x, start_coord.y, 0u},
                                     region, layout,
                                     row_pitch_bytes, slice_pitch_bytes);
    }

    /// Sub-region of a 3D volume (or sparse volume) at `mip_level`, explicit layout.
    template<typename Volume>
        requires is_sparse_volume_v<Volume> || is_volume_v<Volume>
    [[nodiscard]] auto request_for(
        Volume &&volume, uint3 start_coord, uint3 size, uint mip_level,
        DStorageTextureLayout layout,
        DStorageCompression compression = DStorageCompression::None,
        uint32_t row_pitch_bytes = 0u,
        uint32_t slice_pitch_bytes = 0u) const noexcept {
        LUISA_ASSERT(mip_level < volume.mip_levels(),
                     "Mip level {} is out of range (the volume has {} level(s)).",
                     mip_level, volume.mip_levels());
        auto mip_size = luisa::max(volume.size() >> mip_level, 1u);
        LUISA_ASSERT(all(start_coord + size <= mip_size), "Out of range.");
        auto storage = volume.storage();
        _check_texture_source(storage, size, layout, row_pitch_bytes,
                              slice_pitch_bytes, compression);
        return _make_texture_request(volume.handle(), mip_level, storage,
                                     start_coord, size, layout,
                                     row_pitch_bytes, slice_pitch_bytes);
    }

    // ---------------------------------------------------------------------
    // Multi-subresource (mip chain) requests
    // ---------------------------------------------------------------------

    /// Load `level_count` consecutive mip levels in one request.  The source
    /// packs the levels back to back, level order, each one laid out according
    /// to `layout` (see `dstorage_multi_subresource_source_size()`).
    template<typename TextureOrView>
        requires is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>
    [[nodiscard]] auto request_for_mips(
        TextureOrView &&texture, uint32_t first_level, uint32_t level_count,
        DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        uint64_t handle = 0u;
        // A *view* only knows its own level and size, not how many levels the
        // resource has, so the range check below is only as strict as what the
        // argument carries (an `Image` / `Volume` is checked exactly).
        uint32_t mip_levels = 0u;
        bool mip_levels_known = false;
        PixelStorage storage = PixelStorage::BYTE1;
        uint32_t base_size[3u] = {1u, 1u, 1u};
        if constexpr (is_volume_or_view_v<TextureOrView>) {
            VolumeView view{texture};
            handle = view.handle();
            storage = view.storage();
            auto s = view.size();
            base_size[0] = s.x;
            base_size[1] = s.y;
            base_size[2] = s.z;
            if constexpr (is_volume_v<TextureOrView>) {
                mip_levels = texture.mip_levels();
                mip_levels_known = true;
            }
        } else {
            ImageView view{texture};
            handle = view.handle();
            storage = view.storage();
            auto s = view.size();
            base_size[0] = s.x;
            base_size[1] = s.y;
            base_size[2] = 1u;
            if constexpr (is_image_v<TextureOrView>) {
                mip_levels = texture.mip_levels();
                mip_levels_known = true;
            }
        }
        LUISA_ASSERT(level_count != 0u, "A mip chain needs at least one level.");
        LUISA_ASSERT(!mip_levels_known ||
                         (first_level <= mip_levels &&
                          level_count <= mip_levels - first_level),
                     "Mip range (first {}, count {}) is out of range (the texture has {} level(s)).",
                     first_level, level_count, mip_levels);
        if (compression == DStorageCompression::None) {
            auto required = dstorage_multi_subresource_source_size(
                storage, uint3{base_size[0], base_size[1], base_size[2]},
                first_level, level_count, layout);
            if (size_bytes() < required) [[unlikely]] {
                LUISA_WARNING(
                    "DStorage mip-chain request: source view of {} byte(s) is smaller "
                    "than the packed mip chain of {} byte(s); the transfer will be "
                    "truncated. Lay out mip chains with "
                    "dstorage_multi_subresource_source_size().",
                    size_bytes(), required);
            }
        }
        return DStorageReadCommand::Request{
            DStorageReadCommand::MultiSubresourceTextureRequest{
                .handle = handle,
                .storage = storage,
                .first_level = first_level,
                .level_count = level_count,
                .base_size = {base_size[0], base_size[1], base_size[2]},
                .layout = layout}};
    }

    // ---------------------------------------------------------------------
    // Sparse (64 KiB tiled) requests
    // ---------------------------------------------------------------------

    /// Populate a range of 64 KiB sparse tiles of a sparse image.
    template<typename Image>
        requires is_sparse_image_v<Image>
    [[nodiscard]] auto request_for_tiles(
        Image &&image, uint2 tile_offset, uint2 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        LUISA_ASSERT(mip_level < image.mip_levels(),
                     "Mip level {} is out of range (the image has {} level(s)).",
                     mip_level, image.mip_levels());
        auto storage = image.storage();
        auto request = DStorageReadCommand::Request{
            DStorageReadCommand::SparseTileRequest{
                .handle = image.handle(),
                .level = mip_level,
                .storage = storage,
                .tile_offset = {tile_offset.x, tile_offset.y, 0u},
                .tile_count = {tile_count.x, tile_count.y, 1u}}};
        _check_sparse_tile_source(image, request, compression);
        return request;
    }

    /// Populate a range of 64 KiB sparse tiles of a sparse volume.
    template<typename Volume>
        requires is_sparse_volume_v<Volume>
    [[nodiscard]] auto request_for_tiles(
        Volume &&volume, uint3 tile_offset, uint3 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        LUISA_ASSERT(mip_level < volume.mip_levels(),
                     "Mip level {} is out of range (the volume has {} level(s)).",
                     mip_level, volume.mip_levels());
        auto storage = volume.storage();
        auto request = DStorageReadCommand::Request{
            DStorageReadCommand::SparseTileRequest{
                .handle = volume.handle(),
                .level = mip_level,
                .storage = storage,
                .tile_offset = {tile_offset.x, tile_offset.y, tile_offset.z},
                .tile_count = {tile_count.x, tile_count.y, tile_count.z}}};
        _check_sparse_tile_source(volume, request, compression);
        return request;
    }

public:
    template<typename BufferOrView>
        requires is_buffer_or_view_v<BufferOrView>
    [[nodiscard]] auto copy_to(BufferOrView &&buffer,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<BufferOrView>(buffer), compression),
            compression);
    }

    template<typename ImageOrView>
        requires is_image_or_view_v<ImageOrView>
    [[nodiscard]] auto copy_to(ImageOrView &&image,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<ImageOrView>(image), compression),
            compression);
    }

    template<typename VolumeOrView>
        requires is_volume_or_view_v<VolumeOrView>
    [[nodiscard]] auto copy_to(VolumeOrView &&volume,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<VolumeOrView>(volume), compression),
            compression);
    }

    template<typename Image>
        requires is_sparse_image_v<Image> || is_image_v<Image>
    [[nodiscard]] auto copy_to(
        Image &&image,
        uint2 start_coord, uint2 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<Image>(image), start_coord, size, mip_level, compression),
            compression);
    }

    template<typename Volume>
        requires is_sparse_volume_v<Volume> || is_volume_v<Volume>
    [[nodiscard]] auto copy_to(
        Volume &&volume,
        uint3 start_coord, uint3 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<Volume>(volume), start_coord, size, mip_level, compression),
            compression);
    }

    [[nodiscard]] auto copy_to(void *data, size_t size,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(data, size, compression),
            compression);
    }

    template<typename T>
    [[nodiscard]] auto copy_to(luisa::span<T> data,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        return copy_to(static_cast<void *>(data.data()), data.size_bytes(), compression);
    }

public:// ---------------------------------------------------------------------
    // Explicit-layout / mip-chain / sparse-tile copies
    // ---------------------------------------------------------------------

    template<typename ImageOrView>
        requires is_image_or_view_v<ImageOrView>
    [[nodiscard]] auto copy_to(ImageOrView &&image, DStorageTextureLayout layout,
                               DStorageCompression compression = DStorageCompression::None,
                               uint32_t row_pitch_bytes = 0u,
                               uint32_t slice_pitch_bytes = 0u) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<ImageOrView>(image), layout, compression,
                        row_pitch_bytes, slice_pitch_bytes),
            compression);
    }

    template<typename VolumeOrView>
        requires is_volume_or_view_v<VolumeOrView>
    [[nodiscard]] auto copy_to(VolumeOrView &&volume, DStorageTextureLayout layout,
                               DStorageCompression compression = DStorageCompression::None,
                               uint32_t row_pitch_bytes = 0u,
                               uint32_t slice_pitch_bytes = 0u) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<VolumeOrView>(volume), layout, compression,
                        row_pitch_bytes, slice_pitch_bytes),
            compression);
    }

    template<typename Image>
        requires is_sparse_image_v<Image> || is_image_v<Image>
    [[nodiscard]] auto copy_to(
        Image &&image, uint2 start_coord, uint2 size, uint mip_level,
        DStorageTextureLayout layout,
        DStorageCompression compression = DStorageCompression::None,
        uint32_t row_pitch_bytes = 0u,
        uint32_t slice_pitch_bytes = 0u) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<Image>(image), start_coord, size, mip_level,
                        layout, compression, row_pitch_bytes, slice_pitch_bytes),
            compression);
    }

    template<typename Volume>
        requires is_sparse_volume_v<Volume> || is_volume_v<Volume>
    [[nodiscard]] auto copy_to(
        Volume &&volume, uint3 start_coord, uint3 size, uint mip_level,
        DStorageTextureLayout layout,
        DStorageCompression compression = DStorageCompression::None,
        uint32_t row_pitch_bytes = 0u,
        uint32_t slice_pitch_bytes = 0u) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for(std::forward<Volume>(volume), start_coord, size, mip_level,
                        layout, compression, row_pitch_bytes, slice_pitch_bytes),
            compression);
    }

    /// Load a whole mip chain (`level_count` levels starting at `first_level`)
    /// in a single direct-storage request.
    template<typename TextureOrView>
        requires is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>
    [[nodiscard]] auto copy_to_mips(
        TextureOrView &&texture, uint32_t first_level, uint32_t level_count,
        DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for_mips(std::forward<TextureOrView>(texture), first_level,
                             level_count, layout, compression),
            compression);
    }

    /// Populate a range of 64 KiB sparse tiles of a sparse image.
    template<typename SparseImage>
        requires is_sparse_image_v<SparseImage>
    [[nodiscard]] auto copy_to_tiles(
        SparseImage &&image, uint2 tile_offset, uint2 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for_tiles(std::forward<SparseImage>(image), tile_offset,
                              tile_count, mip_level, compression),
            compression);
    }

    /// Populate a range of 64 KiB sparse tiles of a sparse volume.
    template<typename SparseVolume>
        requires is_sparse_volume_v<SparseVolume>
    [[nodiscard]] auto copy_to_tiles(
        SparseVolume &&volume, uint3 tile_offset, uint3 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return luisa::make_unique<DStorageReadCommand>(
            _dstorage_source(),
            request_for_tiles(std::forward<SparseVolume>(volume), tile_offset,
                              tile_count, mip_level, compression),
            compression);
    }

    /// `_dstorage_source()` / `_dstorage_request()` accessors for a batch
    /// builder (which stores the descriptor instead of a command object).
    [[nodiscard]] auto dstorage_source() const noexcept { return _dstorage_source(); }

    // ---------------------------------------------------------------------
    // Fixed write destination
    // ---------------------------------------------------------------------

    /// Manufacture a **fixed** write into this view (a `DStorageWriteCommand`).
    ///
    /// A fixed destination never grows: a request larger than the view is an
    /// error (checked here and again at dispatch, never truncated), a smaller one
    /// leaves the view's tail unchanged, and only a whole
    /// `DStorageFile::copy_from()` / `append_from()` may extend the file's EOF.
    /// The view keeps meaning exactly the immutable `[offset, offset + size)`
    /// snapshot it was created as.
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_from(
        DStorageDeviceView const &source) const noexcept;

private:
    [[nodiscard]] static DStorageReadCommand::Request _make_texture_request(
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

    void _check_texture_source(PixelStorage storage, uint3 size,
                               DStorageCompression compression) const noexcept {
        _check_texture_source(storage, size, DStorageTextureLayout::RowPitchAligned256,
                              0u, 0u, compression);
    }

    void _check_texture_source(PixelStorage storage, uint3 size,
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
                layout == DStorageTextureLayout::Tight ? "tight" :
                layout == DStorageTextureLayout::Custom ? "custom-pitch" :
                                                          "256-byte-pitch-aligned",
                required);
        }
    }

    template<typename SparseTexture>
        requires is_sparse_image_v<SparseTexture> || is_sparse_volume_v<SparseTexture>
    void _check_sparse_tile_source(SparseTexture &&texture,
                                   DStorageReadCommand::Request const &request,
                                   DStorageCompression compression) const noexcept {
        if (compression != DStorageCompression::None) { return; }// source is compressed
        auto required = luisa::visit(
            [](auto const &r) noexcept -> size_t {
                using T = std::remove_cvref_t<decltype(r)>;
                if constexpr (std::is_same_v<T, DStorageReadCommand::SparseTileRequest>) {
                    return dstorage_sparse_tile_size *
                           static_cast<size_t>(r.tile_count[0]) *
                           static_cast<size_t>(r.tile_count[1]) *
                           static_cast<size_t>(r.tile_count[2]);
                } else {
                    return 0u;
                }
            },
            request);
        if (size_bytes() < required) [[unlikely]] {
            LUISA_WARNING(
                "DStorage sparse-tile request: source view of {} byte(s) is smaller "
                "than the {} byte(s) of packed 64 KiB tiles; the transfer will be "
                "truncated.",
                size_bytes(), required);
        }
        (void)texture;
    }
};

/// A lightweight, non-owning **device source** view, the mirror image of
/// `DStorageFileView`.
///
/// It describes a device range (buffer, texture region, mip chain or sparse tile
/// box) and manufactures `DStorageWriteCommand`s; it never submits anything and
/// owns no GPU resource, so the resource must stay alive until the command
/// completes (unless a `DStorageBufferRegistration` retains it).
///
/// No method is added to `Buffer`, `Image`, `Volume`, `SparseImage` or
/// `SparseVolume`: the runtime headers stay free of any dependency on this
/// extension.
class DStorageDeviceView {

private:
    DStorageWriteCommand::Source _source;
    /// Only meaningful for a sparse-tile source (see `sparse_layout()`).
    DStorageSparseTileLayout _sparse_layout{};
    size_t _required_bytes{0u};
    DStorageTextureDownloadMode _texture_download_mode{
        DStorageTextureDownloadMode::Auto};
    DStorageWriteFlags _flags{DStorageWriteFlags::None};

private:
    void _set_source(DStorageWriteCommand::Source source) noexcept {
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

    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> _make(
        DStorageWriteCommand::Destination destination) const noexcept {
        return luisa::make_unique<DStorageWriteCommand>(
            _source, std::move(destination), _texture_download_mode, _flags);
    }

    template<typename TextureOrView>
        requires is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>
    [[nodiscard]] static DStorageWriteCommand::MultiSubresourceTextureSource
    _make_mip_source(TextureOrView &&texture, uint32_t first_level,
                     uint32_t level_count, DStorageTextureLayout layout) noexcept {
        uint64_t handle = 0u;
        uint32_t mip_levels = 0u;
        bool mip_levels_known = false;
        PixelStorage storage = PixelStorage::BYTE1;
        uint32_t base_size[3u] = {1u, 1u, 1u};
        if constexpr (is_volume_or_view_v<TextureOrView>) {
            VolumeView view{texture};
            handle = view.handle();
            storage = view.storage();
            auto s = view.size();
            base_size[0] = s.x;
            base_size[1] = s.y;
            base_size[2] = s.z;
            if constexpr (is_volume_v<TextureOrView>) {
                mip_levels = texture.mip_levels();
                mip_levels_known = true;
            }
        } else {
            ImageView view{texture};
            handle = view.handle();
            storage = view.storage();
            auto s = view.size();
            base_size[0] = s.x;
            base_size[1] = s.y;
            base_size[2] = 1u;
            if constexpr (is_image_v<TextureOrView>) {
                mip_levels = texture.mip_levels();
                mip_levels_known = true;
            }
        }
        LUISA_ASSERT(level_count != 0u, "A mip chain needs at least one level.");
        LUISA_ASSERT(!mip_levels_known ||
                         (first_level <= mip_levels &&
                          level_count <= mip_levels - first_level),
                     "Mip range (first {}, count {}) is out of range (the texture has {} level(s)).",
                     first_level, level_count, mip_levels);
        // The external byte contract is the read path's: a custom pitch cannot
        // describe a whole mip chain, because the request carries no per-level
        // pitch fields.
        LUISA_ASSERT(layout != DStorageTextureLayout::Custom,
                     "A mip chain cannot use a custom source layout; use "
                     "RowPitchAligned256 or Tight.");
        return DStorageWriteCommand::MultiSubresourceTextureSource{
            .handle = handle,
            .storage = storage,
            .first_level = first_level,
            .level_count = level_count,
            .base_size = {base_size[0], base_size[1], base_size[2]},
            .layout = layout};
    }

public:
    /// Whole-buffer source (`Buffer<T>` or `BufferView<T>`).
    template<typename BufferOrView>
        requires is_buffer_or_view_v<BufferOrView>
    explicit DStorageDeviceView(BufferOrView &&buffer) noexcept {
        BufferView view{buffer};
        _set_source(DStorageWriteCommand::BufferSource{
            .handle = view.handle(),
            .offset_bytes = view.offset_bytes(),
            .size_bytes = view.size_bytes()});
    }

    /// Whole-texture source (image or volume) with an explicit external layout.
    /// The default stays `RowPitchAligned256`, matching the upload contract;
    /// texture output padding is zero.
    template<typename TextureOrView>
        requires is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>
    DStorageDeviceView(TextureOrView &&texture,
                       DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
                       uint32_t row_pitch_bytes = 0u,
                       uint32_t slice_pitch_bytes = 0u) noexcept {
        _set_source(_make_texture_source(std::forward<TextureOrView>(texture),
                                         layout, row_pitch_bytes,
                                         slice_pitch_bytes));
    }

    /// Sub-region of a 2D image (or sparse image) at `mip_level`.
    template<typename Image>
        requires is_sparse_image_v<Image> || is_image_v<Image>
    DStorageDeviceView(Image &&image, uint2 offset, uint2 size, uint mip_level,
                       DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
                       uint32_t row_pitch_bytes = 0u,
                       uint32_t slice_pitch_bytes = 0u) noexcept {
        LUISA_ASSERT(mip_level < image.mip_levels(),
                     "Mip level {} is out of range (the image has {} level(s)).",
                     mip_level, image.mip_levels());
        auto mip_size = luisa::max(image.size() >> mip_level, 1u);
        // Per-axis `offset <= mip && size <= mip - offset`: `offset + size`
        // would wrap a hostile pair into an in-range-looking region.
        LUISA_ASSERT(offset.x <= mip_size.x && size.x <= mip_size.x - offset.x &&
                         offset.y <= mip_size.y && size.y <= mip_size.y - offset.y,
                     "Out of range.");
        LUISA_ASSERT(size.x != 0u && size.y != 0u,
                     "A zero-extent texture download is not a valid request.");
        _set_source(_make_texture_region_source(
            image.handle(), mip_level, image.storage(),
            uint3{offset.x, offset.y, 0u}, uint3{size.x, size.y, 1u},
            layout, row_pitch_bytes, slice_pitch_bytes));
    }

    /// Sub-region of a 3D volume (or sparse volume) at `mip_level`.
    template<typename Volume>
        requires is_sparse_volume_v<Volume> || is_volume_v<Volume>
    DStorageDeviceView(Volume &&volume, uint3 offset, uint3 size, uint mip_level,
                       DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
                       uint32_t row_pitch_bytes = 0u,
                       uint32_t slice_pitch_bytes = 0u) noexcept {
        LUISA_ASSERT(mip_level < volume.mip_levels(),
                     "Mip level {} is out of range (the volume has {} level(s)).",
                     mip_level, volume.mip_levels());
        auto mip_size = luisa::max(volume.size() >> mip_level, 1u);
        // Per-axis, overflow-safe variant of `offset + size <= mip_size`.
        LUISA_ASSERT(offset.x <= mip_size.x && size.x <= mip_size.x - offset.x &&
                         offset.y <= mip_size.y && size.y <= mip_size.y - offset.y &&
                         offset.z <= mip_size.z && size.z <= mip_size.z - offset.z,
                     "Out of range.");
        LUISA_ASSERT(size.x != 0u && size.y != 0u && size.z != 0u,
                     "A zero-extent texture download is not a valid request.");
        _set_source(_make_texture_region_source(
            volume.handle(), mip_level, volume.storage(), offset, size,
            layout, row_pitch_bytes, slice_pitch_bytes));
    }

    /// Whole mip chain of a texture: `level_count` levels from `first_level`,
    /// packed in ascending level order, each laid out according to `layout`.
    template<typename TextureOrView>
        requires is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>
    [[nodiscard]] static DStorageDeviceView mips(
        TextureOrView &&texture, uint32_t first_level, uint32_t level_count,
        DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256) noexcept {
        DStorageDeviceView view;
        view._set_source(DStorageWriteCommand::Source{
            _make_mip_source(std::forward<TextureOrView>(texture), first_level,
                             level_count, layout)});
        return view;
    }

    /// A box of the sparse resource's **tile grid** (the same grid as
    /// `SparseImage::map_tile` / `SparseVolume::map_tile`), not a texel region.
    ///
    /// The output is packed x-fastest, then y, then z in request order, and every
    /// tile occupies exactly `tile_size_bytes`; keep `sparse_layout()` with the
    /// bytes, because the raw output carries no header.  Every requested tile
    /// must be resident and mapped for the whole copy: an unmapped tile is an
    /// error, never silently zero.
    template<typename SparseImage>
        requires is_sparse_image_v<SparseImage>
    [[nodiscard]] static DStorageDeviceView tiles(
        SparseImage &&image, uint2 tile_offset, uint2 tile_count,
        uint32_t mip_level = 0u) noexcept {
        LUISA_ASSERT(mip_level < image.mip_levels(),
                     "Mip level {} is out of range (the image has {} level(s)).",
                     mip_level, image.mip_levels());
        LUISA_ASSERT(tile_count.x != 0u && tile_count.y != 0u,
                     "A sparse-tile download needs at least one tile per axis.");
        // The requested box must lie inside the mip's logical tile grid, exactly
        // like `SparseImage::map_tile` (checked arithmetic, no wrap).
        auto storage = image.storage();
        auto shape = image.tile_size();
        DStorageDeviceView view;
        LUISA_ASSERT(dstorage_check_sparse_tile_grid(
                         uint3{image.size().x, image.size().y, 1u},
                         uint3{shape.x, shape.y, 1u}, image.mip_levels(),
                         mip_level, uint3{tile_offset.x, tile_offset.y, 0u},
                         uint3{tile_count.x, tile_count.y, 1u}) ==
                         DStorageWriteReject::None,
                     "Sparse-tile box (offset {}, count {}) is not inside the tile "
                     "grid of level {} of a {} texel sparse image with tile shape {}.",
                     tile_offset, tile_count, mip_level, image.size(), shape);
        view._set_sparse_source(
            DStorageReadCommand::SparseTileRequest{
                .handle = image.handle(),
                .level = mip_level,
                .storage = storage,
                .tile_offset = {tile_offset.x, tile_offset.y, 0u},
                .tile_count = {tile_count.x, tile_count.y, 1u}},
            uint3{shape.x, shape.y, 1u}, image.tile_size_bytes());
        return view;
    }

    /// Sparse-volume counterpart of the image overload.
    template<typename SparseVolume>
        requires is_sparse_volume_v<SparseVolume>
    [[nodiscard]] static DStorageDeviceView tiles(
        SparseVolume &&volume, uint3 tile_offset, uint3 tile_count,
        uint32_t mip_level = 0u) noexcept {
        LUISA_ASSERT(mip_level < volume.mip_levels(),
                     "Mip level {} is out of range (the volume has {} level(s)).",
                     mip_level, volume.mip_levels());
        LUISA_ASSERT(tile_count.x != 0u && tile_count.y != 0u && tile_count.z != 0u,
                     "A sparse-tile download needs at least one tile per axis.");
        // Same tile-grid contract as the image overload, including the z axis.
        auto storage = volume.storage();
        DStorageDeviceView view;
        LUISA_ASSERT(dstorage_check_sparse_tile_grid(
                         volume.size(), volume.tile_size(), volume.mip_levels(),
                         mip_level, tile_offset, tile_count) ==
                         DStorageWriteReject::None,
                     "Sparse-tile box (offset {}, count {}) is not inside the tile "
                     "grid of level {} of a {} texel sparse volume with tile shape {}.",
                     tile_offset, tile_count, mip_level, volume.size(),
                     volume.tile_size());
        view._set_sparse_source(
            DStorageReadCommand::SparseTileRequest{
                .handle = volume.handle(),
                .level = mip_level,
                .storage = storage,
                .tile_offset = {tile_offset.x, tile_offset.y, tile_offset.z},
                .tile_count = {tile_count.x, tile_count.y, tile_count.z}},
            volume.tile_size(), volume.tile_size_bytes());
        return view;
    }

    /// An empty, zero-byte view (a `BufferSource` of `{0, 0, 0}`).  Useful as a
    /// member/container element; it describes no transfer, so a command built
    /// from it moves zero bytes.
    DStorageDeviceView() noexcept
        : _source{DStorageWriteCommand::BufferSource{}} {}

    [[nodiscard]] auto const &source() const noexcept { return _source; }
    /// Bytes the device source provides, i.e. what the destination must hold.
    [[nodiscard]] size_t required_destination_size_bytes() const noexcept {
        return _required_bytes;
    }
    /// True when this view is a sparse-tile box (see `sparse_layout()`).
    [[nodiscard]] bool is_sparse_tiles() const noexcept {
        return luisa::holds_alternative<DStorageWriteCommand::SparseTileSource>(_source);
    }
    /// Layout that describes the packed sparse-tile output.  Only valid for a
    /// sparse-tile view; a non-tile view returns an empty layout.
    [[nodiscard]] DStorageSparseTileLayout const &sparse_layout() const noexcept {
        return _sparse_layout;
    }
    /// How the backend may serve this texture download.  `HostImageCopy` needs
    /// `VK_EXT_host_image_copy` and errors everywhere else.
    [[nodiscard]] auto texture_download_mode() const noexcept {
        return _texture_download_mode;
    }
    void set_texture_download_mode(DStorageTextureDownloadMode mode) noexcept {
        _texture_download_mode = mode;
    }
    [[nodiscard]] auto flags() const noexcept { return _flags; }
    void set_flags(DStorageWriteFlags flags) noexcept { _flags = flags; }
    void set_flush_on_completion(bool flush = true) noexcept {
        auto bits = to_underlying(_flags);
        auto bit = to_underlying(DStorageWriteFlags::FlushOnCompletion);
        _flags = static_cast<DStorageWriteFlags>(flush ? (bits | bit) : (bits & ~bit));
    }

public:
    // ---------------------------------------------------------------------
    // Destinations
    // ---------------------------------------------------------------------

    /// Whole-file destination: a **positioned grow** at offset 0, i.e. exactly
    /// `file.copy_from(device_source)`.  The file must be writable; a pinned
    /// memory handle is not a file and is rejected.
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_to(
        DStorageFile const &file) const noexcept;

    /// Fixed destination: writes inside the view's immutable snapshot and never
    /// grows it.
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_to(
        DStorageFileView const &view) const noexcept;

    /// Pinned/backend-owned host destination (`MemoryDestination`).  Requires a
    /// CPU-readable usage (`Download` or `Bidirectional`).
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_to(
        DStorageHostMemory const &memory) const noexcept;
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_to(
        DStorageHostMemory &memory) const noexcept {
        return copy_to(static_cast<DStorageHostMemory const &>(memory));
    }

    /// Raw caller memory.  Unlike `pin_memory()`, this range has no registered
    /// handle: it is staged by the backend and must stay alive and untouched
    /// until completion.
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_to(
        void *data, size_t size_bytes) const noexcept;
    template<typename T>
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_to(
        luisa::span<T> data) const noexcept {
        return copy_to(static_cast<void *>(data.data()), data.size_bytes());
    }

private:
    template<typename TextureOrView>
        requires is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>
    [[nodiscard]] static DStorageWriteCommand::Source _make_texture_source(
        TextureOrView &&texture, DStorageTextureLayout layout,
        uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes) noexcept {
        if constexpr (is_volume_or_view_v<TextureOrView>) {
            VolumeView view{texture};
            auto size = view.size();
            return _make_texture_region_source(
                view.handle(), view.level(), view.storage(), uint3{},
                uint3{size.x, size.y, size.z}, layout, row_pitch_bytes,
                slice_pitch_bytes);
        } else {
            ImageView view{texture};
            auto size = view.size();
            return _make_texture_region_source(
                view.handle(), view.level(), view.storage(), uint3{},
                uint3{size.x, size.y, 1u}, layout, row_pitch_bytes,
                slice_pitch_bytes);
        }
    }

    [[nodiscard]] static DStorageWriteCommand::Source _make_texture_region_source(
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

    void _set_sparse_source(DStorageReadCommand::SparseTileRequest request,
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
};

class DStorageFile : public Resource {

private:
    DStorageExt *_ext;
    /// Access, committed size, reservation frontier and growth failure state.
    /// Shared by every wrapper copy of this handle, so growth is visible to all
    /// of them while a view stays the immutable snapshot it was created as.
    luisa::shared_ptr<DStorageFileControl> _control;

private:
    // proxy move constructor to eliminate the use-after-move problem
    DStorageFile(DStorageFile &&file,
                 DStorageExt *ext,
                 luisa::shared_ptr<DStorageFileControl> control) noexcept
        : Resource{std::move(file)},
          _ext{ext}, _control{std::move(control)} {}

public:
    explicit DStorageFile(DStorageExt *ext,
                          const DStorageExt::FileCreationInfo &info) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_FILE, info},
          _ext{ext},
          _control{luisa::make_shared<DStorageFileControl>(
              info.handle, info.access, info.size_bytes)} {}

    /// Option-aware construction: `access` is the access the backend *granted*
    /// (`FileCreationInfo::access`), which is authoritative.  A grant that does
    /// not cover the request is rejected by `DStorageExt::open_file()` /
    /// `create_file()`, so the control block never records an access the handle
    /// does not really have.
    DStorageFile(DStorageExt *ext,
                 const DStorageExt::FileCreationInfo &info,
                 DStorageFileAccess access) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_FILE, info},
          _ext{ext},
          _control{luisa::make_shared<DStorageFileControl>(
              info.handle, access, info.size_bytes)} {}

    explicit DStorageFile(DStorageExt *ext,
                          const DStorageExt::PinnedMemoryInfo &info) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_PINNED_MEMORY, info},
          _ext{ext},
          _control{luisa::make_shared<DStorageFileControl>(
              info.handle, DStorageFileAccess::ReadOnly, info.size_bytes)} {}

    /// A pinned-memory handle is writable only when the caller pinned a mutable
    /// range; a `const`-originated pin stays upload-only.
    DStorageFile(DStorageExt *ext,
                 const DStorageExt::PinnedMemoryInfo &info,
                 DStorageFileAccess access) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_PINNED_MEMORY, info},
          _ext{ext},
          _control{luisa::make_shared<DStorageFileControl>(
              info.handle, access, info.size_bytes)} {}

    DStorageFile(const DStorageFile &rhs) noexcept
        : Resource{rhs}, _ext{rhs._ext}, _control{rhs._control} {}
    DStorageFile(DStorageFile &&rhs) noexcept
        : DStorageFile{std::move(rhs), rhs._ext, rhs._control} {}

    DStorageFile &operator=(DStorageFile const &rhs) noexcept {
        if (this != &rhs) [[likely]] {
            Resource::operator=(rhs);
            _ext = rhs._ext;
            _control = rhs._control;
        }
        return *this;
    }
    DStorageFile &operator=(DStorageFile &&rhs) noexcept {
        if (this != &rhs) [[likely]] {
            // the proxy move constructor above keeps the payload of `rhs` readable
            // until it has been handed over, so read it before the base assignment
            auto ext = rhs._ext;
            auto control = rhs._control;
            Resource::operator=(std::move(rhs));
            _ext = ext;
            _control = std::move(control);
        }
        return *this;
    }
    using Resource::operator bool;

    ~DStorageFile() noexcept override { _release(); }

    /// **Committed logical size**, i.e. the bytes a new view may address.  It is
    /// unchanged for an existing read-only file and only advances when a
    /// growing/append write commits its frontier, so a wrapper copy always sees
    /// the latest committed size while an already-created view keeps its own
    /// immutable bounds.
    [[nodiscard]] size_t size_bytes() const noexcept {
        return _control->committed_size();
    }

    /// Reservation frontier for diagnostics (`>= size_bytes()` once a growing
    /// write reserved bytes).  Reserved bytes are *not* readable through a new
    /// view until they commit.
    [[nodiscard]] size_t reserved_size_bytes() const noexcept {
        return _control->reserved_size();
    }
    /// Access this handle was opened/created with.
    [[nodiscard]] DStorageFileAccess access() const noexcept { return _control->access(); }
    [[nodiscard]] bool is_writable() const noexcept { return _control->writable(); }
    [[nodiscard]] bool is_readable() const noexcept { return _control->readable(); }
    /// True once a growth/append operation of this handle failed.  Further growth
    /// on the handle fails closed until it is closed/recreated; already committed
    /// prefixes stay valid.
    [[nodiscard]] bool growth_failed() const noexcept { return _control->growth_failed(); }
    /// True when this handle is a pinned/owned host range rather than an OS file.
    /// Growth applies only to actual OS files.
    [[nodiscard]] bool is_pinned_memory() const noexcept {
        return tag() == Tag::DSTORAGE_PINNED_MEMORY;
    }
    /// The shared control block (frontend state of this handle).
    [[nodiscard]] auto const &control() const noexcept { return _control; }

    /// A view of the whole committed file.  A zero-length file yields a
    /// zero-length view, which is what makes `create_file(path, 0)` usable as an
    /// append/growing output.
    ///
    /// Note that the legacy `open_file(path)` on a 0-byte file returns an
    /// *invalid* `DStorageFile` (`!file`), matching DX / VK / CUDA; that legacy
    /// rule is not relaxed by the writable APIs.
    [[nodiscard]] DStorageFileView view(size_t offset_bytes = 0u) const noexcept {
        auto committed = size_bytes();
        LUISA_ASSERT(offset_bytes <= committed, "Offset exceeds file size.");
        return DStorageFileView{*this}.subview(offset_bytes, committed - offset_bytes);
    }
    [[nodiscard]] DStorageFileView view(size_t offset_bytes, size_t size_bytes) const noexcept {
        return DStorageFileView{*this}.subview(offset_bytes, size_bytes);
    }

    template<typename ResourceOrView>
    [[nodiscard]] auto copy_to(ResourceOrView &&resource,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to(std::forward<ResourceOrView>(resource), compression);
    }

    [[nodiscard]] auto copy_to(void *data, size_t size,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to(data, size, compression);
    }

    // Sub-region copies.  Both the sparse and the ordinary texture types are
    // accepted: the request only carries the resource handle, the storage and the
    // region, all of which the two families share.
    template<typename Image>
        requires is_sparse_image_v<Image> || is_image_v<Image>
    [[nodiscard]] auto copy_to(
        Image &&image,
        uint2 start_coord, uint2 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to(std::forward<Image>(image), start_coord, size, mip_level, compression);
    }

    template<typename Volume>
        requires is_sparse_volume_v<Volume> || is_volume_v<Volume>
    [[nodiscard]] auto copy_to(
        Volume &&volume,
        uint3 start_coord, uint3 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to(std::forward<Volume>(volume), start_coord, size, mip_level, compression);
    }

    /// Explicit-source-layout variant of `copy_to()` (see
    /// `DStorageFileView::copy_to`); forwards to the whole-file view.
    template<typename ResourceOrView>
    [[nodiscard]] auto copy_to(ResourceOrView &&resource, DStorageTextureLayout layout,
                               DStorageCompression compression = DStorageCompression::None,
                               uint32_t row_pitch_bytes = 0u,
                               uint32_t slice_pitch_bytes = 0u) const noexcept {
        return view().copy_to(std::forward<ResourceOrView>(resource), layout, compression,
                              row_pitch_bytes, slice_pitch_bytes);
    }

    /// Load a whole mip chain in one request; forwards to the whole-file view.
    template<typename TextureOrView>
    [[nodiscard]] auto copy_to_mips(
        TextureOrView &&texture, uint32_t first_level, uint32_t level_count,
        DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to_mips(std::forward<TextureOrView>(texture), first_level,
                                   level_count, layout, compression);
    }

    /// Populate a range of 64 KiB sparse tiles; forwards to the whole-file view.
    template<typename SparseImage>
    [[nodiscard]] auto copy_to_tiles(
        SparseImage &&image, uint2 tile_offset, uint2 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to_tiles(std::forward<SparseImage>(image), tile_offset,
                                    tile_count, mip_level, compression);
    }
    template<typename SparseVolume>
    [[nodiscard]] auto copy_to_tiles(
        SparseVolume &&volume, uint3 tile_offset, uint3 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to_tiles(std::forward<SparseVolume>(volume), tile_offset,
                                    tile_count, mip_level, compression);
    }

public:
    // ---------------------------------------------------------------------
    // Write destinations (download direction)
    // ---------------------------------------------------------------------

    /// Positioned **growing** write at offset 0: the operation reserves
    /// `max(frontier, required_bytes)` and may extend EOF, zero-filling the gap
    /// it exposes.  A pinned-memory handle is rejected here, because growth
    /// applies only to actual OS files.
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_from(
        DStorageDeviceView const &source) const noexcept {
        return source.copy_to(*this);
    }

    /// Positioned growing write at `offset_bytes`; same contract as above.
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_from(
        size_t offset_bytes, DStorageDeviceView const &source) const noexcept;

    /// Append: the backend reserves the range at submission time and reports it
    /// through the returned receipt.  The receipt is shared, so destroying the
    /// command never invalidates the caller's status.
    [[nodiscard]] DStorageAppendRequest append_from(
        DStorageDeviceView const &source) const noexcept;

protected:
    void destroy() noexcept override {
        if (handle() != invalid_resource_handle) {
            if (tag() == Tag::DSTORAGE_FILE) {
                _ext->close_file_handle(handle());
            } else {
                _ext->unpin_host_memory(handle());
            }
        }
    }
};

inline DStorageFileView::DStorageFileView(const DStorageFile &file) noexcept
    : DStorageFileView{file.handle(), 0u, file.size_bytes(),
                       file.tag() == Resource::Tag::DSTORAGE_PINNED_MEMORY,
                       file.access(), file.control()} {}

inline DStorageFileView::DStorageFileView(const DStorageFile &file, size_t offset_bytes, size_t size_bytes) noexcept
    : DStorageFileView{file.handle(), offset_bytes, size_bytes,
                       file.tag() == Resource::Tag::DSTORAGE_PINNED_MEMORY,
                       file.access(), file.control()} {
    LUISA_ASSERT(offset_bytes <= file.size_bytes() &&
                     size_bytes <= file.size_bytes() - offset_bytes,
                 "Offset exceeds file size.");
}

inline DStorageFile DStorageExt::open_file(luisa::string_view path) noexcept {
    // The legacy overload is exactly what it always was: read-only, an existing
    // file, and an empty file yields an invalid handle.  Nothing about the
    // writable API below relaxes that, and the access is forced to `ReadOnly`
    // here: a backend that leaves a different grant in the legacy
    // `FileCreationInfo` cannot make this overload writable by accident.
    return DStorageFile{this, this->open_file_handle(path),
                        DStorageFileAccess::ReadOnly};
}

namespace detail {

/// Outcome of applying a backend's access grant to an option-aware open.
struct DStorageFileAccessGrant {
    /// False when the grant does not cover the request; the caller must close
    /// the handle instead of using it.
    bool accepted{false};
    /// The value the handle really has: the *granted* access, never a widened
    /// copy of the request.
    DStorageFileAccess access{DStorageFileAccess::ReadOnly};
};

/// The "granted access is authoritative" rule of `DStorageExt::open_file()`.
///
/// A grant that covers the request is accepted as-is (a wider grant such as
/// `ReadWrite` for a `ReadOnly` open stays `ReadWrite`, because that is what the
/// handle really is).  A grant that is narrower than the request is rejected: the
/// request is never widened to make it fit and the handle is never mislabeled.
[[nodiscard]] inline DStorageFileAccessGrant dstorage_apply_access_grant(
    DStorageFileAccess granted, DStorageFileAccess requested) noexcept {
    if (!dstorage_file_access_covers(granted, requested)) {
        return {false, granted};
    }
    return {true, granted};
}

}// namespace detail

inline DStorageFile DStorageExt::open_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    auto info = this->open_file_handle(path, option);
    if (!info.valid()) {
        return DStorageFile{this, info, DStorageFileAccess::ReadOnly};
    }
    // The *granted* access is authoritative: the control block (and every view
    // derived from it) records what the backend really did, never what the caller
    // asked for.  A grant that does not cover the request is rejected here
    // instead of being widened or mislabeled, and the handle is closed because no
    // `DStorageFile` will ever own it.
    auto grant = detail::dstorage_apply_access_grant(info.access, option.access);
    if (!grant.accepted) {
        LUISA_WARNING_WITH_LOCATION(
            "open_file('{}') requested {} access but the backend granted {}; the "
            "handle is closed instead of being used with an access it does not "
            "have.",
            path, dstorage_file_access_name(option.access),
            dstorage_file_access_name(info.access));
        this->close_file_handle(info.handle);
        return DStorageFile{this, FileCreationInfo::make_invalid(),
                            DStorageFileAccess::ReadOnly};
    }
    return DStorageFile{this, info, grant.access};
}

inline DStorageFile DStorageExt::create_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    auto info = this->create_file_handle(path, initial_size_bytes, option);
    if (!info.valid()) {
        return DStorageFile{this, info, DStorageFileAccess::ReadWrite};
    }
    // Creation implies a writable handle; the *granted* access is authoritative
    // and is never widened.  A backend that answers with a narrower grant (e.g. a
    // real ReadOnly handle) is rejected instead of being relabelled ReadWrite,
    // because growing/append writes would otherwise be accepted for a file that
    // cannot be written.  A zero-length result is valid here (only the legacy
    // read-only open rejects empty files).
    if (!dstorage_file_access_writable(info.access)) {
        LUISA_WARNING_WITH_LOCATION(
            "create_file('{}', {}) was granted {} access; a created file must be "
            "writable (WriteOnly or ReadWrite), so the handle is closed instead of "
            "being widened to ReadWrite.",
            path, initial_size_bytes,
            dstorage_file_access_name(info.access));
        this->close_file_handle(info.handle);
        return DStorageFile{this, FileCreationInfo::make_invalid(),
                            DStorageFileAccess::ReadWrite};
    }
    return DStorageFile{this, info, info.access};
}

inline DStorageFile DStorageExt::pin_memory(void *ptr, size_t size_bytes) noexcept {
    // A mutable pin may be a download destination, so its view is writable and
    // the usage is Bidirectional; the `const void *` overload below stays
    // upload-only.  Both go through the usage-aware virtual, whose default
    // forwards to the legacy `pin_host_memory(void *, size_t)` so no backend has
    // to implement a new pure virtual.
    return DStorageFile{this,
                        this->pin_host_memory(ptr, size_bytes,
                                              DStorageHostMemoryUsage::Bidirectional),
                        DStorageFileAccess::ReadWrite};
}

inline DStorageFile DStorageExt::pin_memory(const void *ptr, size_t size_bytes) noexcept {
    // A const-originated pin is upload-only: it may be a `MemorySource` but never
    // a download destination.  The protected virtual keeps its `void *` signature
    // (all backends implement it), the constness is dropped here, and the
    // Upload/ReadOnly usage is what validation records, so the contract survives
    // the `const_cast` in front of a backend that only knows about addresses.
    return DStorageFile{this,
                        this->pin_host_memory(const_cast<void *>(ptr), size_bytes,
                                              DStorageHostMemoryUsage::Upload),
                        DStorageFileAccess::ReadOnly};
}

inline Stream DStorageExt::create_stream(const DStorageStreamOption &option) noexcept {
    // Generic, fail-closed direction guard.  It runs before any backend work, so
    // an upload-only backend rejects `Download` even when its own
    // `create_stream_handle()` ignores `option.type` (Metal/Metal4 read through
    // MTLIO and have no download engine), and an unknown `DStorageStreamType`
    // value is rejected as well.  Callers that want to *probe* the direction
    // without risking a fatal diagnostic use
    // `DStorageCapabilities::supports_download` / `supports_stream_type()`.
    auto capabilities = this->query_capabilities();
    if (!this->supports_stream_type(option.type)) {
        LUISA_ERROR_WITH_LOCATION(
            "A DirectStorage stream of type {} cannot be created: "
            "DStorageCapabilities::supports_download is {}.",
            dstorage_stream_type_name(option.type),
            capabilities.supports_download);
    }
    // Direction-specific I/O modes and strict alignment/direct-IO hints are
    // validated against the capability report *before* the backend runs, so a
    // forced Native/hardware-direct request fails closed instead of being
    // silently served by the staged path.  The backend repeats its own checks at
    // dispatch, because validation is optional.
    if (auto error = dstorage_stream_option_error(option, capabilities); !error.empty()) {
        LUISA_ERROR_WITH_LOCATION(
            "Cannot create a DirectStorage {} stream: {}.",
            dstorage_stream_type_name(option.type), error);
    }
    return Stream{this->device(), StreamTag::CUSTOM, this->create_stream_handle(option)};
}

// ---- per-stream asynchronous error reporting & flow control ---------------
// The backend entry points take the opaque stream handle (see
// `dstorage_ext_interface.h`); these forward the real `Stream`'s handle because
// only the complete type knows how to reach it.
inline void DStorageExt::set_error_callback(
    Stream &stream, DStorageErrorCallback callback) noexcept {
    this->set_stream_error_callback(stream.handle(), std::move(callback));
}

inline DStorageErrorRecord DStorageExt::poll_last_error(Stream &stream) noexcept {
    return this->poll_stream_last_error(stream.handle());
}

inline void DStorageExt::cancel_requests(
    Stream &stream, uint64_t mask, uint64_t value) noexcept {
    this->cancel_stream_requests(stream.handle(), mask, value);
}

inline DStorageQueueStatus DStorageExt::query_queue_status(const Stream &stream) const noexcept {
    return this->query_stream_queue_status(stream.handle());
}

/// Host memory allocated by the extension (`DStorageExt::allocate_host_memory()`).
///
/// The range lives in memory the backend itself can DMA from: on VK it is a
/// host-visible `VkBuffer` submitted straight to the transfer queue, on CUDA a
/// `cuMemHostAlloc` range with a device address, on DX a 4 KiB-aligned staging
/// range.  Writing `data()` and reading through `view()` therefore moves the
/// payload with no caller-side copy on the fast path.
///
/// The class uses `Resource::Tag::DSTORAGE_PINNED_MEMORY` because a view of it
/// *is* a `MemorySource`; the handle is the extension's own host-memory handle
/// and is released through `free_host_memory_handle()`.
class DStorageHostMemory : public Resource {

private:
    friend class DStorageReadBatchBuilder;

    DStorageExt *_ext;
    void *_host_ptr;
    size_t _size_bytes;
    /// Intended role of the range.  A `Download`-only range is never an upload
    /// source, and only `Download`/`Bidirectional` ranges are CPU-readable
    /// download destinations.
    DStorageHostMemoryUsage _usage{DStorageHostMemoryUsage::Upload};

private:
    // Proxy move constructor, same trick as `DStorageFile`: it keeps the payload
    // of `mem` readable until it has been handed over.
    DStorageHostMemory(DStorageHostMemory &&mem,
                       DStorageExt *ext,
                       void *host_ptr,
                       size_t size_bytes,
                       DStorageHostMemoryUsage usage) noexcept
        : Resource{std::move(mem)},
          _ext{ext}, _host_ptr{host_ptr}, _size_bytes{size_bytes},
          _usage{usage} {}

public:
    /// Legacy construction: an `Upload`-usage range, as before.
    explicit DStorageHostMemory(DStorageExt *ext,
                                const DStorageExt::HostMemoryInfo &info) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_PINNED_MEMORY, info},
          _ext{ext}, _host_ptr{info.host_ptr}, _size_bytes{info.size_bytes} {}

    DStorageHostMemory(DStorageExt *ext,
                       const DStorageExt::HostMemoryInfo &info,
                       DStorageHostMemoryUsage usage) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_PINNED_MEMORY, info},
          _ext{ext}, _host_ptr{info.host_ptr}, _size_bytes{info.size_bytes},
          _usage{usage} {}

    DStorageHostMemory(const DStorageHostMemory &rhs) noexcept
        : Resource{rhs}, _ext{rhs._ext},
          _host_ptr{rhs._host_ptr}, _size_bytes{rhs._size_bytes},
          _usage{rhs._usage} {}
    DStorageHostMemory(DStorageHostMemory &&rhs) noexcept
        : DStorageHostMemory{std::move(rhs), rhs._ext, rhs._host_ptr,
                             rhs._size_bytes, rhs._usage} {}

    DStorageHostMemory &operator=(DStorageHostMemory const &rhs) noexcept {
        if (this != &rhs) [[likely]] {
            Resource::operator=(rhs);
            _ext = rhs._ext;
            _host_ptr = rhs._host_ptr;
            _size_bytes = rhs._size_bytes;
            _usage = rhs._usage;
        }
        return *this;
    }
    DStorageHostMemory &operator=(DStorageHostMemory &&rhs) noexcept {
        if (this != &rhs) [[likely]] {
            auto ext = rhs._ext;
            auto host_ptr = rhs._host_ptr;
            auto size_bytes = rhs._size_bytes;
            auto usage = rhs._usage;
            Resource::operator=(std::move(rhs));
            _ext = ext;
            _host_ptr = host_ptr;
            _size_bytes = size_bytes;
            _usage = usage;
        }
        return *this;
    }
    using Resource::operator bool;

    ~DStorageHostMemory() noexcept override { _release(); }

    [[nodiscard]] void *data() noexcept { return _host_ptr; }
    [[nodiscard]] const void *data() const noexcept { return _host_ptr; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }

    /// Intended role of the range (`Upload`, `Download` or `Bidirectional`).
    [[nodiscard]] auto usage() const noexcept { return _usage; }
    /// Whether this range may be handed to a read command as a source.
    [[nodiscard]] bool is_upload_source() const noexcept {
        return dstorage_host_memory_is_upload_source(_usage);
    }
    /// Whether this range is a CPU-readable download destination.
    [[nodiscard]] bool is_download_destination() const noexcept {
        return dstorage_host_memory_is_cpu_readable(_usage);
    }
    /// Access a view of this range carries: upload-only ranges are read-only,
    /// `Download` ranges write-only, `Bidirectional` ranges read-write.
    [[nodiscard]] DStorageFileAccess access() const noexcept {
        return dstorage_host_memory_access(_usage);
    }

    [[nodiscard]] luisa::span<std::byte> span() noexcept {
        return luisa::span<std::byte>{static_cast<std::byte *>(_host_ptr), _size_bytes};
    }
    [[nodiscard]] luisa::span<const std::byte> span() const noexcept {
        return luisa::span<const std::byte>{static_cast<const std::byte *>(_host_ptr), _size_bytes};
    }

    /// A `MemorySource` view of the whole allocation (or of a sub-range of it).
    ///
    /// Only an `Upload`/`Bidirectional` range is a legal source, so a
    /// `Download`-only allocation is rejected here instead of being handed to a
    /// read command.
    [[nodiscard]] DStorageFileView view(size_t offset_bytes = 0u) const noexcept {
        _check_upload_source();
        LUISA_ASSERT(offset_bytes <= _size_bytes, "Offset exceeds host memory size.");
        return view(offset_bytes, _size_bytes - offset_bytes);
    }
    [[nodiscard]] DStorageFileView view(size_t offset_bytes, size_t size_bytes) const noexcept {
        _check_upload_source();
        LUISA_ASSERT(offset_bytes <= _size_bytes &&
                         size_bytes <= _size_bytes - offset_bytes,
                     "Offset exceeds host memory size.");
        // `DStorageHostMemory` is a friend of `DStorageFileView`, so the private
        // (handle, offset, size, is_pinned_memory, access) constructor is reachable
        // here; the access records whether the range may also be a destination.
        return DStorageFileView{handle(), offset_bytes, size_bytes, true, access()};
    }

    template<typename ResourceOrView>
    [[nodiscard]] auto copy_to(ResourceOrView &&resource,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        _check_upload_source();
        return view().copy_to(std::forward<ResourceOrView>(resource), compression);
    }
    [[nodiscard]] auto copy_to(void *data, size_t size,
                               DStorageCompression compression = DStorageCompression::None) const noexcept {
        _check_upload_source();
        return view().copy_to(data, size, compression);
    }

    /// Manufacture a write **into** this host range: a `MemoryDestination`
    /// bounded by the allocation, so it is always fixed (host memory never
    /// grows).  Requires a CPU-readable `Download`/`Bidirectional` range, and the
    /// memory must stay alive and unread until the write completes.
    [[nodiscard]] luisa::unique_ptr<DStorageWriteCommand> copy_from(
        DStorageDeviceView const &source) const noexcept {
        return source.copy_to(*this);
    }
    template<typename Image>
        requires is_sparse_image_v<Image> || is_image_v<Image>
    [[nodiscard]] auto copy_to(
        Image &&image, uint2 start_coord, uint2 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to(std::forward<Image>(image), start_coord, size, mip_level, compression);
    }
    template<typename Volume>
        requires is_sparse_volume_v<Volume> || is_volume_v<Volume>
    [[nodiscard]] auto copy_to(
        Volume &&volume, uint3 start_coord, uint3 size, uint mip_level,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to(std::forward<Volume>(volume), start_coord, size, mip_level, compression);
    }

    /// Explicit-source-layout variant of `copy_to()`; forwards to `view()`.
    template<typename ResourceOrView>
    [[nodiscard]] auto copy_to(ResourceOrView &&resource, DStorageTextureLayout layout,
                               DStorageCompression compression = DStorageCompression::None,
                               uint32_t row_pitch_bytes = 0u,
                               uint32_t slice_pitch_bytes = 0u) const noexcept {
        return view().copy_to(std::forward<ResourceOrView>(resource), layout, compression,
                              row_pitch_bytes, slice_pitch_bytes);
    }

    /// Load a whole mip chain in one request; forwards to `view()`.
    template<typename TextureOrView>
    [[nodiscard]] auto copy_to_mips(
        TextureOrView &&texture, uint32_t first_level, uint32_t level_count,
        DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to_mips(std::forward<TextureOrView>(texture), first_level,
                                   level_count, layout, compression);
    }

    /// Populate a range of 64 KiB sparse tiles; forwards to `view()`.
    template<typename SparseImage>
    [[nodiscard]] auto copy_to_tiles(
        SparseImage &&image, uint2 tile_offset, uint2 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to_tiles(std::forward<SparseImage>(image), tile_offset,
                                    tile_count, mip_level, compression);
    }
    template<typename SparseVolume>
    [[nodiscard]] auto copy_to_tiles(
        SparseVolume &&volume, uint3 tile_offset, uint3 tile_count,
        uint32_t mip_level = 0u,
        DStorageCompression compression = DStorageCompression::None) const noexcept {
        return view().copy_to_tiles(std::forward<SparseVolume>(volume), tile_offset,
                                    tile_count, mip_level, compression);
    }

private:
    void _check_upload_source() const noexcept {
        LUISA_ASSERT(is_upload_source(),
                     "DStorageHostMemory of {} usage cannot be a MemorySource; only "
                     "Upload and Bidirectional ranges may be read.",
                     dstorage_host_memory_usage_name(_usage));
    }

protected:
    void destroy() noexcept override {
        if (handle() != invalid_resource_handle) {
            _ext->free_host_memory_handle(handle());
        }
    }
};

inline DStorageFileView::DStorageFileView(const DStorageHostMemory &mem) noexcept
    : DStorageFileView{mem.view(0u, mem.size_bytes())} {}

inline DStorageFileView::DStorageFileView(const DStorageHostMemory &mem,
                                          size_t offset_bytes, size_t size_bytes) noexcept
    : DStorageFileView{mem.view(offset_bytes, size_bytes)} {}

/// A source a batch entry may read from: a view, a file or a host allocation.
template<typename T>
concept DStorageBatchSource =
    std::is_same_v<std::remove_cvref_t<T>, DStorageFileView> ||
    std::is_same_v<std::remove_cvref_t<T>, DStorageFile> ||
    std::is_same_v<std::remove_cvref_t<T>, DStorageHostMemory>;

namespace detail {
[[nodiscard]] inline DStorageFileView dstorage_batch_view(const DStorageFileView &view) noexcept { return view; }
[[nodiscard]] inline DStorageFileView dstorage_batch_view(const DStorageFile &file) noexcept { return file.view(); }
[[nodiscard]] inline DStorageFileView dstorage_batch_view(const DStorageHostMemory &mem) noexcept { return mem.view(); }
}// namespace detail

/// Collects read descriptors and turns them into one `DStorageReadBatchCommand`.
///
/// Every `add()` overload mirrors the matching `DStorageFileView::copy_to()`
/// (same clamping and the same texture-layout validation), so a batch behaves
/// exactly like the sequence of single reads it replaces - except that a
/// backend may reorder/coalesce the entries when `set_unordered()` was called.
class DStorageReadBatchBuilder {

private:
    luisa::vector<DStorageReadDesc> _requests;
    DStorageBatchFlags _flags{DStorageBatchFlags::None};
    uint64_t _tag{0u};

private:
    void _push(const DStorageFileView &view,
               DStorageReadCommand::Request request,
               DStorageCompression compression) {
        _requests.emplace_back(DStorageReadDesc{
            view.dstorage_source(), std::move(request), compression});
    }

public:
    DStorageReadBatchBuilder() noexcept = default;

    void reserve(size_t n) { _requests.reserve(n); }
    /// Declare that the destination ranges of this batch are pairwise disjoint
    /// (a backend may then submit/reorder them freely).  The validation layer
    /// still rejects an actual overlap.
    void set_unordered(bool unordered = true) noexcept {
        auto bits = to_underlying(_flags);
        auto bit = to_underlying(DStorageBatchFlags::UnorderedDestinations);
        _flags = static_cast<DStorageBatchFlags>(unordered ? (bits | bit) : (bits & ~bit));
    }
    void set_flags(DStorageBatchFlags flags) noexcept { _flags = flags; }
    void set_tag(uint64_t tag) noexcept { _tag = tag; }
    [[nodiscard]] auto flags() const noexcept { return _flags; }
    [[nodiscard]] auto tag() const noexcept { return _tag; }
    [[nodiscard]] auto size() const noexcept { return _requests.size(); }
    [[nodiscard]] bool empty() const noexcept { return _requests.empty(); }
    void clear() noexcept { _requests.clear(); }

    /// Buffer destination (`Buffer<T>` / `BufferView<T>`).
    template<typename Source, typename BufferOrView>
        requires DStorageBatchSource<Source> && is_buffer_or_view_v<BufferOrView>
    void add(Source &&source, BufferOrView &&buffer,
             DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for(std::forward<BufferOrView>(buffer), compression), compression);
    }

    /// Whole-texture image destination.
    template<typename Source, typename ImageOrView>
        requires DStorageBatchSource<Source> && is_image_or_view_v<ImageOrView>
    void add(Source &&source, ImageOrView &&image,
             DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for(std::forward<ImageOrView>(image), compression), compression);
    }

    /// Whole-texture volume destination.
    template<typename Source, typename VolumeOrView>
        requires DStorageBatchSource<Source> && is_volume_or_view_v<VolumeOrView>
    void add(Source &&source, VolumeOrView &&volume,
             DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for(std::forward<VolumeOrView>(volume), compression), compression);
    }

    /// Sub-region of a 2D image (or sparse image) at `mip_level`.
    template<typename Source, typename Image>
        requires DStorageBatchSource<Source> && (is_sparse_image_v<Image> || is_image_v<Image>)
    void add(Source &&source, Image &&image,
             uint2 start_coord, uint2 size, uint mip_level,
             DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for(std::forward<Image>(image), start_coord, size, mip_level, compression), compression);
    }

    /// Sub-region of a 3D volume (or sparse volume) at `mip_level`.
    template<typename Source, typename Volume>
        requires DStorageBatchSource<Source> && (is_sparse_volume_v<Volume> || is_volume_v<Volume>)
    void add(Source &&source, Volume &&volume,
             uint3 start_coord, uint3 size, uint mip_level,
             DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for(std::forward<Volume>(volume), start_coord, size, mip_level, compression), compression);
    }

    /// Raw host memory destination.
    template<typename Source>
        requires DStorageBatchSource<Source>
    void add(Source &&source, void *data, size_t size,
             DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for(data, size, compression), compression);
    }

    template<typename Source, typename T>
        requires DStorageBatchSource<Source>
    void add(Source &&source, luisa::span<T> data,
             DStorageCompression compression = DStorageCompression::None) {
        add(std::forward<Source>(source), static_cast<void *>(data.data()),
            data.size_bytes(), compression);
    }

    /// Explicit-source-layout whole-texture destination (see
    /// `DStorageFileView::copy_to`).
    template<typename Source, typename TextureOrView>
        requires DStorageBatchSource<Source> &&
                 (is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>)
    void add(Source &&source, TextureOrView &&texture,
             DStorageTextureLayout layout,
             DStorageCompression compression = DStorageCompression::None,
             uint32_t row_pitch_bytes = 0u,
             uint32_t slice_pitch_bytes = 0u) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for(std::forward<TextureOrView>(texture), layout,
                                     compression, row_pitch_bytes, slice_pitch_bytes),
              compression);
    }

    /// Whole mip chain in one batch entry.
    template<typename Source, typename TextureOrView>
        requires DStorageBatchSource<Source> &&
                 (is_image_or_view_v<TextureOrView> || is_volume_or_view_v<TextureOrView>)
    void add_mips(Source &&source, TextureOrView &&texture,
                  uint32_t first_level, uint32_t level_count,
                  DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
                  DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for_mips(std::forward<TextureOrView>(texture),
                                          first_level, level_count, layout, compression),
              compression);
    }

    /// Range of 64 KiB sparse tiles of a sparse image.
    template<typename Source, typename SparseImage>
        requires DStorageBatchSource<Source> && is_sparse_image_v<SparseImage>
    void add_tiles(Source &&source, SparseImage &&image,
                   uint2 tile_offset, uint2 tile_count,
                   uint32_t mip_level = 0u,
                   DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for_tiles(std::forward<SparseImage>(image), tile_offset,
                                           tile_count, mip_level, compression),
              compression);
    }

    /// Range of 64 KiB sparse tiles of a sparse volume.
    template<typename Source, typename SparseVolume>
        requires DStorageBatchSource<Source> && is_sparse_volume_v<SparseVolume>
    void add_tiles(Source &&source, SparseVolume &&volume,
                   uint3 tile_offset, uint3 tile_count,
                   uint32_t mip_level = 0u,
                   DStorageCompression compression = DStorageCompression::None) {
        auto view = detail::dstorage_batch_view(source);
        _push(view, view.request_for_tiles(std::forward<SparseVolume>(volume), tile_offset,
                                           tile_count, mip_level, compression),
              compression);
    }

    /// Hand the collected descriptors over to a command (the builder is left
    /// empty and may be reused).
    [[nodiscard]] luisa::unique_ptr<DStorageReadBatchCommand> build() noexcept {
        auto requests = std::move(_requests);
        _requests.clear();
        return luisa::make_unique<DStorageReadBatchCommand>(
            std::move(requests), _flags, _tag);
    }
};

inline DStorageHostMemory DStorageExt::allocate_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    // `write_combined` and `gpu_read_only` are legacy *upload* hints.  A
    // CPU-readable destination must not be write-combined (CPU reads are very
    // slow) and must not be mapped write-only, so a conflicting request is
    // downgraded with a prominent diagnostic instead of being passed through to a
    // backend that may not know about `usage`.
    auto effective = option;
    if (dstorage_host_memory_is_cpu_readable(option.usage)) {
        if (effective.write_combined) {
            LUISA_WARNING_WITH_LOCATION(
                "allocate_host_memory({}) requested {} usage together with "
                "write_combined=true; write-combined memory cannot be read back on "
                "the CPU, so the range is allocated as ordinary CPU-readable "
                "memory instead.",
                size_bytes, dstorage_host_memory_usage_name(option.usage));
            effective.write_combined = false;
        }
        // `gpu_read_only` only applies to an upload range; leaving it set would let
        // a backend pick a write-only mapping for a download destination.
        effective.gpu_read_only = false;
    }
    return DStorageHostMemory{this,
                              this->allocate_host_memory_handle(size_bytes, effective),
                              option.usage};
}

// ---------------------------------------------------------------------------
// Native device registration (conservative RAII wrapper)
// ---------------------------------------------------------------------------

namespace detail {

/// Shared control block of one native buffer registration: it owns a `Buffer<T>`
/// copy (so the device range cannot die while a native transfer is in flight)
/// plus the backend's registration handle, and deregisters exactly once.
template<typename T>
class DStorageBufferRegistrationControl {

private:
    DStorageExt *_ext;
    Buffer<T> _buffer;
    uint64_t _registration_handle{invalid_resource_handle};

public:
    DStorageBufferRegistrationControl(DStorageExt *ext, Buffer<T> buffer,
                                      uint64_t registration_handle) noexcept
        : _ext{ext}, _buffer{std::move(buffer)},
          _registration_handle{registration_handle} {}
    DStorageBufferRegistrationControl(
        DStorageBufferRegistrationControl const &) = delete;
    DStorageBufferRegistrationControl &operator=(
        DStorageBufferRegistrationControl const &) = delete;
    ~DStorageBufferRegistrationControl() noexcept {
        if (_registration_handle != invalid_resource_handle) {
            _ext->unregister_buffer_handle(_registration_handle);
        }
    }

    [[nodiscard]] auto const &buffer() const noexcept { return _buffer; }
    [[nodiscard]] auto handle() const noexcept { return _registration_handle; }
    [[nodiscard]] bool valid() const noexcept {
        return _registration_handle != invalid_resource_handle;
    }
};

}// namespace detail

/// RAII wrapper of a native (CUDA cuFile) buffer registration.
///
/// Copyable: every copy shares the same control block, so registration and
/// deregistration happen exactly once per registration - never per request - and
/// destroying a wrapper right after a dispatch is safe: an in-flight native
/// read/write retains the block, and the block keeps the `Buffer<T>` alive and
/// deregisters only when the last reference is gone.
///
/// A backend without `DStorageCapabilities::supports_device_registration` returns
/// an invalid wrapper (no backend call is made), so `valid()` is the single
/// "can I use the native path" question.
template<typename T>
class DStorageBufferRegistration {

private:
    luisa::shared_ptr<detail::DStorageBufferRegistrationControl<T>> _control;

public:
    DStorageBufferRegistration() noexcept = default;
    explicit DStorageBufferRegistration(
        luisa::shared_ptr<detail::DStorageBufferRegistrationControl<T>> control) noexcept
        : _control{std::move(control)} {}

    [[nodiscard]] bool valid() const noexcept {
        return _control != nullptr && _control->valid();
    }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    /// The registered buffer (a copy of the one the wrapper owns).  A default
    /// (invalid) buffer when the registration is invalid.
    [[nodiscard]] Buffer<T> buffer() const noexcept {
        return _control != nullptr ? _control->buffer() : Buffer<T>{};
    }
    /// Backend registration handle (`invalid_resource_handle` when invalid).
    [[nodiscard]] uint64_t handle() const noexcept {
        return _control != nullptr ? _control->handle() : invalid_resource_handle;
    }
};

// ---------------------------------------------------------------------------
// Write destinations and the deferred command factories
// ---------------------------------------------------------------------------

namespace detail {

/// Growing file destination: `[offset, offset + required)` may extend EOF, so the
/// backend reserves `max(frontier, offset + required)` at submission and
/// zero-fills the gap it exposes.
[[nodiscard]] inline DStorageWriteCommand::Destination
dstorage_growing_file_destination(const DStorageFile &file, size_t offset_bytes,
                                  size_t required_bytes) noexcept {
    LUISA_ASSERT(file.is_writable(),
                 "DStorage write destination was opened {}; a growing write needs "
                 "WriteOnly or ReadWrite access.",
                 dstorage_file_access_name(file.access()));
    LUISA_ASSERT(!file.is_pinned_memory(),
                 "A pinned-memory DStorageFile is a fixed memory destination; "
                 "positioned growth/append applies only to OS files.");
    LUISA_ASSERT(!file.growth_failed(),
                 "Growth of this DStorageFile already failed; recreate it with "
                 "create_file() or repair/truncate it outside DStorage and reopen "
                 "it before writing more.");
    LUISA_ASSERT(offset_bytes <=
                     std::numeric_limits<size_t>::max() - required_bytes,
                 "DStorage growing write overflows: offset {} + {} byte(s).",
                 offset_bytes, required_bytes);
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::FileDestination{
            .handle = file.handle(),
            .offset_bytes = offset_bytes,
            .size_bytes = required_bytes,
            .mode = DStorageWriteCommand::FileWriteMode::Grow,
            // The command owns a reference, so the growth state survives the
            // destruction of every `DStorageFile` wrapper (and of `file` itself).
            .control = file.control()}};
}

/// Fixed destination: never grows, and a request larger than the destination is
/// an error rather than a truncated transfer.
[[nodiscard]] inline DStorageWriteCommand::Destination
dstorage_fixed_file_destination(const DStorageFileView &view,
                                size_t required_bytes) noexcept {
    LUISA_ASSERT(view.is_writable(),
                 "DStorage write destination view is {}; a fixed write needs a "
                 "WriteOnly/ReadWrite file or a Download/Bidirectional host range.",
                 dstorage_file_access_name(view.access()));
    LUISA_ASSERT(required_bytes <= view.size_bytes(),
                 "DStorage fixed write of {} byte(s) does not fit the {} byte(s) "
                 "destination view; a fixed destination is never truncated. Use a "
                 "whole-file copy_from()/append_from() to grow the destination.",
                 required_bytes, view.size_bytes());
    if (view.is_pinned_memory()) {
        // A pinned range always produces fixed MemoryDestination semantics, which
        // is also why its size never comes from a file-growth watermark.
        return DStorageWriteCommand::Destination{
            DStorageWriteCommand::MemoryDestination{
                .handle = view.handle(),
                .offset_bytes = view.offset_bytes(),
                .size_bytes = view.size_bytes()}};
    }
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::FileDestination{
            .handle = view.handle(),
            .offset_bytes = view.offset_bytes(),
            .size_bytes = view.size_bytes(),
            .mode = DStorageWriteCommand::FileWriteMode::Fixed,
            // The view keeps the handle's control block alive; copying it into
            // the destination lets the command outlive the view and wrapper.
            .control = view.file_control()}};
}

/// A pinned-memory `DStorageFile` is always a *fixed* memory destination bounded
/// by the pinned range: it never grows, and its size never comes from a file
/// growth watermark.
[[nodiscard]] inline DStorageWriteCommand::Destination
dstorage_host_memory_destination_from_file(const DStorageFile &file,
                                           size_t required_bytes) noexcept {
    LUISA_ASSERT(file.is_pinned_memory(),
                 "A pinned-memory destination expected here.");
    LUISA_ASSERT(file.is_writable(),
                 "A const-originated pin_memory() range is upload-only and cannot be "
                 "a download destination.");
    LUISA_ASSERT(required_bytes <= file.size_bytes(),
                 "DStorage write of {} byte(s) does not fit the {} byte(s) pinned "
                 "range.",
                 required_bytes, file.size_bytes());
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::MemoryDestination{
            .handle = file.handle(),
            .offset_bytes = 0u,
            .size_bytes = file.size_bytes()}};
}

[[nodiscard]] inline DStorageWriteCommand::Destination
dstorage_host_memory_destination(const DStorageHostMemory &memory,
                                 size_t required_bytes) noexcept {
    LUISA_ASSERT(memory.is_download_destination(),
                 "DStorageHostMemory of {} usage cannot be a download destination; "
                 "use Download or Bidirectional memory.",
                 dstorage_host_memory_usage_name(memory.usage()));
    LUISA_ASSERT(required_bytes <= memory.size_bytes(),
                 "DStorage write of {} byte(s) does not fit the {} byte(s) host "
                 "memory destination.",
                 required_bytes, memory.size_bytes());
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::MemoryDestination{
            .handle = memory.handle(),
            .offset_bytes = 0u,
            .size_bytes = memory.size_bytes()}};
}

[[nodiscard]] inline DStorageWriteCommand::Destination
dstorage_raw_memory_destination(void *data, size_t size_bytes,
                                size_t required_bytes) noexcept {
    LUISA_ASSERT(data != nullptr || required_bytes == 0u,
                 "A raw DStorage write destination of {} byte(s) needs non-null "
                 "storage.",
                 required_bytes);
    LUISA_ASSERT(required_bytes <= size_bytes,
                 "DStorage write of {} byte(s) does not fit the {} byte(s) raw "
                 "destination.",
                 required_bytes, size_bytes);
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::RawMemoryDestination{
            .data = data, .size_bytes = size_bytes}};
}

}// namespace detail

inline luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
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

inline luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
    DStorageFileView const &view) const noexcept {
    return _make(detail::dstorage_fixed_file_destination(
        view, required_destination_size_bytes()));
}

inline luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
    DStorageHostMemory const &memory) const noexcept {
    return _make(detail::dstorage_host_memory_destination(
        memory, required_destination_size_bytes()));
}

inline luisa::unique_ptr<DStorageWriteCommand> DStorageDeviceView::copy_to(
    void *data, size_t size_bytes) const noexcept {
    return _make(detail::dstorage_raw_memory_destination(
        data, size_bytes, required_destination_size_bytes()));
}

inline luisa::unique_ptr<DStorageWriteCommand> DStorageFileView::copy_from(
    DStorageDeviceView const &source) const noexcept {
    return source.copy_to(*this);
}

inline luisa::unique_ptr<DStorageWriteCommand> DStorageFile::copy_from(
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

inline DStorageAppendRequest DStorageFile::append_from(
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

// ---------------------------------------------------------------------------
// File-destination retention checks
// ---------------------------------------------------------------------------

// Defined here (and not in `dstorage_cmd.h`) because they need the complete
// `DStorageFileControl` type: a destination is only valid when its shared control
// block really belongs to the handle it names, which is what lets a backend commit
// growth into the same state every wrapper observes.

inline bool DStorageWriteCommand::has_file_control() const noexcept {
    if (auto file = file_destination()) {
        return file->control != nullptr && file->control->handle() == file->handle;
    }
    if (auto append = append_destination()) {
        return append->control != nullptr && append->control->handle() == append->handle;
    }
    // A memory/raw destination has no file control to verify.
    return true;
}

inline bool DStorageWriteDesc::has_file_control() const noexcept {
    if (auto file = file_destination()) {
        return file->control != nullptr && file->control->handle() == file->handle;
    }
    if (auto append = append_destination()) {
        return append->control != nullptr && append->control->handle() == append->handle;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Destination state and checked planning
// ---------------------------------------------------------------------------

/// Snapshot the frontend state a write plan is checked against.
[[nodiscard]] inline DStorageWriteDestinationState dstorage_write_destination_state(
    DStorageFileControl const &control) noexcept {
    return DStorageWriteDestinationState{
        .known = true,
        .access = control.access(),
        .committed_size_bytes = control.committed_size(),
        .reserved_size_bytes = control.reserved_size(),
        .growth_failed = control.growth_failed(),
        .handle = control.handle()};
}

/// Same as above for a retained control block; a null block leaves the state
/// unknown, which makes a file destination fail closed (`MissingFileControl`).
[[nodiscard]] inline DStorageWriteDestinationState dstorage_write_destination_state(
    DStorageFileControl const *control) noexcept {
    return control == nullptr ? DStorageWriteDestinationState{} : dstorage_write_destination_state(*control);
}

/// Checked, pre-reservation plan of a write command that resolves its own file
/// destination's control block.  Nothing is reserved, zeroed or committed.
[[nodiscard]] inline DStorageWritePlan dstorage_plan_write(
    DStorageWriteCommand const &command) noexcept {
    auto state = DStorageWriteDestinationState{};
    if (auto file = command.file_destination()) {
        state = dstorage_write_destination_state(file->control.get());
    } else if (auto append = command.append_destination()) {
        state = dstorage_write_destination_state(append->control.get());
    }
    auto plan = DStorageWritePlan{};
    dstorage_plan_write(command.source(), command.destination(), state, plan);
    return plan;
}

/// Checked plan of one batch entry.  A destination whose control block is null
/// or belongs to another handle cannot be verified and is rejected.
[[nodiscard]] inline DStorageWritePlan dstorage_plan_write(
    DStorageWriteDesc const &desc) noexcept {
    auto state = DStorageWriteDestinationState{};
    if (auto file = desc.file_destination()) {
        state = dstorage_write_destination_state(file->control.get());
    } else if (auto append = desc.append_destination()) {
        state = dstorage_write_destination_state(append->control.get());
    }
    auto plan = DStorageWritePlan{};
    dstorage_plan_write(desc.source, desc.destination, state, plan);
    return plan;
}

// ---------------------------------------------------------------------------
// Stream/file route reporting and native registration
// ---------------------------------------------------------------------------

inline DStorageStreamInfo DStorageExt::query_stream_info(const Stream &stream) const noexcept {
    return this->query_stream_info_handle(stream.handle());
}

inline DStorageFileInfo DStorageExt::query_file_info(const DStorageFile &file) const noexcept {
    if (!file) { return {}; }
    auto info = this->query_file_info_handle(file.handle());
    // The frontend's shared control block is authoritative for the logical
    // values, so every wrapper copy of one handle reports the same access, size
    // and growth state on every backend.
    info.access = file.access();
    info.committed_logical_size = file.size_bytes();
    info.reserved_size = file.reserved_size_bytes();
    info.growth_failed = file.growth_failed();
    return info;
}

template<typename T>
DStorageBufferRegistration<T> DStorageExt::register_buffer(Buffer<T> buffer) noexcept {
    if (!buffer || !this->query_capabilities().supports_device_registration) {
        // Fail closed: no backend call, no fake handle.  The caller can still
        // probe `supports_device_registration` to choose a staged route.
        return {};
    }
    auto info = this->register_buffer_handle(buffer.handle(),
                                             buffer.size_bytes(),
                                             DStorageStreamType::Upload);
    if (!info.valid()) { return {}; }
    return DStorageBufferRegistration<T>{
        luisa::make_shared<detail::DStorageBufferRegistrationControl<T>>(
            this, std::move(buffer), info.handle)};
}

// ---------------------------------------------------------------------------
// Write batch builder
// ---------------------------------------------------------------------------

/// Collects write descriptors and turns them into one
/// `DStorageWriteBatchCommand`.
///
/// Every `add*()` overload applies the same construction-time checks as the
/// single-command factories above (access, pinned-memory rules, destination
/// capacity, growth-failure poisoning), so a batch behaves exactly like the
/// sequence of single writes it replaces - except that a backend may coalesce or
/// reorder the entries when `set_unordered()` was called.
class DStorageWriteBatchBuilder {

private:
    luisa::vector<DStorageWriteDesc> _requests;
    DStorageWriteBatchFlags _flags{DStorageWriteBatchFlags::None};
    uint64_t _tag{0u};

private:
    void _push(DStorageDeviceView const &source,
               DStorageWriteCommand::Destination destination) {
        _requests.emplace_back(DStorageWriteDesc{
            source.source(), std::move(destination),
            source.texture_download_mode(), source.flags()});
    }

public:
    DStorageWriteBatchBuilder() noexcept = default;

    void reserve(size_t n) { _requests.reserve(n); }
    void clear() noexcept { _requests.clear(); }
    void set_tag(uint64_t tag) noexcept { _tag = tag; }
    void set_flags(DStorageWriteBatchFlags flags) noexcept { _flags = flags; }
    /// Declare that the resolved destination ranges are pairwise disjoint, which
    /// is what allows a backend to reorder/coalesce them (validation still checks
    /// it).  Source (device) ranges may overlap freely.
    void set_unordered(bool unordered = true) noexcept {
        auto bits = to_underlying(_flags);
        auto bit = to_underlying(DStorageWriteBatchFlags::UnorderedDestinations);
        _flags = static_cast<DStorageWriteBatchFlags>(unordered ? (bits | bit) : (bits & ~bit));
    }
    /// Flush every file destination before the batch completion publishes.
    void set_flush_on_completion(bool flush = true) noexcept {
        auto bits = to_underlying(_flags);
        auto bit = to_underlying(DStorageWriteBatchFlags::FlushOnCompletion);
        _flags = static_cast<DStorageWriteBatchFlags>(flush ? (bits | bit) : (bits & ~bit));
    }
    [[nodiscard]] auto flags() const noexcept { return _flags; }
    [[nodiscard]] auto tag() const noexcept { return _tag; }
    [[nodiscard]] auto size() const noexcept { return _requests.size(); }
    [[nodiscard]] bool empty() const noexcept { return _requests.empty(); }

    /// Positioned **growing** write (may extend EOF at `offset_bytes`).
    void add_positioned(size_t offset_bytes, DStorageDeviceView const &source,
                        DStorageFile const &file) {
        LUISA_ASSERT(!file.is_pinned_memory(),
                     "Positioned growth applies only to OS files; a pinned-memory "
                     "DStorageFile is a fixed memory destination.");
        _push(source, detail::dstorage_growing_file_destination(
                          file, offset_bytes,
                          source.required_destination_size_bytes()));
    }
    /// Positioned grow at offset 0, i.e. `file.copy_from(device_source)`.
    void add(DStorageDeviceView const &source, DStorageFile const &file) {
        add_positioned(0u, source, file);
    }
    /// Fixed write into an immutable destination snapshot.
    void add_fixed(DStorageDeviceView const &source, DStorageFileView const &view) {
        _push(source, detail::dstorage_fixed_file_destination(
                          view, source.required_destination_size_bytes()));
    }
    /// Pinned/backend-owned host destination.
    void add_memory(DStorageDeviceView const &source, DStorageHostMemory const &memory) {
        _push(source, detail::dstorage_host_memory_destination(
                          memory, source.required_destination_size_bytes()));
    }
    /// Raw caller memory destination.
    void add_raw(DStorageDeviceView const &source, void *data, size_t size_bytes) {
        _push(source, detail::dstorage_raw_memory_destination(
                          data, size_bytes, source.required_destination_size_bytes()));
    }
    /// Append entry: the receipt is created here (the caller keeps it to observe
    /// the reserved offset and the committed size after the batch completes).
    [[nodiscard]] luisa::shared_ptr<DStorageAppendReceipt> add_append(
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

    /// Hand the collected descriptors to a command (the builder is left empty and
    /// may be reused).
    [[nodiscard]] luisa::unique_ptr<DStorageWriteBatchCommand> build() noexcept {
        auto requests = std::move(_requests);
        _requests.clear();
        return luisa::make_unique<DStorageWriteBatchCommand>(
            std::move(requests), _flags, _tag);
    }
};

}// namespace luisa::compute
