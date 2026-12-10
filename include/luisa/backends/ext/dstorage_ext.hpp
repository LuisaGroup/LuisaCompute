#pragma once

#include <luisa/core/logging.h>

#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/sparse_image.h>
#include <luisa/runtime/sparse_volume.h>
#include <luisa/runtime/buffer.h>

#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/backends/ext/dstorage_cmd.h>

namespace luisa::compute {

class DStorageHostMemory;
class DStorageReadBatchBuilder;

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

private:
    DStorageFileView(uint64_t handle,
                     size_t offset_bytes,
                     size_t size_bytes,
                     bool is_pinned_memory) noexcept
        : _handle{handle},
          _offset_bytes{offset_bytes},
          _size_bytes{size_bytes},
          _is_pinned_memory{is_pinned_memory} {}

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

    /// A zero-length subview at the very end is legal (`offset == size`).
    [[nodiscard]] auto subview(size_t offset_bytes, size_t size_bytes) const noexcept {
        LUISA_ASSERT(offset_bytes <= _size_bytes, "Offset out of range.");
        LUISA_ASSERT(size_bytes <= _size_bytes - offset_bytes, "Size out of range.");
        return DStorageFileView{_handle, _offset_bytes + offset_bytes,
                                size_bytes, _is_pinned_memory};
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
        LUISA_ASSERT(!mip_levels_known || first_level + level_count <= mip_levels,
                     "Mip range [{}, {}) is out of range (the texture has {} level(s)).",
                     first_level, first_level + level_count, mip_levels);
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

class DStorageFile : public Resource {

private:
    DStorageExt *_ext;
    size_t _size_bytes;

private:
    // proxy move constructor to eliminate the use-after-move problem
    DStorageFile(DStorageFile &&file,
                 DStorageExt *ext,
                 size_t size_bytes) noexcept
        : Resource{std::move(file)},
          _ext{ext}, _size_bytes{size_bytes} {}

public:
    explicit DStorageFile(DStorageExt *ext,
                          const DStorageExt::FileCreationInfo &info) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_FILE, info},
          _ext{ext}, _size_bytes{info.size_bytes} {}

    explicit DStorageFile(DStorageExt *ext,
                          const DStorageExt::PinnedMemoryInfo &info) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_PINNED_MEMORY, info},
          _ext{ext}, _size_bytes{info.size_bytes} {}

    DStorageFile(const DStorageFile &rhs) noexcept
        : Resource{rhs}, _ext{rhs._ext}, _size_bytes{rhs._size_bytes} {}
    DStorageFile(DStorageFile &&rhs) noexcept
        : DStorageFile{std::move(rhs), rhs._ext, rhs._size_bytes} {}

    DStorageFile &operator=(DStorageFile const &rhs) noexcept {
        if (this != &rhs) [[likely]] {
            Resource::operator=(rhs);
            _ext = rhs._ext;
            _size_bytes = rhs._size_bytes;
        }
        return *this;
    }
    DStorageFile &operator=(DStorageFile &&rhs) noexcept {
        if (this != &rhs) [[likely]] {
            // the proxy move constructor above keeps the payload of `rhs` readable
            // until it has been handed over, so read it before the base assignment
            auto ext = rhs._ext;
            auto size_bytes = rhs._size_bytes;
            Resource::operator=(std::move(rhs));
            _ext = ext;
            _size_bytes = size_bytes;
        }
        return *this;
    }
    using Resource::operator bool;

    ~DStorageFile() noexcept override { _release(); }

    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }

    /// A view of the whole file.  A zero-length file yields a zero-length view.
    ///
    /// Note that `open_file` on a 0-byte file returns an *invalid* `DStorageFile`
    /// (`!file`), matching DX / VK / CUDA, so a view of an empty file can only be
    /// reached through a file that shrank after it was opened.
    [[nodiscard]] DStorageFileView view(size_t offset_bytes = 0u) const noexcept {
        LUISA_ASSERT(offset_bytes <= _size_bytes, "Offset exceeds file size.");
        return DStorageFileView{*this}.subview(offset_bytes, _size_bytes - offset_bytes);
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
                       file.tag() == Resource::Tag::DSTORAGE_PINNED_MEMORY} {}

inline DStorageFileView::DStorageFileView(const DStorageFile &file, size_t offset_bytes, size_t size_bytes) noexcept
    : DStorageFileView{file.handle(), offset_bytes, size_bytes,
                       file.tag() == Resource::Tag::DSTORAGE_PINNED_MEMORY} {
    LUISA_ASSERT(offset_bytes <= file.size_bytes() &&
                     size_bytes <= file.size_bytes() - offset_bytes,
                 "Offset exceeds file size.");
}

inline DStorageFile DStorageExt::open_file(luisa::string_view path) noexcept {
    return DStorageFile{this, this->open_file_handle(path)};
}

inline DStorageFile DStorageExt::pin_memory(void *ptr, size_t size_bytes) noexcept {
    return DStorageFile{this, this->pin_host_memory(ptr, size_bytes)};
}

inline DStorageFile DStorageExt::pin_memory(const void *ptr, size_t size_bytes) noexcept {
    // A pinned range is only ever read through the DStorage path, so the
    // protected virtual keeps its `void *` signature (all backends implement it)
    // and the constness is dropped here.
    return pin_memory(const_cast<void *>(ptr), size_bytes);
}

inline Stream DStorageExt::create_stream(const DStorageStreamOption &option) noexcept {
    // Generic, fail-closed direction guard.  It runs before any backend work, so
    // an upload-only backend rejects `Download` even when its own
    // `create_stream_handle()` ignores `option.type` (Metal/Metal4 read through
    // MTLIO and have no download engine), and an unknown `DStorageStreamType`
    // value is rejected as well.  Callers that want to *probe* the direction
    // without risking a fatal diagnostic use
    // `DStorageCapabilities::supports_download` / `supports_stream_type()`.
    if (!this->supports_stream_type(option.type)) {
        LUISA_ERROR_WITH_LOCATION(
            "A DirectStorage stream of type {} cannot be created: "
            "DStorageCapabilities::supports_download is {}.",
            dstorage_stream_type_name(option.type),
            this->query_capabilities().supports_download);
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

private:
    // Proxy move constructor, same trick as `DStorageFile`: it keeps the payload
    // of `mem` readable until it has been handed over.
    DStorageHostMemory(DStorageHostMemory &&mem,
                       DStorageExt *ext,
                       void *host_ptr,
                       size_t size_bytes) noexcept
        : Resource{std::move(mem)},
          _ext{ext}, _host_ptr{host_ptr}, _size_bytes{size_bytes} {}

public:
    explicit DStorageHostMemory(DStorageExt *ext,
                                const DStorageExt::HostMemoryInfo &info) noexcept
        : Resource{ext->device(), Tag::DSTORAGE_PINNED_MEMORY, info},
          _ext{ext}, _host_ptr{info.host_ptr}, _size_bytes{info.size_bytes} {}

    DStorageHostMemory(const DStorageHostMemory &rhs) noexcept
        : Resource{rhs}, _ext{rhs._ext},
          _host_ptr{rhs._host_ptr}, _size_bytes{rhs._size_bytes} {}
    DStorageHostMemory(DStorageHostMemory &&rhs) noexcept
        : DStorageHostMemory{std::move(rhs), rhs._ext, rhs._host_ptr, rhs._size_bytes} {}

    DStorageHostMemory &operator=(DStorageHostMemory const &rhs) noexcept {
        if (this != &rhs) [[likely]] {
            Resource::operator=(rhs);
            _ext = rhs._ext;
            _host_ptr = rhs._host_ptr;
            _size_bytes = rhs._size_bytes;
        }
        return *this;
    }
    DStorageHostMemory &operator=(DStorageHostMemory &&rhs) noexcept {
        if (this != &rhs) [[likely]] {
            auto ext = rhs._ext;
            auto host_ptr = rhs._host_ptr;
            auto size_bytes = rhs._size_bytes;
            Resource::operator=(std::move(rhs));
            _ext = ext;
            _host_ptr = host_ptr;
            _size_bytes = size_bytes;
        }
        return *this;
    }
    using Resource::operator bool;

    ~DStorageHostMemory() noexcept override { _release(); }

    [[nodiscard]] void *data() noexcept { return _host_ptr; }
    [[nodiscard]] const void *data() const noexcept { return _host_ptr; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }

    [[nodiscard]] luisa::span<std::byte> span() noexcept {
        return luisa::span<std::byte>{static_cast<std::byte *>(_host_ptr), _size_bytes};
    }
    [[nodiscard]] luisa::span<const std::byte> span() const noexcept {
        return luisa::span<const std::byte>{static_cast<const std::byte *>(_host_ptr), _size_bytes};
    }

    /// A `MemorySource` view of the whole allocation (or of a sub-range of it).
    [[nodiscard]] DStorageFileView view(size_t offset_bytes = 0u) const noexcept {
        LUISA_ASSERT(offset_bytes <= _size_bytes, "Offset exceeds host memory size.");
        return view(offset_bytes, _size_bytes - offset_bytes);
    }
    [[nodiscard]] DStorageFileView view(size_t offset_bytes, size_t size_bytes) const noexcept {
        LUISA_ASSERT(offset_bytes <= _size_bytes &&
                         size_bytes <= _size_bytes - offset_bytes,
                     "Offset exceeds host memory size.");
        // `DStorageHostMemory` is a friend of `DStorageFileView`, so the private
        // (handle, offset, size, is_pinned_memory) constructor is reachable here.
        return DStorageFileView{handle(), offset_bytes, size_bytes, true};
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

inline DStorageFile DStorageExt::open_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    return DStorageFile{this, this->open_file_handle(path, option)};
}

inline DStorageHostMemory DStorageExt::allocate_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    return DStorageHostMemory{this, this->allocate_host_memory_handle(size_bytes, option)};
}

}// namespace luisa::compute
